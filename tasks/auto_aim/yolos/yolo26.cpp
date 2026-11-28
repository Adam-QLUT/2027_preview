#include "yolo26.hpp"

#include <fmt/format.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
namespace
{
constexpr std::array<ArmorName, 12> ARMOR_NAMES_BY_CLASS = {
  ArmorName::two,     ArmorName::two,     ArmorName::three,  ArmorName::three,
  ArmorName::four,    ArmorName::four,    ArmorName::sentry, ArmorName::sentry,
  ArmorName::outpost, ArmorName::outpost, ArmorName::base,   ArmorName::base};
constexpr std::array<Color, 12> COLORS_BY_CLASS = {
  Color::red, Color::blue, Color::red, Color::blue, Color::red, Color::blue,
  Color::red, Color::blue, Color::red, Color::blue, Color::red, Color::blue};

float clamp_coordinate(float value, int upper_bound)
{
  return std::clamp(value, 0.0F, static_cast<float>(std::max(upper_bound - 1, 0)));
}
}  // namespace

YOLO26::YOLO26(const std::string & config_path, bool debug) : debug_(debug)
{
  const auto yaml = YAML::LoadFile(config_path);
  model_path_ = yaml["yolo26_model_path"].as<std::string>();
  use_roi_ = yaml["use_roi"] ? yaml["use_roi"].as<bool>() : false;
  if (yaml["use_traditional"] && yaml["use_traditional"].as<bool>()) {
    detector_ = std::make_unique<Detector>(config_path, false);
  }
  if (yaml["roi"]) {
    roi_ = cv::Rect(
      yaml["roi"]["x"].as<int>(), yaml["roi"]["y"].as<int>(), yaml["roi"]["width"].as<int>(),
      yaml["roi"]["height"].as<int>());
  }
  if (yaml["yolo26_confidence_threshold"]) {
    confidence_threshold_ = yaml["yolo26_confidence_threshold"].as<float>();
  }
  if (yaml["yolo26_nms_threshold"]) {
    nms_threshold_ = yaml["yolo26_nms_threshold"].as<float>();
  }
  const auto device = yaml["device"] ? yaml["device"].as<std::string>() : "CPU";

  auto model = core_.read_model(model_path_);
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();
  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, input_size_, input_size_, 3})
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);
  input.model().set_layout("NCHW");
  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    .scale(255.0);

  compiled_model_ = core_.compile_model(
    ppp.build(), device, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
  infer_request_ = compiled_model_.create_infer_request();
  for (auto & slot : async_slots_) slot.request = compiled_model_.create_infer_request();
}

YOLO26::Transform YOLO26::make_transform(const cv::Mat & image) const
{
  if (image.empty()) throw std::invalid_argument("YOLO26 received an empty image");

  Transform transform;
  transform.crop = cv::Rect(0, 0, image.cols, image.rows);
  if (use_roi_) {
    transform.crop = roi_;
    if (transform.crop.width == -1) transform.crop.width = image.cols - transform.crop.x;
    if (transform.crop.height == -1) transform.crop.height = image.rows - transform.crop.y;
    if (
      transform.crop.x < 0 || transform.crop.y < 0 || transform.crop.width <= 0 ||
      transform.crop.height <= 0 || transform.crop.x + transform.crop.width > image.cols ||
      transform.crop.y + transform.crop.height > image.rows) {
      throw std::invalid_argument("Invalid YOLO26 ROI for input image");
    }
  }

  const auto crop_size = transform.crop.size();
  transform.scale = std::min(
    static_cast<double>(input_size_) / crop_size.height,
    static_cast<double>(input_size_) / crop_size.width);
  const auto resized_width =
    std::min(input_size_, static_cast<int>(std::round(crop_size.width * transform.scale)));
  const auto resized_height =
    std::min(input_size_, static_cast<int>(std::round(crop_size.height * transform.scale)));
  transform.pad_x = (input_size_ - resized_width) / 2;
  transform.pad_y = (input_size_ - resized_height) / 2;
  return transform;
}

void YOLO26::prepare_input(
  const cv::Mat & image, cv::Mat & input, const Transform & transform) const
{
  input.create(input_size_, input_size_, CV_8UC3);
  input.setTo(cv::Scalar(114, 114, 114));
  const auto crop = image(transform.crop);
  const auto resized_width =
    std::min(input_size_, static_cast<int>(std::round(crop.cols * transform.scale)));
  const auto resized_height =
    std::min(input_size_, static_cast<int>(std::round(crop.rows * transform.scale)));
  const cv::Rect content(transform.pad_x, transform.pad_y, resized_width, resized_height);
  cv::resize(crop, input(content), content.size());
}

std::list<Armor> YOLO26::detect(const cv::Mat & bgr_img, int frame_count)
{
  if (bgr_img.empty()) return {};
  const auto transform = make_transform(bgr_img);
  cv::Mat input;
  prepare_input(bgr_img, input, transform);
  infer_request_.set_input_tensor(ov::Tensor(ov::element::u8, {1, 640, 640, 3}, input.data));
  infer_request_.infer();

  const auto output_tensor = infer_request_.get_output_tensor();
  const auto shape = output_tensor.get_shape();
  if (shape != ov::Shape{1, output_channels_, candidate_count_}) {
    throw std::runtime_error("Unexpected YOLO26 output shape");
  }
  cv::Mat output(output_channels_, candidate_count_, CV_32F, output_tensor.data());
  return parse(output, bgr_img, transform, frame_count);
}

std::optional<YOLO26::AsyncResult> YOLO26::detect_async(
  const cv::Mat & bgr_img, std::chrono::steady_clock::time_point timestamp, int frame_count)
{
  if (bgr_img.empty()) {
    tools::logger()->warn("Empty image received by YOLO26");
    return std::nullopt;
  }

  auto & submitted = async_slots_[async_submit_slot_];
  bgr_img.copyTo(submitted.image);
  submitted.transform = make_transform(submitted.image);
  submitted.timestamp = timestamp;
  submitted.frame_count = frame_count;
  prepare_input(submitted.image, submitted.input, submitted.transform);
  submitted.request.set_input_tensor(
    ov::Tensor(ov::element::u8, {1, 640, 640, 3}, submitted.input.data));
  submitted.request.start_async();

  const auto completed_slot = async_pending_slot_;
  async_pending_slot_ = async_submit_slot_;
  async_submit_slot_ = 1 - async_submit_slot_;
  if (!completed_slot) return std::nullopt;

  auto & completed = async_slots_[*completed_slot];
  completed.request.wait();
  const auto output_tensor = completed.request.get_output_tensor();
  const auto shape = output_tensor.get_shape();
  if (shape != ov::Shape{1, output_channels_, candidate_count_}) {
    throw std::runtime_error("Unexpected YOLO26 asynchronous output shape");
  }
  cv::Mat output(output_channels_, candidate_count_, CV_32F, output_tensor.data());
  auto armors = parse(output, completed.image, completed.transform, completed.frame_count);
  return AsyncResult{
    std::move(armors), completed.timestamp, std::move(completed.image), completed.frame_count};
}

std::list<Armor> YOLO26::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  if (bgr_img.empty()) return {};
  validate_output(output);
  auto transform = make_transform(bgr_img);
  if (scale > 0.0) transform.scale = scale;
  return parse(output, bgr_img, transform, frame_count);
}

void YOLO26::validate_output(const cv::Mat & output) const
{
  if (
    output.empty() || output.type() != CV_32F || output.rows != output_channels_ ||
    output.cols != candidate_count_) {
    throw std::runtime_error("Unexpected YOLO26 output matrix shape");
  }
}

std::list<Armor> YOLO26::parse(
  cv::Mat & output, const cv::Mat & image, const Transform & transform, int frame_count) const
{
  validate_output(output);

  struct Candidate
  {
    float confidence;
    cv::Rect box;
    std::vector<cv::Point2f> points;
  };
  std::array<std::vector<Candidate>, class_count_> candidates_by_class;
  const auto restore_x = [&transform](float x) {
    return (x - transform.pad_x) / static_cast<float>(transform.scale) + transform.crop.x;
  };
  const auto restore_y = [&transform](float y) {
    return (y - transform.pad_y) / static_cast<float>(transform.scale) + transform.crop.y;
  };

  for (int candidate = 0; candidate < candidate_count_; ++candidate) {
    int class_id = 0;
    float confidence = output.at<float>(4, candidate);
    for (int class_index = 1; class_index < class_count_; ++class_index) {
      const auto score = output.at<float>(4 + class_index, candidate);
      if (score > confidence) {
        confidence = score;
        class_id = class_index;
      }
    }
    if (!std::isfinite(confidence) || confidence < confidence_threshold_) continue;

    const auto center_x = output.at<float>(0, candidate);
    const auto center_y = output.at<float>(1, candidate);
    const auto width = output.at<float>(2, candidate);
    const auto height = output.at<float>(3, candidate);
    if (
      !std::isfinite(center_x) || !std::isfinite(center_y) || !std::isfinite(width) ||
      !std::isfinite(height) || width <= 0.0F || height <= 0.0F) {
      continue;
    }

    const auto x1 =
      std::clamp(restore_x(center_x - width * 0.5F), 0.0F, static_cast<float>(image.cols));
    const auto y1 =
      std::clamp(restore_y(center_y - height * 0.5F), 0.0F, static_cast<float>(image.rows));
    const auto x2 =
      std::clamp(restore_x(center_x + width * 0.5F), 0.0F, static_cast<float>(image.cols));
    const auto y2 =
      std::clamp(restore_y(center_y + height * 0.5F), 0.0F, static_cast<float>(image.rows));
    if (x2 <= x1 || y2 <= y1) continue;

    std::vector<cv::Point2f> points;
    points.reserve(4);
    bool valid_points = true;
    for (int point_index = 0; point_index < 4; ++point_index) {
      const auto x = output.at<float>(16 + point_index * 2, candidate);
      const auto y = output.at<float>(17 + point_index * 2, candidate);
      if (!std::isfinite(x) || !std::isfinite(y)) {
        valid_points = false;
        break;
      }
      points.emplace_back(
        clamp_coordinate(restore_x(x), image.cols), clamp_coordinate(restore_y(y), image.rows));
    }
    if (!valid_points) continue;

    // Ultralytics order is TL, BL, BR, TR; Armor/PnP expects TL, TR, BR, BL.
    points = {points[0], points[3], points[2], points[1]};
    const auto left = static_cast<int>(std::floor(x1));
    const auto top = static_cast<int>(std::floor(y1));
    const auto right = static_cast<int>(std::ceil(x2));
    const auto bottom = static_cast<int>(std::ceil(y2));
    candidates_by_class[class_id].push_back(
      {confidence, cv::Rect(left, top, right - left, bottom - top), std::move(points)});
  }

  std::list<Armor> armors;
  for (int class_id = 0; class_id < class_count_; ++class_id) {
    auto & candidates = candidates_by_class[class_id];
    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    boxes.reserve(candidates.size());
    confidences.reserve(candidates.size());
    for (const auto & candidate : candidates) {
      boxes.push_back(candidate.box);
      confidences.push_back(candidate.confidence);
    }

    std::vector<int> kept;
    cv::dnn::NMSBoxes(boxes, confidences, confidence_threshold_, nms_threshold_, kept);
    for (const auto index : kept) {
      auto & candidate = candidates[index];
      const auto max_width = std::max(
        cv::norm(candidate.points[0] - candidate.points[3]),
        cv::norm(candidate.points[1] - candidate.points[2]));
      const auto max_length = std::max(
        cv::norm(candidate.points[0] - candidate.points[1]),
        cv::norm(candidate.points[3] - candidate.points[2]));
      if (max_width <= 0.0 || max_length <= 0.0) continue;

      Armor armor(class_id, candidate.confidence, candidate.box, candidate.points);
      armor.name = ARMOR_NAMES_BY_CLASS[class_id];
      armor.color = COLORS_BY_CLASS[class_id];
      armor.type = ArmorType::small;
      armor.class_id = class_id;
      armor.center_norm = {armor.center.x / image.cols, armor.center.y / image.rows};
      armors.emplace_back(std::move(armor));
    }
  }

  if (detector_) {
    for (auto & armor : armors) {
      if (!detector_->detect(armor, image)) continue;
      armor.center = (armor.points[0] + armor.points[1] + armor.points[2] + armor.points[3]) / 4;
      armor.center_norm = {armor.center.x / image.cols, armor.center.y / image.rows};
    }
  }

  if (debug_) {
    auto visualization = image.clone();
    for (const auto & armor : armors) {
      tools::draw_points(visualization, armor.points, {0, 255, 0});
      tools::draw_text(
        visualization,
        fmt::format("{:.2f} {} {}", armor.confidence, COLORS[armor.color], ARMOR_NAMES[armor.name]),
        armor.center, {0, 255, 0});
    }
    tools::draw_text(visualization, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
    cv::resize(visualization, visualization, {}, 0.5, 0.5);  // Display at half size.
    cv::imshow("detection", visualization);
  }

  return armors;
}

}  // namespace auto_aim
