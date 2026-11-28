#include "mt_detector.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>

namespace auto_aim
{
namespace multithread
{

MultiThreadDetector::MultiThreadDetector(const std::string & config_path, bool debug)
: yolo_(config_path, debug)
{
  auto yaml = YAML::LoadFile(config_path);
  auto yolo_name = yaml["yolo_name"].as<std::string>();
  is_yolo26_ = yolo_name == "yolo26";
  if (is_yolo26_) {
    use_roi_ = yaml["use_roi"].as<bool>();
    roi_ = cv::Rect(
      yaml["roi"]["x"].as<int>(), yaml["roi"]["y"].as<int>(), yaml["roi"]["width"].as<int>(),
      yaml["roi"]["height"].as<int>());
  }
  auto variant = yaml["yolov5_variant"] ? yaml["yolov5_variant"].as<std::string>() : "original";
  auto model_key = yolo_name + "_model_path";
  if (yolo_name == "yolov5" && variant == "yolov5n") {
    model_key = "yolov5n_model_path";
  }
  auto model_path = yaml[model_key].as<std::string>();
  device_ = yaml["device"].as<std::string>();

  auto model = core_.read_model(model_path);
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();

  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, 640, 640, 3})  // TODO
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);

  input.model().set_layout("NCHW");

  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    // .resize(ov::preprocess::ResizeAlgorithm::RESIZE_LINEAR)
    .scale(255.0);

  model = ppp.build();
  compiled_model_ = core_.compile_model(
    model, device_, ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));

  tools::logger()->info("[MultiThreadDetector] initialized !");
}

void MultiThreadDetector::push(cv::Mat img, std::chrono::steady_clock::time_point t)
{
  cv::Mat inference_img = img;
  if (is_yolo26_ && use_roi_) {
    auto roi = roi_;
    if (roi.width == -1) roi.width = img.cols - roi.x;
    if (roi.height == -1) roi.height = img.rows - roi.y;
    if (
      roi.x < 0 || roi.y < 0 || roi.width <= 0 || roi.height <= 0 || roi.x + roi.width > img.cols ||
      roi.y + roi.height > img.rows) {
      throw std::runtime_error("Invalid YOLO26 ROI for input image");
    }
    inference_img = img(roi);
  }

  auto x_scale = static_cast<double>(640) / inference_img.rows;
  auto y_scale = static_cast<double>(640) / inference_img.cols;
  auto scale = std::min(x_scale, y_scale);
  auto h = std::min(640, static_cast<int>(std::round(inference_img.rows * scale)));
  auto w = std::min(640, static_cast<int>(std::round(inference_img.cols * scale)));

  // Match the Ultralytics YOLO26 export's default letterbox padding.
  auto pad_value = is_yolo26_ ? 114 : 124;
  auto input = cv::Mat(640, 640, CV_8UC3, cv::Scalar(pad_value, pad_value, pad_value));
  auto roi = cv::Rect((640 - w) / 2, (640 - h) / 2, w, h);
  cv::resize(inference_img, input(roi), {w, h});

  auto input_port = compiled_model_.input();
  auto infer_request = compiled_model_.create_infer_request();
  ov::Tensor input_tensor(ov::element::u8, {1, 640, 640, 3}, input.data);

  infer_request.set_input_tensor(input_tensor);
  infer_request.start_async();
  queue_.push({img.clone(), input, scale, t, std::move(infer_request)});
}

std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> MultiThreadDetector::pop()
{
  auto [img, input, scale, t, infer_request] = queue_.pop();
  (void)input;
  infer_request.wait();

  // postprocess
  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());
  auto armors = yolo_.postprocess(scale, output, img, 0);

  return {std::move(armors), t};
}

std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point>
MultiThreadDetector::debug_pop()
{
  auto [img, input, scale, t, infer_request] = queue_.pop();
  (void)input;
  infer_request.wait();

  // postprocess
  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());
  auto armors = yolo_.postprocess(scale, output, img, 0);

  return {img, std::move(armors), t};
}

}  // namespace multithread

}  // namespace auto_aim
