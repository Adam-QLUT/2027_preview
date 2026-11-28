#ifndef AUTO_AIM__YOLO26_HPP
#define AUTO_AIM__YOLO26_HPP

#include <array>
#include <chrono>
#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <optional>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{
class YOLO26 : public YOLOBase
{
public:
  struct AsyncResult
  {
    std::list<Armor> armors;
    std::chrono::steady_clock::time_point timestamp;
    cv::Mat image;
    int frame_count;
  };

  YOLO26(const std::string & config_path, bool debug);

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;
  std::optional<AsyncResult> detect_async(
    const cv::Mat & bgr_img, std::chrono::steady_clock::time_point timestamp, int frame_count = -1);
  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  static constexpr int input_size_ = 640;
  static constexpr int class_count_ = 12;
  static constexpr int output_channels_ = 24;
  static constexpr int candidate_count_ = 8400;

  struct Transform
  {
    cv::Rect crop;
    double scale = 1.0;
    int pad_x = 0;
    int pad_y = 0;
  };

  struct AsyncSlot
  {
    ov::InferRequest request;
    cv::Mat input;
    cv::Mat image;
    Transform transform;
    std::chrono::steady_clock::time_point timestamp;
    int frame_count = -1;
  };

  std::string model_path_;
  bool debug_ = false;
  bool use_roi_ = false;
  std::unique_ptr<Detector> detector_;
  cv::Rect roi_;
  float confidence_threshold_ = 0.25F;
  float nms_threshold_ = 0.45F;

  ov::Core core_;
  ov::CompiledModel compiled_model_;
  ov::InferRequest infer_request_;
  std::array<AsyncSlot, 2> async_slots_;
  std::size_t async_submit_slot_ = 0;
  std::optional<std::size_t> async_pending_slot_;

  Transform make_transform(const cv::Mat & image) const;
  void prepare_input(const cv::Mat & image, cv::Mat & input, const Transform & transform) const;
  std::list<Armor> parse(
    cv::Mat & output, const cv::Mat & image, const Transform & transform, int frame_count) const;
  void validate_output(const cv::Mat & output) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLO26_HPP
