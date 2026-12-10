#include "buff_detector.hpp"

#include <algorithm>
#include <exception>
#include <opencv2/core.hpp>

#include "network_deployment_interface.hpp"
#include "tools/logger.hpp"

namespace auto_buff
{
Buff_Detector::Buff_Detector(const std::string & config) : status_(LOSE), lose_(0)
{
  std::string model_path;
  // SZU RuneModel：OpenVINO 后端，Intel 集显用 GPU device
  //
  // 必须用 sync：async 模式下 netProcess(第 N 帧) 返回的是第 N-1 帧的推理结果
  // （SZU 库 network_deployment_openvino.cpp 的 asyncInfer 提交当前帧、却取上一帧的输出，
  //  调用方需要自行按 pipeline_delay 对齐）。而本模块用当前帧的 IMU 与时间戳做 PnP/预测，
  // 不补偿就会引入整整 1 帧的系统性滞后；SZU 库本身也提示"标准情况下打符应该使用 sync 推理"。
  try {
    auto yaml = YAML::LoadFile(config);
    model_path = yaml["rune_model"]["path"].as<std::string>();
    // device 可由 rune_model.device 覆盖，缺省仍为 GPU（机器人上行为不变）。
    // 无 Intel 集显 OpenCL 的开发机写 CPU 即可离线验证识别效果。
    const auto device = yaml["rune_model"]["device"].as<std::string>("GPU");
    // 大/小符模式，对应 RP-26Rune 的 AimMode：any(默认) | small | big
    const auto mode = yaml["rune_model"]["mode"].as<std::string>("any");
    rune_mode_ = (mode == "small") ? 1 : ((mode == "big") ? 2 : 0);
    rune_model_ = std::make_unique<RuneModel>(model_path, "sync", "openvino", device);
  } catch (const std::exception & e) {
    // 模型缺失 / device 不可用 / 形状不匹配等：不要让整个程序 terminate
    tools::logger()->error(
      "[BuffDetector] RuneModel 加载失败，打符检测将全程返回空: {} (path={})", e.what(), model_path);
    rune_model_.reset();
  }
}

Buff_Detector::~Buff_Detector() = default;

void Buff_Detector::handle_lose()
{
  lose_++;
  if (lose_ >= LOSE_MAX) {
    last_powerrune_ = std::nullopt;
    status_ = LOSE;
  } else {
    status_ = TEM_LOSE;
  }
}

std::optional<PowerRune> Buff_Detector::detect(cv::Mat & bgr_img)
{
  if (!rune_model_) {
    handle_lose();
    return std::nullopt;
  }

  std::vector<NetRuneResult> results;
  try {
    results = rune_model_->netProcess(bgr_img);
  } catch (const std::exception & e) {
    if (!net_error_logged_) {
      tools::logger()->error("[BuffDetector] 推理抛异常，之后按丢失处理: {}", e.what());
      net_error_logged_ = true;
    }
    handle_lose();
    return std::nullopt;
  }

  if (results.empty()) {
    handle_lose();
    return std::nullopt;
  }

  // 类别映射（对齐 RP-26Rune 的 map_class_for_mode）：
  //   class 0（未激活）两种模式都接受——打符的第一步就是打未点亮的叶；
  //   class 1（小符已激活）只在 small/any 模式接受；
  //   class 2（大符已激活）只在 big/any 模式接受。
  // SZU 后处理已按 score 降序，find_if 得到的即置信度最高的可用叶。
  auto accept = [this](const NetRuneResult & res) {
    if (res.class_id == 0) return true;
    if (res.class_id == 1) return rune_mode_ != 2;
    if (res.class_id == 2) return rune_mode_ != 1;
    return false;
  };
  const auto picked = std::find_if(results.begin(), results.end(), accept);
  if (picked == results.end()) {
    handle_lose();
    return std::nullopt;
  }
  const auto & r = *picked;

  // 类别变化时打一行日志：0=未激活（靶心还在，需打），1=小符已激活，2=大符已激活。
  if (r.class_id != last_class_id_) {
    last_class_id_ = r.class_id;
    tools::logger()->info(
      "[BuffDetector] 选中类别变化: class_id={} (\"{}\") score={:.3f} 候选数={}", r.class_id,
      r.class_name, r.score, results.size());
  }

  // SZU 5 点: top, left, R, right, bottom；PnP 只需 4 角点（上/左/下/右）
  const cv::Point2f top(r.top), left(r.left), bottom(r.bottom), right(r.right);
  const cv::Point2f point_r(r.point_R);
  std::vector<cv::Point2f> kpt = {top, left, bottom, right};
  std::vector<FanBlade> fanblades;
  // class 0 = 未激活叶（_unlight），其余为已点亮/已激活
  const auto blade_type = (r.class_id == 0) ? _unlight : _light;
  fanblades.emplace_back(FanBlade(kpt, point_r, blade_type));

  /// 生成PowerRune（r_center 直接使用模型输出的 R 字中心）
  PowerRune powerrune(fanblades, point_r, last_powerrune_);
  // 保留网络类别：PowerRune 构造函数会把 fanblades[0].type 改成 _target，
  // 下游要区分"未激活/已激活"请读 class_id（或 is_inactive()）。
  powerrune.class_id = r.class_id;

  /// 双候选收集：取与主候选同类别、置信度次高的另一片叶。
  /// 大符切换期两叶短暂同亮，此时 results[1] 是另一片亮叶；相位引擎用双候选
  /// 做连续目标切换（避免单候选在切换瞬间被误判成跳变）。每帧至多 1 个副候选。
  for (size_t i = 1; i < results.size() && powerrune.extra_blades_pix.empty(); i++) {
    if (results[i].class_id != r.class_id) continue;
    powerrune.extra_blades_pix.push_back(
      {cv::Point2f(results[i].top), cv::Point2f(results[i].left),
       cv::Point2f(results[i].bottom), cv::Point2f(results[i].right)});
  }

  /// handle error
  if (powerrune.is_unsolve()) {
    handle_lose();
    return std::nullopt;
  }

  status_ = TRACK;
  lose_ = 0;
  std::optional<PowerRune> P;
  P.emplace(powerrune);
  last_powerrune_ = P;
  return P;
}

}  // namespace auto_buff
