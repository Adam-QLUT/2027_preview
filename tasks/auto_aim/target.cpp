#include "target.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Target::Target(
  const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
  Eigen::VectorXd P0_dig, double v1, double v2, const std::string & config_path)
: name(armor.name),
  armor_type(armor.type),
  jumped(false),
  last_id(0),
  update_count_(0),
  armor_num_(armor_num),
  v1_(v1),
  v2_(v2),
  t_(t),
  is_switch_(false),
  is_converged_(false),
  outpost_rotation_direction_(0),
  switch_count_(0)
{
  const bool is_outpost = name == ArmorName::outpost && armor_num_ == 3;
  if (is_outpost && !config_path.empty()) {
    auto yaml = YAML::LoadFile(config_path);
    auto outpost = yaml["outpost"];
    if (outpost.IsMap()) {
      if (outpost["radius"].IsDefined()) outpost_config_.radius = outpost["radius"].as<double>();
      if (outpost["rotation_speed"].IsDefined())
        outpost_config_.rotation_speed = outpost["rotation_speed"].as<double>();
      if (outpost["height_process_noise"].IsDefined())
        outpost_config_.height_process_noise = outpost["height_process_noise"].as<double>();
      if (outpost["center_height_process_noise"].IsDefined())
        outpost_config_.center_height_process_noise = outpost["center_height_process_noise"].as<double>();
      if (outpost["height_association_scale"].IsDefined())
        outpost_config_.height_association_scale = outpost["height_association_scale"].as<double>();
      if (outpost["height_offset_min"].IsDefined())
        outpost_config_.height_offset_min = outpost["height_offset_min"].as<double>();
      if (outpost["height_offset_max"].IsDefined())
        outpost_config_.height_offset_max = outpost["height_offset_max"].as<double>();
      if (outpost["translation_accel_variance"].IsDefined())
        outpost_config_.translation_accel_variance = outpost["translation_accel_variance"].as<double>();
      if (outpost["angular_accel_variance_unconfirmed"].IsDefined())
        outpost_config_.angular_accel_variance_unconfirmed =
          outpost["angular_accel_variance_unconfirmed"].as<double>();
      if (outpost["initial_covariance"].IsDefined()) {
        auto covariance = outpost["initial_covariance"];
        if (!covariance.IsSequence() || covariance.size() != outpost_config_.initial_covariance.size())
          throw std::runtime_error("outpost.initial_covariance must contain 11 values");
        for (std::size_t i = 0; i < outpost_config_.initial_covariance.size(); ++i)
          outpost_config_.initial_covariance[i] = covariance[i].as<double>();
      }

      auto pnp = outpost["pnp"];
      if (pnp.IsMap()) {
        if (pnp["max_gap"].IsDefined()) outpost_config_.pnp_max_gap = pnp["max_gap"].as<double>();
        if (pnp["window"].IsDefined()) outpost_config_.pnp_window = pnp["window"].as<double>();
        if (pnp["min_span"].IsDefined()) outpost_config_.pnp_min_span = pnp["min_span"].as<double>();
        if (pnp["min_samples"].IsDefined()) outpost_config_.pnp_min_samples = pnp["min_samples"].as<int>();
        if (pnp["min_motion"].IsDefined()) outpost_config_.pnp_min_motion = pnp["min_motion"].as<double>();
        if (pnp["min_speed"].IsDefined()) outpost_config_.pnp_min_speed = pnp["min_speed"].as<double>();
        if (pnp["max_speed_scale"].IsDefined()) outpost_config_.pnp_max_speed_scale = pnp["max_speed_scale"].as<double>();
        if (pnp["max_fit_rms"].IsDefined()) outpost_config_.pnp_max_fit_rms = pnp["max_fit_rms"].as<double>();
        if (pnp["min_range"].IsDefined()) outpost_config_.pnp_min_range = pnp["min_range"].as<double>();
        if (pnp["forward_weight"].IsDefined()) outpost_config_.pnp_forward_weight = pnp["forward_weight"].as<double>();
        if (pnp["max_step_margin"].IsDefined()) outpost_config_.pnp_max_step_margin = pnp["max_step_margin"].as<double>();
        if (pnp["max_step_speed_scale"].IsDefined()) outpost_config_.pnp_max_step_speed_scale = pnp["max_step_speed_scale"].as<double>();
        if (pnp["switch_min_jump"].IsDefined()) outpost_config_.pnp_switch_min_jump = pnp["switch_min_jump"].as<double>();
        if (pnp["switch_max_jump_radius_scale"].IsDefined())
          outpost_config_.pnp_switch_max_jump_radius_scale = pnp["switch_max_jump_radius_scale"].as<double>();
        if (pnp["switch_max_jump_margin"].IsDefined())
          outpost_config_.pnp_switch_max_jump_margin = pnp["switch_max_jump_margin"].as<double>();
      }
      auto direction = outpost["direction"];
      if (direction.IsMap()) {
        if (direction["confirm_time"].IsDefined())
          outpost_config_.direction_confirm_time = direction["confirm_time"].as<double>();
        if (direction["reverse_time"].IsDefined())
          outpost_config_.direction_reverse_time = direction["reverse_time"].as<double>();
      }
      auto center = outpost["center_lock"];
      if (center.IsMap()) {
        if (center["window"].IsDefined()) outpost_config_.center_window = center["window"].as<double>();
        if (center["min_span"].IsDefined()) outpost_config_.center_min_span = center["min_span"].as<double>();
        if (center["max_gap"].IsDefined()) outpost_config_.center_max_gap = center["max_gap"].as<double>();
        if (center["max_deviation"].IsDefined())
          outpost_config_.center_max_deviation = center["max_deviation"].as<double>();
        if (center["max_speed"].IsDefined()) outpost_config_.center_max_speed = center["max_speed"].as<double>();
        if (center["min_samples"].IsDefined())
          outpost_config_.center_min_samples = center["min_samples"].as<int>();
      }
      for (std::size_t i = 0; i < outpost_config_.initial_covariance.size(); ++i)
        P0_dig[i] = outpost_config_.initial_covariance[i];
    }
  }
  auto r = is_outpost ? outpost_config_.radius : radius;
  priority = armor.priority;
  const Eigen::VectorXd & xyz = armor.xyz_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;

  // 旋转中心的坐标
  auto center_x = xyz[0] + r * std::cos(ypr[0]);
  auto center_y = xyz[1] + r * std::sin(ypr[0]);
  auto center_z = xyz[2];

  // x vx y vy z vz a w r l h
  // a: angle
  // w: angular velocity
  // l: r2 - r1; for the outpost, z1 - z0
  // h: z2 - z1; for the outpost, z2 - z0
  Eigen::VectorXd x0{{center_x, 0, center_y, 0, center_z, 0, ypr[0], 0, r, 0, 0}};
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  if (name == ArmorName::outpost && armor_num_ == 3) {
    tools::logger()->debug(
      "[Target][Outpost] init: armor 0 anchored at z={:.3f} m; armor 1/2 heights unknown",
      center_z);
  }
  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
  enforce_outpost_radius();
  if (is_outpost) {
    ekf_.data["outpost_center_locked"] = 0.0;
    ekf_.data["outpost_center_block_reason"] = 1.0;
    ekf_.data["outpost_center_stable_s"] = 0.0;
    ekf_.data["outpost_center_max_deviation"] = 0.0;
    tools::logger()->info("[Target][Outpost] hard center anchor enabled; waiting for direction");
  }
  update_outpost_direction({armor.xyz_in_world}, t);
}

Target::Target(double x, double vyaw, double radius, double h)
: name(ArmorName::three), armor_type(ArmorType::small), priority(ArmorPriority::first),
  jumped(false), last_id(0), armor_num_(4), switch_count_(0), update_count_(0),
  is_switch_(false), is_converged_(false), v1_(100), v2_(400)
{
  Eigen::VectorXd x0{{x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h}};
  Eigen::VectorXd P0_dig{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

void Target::predict(std::chrono::steady_clock::time_point t)
{
  auto dt = tools::delta_time(t, t_);
  predict(dt);
  t_ = t;
}

void Target::predict(double dt)
{
  // 状态转移矩阵
  // clang-format off
  Eigen::MatrixXd F{
    {1, dt,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  1, dt,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  1, dt,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  1, dt,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1}
  };
  // clang-format on

  // Piecewise White Noise Model
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  double v1 = v1_, v2 = v2_;
  if (name == ArmorName::outpost) {
    v1 = outpost_config_.translation_accel_variance;
    v2 = (outpost_rotation_direction_ == 0) ?
      outpost_config_.angular_accel_variance_unconfirmed : 0.0;
  }

  auto a = dt * dt * dt * dt / 4;
  auto b = dt * dt * dt / 2;
  auto c = dt * dt;
  // 预测过程噪声偏差的方差
  // clang-format off
  Eigen::MatrixXd Q{
    {a * v1, b * v1,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {b * v1, c * v1,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0, a * v1, b * v1,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0, b * v1, c * v1,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0, a * v1, b * v1,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0, b * v1, c * v1,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0, a * v2, b * v2, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0, b * v2, c * v2, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0},
    {     0,      0,      0,      0,      0,      0,      0,      0, 0, 0, 0}
  };
  // clang-format on

  if (name == ArmorName::outpost && outpost_center_locked_) {
    enforce_outpost_center_anchor();
    F(0, 1) = 0.0;
    F(2, 3) = 0.0;
    Q.topLeftCorner(4, 4).setZero();
  }

  if (name == ArmorName::outpost) {
    // Do not extrapolate vertical motion, but keep the common height responsive to
    // pose/PnP drift. Relative plate heights adapt much more slowly (their own Q).
    F(4, 5) = 0.0;
    ekf_.x[5] = 0.0;
    ekf_.P.row(5).setZero();
    ekf_.P.col(5).setZero();
    Q.block(4, 4, 2, 2).setZero();
    Q(4, 4) = outpost_config_.center_height_process_noise * std::max(0.0, dt);
    Q(9, 9) = Q(10, 10) = outpost_config_.height_process_noise * std::max(0.0, dt);
  }

  // 防止夹角求和出现异常值
  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = F * x;
    x_prior[6] = tools::limit_rad(x_prior[6]);
    return x_prior;
  };

  enforce_outpost_rotation_speed();

  ekf_.predict(F, Q, f);
  enforce_outpost_radius();
  enforce_outpost_center_anchor();
}

void Target::update(const Armor & armor)
{
  // 装甲板匹配
  int id = 0;
  auto min_error = 1e10;
  const std::vector<Eigen::Vector4d> & xyza_list = armor_xyza_list();

  std::vector<std::pair<Eigen::Vector4d, int>> xyza_i_list;
  for (int i = 0; i < armor_num_; i++) {
    xyza_i_list.push_back({xyza_list[i], i});
  }

  std::sort(
    xyza_i_list.begin(), xyza_i_list.end(),
    [](const std::pair<Eigen::Vector4d, int> & a, const std::pair<Eigen::Vector4d, int> & b) {
      Eigen::Vector3d ypd1 = tools::xyz2ypd(a.first.head(3));
      Eigen::Vector3d ypd2 = tools::xyz2ypd(b.first.head(3));
      return ypd1[2] < ypd2[2];
    });

  // 普通车辆只考虑距离相机最近的三块板；前哨站恰好有三块板。
  const int candidate_count = std::min(3, armor_num_);
  for (int i = 0; i < candidate_count; i++) {
    const auto & xyza = xyza_i_list[i].first;
    const int candidate_id = xyza_i_list[i].second;
    const auto error = association_error(armor, xyza, candidate_id);

    if (error < min_error) {
      id = candidate_id;
      min_error = error;
    }
  }

  if (id != 0) jumped = true;

  if (id != last_id) {
    is_switch_ = true;
  } else {
    is_switch_ = false;
  }

  if (is_switch_) switch_count_++;

  last_id = id;
  update_count_++;

  initialize_outpost_height(armor, id);
  update_ypda(armor, id);
  enforce_outpost_radius();
  clamp_outpost_height_offsets();
  enforce_outpost_rotation_speed();
  enforce_outpost_center_anchor();
}

double Target::association_error(
  const Armor & armor, const Eigen::Vector4d & xyza, int id) const
{
  const Eigen::Vector3d ypd = tools::xyz2ypd(xyza.head(3));
  auto error = std::abs(tools::limit_rad(armor.ypr_in_world[0] - xyza[3])) +
               std::abs(tools::limit_rad(armor.ypd_in_world[0] - ypd[0]));

  if (
    name == ArmorName::outpost && id >= 0 && id < outpost_height_initialized_.size() &&
    outpost_height_initialized_[id]) {
    error += std::abs(armor.xyz_in_world[2] - xyza[2]) / outpost_config_.height_association_scale;
  }

  return error;
}

void Target::initialize_outpost_height(const Armor & armor, int id)
{
  if (
    name != ArmorName::outpost || armor_num_ != 3 || id <= 0 ||
    id >= outpost_height_initialized_.size() || outpost_height_initialized_[id])
    return;

  const int state_index = (id == 1) ? 9 : 10;
  ekf_.x[state_index] = armor.xyz_in_world[2] - ekf_.x[4];
  outpost_height_initialized_[id] = true;
  clamp_outpost_height_offsets();
  tools::logger()->debug(
    "[Target][Outpost] armor {} height offset initialized to {:.3f} m", id,
    ekf_.x[state_index]);
}

void Target::clamp_outpost_height_offsets()
{
  if (name != ArmorName::outpost || armor_num_ != 3) return;

  for (int id = 1; id < 3; ++id) {
    if (!outpost_height_initialized_[id]) continue;

    const int state_index = (id == 1) ? 9 : 10;
    const double sign = ekf_.x[state_index] < 0.0 ? -1.0 : 1.0;
    const double magnitude = std::clamp(
      std::abs(ekf_.x[state_index]), outpost_config_.height_offset_min,
      outpost_config_.height_offset_max);
    ekf_.x[state_index] = sign * magnitude;
  }
}

void Target::enforce_outpost_radius()
{
  if (name != ArmorName::outpost || armor_num_ != 3) return;

  ekf_.x[8] = outpost_config_.radius;
  ekf_.P.row(8).setZero();
  ekf_.P.col(8).setZero();
}

void Target::update_ypda(const Armor & armor, int id)
{
  //观测jacobi
  Eigen::MatrixXd H = h_jacobian(ekf_.x, id);
  // Eigen::VectorXd R_dig{{4e-3, 4e-3, 1, 9e-2}};
  auto center_yaw = std::atan2(armor.xyz_in_world[1], armor.xyz_in_world[0]);
  auto delta_angle = tools::limit_rad(armor.ypr_in_world[0] - center_yaw);
  Eigen::VectorXd R_dig{
    {4e-3, 4e-3, log(std::abs(delta_angle) + 1) + 1,
     log(std::abs(armor.ypd_in_world[2]) + 1) / 200 + 9e-2}};

  //测量过程噪声偏差的方差
  Eigen::MatrixXd R = R_dig.asDiagonal();

  // 定义非线性转换函数h: x -> z
  auto h = [&](const Eigen::VectorXd & x) -> Eigen::Vector4d {
    Eigen::VectorXd xyz = h_armor_xyz(x, id);
    Eigen::VectorXd ypd = tools::xyz2ypd(xyz);
    auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
    return {ypd[0], ypd[1], ypd[2], angle};
  };

  // 防止夹角求差出现异常值
  auto z_subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    c[3] = tools::limit_rad(c[3]);
    return c;
  };

  const Eigen::VectorXd & ypd = armor.ypd_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;
  Eigen::VectorXd z{{ypd[0], ypd[1], ypd[2], ypr[0]}};  //获得观测量

  ekf_.update(z, H, R, h, z_subtract);
}

Eigen::VectorXd Target::ekf_x() const { return ekf_.x; }

const tools::ExtendedKalmanFilter & Target::ekf() const { return ekf_; }

std::vector<Eigen::Vector4d> Target::armor_xyza_list() const
{
  std::vector<Eigen::Vector4d> _armor_xyza_list;

  for (int i = 0; i < armor_num_; i++) {
    auto angle = tools::limit_rad(ekf_.x[6] + i * 2 * CV_PI / armor_num_);
    Eigen::Vector3d xyz = h_armor_xyz(ekf_.x, i);
    _armor_xyza_list.push_back({xyz[0], xyz[1], xyz[2], angle});
  }
  return _armor_xyza_list;
}

bool Target::diverged() const
{
  if (!ekf_.x.allFinite() || !ekf_.P.allFinite()) return true;
  auto r_ok = ekf_.x[8] > 0.05 && ekf_.x[8] < 0.5;
  if (name == ArmorName::outpost) return !r_ok;

  auto l_ok = ekf_.x[8] + ekf_.x[9] > 0.05 && ekf_.x[8] + ekf_.x[9] < 0.5;

  if (r_ok && l_ok) return false;

  tools::logger()->debug("[Target] r={:.3f}, l={:.3f}", ekf_.x[8], ekf_.x[9]);
  return true;
}

void Target::enforce_outpost_center_anchor()
{
  if (name != ArmorName::outpost || !outpost_center_locked_) return;
  ekf_.x[0] = outpost_center_anchor_.x();
  ekf_.x[2] = outpost_center_anchor_.y();
  ekf_.x[1] = ekf_.x[3] = 0.0;
  // Remove both variances and cross covariances: observations cannot move the anchor.
  for (int i = 0; i < 4; ++i) {
    ekf_.P.row(i).setZero();
    ekf_.P.col(i).setZero();
  }
}

void Target::update_outpost_center_anchor(std::chrono::steady_clock::time_point t)
{
  if (name != ArmorName::outpost || armor_num_ != 3) return;
  ekf_.data["outpost_center_locked"] = outpost_center_locked_ ? 1.0 : 0.0;
  if (outpost_center_locked_) return;
  if (!outpost_center_history_.empty() && t <= outpost_center_history_.back().first) return;

  const Eigen::Vector2d center(ekf_.x[0], ekf_.x[2]);
  const double speed = std::hypot(ekf_.x[1], ekf_.x[3]);
  ekf_.data["outpost_center_speed"] = speed;
  ekf_.data["outpost_center_check_nis"] = ekf_.last_nis;
  auto block = [&](int reason) {
    // 0=locked, 1=direction unknown, 2=invalid state, 3=NIS,
    // 4=center speed, 5=collecting samples, 6=center spread.
    ekf_.data["outpost_center_block_reason"] = reason;
    if (outpost_center_block_reason_ != reason) {
      tools::logger()->debug(
        "[Target][Outpost] center lock waiting: reason={}, speed={:.3f}, NIS={:.2f}",
        reason, speed, ekf_.last_nis);
      outpost_center_block_reason_ = reason;
    }
  };
  // Direction confirmation alone is not evidence that the center has settled.
  if (outpost_rotation_direction_ == 0 || !ekf_.x.allFinite() || !ekf_.P.allFinite() ||
      !std::isfinite(ekf_.last_nis) || ekf_.last_nis > 9.48 ||
      speed > outpost_config_.center_max_speed) {
    outpost_center_history_.clear();
    ekf_.data["outpost_center_stable_s"] = 0.0;
    ekf_.data["outpost_center_max_deviation"] = 0.0;
    block(outpost_rotation_direction_ == 0 ? 1 :
      (!ekf_.x.allFinite() || !ekf_.P.allFinite()) ? 2 :
      (!std::isfinite(ekf_.last_nis) || ekf_.last_nis > 9.48) ? 3 : 4);
    return;
  }
  if (!outpost_center_history_.empty() &&
      tools::delta_time(t, outpost_center_history_.back().first) > outpost_config_.center_max_gap)
    outpost_center_history_.clear();

  outpost_center_history_.emplace_back(t, center);
  while (tools::delta_time(t, outpost_center_history_.front().first) > outpost_config_.center_window)
    outpost_center_history_.pop_front();

  Eigen::Vector2d mean = Eigen::Vector2d::Zero();
  for (const auto & sample : outpost_center_history_) mean += sample.second;
  mean /= static_cast<double>(outpost_center_history_.size());
  double max_deviation = 0.0;
  for (const auto & sample : outpost_center_history_)
    max_deviation = std::max(max_deviation, (sample.second - mean).norm());
  const double span = tools::delta_time(t, outpost_center_history_.front().first);
  ekf_.data["outpost_center_stable_s"] = span;
  ekf_.data["outpost_center_max_deviation"] = max_deviation;
  if (outpost_center_history_.size() <
        static_cast<std::size_t>(outpost_config_.center_min_samples) ||
      span < outpost_config_.center_min_span) {
    block(5);
    return;
  }
  if (max_deviation > outpost_config_.center_max_deviation) {
    block(6);
    return;
  }

  outpost_center_anchor_ = mean;
  outpost_center_locked_ = true;
  enforce_outpost_center_anchor();
  ekf_.data["outpost_center_locked"] = 1.0;
  ekf_.data["outpost_center_block_reason"] = 0.0;
  ekf_.data["outpost_center_anchor_x"] = mean.x();
  ekf_.data["outpost_center_anchor_y"] = mean.y();
  tools::logger()->info(
    "[Target][Outpost] center locked at ({:.3f}, {:.3f}) m", mean.x(), mean.y());
}

bool Target::convergened()
{
  if (this->name != ArmorName::outpost && update_count_ > 3 && !this->diverged()) {
    is_converged_ = true;
  }

  //前哨站特殊判断
  if (this->name == ArmorName::outpost && update_count_ > 20 && !this->diverged()) {
    is_converged_ = true;
  }

  return is_converged_;
}

void Target::update_outpost_direction(
  const std::vector<Eigen::Vector3d> & positions, std::chrono::steady_clock::time_point t)
{
  if (name != ArmorName::outpost || armor_num_ != 3) return;
  // Neither EKF updates of other plates nor planner predictions advance this clock.
  if (outpost_position_valid_ && t <= outpost_position_time_) return;

  std::vector<Eigen::Vector2d> candidates;
  for (const auto & position : positions) {
    if (position.allFinite() && position.head<2>().norm() > outpost_config_.pnp_min_range)
      candidates.push_back(position.head<2>());
  }
  if (candidates.empty()) return;

  auto publish = [&]() {
    ekf_.data["outpost_direction"] = outpost_rotation_direction_;
    ekf_.data["outpost_direction_candidate"] = outpost_direction_candidate_;
    ekf_.data["outpost_direction_evidence_s"] = outpost_direction_evidence_;
  };
  auto reset_evidence = [&]() {
    outpost_direction_candidate_ = 0;
    outpost_direction_evidence_ = 0.0;
    outpost_last_trend_ = 0;
  };
  auto start_segment = [&](const Eigen::Vector2d & position) {
    outpost_position_history_.clear();
    outpost_position_history_.emplace_back(t, position);
    outpost_previous_position_ = position;
    outpost_position_time_ = t;
    outpost_position_valid_ = true;
    // Fixed within this segment: projecting p on its own per-frame tangent is zero.
    outpost_right_axis_ = Eigen::Vector2d(position.y(), -position.x()).normalized();
    outpost_last_trend_ = 0;
  };
  const auto nearest = *std::min_element(
    candidates.begin(), candidates.end(),
    [](const auto & a, const auto & b) { return a.squaredNorm() < b.squaredNorm(); });
  ekf_.data["outpost_pnp_lateral_velocity"] = 0.0;
  ekf_.data["outpost_pnp_fit_rms"] = 0.0;
  ekf_.data["outpost_pnp_switch"] = 0.0;
  const double dt = outpost_position_valid_ ? tools::delta_time(t, outpost_position_time_) : 0.0;
  if (!outpost_position_valid_ || dt > outpost_config_.pnp_max_gap) {
    reset_evidence();
    start_segment(nearest);
    publish();
    return;
  }

  // Depth is noisier than lateral PnP position. Keep continuity without relying
  // on EKF plate IDs, which can themselves be wrong before direction is known.
  const Eigen::Vector2d forward(-outpost_right_axis_.y(), outpost_right_axis_.x());
  auto continuity_error = [&](const Eigen::Vector2d & position) {
    const Eigen::Vector2d delta = position - outpost_previous_position_;
    return std::hypot(
      delta.dot(outpost_right_axis_), outpost_config_.pnp_forward_weight * delta.dot(forward));
  };
  const auto selected = *std::min_element(
    candidates.begin(), candidates.end(),
    [&](const auto & a, const auto & b) { return continuity_error(a) < continuity_error(b); });
  const double max_step = outpost_config_.pnp_max_step_margin +
    outpost_config_.pnp_max_step_speed_scale * outpost_config_.radius *
      outpost_config_.rotation_speed * dt;
  if (continuity_error(selected) > max_step) {
    const double jump = (nearest - outpost_previous_position_).dot(outpost_right_axis_);
    const int jump_direction = jump < 0.0 ? 1 : -1;
    const bool confirms_trend = std::abs(jump) > outpost_config_.pnp_switch_min_jump &&
      std::abs(jump) < outpost_config_.pnp_switch_max_jump_radius_scale *
        outpost_config_.radius + outpost_config_.pnp_switch_max_jump_margin &&
      jump_direction == outpost_last_trend_;
    // A jump can preserve existing trend evidence, but never establish direction.
    if (!confirms_trend) reset_evidence();
    ekf_.data["outpost_pnp_switch"] = confirms_trend ? jump_direction : 0;
    start_segment(nearest);
    publish();
    return;
  }

  outpost_previous_position_ = selected;
  outpost_position_time_ = t;
  outpost_position_history_.emplace_back(t, selected);
  while (tools::delta_time(t, outpost_position_history_.front().first) > outpost_config_.pnp_window)
    outpost_position_history_.pop_front();
  const auto & first = outpost_position_history_.front();
  const double span = tools::delta_time(t, first.first);
  if (outpost_position_history_.size() <
        static_cast<std::size_t>(outpost_config_.pnp_min_samples) ||
      span < outpost_config_.pnp_min_span) {
    publish();
    return;
  }

  double mean_time = 0.0, mean_position = 0.0;
  for (const auto & sample : outpost_position_history_) {
    mean_time += tools::delta_time(sample.first, first.first);
    mean_position += (sample.second - first.second).dot(outpost_right_axis_);
  }
  mean_time /= outpost_position_history_.size();
  mean_position /= outpost_position_history_.size();
  double covariance = 0.0, time_variance = 0.0;
  for (const auto & sample : outpost_position_history_) {
    const double sample_time = tools::delta_time(sample.first, first.first) - mean_time;
    const double lateral = (sample.second - first.second).dot(outpost_right_axis_) - mean_position;
    covariance += sample_time * lateral;
    time_variance += sample_time * sample_time;
  }
  const double slope = covariance / time_variance;
  double squared_error = 0.0;
  for (const auto & sample : outpost_position_history_) {
    const double residual = (sample.second - first.second).dot(outpost_right_axis_) -
      mean_position - slope * (tools::delta_time(sample.first, first.first) - mean_time);
    squared_error += residual * residual;
  }
  const double rms = std::sqrt(squared_error / outpost_position_history_.size());
  const double motion = (selected - first.second).dot(outpost_right_axis_);
  ekf_.data["outpost_pnp_lateral_velocity"] = slope;
  ekf_.data["outpost_pnp_fit_rms"] = rms;
  if (std::abs(slope) < outpost_config_.pnp_min_speed ||
      std::abs(slope) > outpost_config_.pnp_max_speed_scale * outpost_config_.radius *
        outpost_config_.rotation_speed ||
      std::abs(motion) < outpost_config_.pnp_min_motion || slope * motion <= 0.0 ||
      rms > outpost_config_.pnp_max_fit_rms) {
    reset_evidence();
    publish();
    return;
  }

  // p = center - r(cos(a), sin(a)): visible front plates move right for positive omega.
  const int direction = slope > 0.0 ? 1 : -1;
  outpost_last_trend_ = direction;
  if (outpost_direction_candidate_ != direction) {
    outpost_direction_candidate_ = direction;
    outpost_direction_evidence_ = 0.0;
  }
  outpost_direction_evidence_ += dt;
  const double required = outpost_rotation_direction_ == 0 ?
    outpost_config_.direction_confirm_time : outpost_config_.direction_reverse_time;
  outpost_direction_evidence_ = std::min(outpost_direction_evidence_, required);
  if (outpost_direction_evidence_ >= required && outpost_rotation_direction_ != direction) {
    tools::logger()->info(
      "[Target][Outpost] PnP direction {} -> {}, lateral speed={:.3f} m/s",
      outpost_rotation_direction_, direction, slope);
    outpost_rotation_direction_ = direction;
  }
  enforce_outpost_rotation_speed();
  publish();
}

void Target::enforce_outpost_rotation_speed()
{
  if (name == ArmorName::outpost && outpost_rotation_direction_ != 0) {
    ekf_.x[7] = outpost_rotation_direction_ * outpost_config_.rotation_speed;
    ekf_.P.row(7).setZero();
    ekf_.P.col(7).setZero();
  }
}

// 计算出装甲板中心的坐标（考虑长短轴和高度差）
Eigen::Vector3d Target::h_armor_xyz(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto armor_x = x[0] - r * std::cos(angle);
  auto armor_y = x[2] - r * std::sin(angle);
  auto armor_z = x[4];
  if (name == ArmorName::outpost && armor_num_ == 3) {
    if (id == 1) armor_z += x[9];
    if (id == 2) armor_z += x[10];
  } else if (use_l_h) {
    armor_z += x[10];
  }

  return {armor_x, armor_y, armor_z};
}

Eigen::MatrixXd Target::h_jacobian(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);
  auto is_outpost = name == ArmorName::outpost && armor_num_ == 3;

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto dx_da = r * std::sin(angle);
  auto dy_da = -r * std::cos(angle);

  auto dx_dr = -std::cos(angle);
  auto dy_dr = -std::sin(angle);
  auto dx_dl = (use_l_h) ? -std::cos(angle) : 0.0;
  auto dy_dl = (use_l_h) ? -std::sin(angle) : 0.0;

  auto dz_dl = (is_outpost && id == 1) ? 1.0 : 0.0;
  auto dz_dh = ((is_outpost && id == 2) || (!is_outpost && use_l_h)) ? 1.0 : 0.0;

  // clang-format off
  Eigen::MatrixXd H_armor_xyza{
    {1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, dx_dl,     0},
    {0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, dy_dl,     0},
    {0, 0, 0, 0, 1, 0,     0, 0,     0, dz_dl, dz_dh},
    {0, 0, 0, 0, 0, 0,     1, 0,     0,     0,     0}
  };
  // clang-format on

  Eigen::VectorXd armor_xyz = h_armor_xyz(x, id);
  Eigen::MatrixXd H_armor_ypd = tools::xyz2ypd_jacobian(armor_xyz);
  // clang-format off
  Eigen::MatrixXd H_armor_ypda{
    {H_armor_ypd(0, 0), H_armor_ypd(0, 1), H_armor_ypd(0, 2), 0},
    {H_armor_ypd(1, 0), H_armor_ypd(1, 1), H_armor_ypd(1, 2), 0},
    {H_armor_ypd(2, 0), H_armor_ypd(2, 1), H_armor_ypd(2, 2), 0},
    {                0,                 0,                 0, 1}
  };
  // clang-format on

  return H_armor_ypda * H_armor_xyza;
}

bool Target::checkinit() { return isinit; }

}  // namespace auto_aim
