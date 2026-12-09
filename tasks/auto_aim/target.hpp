#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <deque>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "armor.hpp"
#include "tools/extended_kalman_filter.hpp"

namespace auto_aim
{

struct OutpostConfig
{
  double radius = 0.2765;
  double rotation_speed = 0.6 * 3.14159265358979323846;
  double height_process_noise = 1e-5;
  double center_height_process_noise = 1e-2;
  double height_association_scale = 0.10;
  double height_offset_min = 0.0;
  double height_offset_max = 0.21;
  double translation_accel_variance = 10.0;
  double angular_accel_variance_unconfirmed = 200.0;
  std::array<double, 11> initial_covariance{{1, 64, 1, 64, 1, 81, 0.4, 100, 0, 0.04, 0.04}};

  double pnp_max_gap = 0.15;
  double pnp_window = 0.25;
  double pnp_min_span = 0.12;
  int pnp_min_samples = 5;
  double pnp_min_motion = 0.02;
  double pnp_min_speed = 0.08;
  double pnp_max_speed_scale = 2.0;
  double pnp_max_fit_rms = 0.02;
  double direction_confirm_time = 0.18;
  double direction_reverse_time = 0.30;
  double center_window = 0.25;
  double center_min_span = 0.20;
  double center_max_gap = 0.10;
  double center_max_deviation = 0.06;
  double center_max_speed = 0.40;
  int center_min_samples = 5;

  double pnp_forward_weight = 0.2;
  double pnp_max_step_margin = 0.06;
  double pnp_max_step_speed_scale = 1.5;
  double pnp_switch_min_jump = 0.12;
  double pnp_switch_max_jump_radius_scale = 2.0;
  double pnp_switch_max_jump_margin = 0.12;
  double pnp_min_range = 0.5;
};

class Target
{
public:
  ArmorName name = ArmorName::not_armor;
  ArmorType armor_type;
  ArmorPriority priority;
  bool jumped;
  int last_id;  // debug only

  Target() = default;
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
    Eigen::VectorXd P0_dig, double v1 = 100, double v2 = 400,
    const std::string & config_path = "");
  Target(double x, double vyaw, double radius, double h);

  void predict(std::chrono::steady_clock::time_point t);
  void predict(double dt);
  void update(const Armor & armor);
  // One batch per image timestamp, containing IMU-compensated PnP positions.
  void update_outpost_direction(
    const std::vector<Eigen::Vector3d> & positions, std::chrono::steady_clock::time_point t);
  // Call once after all successful armor updates for an image.
  void update_outpost_center_anchor(std::chrono::steady_clock::time_point t);

  Eigen::VectorXd ekf_x() const;
  const tools::ExtendedKalmanFilter & ekf() const;
  std::vector<Eigen::Vector4d> armor_xyza_list() const;

  bool diverged() const;

  bool convergened();

  bool isinit = false;

  bool checkinit();

private:
  int armor_num_;
  int switch_count_;
  int update_count_;

  bool is_switch_, is_converged_;

  int outpost_rotation_direction_ = 0;  // 0: unknown, 1: CCW, -1: CW
  OutpostConfig outpost_config_;
  std::array<bool, 3> outpost_height_initialized_{{true, false, false}};

  double v1_;  // 加速度方差
  double v2_;  // 角加速度方差

  tools::ExtendedKalmanFilter ekf_;
  std::chrono::steady_clock::time_point t_;

  void update_ypda(const Armor & armor, int id);  // yaw pitch distance angle
  void enforce_outpost_rotation_speed();
  bool outpost_position_valid_ = false;
  std::chrono::steady_clock::time_point outpost_position_time_;
  Eigen::Vector2d outpost_previous_position_ = Eigen::Vector2d::Zero();
  Eigen::Vector2d outpost_right_axis_ = Eigen::Vector2d::Zero();
  std::deque<std::pair<std::chrono::steady_clock::time_point, Eigen::Vector2d>>
    outpost_position_history_;
  int outpost_direction_candidate_ = 0;
  int outpost_last_trend_ = 0;
  double outpost_direction_evidence_ = 0.0;
  bool outpost_center_locked_ = false;
  int outpost_center_block_reason_ = -1;
  Eigen::Vector2d outpost_center_anchor_ = Eigen::Vector2d::Zero();
  std::deque<std::pair<std::chrono::steady_clock::time_point, Eigen::Vector2d>>
    outpost_center_history_;
  void enforce_outpost_center_anchor();
  void enforce_outpost_radius();
  void initialize_outpost_height(const Armor & armor, int id);
  void clamp_outpost_height_offsets();
  double association_error(const Armor & armor, const Eigen::Vector4d & xyza, int id) const;

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP
