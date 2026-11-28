#include <fmt/core.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include "tasks/auto_buff/buff_aimer.hpp"
#include "tasks/auto_buff/buff_detector.hpp"
#include "tasks/auto_buff/buff_solver.hpp"
#include "tasks/auto_buff/buff_target.hpp"
#include "tasks/auto_buff/buff_type.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明 }"
  "{config-path c  | configs/sentry.yaml    | yaml配置文件的路径}"
  "{start-index s  | 0                      | 视频起始帧下标    }"
  "{end-index e    | 0                      | 视频结束帧下标    }"
  "{@input-path    |                        | avi和txt文件的路径}";

int main(int argc, char * argv[])
{
  // 读取命令行参数
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  auto input_path = cli.get<std::string>(0);
  auto config_path = cli.get<std::string>("config-path");
  auto start_index = cli.get<int>("start-index");
  auto end_index = cli.get<int>("end-index");

  if (!cli.check() || input_path.empty() || start_index < 0 ||
      end_index < 0 || (end_index > 0 && end_index < start_index)) {
    cli.printErrors();
    cli.printMessage();
    return 1;
  }

  tools::Plotter plotter;
  tools::Exiter exiter;

  auto video_path = fmt::format("{}.avi", input_path);
  auto text_path = fmt::format("{}.txt", input_path);
  cv::VideoCapture video(video_path);
  std::ifstream text(text_path);

  if (!video.isOpened() || !text.is_open()) {
    tools::logger()->error("Cannot open replay pair: {} and {}", video_path, text_path);
    return 1;
  }

  auto_buff::Buff_Detector detector(config_path);
  auto_buff::Solver solver(config_path);
  // auto_buff::SmallTarget target;
  auto_buff::BigTarget target(config_path);
  auto_buff::Aimer aimer(config_path);

  cv::Mat img, drawing;
  auto t0 = std::chrono::steady_clock::now();

  double previous_time = -1;
  for (int frame_count = 0; !exiter.exit(); ++frame_count) {
    if (end_index > 0 && frame_count > end_index) break;
    if (!video.grab()) {
      if (frame_count <= start_index || text.peek() != std::char_traits<char>::eof()) {
        tools::logger()->error("Missing video frame {}", frame_count);
        return 1;
      }
      break;
    }

    std::string line, extra;
    std::getline(text, line);
    std::istringstream row(line);
    double t, w, x, y, z;
    if (!(row >> t >> w >> x >> y >> z) || (row >> extra) ||
        !std::isfinite(t) || t < 0 || t <= previous_time ||
        !(t < std::chrono::duration<double>(std::chrono::steady_clock::time_point::max() - t0).count()) ||
        !std::isfinite(w) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        (w == 0 && x == 0 && y == 0 && z == 0)) {
      tools::logger()->error("Invalid or missing IMU record at frame {}", frame_count);
      return 1;
    }
    previous_time = t;
    if (frame_count < start_index) continue;
    if (!video.retrieve(img) || img.empty()) {
      tools::logger()->error("Cannot decode video frame {}", frame_count);
      return 1;
    }
    auto timestamp = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(t));

    /// 自瞄核心逻辑

    solver.set_R_gimbal2world({w, x, y, z});

    auto power_runes = detector.detect(img);

    solver.solve(power_runes);

    target.get_target(power_runes, timestamp);

    auto target_copy = target;

    auto command = aimer.aim(target_copy, timestamp, 22, false);

    // cboard.send(command);

    // -------------- 调试输出 --------------

    nlohmann::json data;

    // data["bullet_speed"] = cboard.bullet_speed;

    // buff原始观测数据 + 检测点绘制：只依赖“本帧有检测”
    data["pnp_ok"] = power_runes.has_value() && power_runes->pnp_ok;
    if (power_runes.has_value()) {
      auto & p = power_runes.value();
      for (int i = 0; i < 4; i++) tools::draw_point(img, p.target().points[i]);
      tools::draw_point(img, p.target().center, {0, 0, 255}, 3);
      tools::draw_point(img, p.r_center, {0, 0, 255}, 3);

      if (p.pnp_ok) {
        data["buff_R_yaw"] = p.blade_ypd_in_world[0];
        data["buff_R_pitch"] = p.blade_ypd_in_world[1];
        data["buff_R_dis"] = p.blade_ypd_in_world[2];
        data["buff_yaw"] = p.ypr_in_world[0] * 57.3;
        data["buff_pitch"] = p.ypr_in_world[1] * 57.3;
        data["buff_roll"] = p.ypr_in_world[2] * 57.3;
      }
    }

    // 观测器内部数据：只依赖“有跟踪状态”，丢帧期间曲线照常输出
    if (!target.is_unsolve()) {
      Eigen::VectorXd x = target.ekf_x();
      data["R_yaw"] = x[0];
      data["R_V_yaw"] = x[1];
      data["R_pitch"] = x[2];
      data["R_dis"] = x[3];
      data["yaw"] = x[4] * 57.3;

      data["angle"] = x[5] * 57.3;
      data["spd"] = x[6] * 57.3;
      if (x.size() >= 10) {
        data["spd"] = x[6];
        data["a"] = x[7];
        data["w"] = x[8];
        data["fi"] = x[9];
        data["spd0"] = target.spd;
      }
    }

    // 云台响应情况
    Eigen::Vector3d ypr = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);
    data["gimbal_yaw"] = ypr[0] * 57.3;
    data["gimbal_pitch"] = -ypr[1] * 57.3;

    if (command.control) {
      data["cmd_yaw"] = command.yaw * 57.3;
      data["cmd_pitch"] = command.pitch * 57.3;
    }

    plotter.plot(data);

    cv::imshow("result", img);

    int key = cv::waitKey(1);
    if (key == ' ') {
      do {
        key = cv::waitKey(30);
      } while (!exiter.exit() && key != ' ' && key != 'q');
    }
    if (key == 'q') break;
  }
  cv::destroyAllWindows();
  text.close();  // 关闭文件

  return 0;
}