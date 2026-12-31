#include "pursuit_guidance/noe_optical_flow.hpp"

#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;

enum class NoeState {
    TAKEOFF,
    NOE_TRANSIT,
    TERMINAL_STRIKE,
    IMPACT
};

inline const char *noe_state_name(NoeState s)
{
    switch (s) {
        case NoeState::TAKEOFF:         return "TAKEOFF";
        case NoeState::NOE_TRANSIT:     return "NOE_TRANSIT";
        case NoeState::TERMINAL_STRIKE: return "TERMINAL_STRIKE";
        case NoeState::IMPACT:          return "IMPACT";
    }
    return "UNKNOWN";
}

class NoePilotNode : public rclcpp::Node
{
public:
    NoePilotNode() : Node("noe_pilot_node")
    {
        this->declare_parameter<bool>("enable_avoidance", true);
        this->declare_parameter<double>("noe_alt_m", 4.8);
        this->declare_parameter<double>("cruise_speed", 12.0);
        this->declare_parameter<double>("goal_x", 152.0);
        this->declare_parameter<double>("goal_y", 0.0);
        this->declare_parameter<double>("avoid_gain", 8.5);
        this->declare_parameter<double>("danger_thresh", 0.65);
        this->declare_parameter<double>("impact_dist_m", 3.8);

        ocm_pub_ = this->create_publisher<OffboardControlMode>("/fmu/in/offboard_control_mode", 10);
        sp_pub_ = this->create_publisher<TrajectorySetpoint>("/fmu/in/trajectory_setpoint", 10);
        cmd_pub_ = this->create_publisher<VehicleCommand>("/fmu/in/vehicle_command", 10);
        state_pub_ = this->create_publisher<std_msgs::msg::String>("/noe/state", 10);
        debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/noe/debug_image", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());

        status_sub_ = this->create_subscription<VehicleStatus>(
            "/fmu/out/vehicle_status", rclcpp::SensorDataQoS(),
            [this](const VehicleStatus::SharedPtr msg) {
                is_armed_ = (msg->arming_state == VehicleStatus::ARMING_STATE_ARMED);
                is_offboard_ = (msg->nav_state == VehicleStatus::NAVIGATION_STATE_OFFBOARD);
            });

        odom_sub_ = this->create_subscription<VehicleOdometry>(
            "/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            [this](const VehicleOdometry::SharedPtr msg) {
                // PX4 NED -> ENU: x_e = y_n, y_e = x_n, z_e = -z_n
                drone_x_ = msg->position[1];
                drone_y_ = msg->position[0];
                alt_m_ = -msg->position[2];
                vz_ned_ = msg->velocity[2];

                const double w = msg->q[0], x = msg->q[1], y = msg->q[2], z = msg->q[3];
                const double sinr = 2.0 * (w * x + y * z);
                const double cosr = 1.0 - 2.0 * (x * x + y * y);
                roll_rad_ = std::atan2(sinr, cosr);

                const double sinp = 2.0 * (w * y - z * x);
                pitch_rad_ = (std::abs(sinp) >= 1.0)
                    ? std::copysign(M_PI / 2.0, sinp)
                    : std::asin(sinp);

                yaw_ned_ = static_cast<float>(std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)));
                if (std::isfinite(msg->angular_velocity[2])) {
                    yaw_rate_ = msg->angular_velocity[2];
                }
                has_odom_ = true;
            });

        gt_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/drone/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                gt_x_ = msg->pose.position.x;
                gt_y_ = msg->pose.position.y;
                gt_z_ = msg->pose.position.z;
                has_gt_ = true;
            });

        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            std::bind(&NoePilotNode::image_callback, this, std::placeholders::_1));

        last_flow_time_ = this->now();
        last_log_time_ = this->now();
        timer_ = this->create_wall_timer(50ms, std::bind(&NoePilotNode::control_loop, this));
        RCLCPP_INFO(
            this->get_logger(), "NoePilotNode ready (stabilized 1x RGB, enable_avoidance=%d)",
            this->get_parameter("enable_avoidance").as_bool() ? 1 : 0);
    }

private:
    void transition_to(NoeState next, const char *reason)
    {
        if (next != state_) {
            RCLCPP_INFO(
                this->get_logger(), "FSM %s -> %s (%s)",
                noe_state_name(state_), noe_state_name(next), reason);
            state_ = next;
        }
    }

    void publish_cmd(uint16_t command, float p1 = 0.0f, float p2 = 0.0f)
    {
        VehicleCommand msg{};
        msg.param1 = p1;
        msg.param2 = p2;
        msg.command = command;
        msg.target_system = 1;
        msg.target_component = 1;
        msg.source_system = 1;
        msg.source_component = 1;
        msg.from_external = true;
        msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        cmd_pub_->publish(msg);
    }

    void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        cv::Mat bgr;
        try {
            bgr = cv_bridge::toCvShare(msg, "bgr8")->image;
        } catch (const cv_bridge::Exception &) {
            return;
        }
        if (bgr.empty()) {
            return;
        }

        const auto now = this->now();
        const double dt = std::clamp((now - last_flow_time_).seconds(), 0.01, 0.25);
        last_flow_time_ = now;

        cv::Mat bgr_small;
        cv::resize(bgr, bgr_small, cv::Size(160, 120));

        const double danger_thresh = this->get_parameter("danger_thresh").as_double();
        const auto t0 = std::chrono::steady_clock::now();
        const cv::Mat stab_bgr = pursuit_guidance::stabilize_horizon(bgr_small, roll_rad_, pitch_rad_, 61.4);

        if (!prev_stab_bgr_.empty()) {
            last_flow_ = pursuit_guidance::compute_noe_avoidance(
                prev_stab_bgr_, stab_bgr, yaw_rate_, dt, 61.4, danger_thresh);

            // Hysteresis commitment: lock evade side until obstacle clears below 0.55 * danger_thresh
            if (last_flow_.avoid_active) {
                if (!evade_locked_) {
                    evade_locked_ = true;
                    hold_dir_ = (last_flow_.steer_lat_cmd >= 0.0) ? 1.0 : -1.0;
                }
                const double mag = std::max(0.65, std::abs(last_flow_.steer_lat_cmd));
                steer_smooth_ = 0.45 * steer_smooth_ + 0.55 * (hold_dir_ * mag);
            } else {
                if (last_flow_.center_threat < 0.55 * danger_thresh) {
                    evade_locked_ = false;
                }
                const double target_steer = evade_locked_ ? (hold_dir_ * 0.50) : last_flow_.steer_lat_cmd;
                steer_smooth_ = 0.45 * steer_smooth_ + 0.55 * target_steer;
            }
        }
        prev_stab_bgr_ = stab_bgr;
        const auto t1 = std::chrono::steady_clock::now();
        flow_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Detect high-contrast red strike target in final clearing
        red_found_ = false;
        cv::Rect best_red;
        double best_area = 0.0;
        if (drone_x_ > 118.0 || state_ == NoeState::TERMINAL_STRIKE) {
            cv::Mat hsv, m1, m2, red_mask;
            cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
            cv::inRange(hsv, cv::Scalar(0, 120, 90), cv::Scalar(12, 255, 255), m1);
            cv::inRange(hsv, cv::Scalar(165, 120, 90), cv::Scalar(180, 255, 255), m2);
            cv::bitwise_or(m1, m2, red_mask);
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(red_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            for (const auto &c : contours) {
                const double area = cv::contourArea(c);
                if (area > best_area && area > 60.0) {
                    best_area = area;
                    best_red = cv::boundingRect(c);
                }
            }
            if (best_area > 60.0) {
                red_found_ = true;
                red_cx_ = best_red.x + best_red.width * 0.5f;
                red_cy_ = best_red.y + best_red.height * 0.5f;
                red_hits_++;
            } else {
                red_hits_ = 0;
            }
        }

        if (debug_pub_->get_subscription_count() > 0) {
            cv::Mat vis = bgr.clone();
            // Draw horizon reference line & clamped obstacle-band flow vectors
            cv::line(vis, cv::Point(0, vis.rows / 2), cv::Point(vis.cols, vis.rows / 2), cv::Scalar(90, 90, 90), 1);
            if (!last_flow_.flow_small.empty()) {
                for (int y = 16; y < 52; y += 9) {
                    for (int x = 8; x < 160; x += 12) {
                        const cv::Vec2f f = last_flow_.flow_small.at<cv::Vec2f>(y, x);
                        const double mag = std::hypot(f[0], f[1]);
                        if (mag < 0.45) {
                            continue;
                        }
                        const double scale = std::min(40.0, mag * 6.0) / mag;
                        const cv::Point p1(x * 4, y * 4);
                        const cv::Point p2(
                            std::clamp(static_cast<int>(p1.x + f[0] * scale), 0, vis.cols - 1),
                            std::clamp(static_cast<int>(p1.y + f[1] * scale), 0, vis.rows - 1));
                        const cv::Scalar col = (mag > 1.8)
                            ? cv::Scalar(40, 40, 255)
                            : cv::Scalar(80, 235, 140);
                        cv::arrowedLine(vis, p1, p2, col, 1, cv::LINE_AA, 0, 0.3);
                    }
                }
            }

            // Draw 5-sector threat bars across the bottom
            const int bar_w = vis.cols / 5;
            for (int s = 0; s < 5; ++s) {
                const double val = last_flow_.sector_flow[s];
                const int h = std::clamp(static_cast<int>((val / (danger_thresh * 2.2)) * 68.0), 4, 68);
                const cv::Scalar col = (val > danger_thresh)
                    ? cv::Scalar(35, 35, 255)
                    : (s == last_flow_.safest_sector ? cv::Scalar(60, 240, 100) : cv::Scalar(220, 180, 60));
                const int x0 = s * bar_w + 6;
                cv::rectangle(vis, cv::Point(x0, vis.rows - h - 8), cv::Point(x0 + bar_w - 12, vis.rows - 8), col, -1);
                cv::putText(
                    vis, cv::format("%.1f", val), cv::Point(x0 + 6, vis.rows - 14),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, cv::Scalar(15, 15, 15), 1, cv::LINE_AA);
            }

            if (red_found_) {
                cv::rectangle(vis, best_red, cv::Scalar(0, 255, 255), 2);
                cv::putText(
                    vis, "STRIKE TARGET", cv::Point(best_red.x, std::max(18, best_red.y - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
            }

            cv::rectangle(vis, cv::Point(0, 0), cv::Point(vis.cols, 34), cv::Scalar(14, 18, 24), -1);
            const bool active_disp = evade_locked_ || last_flow_.avoid_active;
            const char *badge = active_disp
                ? (steer_smooth_ >= 0.0 ? "EVADE RIGHT >>" : "<< EVADE LEFT")
                : "CLEAR PATH";
            cv::putText(
                vis,
                cv::format("%s | FLOW %.1fms | %s", noe_state_name(state_), flow_ms_, badge),
                cv::Point(10, 23), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                active_disp ? cv::Scalar(60, 165, 255) : cv::Scalar(90, 255, 130), 2, cv::LINE_AA);

            if (state_ == NoeState::IMPACT) {
                cv::rectangle(vis, cv::Point(120, 195), cv::Point(520, 265), cv::Scalar(20, 145, 55), -1);
                cv::putText(
                    vis, "*** IMPACT! ***", cv::Point(165, 243),
                    cv::FONT_HERSHEY_SIMPLEX, 1.35, cv::Scalar(255, 255, 255), 3, cv::LINE_AA);
            }

            cv_bridge::CvImage dbg;
            dbg.header = msg->header;
            dbg.encoding = "bgr8";
            dbg.image = vis;
            debug_pub_->publish(*dbg.toImageMsg());
        }
    }

    void control_loop()
    {
        const auto now = this->now();
        const double dt = 0.05;

        OffboardControlMode ocm{};
        ocm.position = true;
        ocm.velocity = true;
        ocm.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        ocm_pub_->publish(ocm);

        if (setpoint_counter_ >= 10 && (setpoint_counter_ % 10 == 0)) {
            if (!is_offboard_) {
                publish_cmd(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
            }
            if (!is_armed_) {
                publish_cmd(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
            }
        }
        setpoint_counter_++;

        const bool enable_avoid = this->get_parameter("enable_avoidance").as_bool();
        const double noe_alt = this->get_parameter("noe_alt_m").as_double();
        const double cruise_speed = this->get_parameter("cruise_speed").as_double();
        const double goal_x = this->get_parameter("goal_x").as_double();
        const double goal_y = this->get_parameter("goal_y").as_double();
        const double avoid_gain = this->get_parameter("avoid_gain").as_double();
        const double impact_dist = this->get_parameter("impact_dist_m").as_double();

        const double px = has_gt_ ? gt_x_ : drone_x_;
        const double py = has_gt_ ? gt_y_ : drone_y_;
        const double pz = has_gt_ ? gt_z_ : alt_m_;
        const double dist_goal_3d = std::sqrt(
            (goal_x - px) * (goal_x - px) +
            (goal_y - py) * (goal_y - py) +
            (1.0 - pz) * (1.0 - pz));

        TrajectorySetpoint sp{};
        sp.position = {NAN, NAN, NAN};
        sp.velocity = {0.0f, 0.0f, 0.0f};
        sp.yaw = 1.5708f;  // +X East down corridor
        sp.yawspeed = NAN;

        switch (state_) {
            case NoeState::TAKEOFF:
                sp.position = {0.0f, 0.0f, -static_cast<float>(noe_alt)};
                sp.velocity = {NAN, NAN, NAN};
                if (alt_m_ >= noe_alt - 0.5 && std::abs(vz_ned_) < 0.8) {
                    v_fwd_cmd_ = 0.0;
                    v_lat_cmd_ = 0.0;
                    transition_to(NoeState::NOE_TRANSIT, "NOE altitude stabilized");
                }
                break;

            case NoeState::NOE_TRANSIT: {
                if (dist_goal_3d <= impact_dist) {
                    transition_to(NoeState::IMPACT, "direct strike");
                    break;
                }
                if (px > 122.0 && (red_hits_ >= 2 || px > 128.0)) {
                    transition_to(NoeState::TERMINAL_STRIKE, "clearing reached -> strike");
                    break;
                }

                const double goal_lat_enu = std::clamp((goal_y - py) * 0.30, -2.0, 2.0);
                double v_fwd_des = cruise_speed;
                double v_lat_right_des = -goal_lat_enu;

                const double speed_scale = std::max(1.0, cruise_speed / 12.0);
                if (enable_avoid) {
                    if (last_flow_.emergency_brake) {
                        v_fwd_des = 5.5;
                    } else if (evade_locked_ || last_flow_.avoid_active) {
                        v_fwd_des = (cruise_speed > 12.5 ? 0.72 : 0.85) * cruise_speed;
                    }
                    // +steer_lat_cmd = steer right = -Y ENU = +X NED
                    v_lat_right_des = (avoid_gain * speed_scale) * steer_smooth_ + (evade_locked_ ? 0.0 : -goal_lat_enu);
                    // Soft corridor keep-in only when no obstacle evade is active
                    if (!evade_locked_) {
                        if (py > 17.0) v_lat_right_des = std::max(v_lat_right_des, 2.5);
                        if (py < -17.0) v_lat_right_des = std::min(v_lat_right_des, -2.5);
                    }
                }

                // Fast crisp slew limiter (14.0 m/s^2 scaled for high-speed NOE) without shaking
                const double max_dv = 14.0 * speed_scale * dt;
                v_fwd_cmd_ += std::clamp(v_fwd_des - v_fwd_cmd_, -max_dv, max_dv);
                v_lat_cmd_ += std::clamp(v_lat_right_des - v_lat_cmd_, -max_dv, max_dv);

                // Tight proportional altitude hold (flat 4.8 m AGL at 12 m/s)
                const float vz_ned = static_cast<float>(std::clamp(-(noe_alt - alt_m_) * 2.2, -3.5, 3.5));
                const float vn = static_cast<float>(-v_lat_cmd_);
                const float ve = static_cast<float>(v_fwd_cmd_);

                // Coordinated yaw-steer curve (smoothly looks into turns, clamped +/-24 deg around East)
                const double desired_yaw_ned = std::clamp(
                    std::atan2(static_cast<double>(ve), static_cast<double>(vn)),
                    1.5708 - 0.42, 1.5708 + 0.42);
                const double max_dyaw = 1.6 * dt;
                yaw_cmd_ned_ += std::clamp(desired_yaw_ned - yaw_cmd_ned_, -max_dyaw, max_dyaw);

                sp.position = {NAN, NAN, NAN};
                sp.velocity = {vn, ve, vz_ned};
                sp.yaw = static_cast<float>(yaw_cmd_ned_);
                break;
            }

            case NoeState::TERMINAL_STRIKE: {
                if (dist_goal_3d <= impact_dist) {
                    RCLCPP_INFO(this->get_logger(), "IMPACT! dist=%.2fm", dist_goal_3d);
                    transition_to(NoeState::IMPACT, "direct strike achieved");
                    break;
                }
                const Eigen::Vector2d to_goal(goal_x - px, goal_y - py);
                const double d_xy = std::max(0.5, to_goal.norm());
                const double spd = cruise_speed * 1.25;
                double ve = (to_goal.x() / d_xy) * spd;
                double vn = (to_goal.y() / d_xy) * spd;
                if (red_found_) {
                    const double ex = (red_cx_ - 320.0) / 320.0;
                    vn -= std::clamp(4.0 * ex, -4.0, 4.0);
                }
                const double vz_ned = std::clamp(-(1.0 - pz) * 1.6, -3.5, 3.5);
                sp.position = {NAN, NAN, NAN};
                sp.velocity = {static_cast<float>(vn), static_cast<float>(ve), static_cast<float>(vz_ned)};
                sp.yaw = 1.5708f;
                break;
            }

            case NoeState::IMPACT:
                sp.position = {NAN, NAN, -std::max(1.2f, alt_m_)};
                sp.velocity = {0.0f, 0.0f, NAN};
                sp.yawspeed = 0.0f;
                break;
        }

        sp.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        sp_pub_->publish(sp);

        std_msgs::msg::String st;
        st.data = noe_state_name(state_);
        state_pub_->publish(st);

        if ((now - last_log_time_).seconds() >= 1.5) {
            last_log_time_ = now;
            const double max_s = *std::max_element(
                last_flow_.sector_flow.begin(), last_flow_.sector_flow.end());
            RCLCPP_INFO(
                this->get_logger(),
                "NOE | %s | pos=(%.1f,%.1f,%.1f) | dist=%.1fm | thr=%.2f | steer=%+.2f | r=%.0f p=%.0f | %.1fms",
                noe_state_name(state_), px, py, pz, dist_goal_3d,
                max_s, steer_smooth_,
                roll_rad_ * 180.0 / M_PI, pitch_rad_ * 180.0 / M_PI, flow_ms_);
        }
    }

    NoeState state_ = NoeState::TAKEOFF;
    uint64_t setpoint_counter_ = 0;
    bool is_armed_ = false;
    bool is_offboard_ = false;
    bool has_odom_ = false;
    bool has_gt_ = false;
    float alt_m_ = 0.0f;
    float yaw_ned_ = 1.5708f;
    double roll_rad_ = 0.0, pitch_rad_ = 0.0;
    double vz_ned_ = 0.0, yaw_rate_ = 0.0;
    double drone_x_ = 0.0, drone_y_ = 0.0;
    double gt_x_ = 0.0, gt_y_ = 0.0, gt_z_ = 0.0;

    cv::Mat prev_stab_bgr_;
    pursuit_guidance::NoeFlowResult last_flow_;
    double flow_ms_ = 0.0;
    double steer_smooth_ = 0.0;
    double v_fwd_cmd_ = 0.0;
    double v_lat_cmd_ = 0.0;
    double yaw_cmd_ned_ = 1.5708;
    double hold_dir_ = 1.0;
    bool evade_locked_ = false;

    bool red_found_ = false;
    float red_cx_ = 320.0f, red_cy_ = 240.0f;
    int red_hits_ = 0;

    rclcpp::Time last_flow_time_;
    rclcpp::Time last_log_time_;
    rclcpp::TimerBase::SharedPtr timer_;

    rclcpp::Publisher<OffboardControlMode>::SharedPtr ocm_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr sp_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr status_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr gt_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<NoePilotNode>());
    rclcpp::shutdown();
    return 0;
}
