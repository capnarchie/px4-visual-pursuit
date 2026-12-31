#include "pursuit_localizer/air_target_ekf.hpp"
#include "pursuit_guidance/swarm_allocator.hpp"

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <std_msgs/msg/string.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;

enum class InterceptState {
    TAKEOFF,
    ACQUIRE,
    INTERCEPT_3D,
    SPLASH
};

inline const char *intercept_state_name(InterceptState s)
{
    switch (s) {
        case InterceptState::TAKEOFF:      return "TAKEOFF";
        case InterceptState::ACQUIRE:      return "ACQUIRE";
        case InterceptState::INTERCEPT_3D: return "INTERCEPT_3D";
        case InterceptState::SPLASH:       return "SPLASH";
    }
    return "UNKNOWN";
}

class CuavInterceptorNode : public rclcpp::Node
{
public:
    CuavInterceptorNode() : Node("cuav_interceptor_node")
    {
        this->declare_parameter<double>("takeoff_alt", 16.0);
        this->declare_parameter<double>("intercept_speed", 18.0);
        this->declare_parameter<double>("kp_yaw", 3.0);
        this->declare_parameter<double>("kd_yaw", 0.6);
        this->declare_parameter<double>("kp_lat", 5.0);
        this->declare_parameter<double>("kd_lat", 2.2);
        this->declare_parameter<double>("max_lat_vel", 8.0);
        this->declare_parameter<double>("kp_z", 9.0);
        this->declare_parameter<double>("kd_z", 2.5);
        this->declare_parameter<double>("max_vz", 8.0);
        this->declare_parameter<double>("splash_dist_m", 2.5);
        this->declare_parameter<double>("camera_up_tilt_rad", 0.21);  // +12 deg UP
        this->declare_parameter<double>("search_yaw_rate", 0.55);
        this->declare_parameter<std::string>("guidance_mode", "pn3d");
        this->declare_parameter<double>("pn_nav_gain", 3.5);
        this->declare_parameter<double>("pn_max_accel", 24.0);
        this->declare_parameter<double>("ekf_max_std_m", 12.0);
        this->declare_parameter<int>("target_system", 1);
        this->declare_parameter<double>("spawn_x", 0.0);
        this->declare_parameter<double>("spawn_y", 0.0);
        this->declare_parameter<double>("spawn_z", 0.05);
        this->declare_parameter<double>("separation_radius_m", 5.0);
        this->declare_parameter<double>("max_sep_vel", 4.0);

        ocm_pub_ = this->create_publisher<OffboardControlMode>("/fmu/in/offboard_control_mode", 10);
        sp_pub_ = this->create_publisher<TrajectorySetpoint>("/fmu/in/trajectory_setpoint", 10);
        cmd_pub_ = this->create_publisher<VehicleCommand>("/fmu/in/vehicle_command", 10);
        state_pub_ = this->create_publisher<std_msgs::msg::String>("/guidance/state", 10);

        target_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            "/tracker/target", 10,
            [this](const vision_msgs::msg::Detection2DArray::SharedPtr msg) {
                if (!msg->detections.empty()) {
                    const auto now = this->now();
                    const auto &d = msg->detections[0];
                    const float new_cx = static_cast<float>(d.bbox.center.position.x);
                    const float new_cy = static_cast<float>(d.bbox.center.position.y);
                    const float new_ex = (new_cx - 320.0f) / 320.0f;
                    const float new_ey = (new_cy - 240.0f) / 240.0f;
                    if (has_prev_exy_) {
                        const double dt = (now - last_det_time_).seconds();
                        if (dt > 0.005 && dt < 0.3) {
                            const float raw_dex = std::clamp(
                                static_cast<float>((new_ex - prev_ex_) / dt), -3.0f, 3.0f);
                            const float raw_dey = std::clamp(
                                static_cast<float>((new_ey - prev_ey_) / dt), -3.0f, 3.0f);
                            dex_dt_ = 0.7f * dex_dt_ + 0.3f * raw_dex;
                            dey_dt_ = 0.7f * dey_dt_ + 0.3f * raw_dey;
                        }
                    }
                    prev_ex_ = new_ex;
                    prev_ey_ = new_ey;
                    has_prev_exy_ = true;
                    target_cx_ = new_cx;
                    target_cy_ = new_cy;
                    target_detected_ = true;
                    consecutive_hits_++;
                    last_det_time_ = now;
                    last_target_side_ = (target_cx_ >= 320.0f) ? 1.0f : -1.0f;
                }
            });

        status_sub_ = this->create_subscription<VehicleStatus>(
            "/fmu/out/vehicle_status", rclcpp::SensorDataQoS(),
            [this](const VehicleStatus::SharedPtr msg) {
                is_armed_ = (msg->arming_state == VehicleStatus::ARMING_STATE_ARMED);
                is_offboard_ = (msg->nav_state == VehicleStatus::NAVIGATION_STATE_OFFBOARD);
            });

        odom_sub_ = this->create_subscription<VehicleOdometry>(
            "/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            [this](const VehicleOdometry::SharedPtr msg) {
                const double spawn_x = this->get_parameter("spawn_x").as_double();
                const double spawn_y = this->get_parameter("spawn_y").as_double();
                const double spawn_z = this->get_parameter("spawn_z").as_double();
                alt_m_ = -msg->position[2];
                // PX4 NED -> ENU: x_e = y_n, y_e = x_n, z_e = -z_n + spawn_z
                drone_pos_enu_ = Eigen::Vector3d(
                    msg->position[1] + spawn_x,
                    msg->position[0] + spawn_y,
                    -msg->position[2] + spawn_z);
                drone_vel_enu_ = Eigen::Vector3d(msg->velocity[1], msg->velocity[0], -msg->velocity[2]);
                const float w = msg->q[0], x = msg->q[1], y = msg->q[2], z = msg->q[3];
                yaw_ned_ = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
                has_odom_ = true;
            });

        cue_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/swarm/cue", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                cue_pos_enu_ = Eigen::Vector3d(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
                has_cue_ = true;
                last_cue_time_ = this->now();
            });
        peer_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/swarm/peer_pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                peer_pos_enu_ = Eigen::Vector3d(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
                has_peer_ = true;
                last_peer_time_ = this->now();
            });

        ekf_odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/cuav/target_odom", 10,
            [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
                ekf_pos_enu_ = Eigen::Vector3d(
                    msg->pose.pose.position.x,
                    msg->pose.pose.position.y,
                    msg->pose.pose.position.z);
                ekf_vel_enu_ = Eigen::Vector3d(
                    msg->twist.twist.linear.x,
                    msg->twist.twist.linear.y,
                    msg->twist.twist.linear.z);
                const double trace =
                    msg->pose.covariance[0] +
                    msg->pose.covariance[7] +
                    msg->pose.covariance[14];
                ekf_std_3d_ = std::sqrt(std::max(0.0, trace));
                has_ekf_ = true;
                last_ekf_time_ = this->now();
            });

        // Eval-only ground truth poses for 3D miss-distance / SPLASH scoring (30 Hz)
        drone_gt_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/drone/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                dx_ = msg->pose.position.x;
                dy_ = msg->pose.position.y;
                dz_ = msg->pose.position.z;
                has_drone_gt_ = true;
                update_min_range_3d();
            });
        tgt_gt_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/aerial_target/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                tx_ = msg->pose.position.x;
                ty_ = msg->pose.position.y;
                tz_ = msg->pose.position.z;
                has_tgt_gt_ = true;
                update_min_range_3d();
            });

        last_det_time_ = this->now();
        last_ekf_time_ = this->now();
        last_cue_time_ = this->now();
        last_peer_time_ = this->now();
        last_log_time_ = this->now();
        timer_ = this->create_wall_timer(50ms, std::bind(&CuavInterceptorNode::control_loop, this));
        RCLCPP_INFO(
            this->get_logger(), "CuavInterceptorNode ready (mode=%s)",
            this->get_parameter("guidance_mode").as_string().c_str());
    }

private:
    void update_min_range_3d()
    {
        if (has_drone_gt_ && has_tgt_gt_) {
            const double r = std::sqrt(
                (tx_ - dx_) * (tx_ - dx_) +
                (ty_ - dy_) * (ty_ - dy_) +
                (tz_ - dz_) * (tz_ - dz_));
            if (r < min_range_3d_) {
                min_range_3d_ = r;
            }
        }
    }

    void transition_to(InterceptState next, const char *reason)
    {
        if (next != state_) {
            RCLCPP_INFO(
                this->get_logger(), "FSM %s -> %s (%s)",
                intercept_state_name(state_), intercept_state_name(next), reason);
            state_ = next;
        }
    }

    void publish_cmd(uint16_t command, float p1 = 0.0f, float p2 = 0.0f)
    {
        const uint8_t sys_id = static_cast<uint8_t>(this->get_parameter("target_system").as_int());
        VehicleCommand msg{};
        msg.param1 = p1;
        msg.param2 = p2;
        msg.command = command;
        msg.target_system = sys_id;
        msg.target_component = 1;
        msg.source_system = sys_id;
        msg.source_component = 1;
        msg.from_external = true;
        msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        cmd_pub_->publish(msg);
    }

    void control_loop()
    {
        const auto now = this->now();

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

        if (target_detected_ && (now - last_det_time_).seconds() > 0.8) {
            target_detected_ = false;
            consecutive_hits_ = 0;
            has_prev_exy_ = false;
            dex_dt_ = 0.0f;
            dey_dt_ = 0.0f;
        }

        const double takeoff_alt = this->get_parameter("takeoff_alt").as_double();
        const double intercept_speed = this->get_parameter("intercept_speed").as_double();
        const double kp_yaw = this->get_parameter("kp_yaw").as_double();
        const double kd_yaw = this->get_parameter("kd_yaw").as_double();
        const double kp_lat = this->get_parameter("kp_lat").as_double();
        const double kd_lat = this->get_parameter("kd_lat").as_double();
        const double max_lat_vel = this->get_parameter("max_lat_vel").as_double();
        const double kp_z = this->get_parameter("kp_z").as_double();
        const double kd_z = this->get_parameter("kd_z").as_double();
        const double max_vz = this->get_parameter("max_vz").as_double();
        const double splash_dist = this->get_parameter("splash_dist_m").as_double();
        const double cam_up_rad = this->get_parameter("camera_up_tilt_rad").as_double();
        const double search_yaw = this->get_parameter("search_yaw_rate").as_double();
        const std::string guidance_mode = this->get_parameter("guidance_mode").as_string();
        const double pn_nav_gain = this->get_parameter("pn_nav_gain").as_double();
        const double pn_max_accel = this->get_parameter("pn_max_accel").as_double();
        const double ekf_max_std_m = this->get_parameter("ekf_max_std_m").as_double();
        const bool ekf_fresh = has_ekf_ && ((now - last_ekf_time_).seconds() < 1.5);
        const bool use_pn3d = (guidance_mode == "pn3d") && has_odom_ && ekf_fresh && (ekf_std_3d_ < ekf_max_std_m);

        double range_3d = -1.0;
        if (has_drone_gt_ && has_tgt_gt_) {
            range_3d = std::sqrt(
                (tx_ - dx_) * (tx_ - dx_) +
                (ty_ - dy_) * (ty_ - dy_) +
                (tz_ - dz_) * (tz_ - dz_));
            if (range_3d < min_range_3d_) {
                min_range_3d_ = range_3d;
            }
        }

        const bool cue_fresh = has_cue_ && ((now - last_cue_time_).seconds() < 2.0);
        const bool peer_fresh = has_peer_ && ((now - last_peer_time_).seconds() < 1.0);
        const double sep_radius = this->get_parameter("separation_radius_m").as_double();
        const double max_sep_vel = this->get_parameter("max_sep_vel").as_double();

        auto cue_yaw_err = [&]() -> float {
            const Eigen::Vector3d r_enu = cue_pos_enu_ - drone_pos_enu_;
            const float desired_yaw_ned = std::atan2(
                static_cast<float>(r_enu.x()), static_cast<float>(r_enu.y()));
            float err_yaw = desired_yaw_ned - yaw_ned_;
            while (err_yaw > static_cast<float>(M_PI)) err_yaw -= static_cast<float>(2.0 * M_PI);
            while (err_yaw < -static_cast<float>(M_PI)) err_yaw += static_cast<float>(2.0 * M_PI);
            return err_yaw;
        };
        auto cue_yaw_rate = [&]() -> float {
            return std::clamp(2.2f * cue_yaw_err(), -2.5f, 2.5f);
        };

        TrajectorySetpoint sp{};
        sp.position = {NAN, NAN, -static_cast<float>(takeoff_alt)};
        sp.velocity = {0.0f, 0.0f, NAN};
        sp.yaw = NAN;
        sp.yawspeed = 0.0f;

        switch (state_) {
            case InterceptState::TAKEOFF:
                sp.position = {0.0f, 0.0f, -static_cast<float>(takeoff_alt)};
                sp.velocity = {NAN, NAN, NAN};
                sp.yaw = 1.5708f;  // Face +X East toward Shahed
                sp.yawspeed = NAN;
                if (alt_m_ >= takeoff_alt - 1.5) {
                    transition_to(InterceptState::ACQUIRE, "intercept altitude reached");
                }
                break;

            case InterceptState::ACQUIRE:
                sp.position = {0.0f, 0.0f, -static_cast<float>(takeoff_alt)};
                sp.velocity = {NAN, NAN, NAN};
                if (target_detected_ && consecutive_hits_ >= 2 &&
                    (!cue_fresh || !has_odom_ || std::abs(cue_yaw_err()) < 0.38f)) {
                    transition_to(InterceptState::INTERCEPT_3D, "aerial lock confirmed");
                } else if (cue_fresh && has_odom_) {
                    sp.yawspeed = cue_yaw_rate();
                } else {
                    sp.yawspeed = last_target_side_ * static_cast<float>(search_yaw);
                }
                break;

            case InterceptState::INTERCEPT_3D:
                if (min_range_3d_ <= splash_dist || (range_3d >= 0.0 && range_3d <= splash_dist)) {
                    RCLCPP_INFO(
                        this->get_logger(),
                        "SPLASH! 3D MISS = %.2f m (min=%.2f m)",
                        range_3d >= 0.0 ? range_3d : min_range_3d_, min_range_3d_);
                    transition_to(InterceptState::SPLASH, "3D intercept achieved");
                    break;
                }
                if (use_pn3d) {
                    const Eigen::Vector3d v_prev = has_v_cmd_ ? v_cmd_enu_ : drone_vel_enu_;
                    v_cmd_enu_ = pursuit_localizer::compute_pn3d_step(
                        drone_pos_enu_, drone_vel_enu_,
                        ekf_pos_enu_, ekf_vel_enu_,
                        v_prev, 0.05, pn_nav_gain, intercept_speed, max_vz, pn_max_accel);
                    has_v_cmd_ = true;

                    // ENU -> NED velocity
                    float vn = static_cast<float>(v_cmd_enu_.y());
                    float ve = static_cast<float>(v_cmd_enu_.x());
                    float vz_ned = static_cast<float>(-v_cmd_enu_.z());

                    float yaw_rate = 0.0f;
                    if (target_detected_) {
                        const float ex = (target_cx_ - 320.0f) / 320.0f;
                        const float ey = (target_cy_ - 240.0f) / 240.0f;
                        yaw_rate = std::clamp(
                            static_cast<float>(kp_yaw * ex + kd_yaw * dex_dt_), -3.0f, 3.0f);
                        // Optical terminal vernier to absorb residual EKF range bias
                        const float v_lat_trim = std::clamp(4.5f * ex, -5.0f, 5.0f);
                        vn += v_lat_trim * (-std::sin(yaw_ned_));
                        ve += v_lat_trim * std::cos(yaw_ned_);
                        vz_ned = std::clamp(
                            vz_ned + 6.0f * ey,
                            -static_cast<float>(max_vz), static_cast<float>(max_vz));
                    } else {
                        const Eigen::Vector3d r_enu = ekf_pos_enu_ - drone_pos_enu_;
                        const float desired_yaw_ned = std::atan2(
                            static_cast<float>(r_enu.x()), static_cast<float>(r_enu.y()));
                        float err_yaw = desired_yaw_ned - yaw_ned_;
                        while (err_yaw > static_cast<float>(M_PI)) err_yaw -= static_cast<float>(2.0 * M_PI);
                        while (err_yaw < -static_cast<float>(M_PI)) err_yaw += static_cast<float>(2.0 * M_PI);
                        yaw_rate = std::clamp(2.2f * err_yaw, -2.5f, 2.5f);
                    }

                    sp.position = {NAN, NAN, NAN};
                    sp.velocity = {vn, ve, vz_ned};
                    sp.yawspeed = yaw_rate;
                } else if (!target_detected_) {
                    has_v_cmd_ = false;
                    sp.position = {NAN, NAN, NAN};
                    sp.velocity = {0.0f, 0.0f, 0.0f};
                    sp.yawspeed = (cue_fresh && has_odom_)
                        ? cue_yaw_rate()
                        : last_target_side_ * static_cast<float>(search_yaw);
                } else {
                    has_v_cmd_ = false;
                    // 3D Optical Proportional Navigation (lateral + vertical LOS-rate lead)
                    const float ex = (target_cx_ - 320.0f) / 320.0f;
                    const float ey = (target_cy_ - 240.0f) / 240.0f;
                    const float yaw_rate = std::clamp(
                        static_cast<float>(kp_yaw * ex + kd_yaw * dex_dt_), -3.0f, 3.0f);
                    const float v_fwd = static_cast<float>(
                        intercept_speed * std::max(0.5, 1.0 - 0.4 * std::abs(ex)));
                    const float v_lat = std::clamp(
                        static_cast<float>(kp_lat * ex + kd_lat * dex_dt_),
                        -static_cast<float>(max_lat_vel), static_cast<float>(max_lat_vel));
                    // NED right unit vector: (-sin(yaw), cos(yaw))
                    const float vn = v_fwd * std::cos(yaw_ned_) + v_lat * (-std::sin(yaw_ned_));
                    const float ve = v_fwd * std::sin(yaw_ned_) + v_lat * std::cos(yaw_ned_);
                    // Camera tilts +12 deg UP: cy=240 climbs at tan(12 deg); ey & dey_dt add 3D PN lead
                    const float vz_ned = std::clamp(
                        static_cast<float>(-v_fwd * std::tan(cam_up_rad) + kp_z * ey + kd_z * dey_dt_),
                        -static_cast<float>(max_vz), static_cast<float>(max_vz));

                    sp.position = {NAN, NAN, NAN};
                    sp.velocity = {vn, ve, vz_ned};
                    sp.yawspeed = yaw_rate;
                }
                if (peer_fresh && has_odom_ && std::isfinite(sp.velocity[0])) {
                    const Eigen::Vector3d v_sep_enu = pursuit_guidance::compute_separation_velocity(
                        drone_pos_enu_, peer_pos_enu_, sep_radius, max_sep_vel);
                    sp.velocity[0] += static_cast<float>(v_sep_enu.y());   // N
                    sp.velocity[1] += static_cast<float>(v_sep_enu.x());   // E
                    sp.velocity[2] += static_cast<float>(-v_sep_enu.z());  // D
                }
                break;

            case InterceptState::SPLASH:
                sp.position = {NAN, NAN, -std::max(10.0f, alt_m_)};
                sp.velocity = {0.0f, 0.0f, NAN};
                sp.yawspeed = 0.0f;
                break;
        }

        sp.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        sp_pub_->publish(sp);

        std_msgs::msg::String st;
        st.data = intercept_state_name(state_);
        state_pub_->publish(st);

        if ((now - last_log_time_).seconds() >= 1.5) {
            last_log_time_ = now;
            RCLCPP_INFO(
                this->get_logger(),
                "CUAV | mode=%s | state=%s | alt=%.1fm | R3D=%.1fm (min=%.1fm) | det=%d | ekf_std=%.1fm | armed=%d offb=%d",
                use_pn3d ? "pn3d" : "optical",
                intercept_state_name(state_), alt_m_, range_3d,
                (min_range_3d_ < 999.0 ? min_range_3d_ : -1.0),
                target_detected_ ? 1 : 0,
                has_ekf_ ? ekf_std_3d_ : -1.0,
                is_armed_ ? 1 : 0, is_offboard_ ? 1 : 0);
        }
    }

    InterceptState state_ = InterceptState::TAKEOFF;
    uint64_t setpoint_counter_ = 0;
    bool is_armed_ = false;
    bool is_offboard_ = false;
    bool has_odom_ = false;
    float alt_m_ = 0.0f;
    float yaw_ned_ = 1.5708f;
    Eigen::Vector3d drone_pos_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d drone_vel_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d ekf_pos_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d ekf_vel_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_cmd_enu_ = Eigen::Vector3d::Zero();
    bool has_v_cmd_ = false;
    bool has_ekf_ = false;
    double ekf_std_3d_ = 999.0;
    rclcpp::Time last_ekf_time_;
    bool has_cue_ = false;
    bool has_peer_ = false;
    Eigen::Vector3d cue_pos_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d peer_pos_enu_ = Eigen::Vector3d::Zero();
    rclcpp::Time last_cue_time_;
    rclcpp::Time last_peer_time_;

    bool target_detected_ = false;
    float target_cx_ = 320.0f;
    float target_cy_ = 240.0f;
    bool has_prev_exy_ = false;
    float prev_ex_ = 0.0f;
    float prev_ey_ = 0.0f;
    float dex_dt_ = 0.0f;
    float dey_dt_ = 0.0f;
    int consecutive_hits_ = 0;
    float last_target_side_ = 1.0f;
    rclcpp::Time last_det_time_;
    rclcpp::Time last_log_time_;

    bool has_drone_gt_ = false, has_tgt_gt_ = false;
    double dx_ = 0, dy_ = 0, dz_ = 0, tx_ = 0, ty_ = 0, tz_ = 0;
    double min_range_3d_ = 1000.0;

    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<OffboardControlMode>::SharedPtr ocm_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr sp_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr target_sub_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr status_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr ekf_odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr cue_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr peer_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr drone_gt_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr tgt_gt_sub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CuavInterceptorNode>());
    rclcpp::shutdown();
    return 0;
}
