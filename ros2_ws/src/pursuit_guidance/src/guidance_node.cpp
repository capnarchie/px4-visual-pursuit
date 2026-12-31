#include <rclcpp/rclcpp.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <deque>
#include <string>
#include <utility>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;

/**
 * ============================================================================
 * LESSON 2: C++ State Machines & Visual Servoing (IBVS)
 * ============================================================================
 * An 'enum class' is strongly typed: unlike plain C enums, values do not
 * implicitly convert to integers or collide with other enum names.
 */
enum class FlightState {
    TAKEOFF,    // Ascend to target altitude
    SEARCH,     // Target lost: rotate in place to sweep horizon
    ACQUIRE,    // Hold visual lock for N hits before committing
    TRACK,      // Image-based visual servoing (IBVS)
    PURSUE,     // Proportional Navigation (PN) using EKF target odom
    LOST,       // Brief coast toward last EKF pose before SEARCH
    DIVE,       // Terminal 3D line-of-sight intercept dive onto target
    IMPACT      // Terminal intercept reached (safe low hover)
};

inline const char *state_name(FlightState state)
{
    switch (state) {
        case FlightState::TAKEOFF: return "TAKEOFF";
        case FlightState::SEARCH:  return "SEARCH";
        case FlightState::ACQUIRE: return "ACQUIRE";
        case FlightState::TRACK:   return "TRACK";
        case FlightState::PURSUE:  return "PURSUE";
        case FlightState::LOST:    return "LOST";
        case FlightState::DIVE:    return "DIVE";
        case FlightState::IMPACT:  return "IMPACT";
    }
    return "UNKNOWN";
}

class PursuitGuidance : public rclcpp::Node
{
public:
    PursuitGuidance() : Node("pursuit_guidance"),
        current_state_(FlightState::TAKEOFF),
        offboard_setpoint_counter_(0),
        is_armed_(false),
        is_offboard_(false),
        current_altitude_(0.0f),
        current_yaw_(0.0f),
        has_odom_(false),
        drone_enu_x_(0.0),
        drone_enu_y_(0.0),
        drone_enu_vx_(0.0),
        drone_enu_vy_(0.0),
        target_detected_(false),
        target_cx_(320.0f),
        target_cy_(240.0f),
        target_box_area_(0.0f),
        target_box_h_(0.0f),
        consecutive_hits_(0),
        last_target_side_(1.0f),
        has_ekf_(false),
        target_enu_x_(0.0),
        target_enu_y_(0.0),
        target_enu_vx_(0.0),
        target_enu_vy_(0.0),
        ekf_std_(99.0),
        last_range_(0.0),
        last_v_close_(0.0),
        filt_range_(0.0),
        has_filt_range_(false),
        reversing_(false),
        cmd_vel_north_(0.0f),
        cmd_vel_east_(0.0f),
        last_detection_time_(this->now()),
        last_ekf_time_(this->now()),
        lost_enter_time_(this->now()),
        last_telemetry_log_(this->now())
    {
        // -------------------------------------------------------------
        // ROS 2 Parameters: Live-tunable Flight & Guidance Gains
        // -------------------------------------------------------------
        this->declare_parameter<double>("target_altitude", 4.5);   // Hover height (meters, clears 4.0m obstacles)
        this->declare_parameter<double>("takeoff_yaw", 1.5708);    // Takeoff heading (rad): 1.5708 = 90° East facing cars
        this->declare_parameter<std::string>("target_topic", "/tracker/target");
        this->declare_parameter<std::string>("guidance_mode", "pn"); // "pn" (default) or "ibvs"
        this->declare_parameter<double>("nav_gain", 2.0);          // Proportional Navigation gain N
        this->declare_parameter<double>("standoff_dist", 9.5);     // Desired horizontal standoff range (m)
        this->declare_parameter<double>("max_ekf_std", 4.0);       // Max EKF pos std (m) allowed for PN
        this->declare_parameter<double>("lost_timeout_s", 1.5);    // Coast duration before LOST -> SEARCH
        this->declare_parameter<int>("acquire_hits", 3);           // Consecutive detections for ACQUIRE -> TRACK
        this->declare_parameter<double>("kp_range", 0.85);         // PN forward closing gain (m/s per m)
        this->declare_parameter<double>("kp_reverse", 1.6);        // Immediate reverse gain when closer than standoff
        this->declare_parameter<double>("standoff_deadband", 1.5); // Far-side range deadband (zero on close side)
        this->declare_parameter<double>("target_box_area", 1800.0);// Desired box area in pixels (~9.5m at 4.5m alt)
        this->declare_parameter<double>("kp_yaw", 2.2);            // Yaw rate proportional gain (tracks tight U-turns)
        this->declare_parameter<double>("kp_vel", 1.5);            // Forward velocity proportional gain
        this->declare_parameter<double>("max_forward_vel", 3.2);   // Max horizontal speed (m/s)
        this->declare_parameter<double>("max_accel", 1.8);         // Smooth forward/cruise slew-rate limit (m/s^2)
        this->declare_parameter<double>("reverse_accel", 4.5);     // Fast braking/reverse slew-rate limit (m/s^2)
        this->declare_parameter<double>("max_lat_vel", 0.65);      // Max PN lateral lead velocity (m/s)
        this->declare_parameter<double>("search_yaw_rate", 0.65);  // Search rotation speed (rad/s)
        this->declare_parameter<double>("artificial_delay_ms", 0.0); // Injected perception latency (ms)
        this->declare_parameter<bool>("wait_for_handoff", false);    // Wait for /mission/handoff before taking control
        this->declare_parameter<double>("dive_speed", 8.0);            // Terminal intercept horizontal speed (m/s)
        this->declare_parameter<double>("dive_max_vz", 5.5);           // Max terminal descent speed (m/s, NED +down)
        this->declare_parameter<double>("impact_alt_m", 1.1);          // Altitude threshold for IMPACT trigger (m)
        this->declare_parameter<double>("impact_range_m", 1.8);        // Horizontal range threshold for IMPACT (m)

        // -------------------------------------------------------------
        // Publishers to PX4 & Telemetry
        // -------------------------------------------------------------
        offboard_control_mode_pub_ = this->create_publisher<OffboardControlMode>(
            "/fmu/in/offboard_control_mode", 10);
        trajectory_setpoint_pub_ = this->create_publisher<TrajectorySetpoint>(
            "/fmu/in/trajectory_setpoint", 10);
        vehicle_command_pub_ = this->create_publisher<VehicleCommand>(
            "/fmu/in/vehicle_command", 10);
        state_pub_ = this->create_publisher<std_msgs::msg::String>(
            "/guidance/state", 10);

        // -------------------------------------------------------------
        // Subscribers: Vision Detections, EKF Target Odom, Drone Odometry, Status
        // -------------------------------------------------------------
        const std::string target_topic = this->get_parameter("target_topic").as_string();
        detections_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            target_topic, 10,
            std::bind(&PursuitGuidance::detection_callback, this, std::placeholders::_1));

        target_odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/localizer/target_odom", 10,
            std::bind(&PursuitGuidance::target_odom_callback, this, std::placeholders::_1));

        vehicle_status_sub_ = this->create_subscription<VehicleStatus>(
            "/fmu/out/vehicle_status",
            rclcpp::SensorDataQoS(),
            [this](const VehicleStatus::SharedPtr msg) {
                is_armed_ = (msg->arming_state == VehicleStatus::ARMING_STATE_ARMED);
                is_offboard_ = (msg->nav_state == VehicleStatus::NAVIGATION_STATE_OFFBOARD);
            });

        odometry_sub_ = this->create_subscription<VehicleOdometry>(
            "/fmu/out/vehicle_odometry",
            rclcpp::SensorDataQoS(),
            std::bind(&PursuitGuidance::odometry_callback, this, std::placeholders::_1));

        handoff_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "/mission/handoff", 10,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                if (msg->data && !handoff_received_) {
                    handoff_received_ = true;
                    offboard_setpoint_counter_ = 20;
                    has_filt_range_ = false;
                    RCLCPP_INFO(this->get_logger(), "Mission HANDOFF received -> engaging terminal visual pursuit!");
                    transition_to(target_detected_ ? FlightState::ACQUIRE : FlightState::SEARCH, "mission handoff");
                }
            });

        dive_cmd_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "/guidance/dive_cmd", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                dive_cmd_ = msg->data;
                RCLCPP_INFO(
                    this->get_logger(),
                    "Operator dive_cmd=%s", dive_cmd_ ? "ENGAGE" : "ABORT/RESET");
            });

        // -------------------------------------------------------------
        // Control Loop Timer: 20 Hz (50 ms)
        // -------------------------------------------------------------
        timer_ = this->create_wall_timer(
            50ms, std::bind(&PursuitGuidance::control_loop, this));

        RCLCPP_INFO(this->get_logger(), "PursuitGuidance Node initialized in TAKEOFF state!");
    }

private:
    void transition_to(FlightState next, const char *reason)
    {
        if (next == current_state_) {
            return;
        }
        RCLCPP_INFO(
            this->get_logger(),
            "FSM %s -> %s (%s)",
            state_name(current_state_), state_name(next), reason);
        current_state_ = next;
    }

    void apply_detection(
        const vision_msgs::msg::Detection2DArray::SharedPtr &msg,
        const rclcpp::Time &stamp)
    {
        if (!msg->detections.empty()) {
            const auto &det = msg->detections[0];
            target_cx_ = static_cast<float>(det.bbox.center.position.x);
            target_cy_ = static_cast<float>(det.bbox.center.position.y);
            last_target_side_ = (target_cx_ < 320.0f) ? -1.0f : 1.0f;
            target_box_h_ = static_cast<float>(det.bbox.size_y);
            target_box_area_ = static_cast<float>(det.bbox.size_x * det.bbox.size_y);
            last_detection_time_ = stamp;
            target_detected_ = true;
            consecutive_hits_++;
        }
    }

    void apply_target_odom(
        const nav_msgs::msg::Odometry::SharedPtr &msg,
        const rclcpp::Time &stamp)
    {
        target_enu_x_ = msg->pose.pose.position.x;
        target_enu_y_ = msg->pose.pose.position.y;
        target_enu_vx_ = msg->twist.twist.linear.x;
        target_enu_vy_ = msg->twist.twist.linear.y;
        const double var = std::max(msg->pose.covariance[0], msg->pose.covariance[7]);
        ekf_std_ = std::sqrt(std::max(0.0, var));
        last_ekf_time_ = stamp;
        has_ekf_ = true;
    }

    void detection_callback(const vision_msgs::msg::Detection2DArray::SharedPtr msg)
    {
        const double delay_ms = this->get_parameter("artificial_delay_ms").as_double();
        const rclcpp::Time now = this->now();
        if (delay_ms <= 0.0) {
            apply_detection(msg, now);
        } else {
            det_delay_queue_.emplace_back(now, msg);
        }
    }

    void target_odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        const double delay_ms = this->get_parameter("artificial_delay_ms").as_double();
        const rclcpp::Time now = this->now();
        if (delay_ms <= 0.0) {
            apply_target_odom(msg, now);
        } else {
            odom_delay_queue_.emplace_back(now, msg);
        }
    }

    void odometry_callback(const VehicleOdometry::SharedPtr msg)
    {
        // In NED, z is negative altitude; ENU maps (E = ned[1], N = ned[0])
        current_altitude_ = -msg->position[2];
        drone_enu_x_ = msg->position[1];
        drone_enu_y_ = msg->position[0];
        drone_enu_vx_ = msg->velocity[1];
        drone_enu_vy_ = msg->velocity[0];
        has_odom_ = true;

        float w = msg->q[0];
        float x = msg->q[1];
        float y = msg->q[2];
        float z = msg->q[3];
        current_yaw_ = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    }

    void control_loop()
    {
        if (this->get_parameter("wait_for_handoff").as_bool() && !handoff_received_) {
            return;
        }

        // 1. Offboard Heartbeat: PX4 requires streaming setpoints before switching mode
        publish_offboard_control_mode();

        double target_alt = this->get_parameter("target_altitude").as_double();
        float target_z = -static_cast<float>(std::abs(target_alt));

        // Arm and enter Offboard mode once heartbeat is streaming
        if (offboard_setpoint_counter_ >= 10) {
            if (!is_offboard_) {
                publish_vehicle_command(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
            }
            if (!is_armed_) {
                publish_vehicle_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
            }
        }
        if (offboard_setpoint_counter_ < 100) {
            offboard_setpoint_counter_++;
        }

        const rclcpp::Time now = this->now();

        // Drain artificially delayed perception messages (for latency robustness sweeps)
        const double delay_ms = this->get_parameter("artificial_delay_ms").as_double();
        while (!det_delay_queue_.empty() &&
               (now - det_delay_queue_.front().first).seconds() * 1000.0 >= delay_ms) {
            apply_detection(det_delay_queue_.front().second, now);
            det_delay_queue_.pop_front();
        }
        while (!odom_delay_queue_.empty() &&
               (now - odom_delay_queue_.front().first).seconds() * 1000.0 >= delay_ms) {
            apply_target_odom(odom_delay_queue_.front().second, now);
            odom_delay_queue_.pop_front();
        }

        // Check detection timeout (if no detection for 0.8s, target is lost)
        if (target_detected_) {
            double time_since_detection = (now - last_detection_time_).seconds();
            if (time_since_detection > 0.8) {
                target_detected_ = false;
                consecutive_hits_ = 0;
            }
        }

        // Read live-tunable parameters
        const std::string guidance_mode = this->get_parameter("guidance_mode").as_string();
        const double nav_gain = this->get_parameter("nav_gain").as_double();
        const double standoff_dist = this->get_parameter("standoff_dist").as_double();
        const double max_ekf_std = this->get_parameter("max_ekf_std").as_double();
        const double lost_timeout_s = this->get_parameter("lost_timeout_s").as_double();
        const int acquire_hits = this->get_parameter("acquire_hits").as_int();
        const double kp_range = this->get_parameter("kp_range").as_double();
        const double kp_reverse = this->get_parameter("kp_reverse").as_double();
        const double standoff_deadband = this->get_parameter("standoff_deadband").as_double();
        const double kp_yaw = this->get_parameter("kp_yaw").as_double();
        const double kp_vel = this->get_parameter("kp_vel").as_double();
        const double max_fwd_vel = this->get_parameter("max_forward_vel").as_double();
        const double max_accel = this->get_parameter("max_accel").as_double();
        const double reverse_accel = this->get_parameter("reverse_accel").as_double();
        const double max_lat_vel = this->get_parameter("max_lat_vel").as_double();
        const double search_yaw = this->get_parameter("search_yaw_rate").as_double();
        const double desired_box_area = this->get_parameter("target_box_area").as_double();
        const double dive_speed = this->get_parameter("dive_speed").as_double();
        const double dive_max_vz = this->get_parameter("dive_max_vz").as_double();
        const double impact_alt_m = this->get_parameter("impact_alt_m").as_double();
        (void)this->get_parameter("impact_range_m");

        const double ekf_age = (now - last_ekf_time_).seconds();
        const bool ekf_ready = has_odom_ && has_ekf_ && (ekf_age < 0.5) && (ekf_std_ <= max_ekf_std);

        float vel_north = 0.0f;
        float vel_east = 0.0f;
        float dive_vz = 0.0f;
        float yaw_rate = 0.0f;
        reversing_ = false;
        const float target_bottom_y = target_cy_ + 0.5f * target_box_h_;

        auto compute_ibvs = [&]() {
            const float error_x = (target_cx_ - 320.0f) / 320.0f;
            yaw_rate = std::clamp(static_cast<float>(kp_yaw * error_x), -2.2f, 2.2f);
            const float error_area = static_cast<float>((desired_box_area - target_box_area_) / desired_box_area);
            float body_vx = static_cast<float>(kp_vel * error_area);
            if (target_bottom_y > 380.0f) {
                body_vx = std::min(body_vx, -3.2f * (target_bottom_y - 380.0f) / 80.0f);
            }
            body_vx = std::clamp(body_vx, -3.5f, static_cast<float>(max_fwd_vel));
            reversing_ = (body_vx < -0.2f);
            vel_north = body_vx * std::cos(current_yaw_);
            vel_east = body_vx * std::sin(current_yaw_);
        };

        auto compute_pn = [&]() {
            const double rx = target_enu_x_ - drone_enu_x_;
            const double ry = target_enu_y_ - drone_enu_y_;
            const double R = std::hypot(rx, ry);
            const double R_safe = std::max(0.5, R);
            const double urx = rx / R_safe;
            const double ury = ry / R_safe;
            const double utx = -ury;
            const double uty = urx;

            double tvx = target_enu_vx_;
            double tvy = target_enu_vy_;
            const double t_speed = std::hypot(tvx, tvy);
            if (t_speed > 3.0) {
                const double s = 3.0 / t_speed;
                tvx *= s;
                tvy *= s;
            }

            const double vrx = tvx - drone_enu_vx_;
            const double vry = tvy - drone_enu_vy_;
            const double Vc = std::clamp(-(vrx * urx + vry * ury), 0.5, 4.0);
            const double lambda_dot = std::clamp(
                (rx * vry - ry * vrx) / std::max(1.0, R * R), -1.0, 1.0);
            const double a_pn = nav_gain * Vc * lambda_dot;

            // Low-pass filter far-side range; use min(R, filt) so approaching targets trigger instant reverse
            filt_range_ = has_filt_range_ ? (0.25 * R + 0.75 * filt_range_) : R;
            has_filt_range_ = true;
            const double eff_range = std::min(R, filt_range_);

            // Asymmetric deadband: ZERO deadband on close/reverse side, deadband only on far/forward side
            double v_close = 0.0;
            if (eff_range < standoff_dist) {
                v_close = kp_reverse * (eff_range - standoff_dist);
            } else if (filt_range_ > standoff_dist + standoff_deadband && filt_range_ <= 18.0) {
                v_close = kp_range * (filt_range_ - (standoff_dist + standoff_deadband));
            }
            v_close = std::clamp(v_close, -3.5, 2.2);

            // Visual bottom-edge emergency reverse guard (true bottom edge only)
            if (target_bottom_y > 380.0f) {
                v_close = std::clamp(
                    std::min(v_close, -3.5 * (target_bottom_y - 380.0) / 80.0), -3.5, 2.2);
            }
            // Strip forward EKF radial feedforward during reverse so lagging vel can't cancel backing up
            const double tv_radial = tvx * urx + tvy * ury;
            if (v_close < 0.0 && tv_radial > 0.0) {
                tvx -= tv_radial * urx;
                tvy -= tv_radial * ury;
            }

            const double ff_weight = (v_close < -0.2) ? 0.25 : 0.5;
            const double v_lat = std::clamp(a_pn * 0.25, -max_lat_vel, max_lat_vel);
            double v_east = ff_weight * tvx + v_close * urx + v_lat * utx;
            double v_north = ff_weight * tvy + v_close * ury + v_lat * uty;

            reversing_ = (v_close < -0.2);
            last_range_ = eff_range;
            last_v_close_ = v_close;

            const double speed_limit = (v_close < 0.0) ? std::max(max_fwd_vel, 3.5) : max_fwd_vel;
            const double speed = std::hypot(v_east, v_north);
            if (speed > speed_limit) {
                const double scale = speed_limit / speed;
                v_east *= scale;
                v_north *= scale;
            }

            vel_north = static_cast<float>(v_north);
            vel_east = static_cast<float>(v_east);

            // Keep yaw anchored to live pixel error + gentle PN yaw-rate lead (ENU +lambda_dot = CCW, NED +yawspeed = CW)
            const float error_x = (target_cx_ - 320.0f) / 320.0f;
            yaw_rate = std::clamp(static_cast<float>(kp_yaw * error_x - 0.35 * lambda_dot), -2.2f, 2.2f);
        };

        // 6-State FSM
        switch (current_state_)
        {
        case FlightState::TAKEOFF:
            has_filt_range_ = false;
            if (current_altitude_ >= target_alt - 0.3) {
                if (target_detected_) {
                    transition_to(FlightState::ACQUIRE, "altitude reached, target in view");
                } else {
                    transition_to(FlightState::SEARCH, "altitude reached, scanning");
                }
            }
            break;

        case FlightState::SEARCH:
            has_filt_range_ = false;
            if (target_detected_) {
                transition_to(FlightState::ACQUIRE, "detection received");
            } else {
                yaw_rate = last_target_side_ * static_cast<float>(search_yaw);
            }
            break;

        case FlightState::ACQUIRE:
            if (!target_detected_) {
                transition_to(FlightState::SEARCH, "lost during acquire");
            } else if (consecutive_hits_ >= acquire_hits) {
                transition_to(FlightState::TRACK, "lock confirmed");
            } else {
                const float error_x = (target_cx_ - 320.0f) / 320.0f;
                yaw_rate = std::clamp(static_cast<float>(0.5 * kp_yaw * error_x), -1.0f, 1.0f);
            }
            break;

        case FlightState::TRACK:
            if (!target_detected_) {
                lost_enter_time_ = now;
                transition_to(FlightState::LOST, "detection timed out");
            } else if (dive_cmd_) {
                transition_to(FlightState::DIVE, "operator dive command");
            } else if (guidance_mode == "pn" && ekf_ready) {
                transition_to(FlightState::PURSUE, "EKF converged, engaging PN");
                compute_pn();
            } else {
                compute_ibvs();
            }
            break;

        case FlightState::PURSUE:
            if (!target_detected_) {
                lost_enter_time_ = now;
                has_filt_range_ = false;
                transition_to(FlightState::LOST, "detection timed out");
            } else if (dive_cmd_) {
                has_filt_range_ = false;
                transition_to(FlightState::DIVE, "operator dive command");
            } else if (guidance_mode != "pn" || !ekf_ready) {
                has_filt_range_ = false;
                transition_to(FlightState::TRACK, guidance_mode != "pn" ? "mode=ibvs" : "EKF stale/uncertain");
                compute_ibvs();
            } else {
                compute_pn();
            }
            break;

        case FlightState::LOST:
            has_filt_range_ = false;
            if (target_detected_) {
                transition_to(FlightState::TRACK, "target re-acquired");
            } else if ((now - lost_enter_time_).seconds() >= lost_timeout_s) {
                transition_to(FlightState::SEARCH, "coast timeout expired");
            } else {
                // Hover in place instead of drifting blindly toward stale coasted EKF points / distractors
                vel_north = 0.0f;
                vel_east = 0.0f;
                yaw_rate = last_target_side_ * static_cast<float>(search_yaw);
            }
            break;

        case FlightState::DIVE:
            if (!dive_cmd_) {
                transition_to(FlightState::TRACK, "dive aborted by operator");
            } else {
                // Pure visual body-frame optical homing (immune to VPS / EKF drift!)
                const float error_x = (target_cx_ - 320.0f) / 320.0f;
                const float error_y = (target_cy_ - 240.0f) / 240.0f;
                yaw_rate = std::clamp(
                    static_cast<float>(kp_yaw * 1.2 * error_x), -2.5f, 2.5f);
                const float body_vx = static_cast<float>(
                    dive_speed * std::max(0.4, 1.0 - 0.6 * std::abs(error_x)));
                vel_north = body_vx * std::cos(current_yaw_);
                vel_east = body_vx * std::sin(current_yaw_);
                // Camera is mounted 24 deg down; steep slope (0.52 + 3.2*err_y) hits roof squarely
                dive_vz = static_cast<float>(std::clamp(
                    body_vx * 0.52 + 3.2 * error_y, 0.8, dive_max_vz));
                last_v_close_ = body_vx;

                if (current_altitude_ <= impact_alt_m ||
                    (target_box_area_ >= 14000.0f && current_altitude_ <= 2.2f)) {
                    transition_to(FlightState::IMPACT, "TERMINAL INTERCEPT — DIRECT HIT!");
                }
            }
            break;

        case FlightState::IMPACT:
            vel_north = 0.0f;
            vel_east = 0.0f;
            yaw_rate = 0.0f;
            dive_vz = 0.0f;
            if (!dive_cmd_) {
                transition_to(FlightState::TRACK, "reset from impact — climbing back to standoff");
            }
            break;
        }

        // Velocity slew-rate limiter + altitude-floor guard
        if (current_state_ == FlightState::TAKEOFF || current_state_ == FlightState::IMPACT) {
            cmd_vel_north_ = 0.0f;
            cmd_vel_east_ = 0.0f;
        } else {
            const double active_accel = (current_state_ == FlightState::DIVE)
                ? 6.0
                : (reversing_ ? reverse_accel : max_accel);
            const float dv_max = static_cast<float>(std::max(0.1, active_accel) * 0.05);
            const float dn = vel_north - cmd_vel_north_;
            const float de = vel_east - cmd_vel_east_;
            const float dv = std::hypot(dn, de);
            if (dv > dv_max) {
                const float s = dv_max / dv;
                cmd_vel_north_ += dn * s;
                cmd_vel_east_ += de * s;
            } else {
                cmd_vel_north_ = vel_north;
                cmd_vel_east_ = vel_east;
            }
            if (current_altitude_ < 1.2f && current_state_ != FlightState::DIVE) {
                cmd_vel_north_ = 0.0f;
                cmd_vel_east_ = 0.0f;
            }
        }

        // Publish current FSM state string every tick
        std_msgs::msg::String state_msg;
        state_msg.data = state_name(current_state_);
        state_pub_->publish(state_msg);

        // Throttled 2s flight telemetry
        if ((now - last_telemetry_log_).seconds() >= 2.0) {
            last_telemetry_log_ = now;
            RCLCPP_INFO(
                this->get_logger(),
                "GUIDANCE | state=%s | alt=%.2fm | R=%.1fm v_close=%.2f | cmd_v=(%.2f, %.2f) | ekf_std=%.2fm | armed=%d offb=%d",
                state_name(current_state_), current_altitude_, last_range_, last_v_close_,
                cmd_vel_north_, cmd_vel_east_, ekf_std_, is_armed_ ? 1 : 0, is_offboard_ ? 1 : 0);
        }

        // Send Setpoint to PX4:
        TrajectorySetpoint sp{};
        if (current_state_ == FlightState::TAKEOFF) {
            sp.position = {0.0f, 0.0f, target_z};
            sp.velocity = {NAN, NAN, NAN};
            sp.yaw = static_cast<float>(this->get_parameter("takeoff_yaw").as_double());
            sp.yawspeed = NAN;
        } else if (current_state_ == FlightState::DIVE) {
            sp.position = {NAN, NAN, NAN};
            sp.velocity = {cmd_vel_north_, cmd_vel_east_, dive_vz};
            sp.yaw = NAN;
            sp.yawspeed = yaw_rate;
        } else if (current_state_ == FlightState::IMPACT) {
            sp.position = {NAN, NAN, -1.5f};
            sp.velocity = {0.0f, 0.0f, NAN};
            sp.yaw = NAN;
            sp.yawspeed = 0.0f;
        } else {
            sp.position = {NAN, NAN, target_z};
            sp.velocity = {cmd_vel_north_, cmd_vel_east_, NAN};
            sp.yaw = NAN;
            sp.yawspeed = yaw_rate;
        }
        sp.timestamp = now.nanoseconds() / 1000;
        trajectory_setpoint_pub_->publish(sp);
    }

    void publish_offboard_control_mode()
    {
        OffboardControlMode ocm{};
        // In visual pursuit, we control Position in Z (altitude hold),
        // and Velocity in X/Y (visual tracking)!
        ocm.position = true;
        ocm.velocity = true;
        ocm.acceleration = false;
        ocm.attitude = false;
        ocm.body_rate = false;
        ocm.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        offboard_control_mode_pub_->publish(ocm);
    }

    void publish_vehicle_command(uint16_t command, float param1 = 0.0f, float param2 = 0.0f)
    {
        VehicleCommand msg{};
        msg.param1 = param1;
        msg.param2 = param2;
        msg.command = command;
        msg.target_system = 1;
        msg.target_component = 1;
        msg.source_system = 1;
        msg.source_component = 1;
        msg.from_external = true;
        msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        vehicle_command_pub_->publish(msg);
    }

    // Node state & data
    FlightState current_state_;
    uint64_t offboard_setpoint_counter_;
    bool is_armed_;
    bool is_offboard_;
    float current_altitude_;
    float current_yaw_;
    bool has_odom_;
    double drone_enu_x_;
    double drone_enu_y_;
    double drone_enu_vx_;
    double drone_enu_vy_;

    // Target tracking state
    bool target_detected_;
    float target_cx_;
    float target_cy_;
    float target_box_area_;
    float target_box_h_;
    int consecutive_hits_;
    float last_target_side_;

    // Target EKF state (ENU)
    bool has_ekf_;
    double target_enu_x_;
    double target_enu_y_;
    double target_enu_vx_;
    double target_enu_vy_;
    double ekf_std_;
    double last_range_;
    double last_v_close_;
    double filt_range_;
    bool has_filt_range_;
    bool reversing_;
    bool handoff_received_ = false;
    bool dive_cmd_ = false;
    float cmd_vel_north_;
    float cmd_vel_east_;

    rclcpp::Time last_detection_time_;
    rclcpp::Time last_ekf_time_;
    rclcpp::Time lost_enter_time_;
    rclcpp::Time last_telemetry_log_;
    std::deque<std::pair<rclcpp::Time, vision_msgs::msg::Detection2DArray::SharedPtr>> det_delay_queue_;
    std::deque<std::pair<rclcpp::Time, nav_msgs::msg::Odometry::SharedPtr>> odom_delay_queue_;

    // ROS 2 communication
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<OffboardControlMode>::SharedPtr offboard_control_mode_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr trajectory_setpoint_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr vehicle_command_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr target_odom_sub_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr vehicle_status_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr odometry_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr handoff_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr dive_cmd_sub_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PursuitGuidance>());
    rclcpp::shutdown();
    return 0;
}
