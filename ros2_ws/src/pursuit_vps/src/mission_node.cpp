#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace std::chrono_literals;
using px4_msgs::msg::OffboardControlMode;
using px4_msgs::msg::TrajectorySetpoint;
using px4_msgs::msg::VehicleCommand;
using px4_msgs::msg::VehicleOdometry;
using px4_msgs::msg::VehicleStatus;

enum class MissionState {
    TAKEOFF_CLIMB,
    GPS_DENIED_TRANSIT,
    TERMINAL_DESCENT,
    HANDOFF
};

static const char *state_name(MissionState s)
{
    switch (s) {
        case MissionState::TAKEOFF_CLIMB: return "TAKEOFF_CLIMB";
        case MissionState::GPS_DENIED_TRANSIT: return "GPS_DENIED_TRANSIT";
        case MissionState::TERMINAL_DESCENT: return "TERMINAL_DESCENT";
        case MissionState::HANDOFF: return "HANDOFF";
    }
    return "UNKNOWN";
}

class MissionNode : public rclcpp::Node
{
public:
    MissionNode() : Node("mission_node"), last_log_time_(this->now())
    {
        this->declare_parameter<double>("target_east", -4598.57);
        this->declare_parameter<double>("target_north", 940.03);
        this->declare_parameter<double>("cruise_alt", 110.0);
        this->declare_parameter<double>("cruise_speed", 18.0);
        this->declare_parameter<double>("terminal_alt", 4.5);
        this->declare_parameter<double>("standoff_offset_m", 9.5);
        this->declare_parameter<std::string>("route_csv_path", "");
        this->declare_parameter<bool>("pursuit_only", false);
        this->declare_parameter<double>("pursuit_only_yaw_ned", -1.92);

        load_route();

        offboard_pub_ = this->create_publisher<OffboardControlMode>("/fmu/in/offboard_control_mode", 10);
        setpoint_pub_ = this->create_publisher<TrajectorySetpoint>("/fmu/in/trajectory_setpoint", 10);
        cmd_pub_ = this->create_publisher<VehicleCommand>("/fmu/in/vehicle_command", 10);
        state_pub_ = this->create_publisher<std_msgs::msg::String>("/mission/state", 10);
        handoff_pub_ = this->create_publisher<std_msgs::msg::Bool>("/mission/handoff", 10);

        status_sub_ = this->create_subscription<VehicleStatus>(
            "/fmu/out/vehicle_status", rclcpp::SensorDataQoS(),
            [this](const VehicleStatus::SharedPtr msg) {
                is_armed_ = (msg->arming_state == VehicleStatus::ARMING_STATE_ARMED);
                is_offboard_ = (msg->nav_state == VehicleStatus::NAVIGATION_STATE_OFFBOARD);
            });

        odom_sub_ = this->create_subscription<VehicleOdometry>(
            "/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            [this](const VehicleOdometry::SharedPtr msg) {
                drone_e_ = msg->position[1];
                drone_n_ = msg->position[0];
                alt_m_ = std::max(0.0, static_cast<double>(-msg->position[2]));
                has_odom_ = true;
            });

        csrt_lock_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "/tracker/csrt_locked",
            rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local(),
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                csrt_locked_ = msg->data;
            });

        timer_ = this->create_wall_timer(50ms, std::bind(&MissionNode::loop, this));

        RCLCPP_INFO(this->get_logger(),
            "MissionNode ready | target=(%.1f, %.1f) | waypoints=%zu | cruise=%.0fm @ %.1fm/s | terminal=%.1fm",
            this->get_parameter("target_east").as_double(),
            this->get_parameter("target_north").as_double(),
            waypoints_.size(),
            this->get_parameter("cruise_alt").as_double(),
            this->get_parameter("cruise_speed").as_double(),
            this->get_parameter("terminal_alt").as_double());
    }

private:
    void load_route()
    {
        const double target_e = this->get_parameter("target_east").as_double();
        const double target_n = this->get_parameter("target_north").as_double();
        const double standoff = this->get_parameter("standoff_offset_m").as_double();
        const std::string csv_path = this->get_parameter("route_csv_path").as_string();

        waypoints_.clear();
        if (!csv_path.empty()) {
            std::ifstream in(csv_path);
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty()) {
                    continue;
                }
                std::stringstream ss(line);
                std::string se, sn;
                if (std::getline(ss, se, ',') && std::getline(ss, sn, ',')) {
                    try {
                        waypoints_.emplace_back(std::stod(se), std::stod(sn));
                    } catch (const std::exception &) {
                        continue;
                    }
                }
            }
        }
        if (waypoints_.empty()) {
            waypoints_.emplace_back(target_e, target_n);
        }

        // Compute final leg heading & place approach point `standoff` m before target along final leg
        double prev_e = 0.0, prev_n = 0.0;
        if (waypoints_.size() >= 2) {
            prev_e = waypoints_[waypoints_.size() - 2].first;
            prev_n = waypoints_[waypoints_.size() - 2].second;
        }
        const double last_e = waypoints_.back().first;
        const double last_n = waypoints_.back().second;
        const double leg_len = std::max(1.0, std::hypot(last_e - prev_e, last_n - prev_n));
        final_dir_e_ = (last_e - prev_e) / leg_len;
        final_dir_n_ = (last_n - prev_n) / leg_len;
        appr_e_ = last_e - final_dir_e_ * standoff;
        appr_n_ = last_n - final_dir_n_ * standoff;
        waypoints_.back() = {appr_e_, appr_n_};

        // Skip any initial waypoint right on top of launch pad
        wp_idx_ = 0;
        while (wp_idx_ + 1 < waypoints_.size() &&
               std::hypot(waypoints_[wp_idx_].first, waypoints_[wp_idx_].second) < 35.0) {
            ++wp_idx_;
        }
        climb_yaw_ned_ = static_cast<float>(std::atan2(waypoints_[wp_idx_].first, waypoints_[wp_idx_].second));
    }
    void transition_to(MissionState next, const char *reason)
    {
        if (next == state_) {
            return;
        }
        RCLCPP_INFO(this->get_logger(), "MISSION %s -> %s (%s)",
            state_name(state_), state_name(next), reason);
        state_ = next;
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

    void loop()
    {
        std_msgs::msg::String st;
        st.data = state_name(state_);
        state_pub_->publish(st);

        // Once HANDOFF is complete, stop publishing PX4 setpoints so guidance_node owns Offboard
        if (state_ == MissionState::HANDOFF) {
            std_msgs::msg::Bool hb;
            hb.data = true;
            handoff_pub_->publish(hb);
            return;
        }

        const double cruise_alt = this->get_parameter("cruise_alt").as_double();
        const double cruise_spd = this->get_parameter("cruise_speed").as_double();
        const double term_alt = this->get_parameter("terminal_alt").as_double();

        const auto &cur_wp = waypoints_[wp_idx_];
        const bool is_last_wp = (wp_idx_ + 1 >= waypoints_.size());
        const double rem_e = cur_wp.first - drone_e_;
        const double rem_n = cur_wp.second - drone_n_;
        const double rem_dist = std::hypot(rem_e, rem_n);

        // NED yaw facing final road leg during descent; smooth road-facing yaw during transit
        const float yaw_ned_to_target = this->get_parameter("pursuit_only").as_bool()
            ? static_cast<float>(this->get_parameter("pursuit_only_yaw_ned").as_double())
            : static_cast<float>(std::atan2(final_dir_e_, final_dir_n_));
        const float yaw_ned_leg = (rem_dist > 15.0)
            ? static_cast<float>(std::atan2(rem_e, rem_n))
            : last_leg_yaw_;
        last_leg_yaw_ = yaw_ned_leg;

        // Heartbeat + throttled arming (every 0.5s once streaming setpoints)
        if (setpoint_counter_ >= 10 && has_odom_ && (setpoint_counter_ % 10 == 0)) {
            if (!is_offboard_) {
                publish_cmd(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
            }
            if (!is_armed_) {
                publish_cmd(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
            }
        }
        ++setpoint_counter_;

        const float nan = std::numeric_limits<float>::quiet_NaN();
        OffboardControlMode ocm{};
        TrajectorySetpoint sp{};
        sp.position = {nan, nan, nan};
        sp.velocity = {nan, nan, nan};
        sp.yaw = climb_yaw_ned_;
        ocm.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        sp.timestamp = ocm.timestamp;

        switch (state_) {
            case MissionState::TAKEOFF_CLIMB: {
                ocm.position = true;
                if (this->get_parameter("pursuit_only").as_bool()) {
                    sp.yaw = yaw_ned_to_target;
                    sp.position = {0.0f, 0.0f, -static_cast<float>(term_alt)};
                    if (alt_m_ >= term_alt - 0.5) {
                        transition_to(MissionState::HANDOFF, "pursuit_only altitude reached");
                        std_msgs::msg::Bool hb;
                        hb.data = true;
                        handoff_pub_->publish(hb);
                        return;
                    }
                    break;
                }
                sp.position = {0.0f, 0.0f, -static_cast<float>(cruise_alt)};
                if (alt_m_ >= cruise_alt - 3.0) {
                    transition_to(MissionState::GPS_DENIED_TRANSIT, "cruise altitude reached");
                }
                break;
            }

            case MissionState::GPS_DENIED_TRANSIT: {
                ocm.velocity = true;
                sp.yaw = yaw_ned_leg;
                const double speed = is_last_wp
                    ? std::min(cruise_spd, std::max(2.0, rem_dist * 0.4))
                    : cruise_spd;
                const double ve = (rem_dist > 0.5) ? (rem_e / rem_dist) * speed : 0.0;
                const double vn = (rem_dist > 0.5) ? (rem_n / rem_dist) * speed : 0.0;
                const double vz = std::clamp(0.4 * (alt_m_ - cruise_alt), -2.5, 2.5);
                sp.velocity = {static_cast<float>(vn), static_cast<float>(ve), static_cast<float>(vz)};
                if (!is_last_wp && rem_dist <= 45.0) {
                    RCLCPP_INFO(this->get_logger(),
                        "MISSION WP %zu/%zu reached (pos=%.1f, %.1f)",
                        wp_idx_ + 1, waypoints_.size(), drone_e_, drone_n_);
                    ++wp_idx_;
                } else if (is_last_wp && rem_dist <= 25.0) {
                    transition_to(MissionState::TERMINAL_DESCENT, "arrived over destination approach zone");
                }
                break;
            }

            case MissionState::TERMINAL_DESCENT: {
                ocm.position = true;
                sp.yaw = yaw_ned_to_target;
                sp.position = {
                    static_cast<float>(appr_n_),
                    static_cast<float>(appr_e_),
                    -static_cast<float>(term_alt)
                };
                const double appr_err = std::hypot(appr_e_ - drone_e_, appr_n_ - drone_n_);
                if (!has_descent_start_ && alt_m_ < 15.0) {
                    descent_low_start_ = this->now();
                    has_descent_start_ = true;
                }
                const bool low_timeout = has_descent_start_ &&
                    (this->now() - descent_low_start_).seconds() >= 15.0;
                const bool aerial_lock = (alt_m_ <= 30.0 && csrt_locked_);
                if (aerial_lock || (alt_m_ <= term_alt + 2.0 && (appr_err < 12.0 || low_timeout))) {
                    RCLCPP_INFO(
                        this->get_logger(),
                        "MISSION aerial lock acquired at %.1fm -> handing off to terminal dive!",
                        alt_m_);
                    transition_to(MissionState::HANDOFF, "aerial lock handoff to terminal dive");
                    std_msgs::msg::Bool hb;
                    hb.data = true;
                    handoff_pub_->publish(hb);
                    return;
                }
                break;
            }

            case MissionState::HANDOFF:
                return;
        }

        offboard_pub_->publish(ocm);
        setpoint_pub_->publish(sp);

        const auto now = this->now();
        if ((now - last_log_time_).seconds() >= 2.0) {
            last_log_time_ = now;
            RCLCPP_INFO(this->get_logger(),
                "MISSION | state=%s | wp=%zu/%zu | alt=%.1fm | pos=(%.1f, %.1f) | dist_wp=%.1fm | armed=%d offb=%d",
                state_name(state_), wp_idx_ + 1, waypoints_.size(), alt_m_, drone_e_, drone_n_, rem_dist, is_armed_, is_offboard_);
        }
    }

    MissionState state_ = MissionState::TAKEOFF_CLIMB;
    std::vector<std::pair<double, double>> waypoints_;
    std::size_t wp_idx_ = 0;
    double appr_e_ = 0.0, appr_n_ = 0.0;
    double final_dir_e_ = -1.0, final_dir_n_ = 0.0;
    float climb_yaw_ned_ = -0.46f;
    float last_leg_yaw_ = -0.46f;
    uint64_t setpoint_counter_ = 0;
    bool is_armed_ = false;
    bool is_offboard_ = false;
    bool has_odom_ = false;
    bool csrt_locked_ = false;
    bool has_descent_start_ = false;
    rclcpp::Time descent_low_start_;
    double drone_e_ = 0.0, drone_n_ = 0.0, alt_m_ = 0.0;
    rclcpp::Time last_log_time_;

    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<OffboardControlMode>::SharedPtr offboard_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr setpoint_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr handoff_pub_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr status_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr csrt_lock_sub_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MissionNode>());
    rclcpp::shutdown();
    return 0;
}
