#include "pursuit_guidance/swarm_allocator.hpp"

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <cmath>
#include <string>
#include <vector>

using namespace std::chrono_literals;

class SwarmCoordinatorNode : public rclcpp::Node
{
public:
    SwarmCoordinatorNode() : Node("swarm_coordinator_node")
    {
        this->declare_parameter<double>("uav1_spawn_x", 0.0);
        this->declare_parameter<double>("uav1_spawn_y", -6.0);
        this->declare_parameter<double>("uav1_spawn_z", 0.05);
        this->declare_parameter<double>("uav2_spawn_x", 0.0);
        this->declare_parameter<double>("uav2_spawn_y", 6.0);
        this->declare_parameter<double>("uav2_spawn_z", 0.05);
        this->declare_parameter<double>("cue_noise_m", 3.5);
        this->declare_parameter<double>("intercept_speed", 18.0);
        this->declare_parameter<double>("switch_hysteresis_s", 0.6);

        uav1_cue_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/uav1/swarm/cue", 10);
        uav2_cue_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/uav2/swarm/cue", 10);
        uav1_gt_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/uav1/swarm/assigned_gt", 10);
        uav2_gt_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/uav2/swarm/assigned_gt", 10);
        uav1_peer_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/uav1/swarm/peer_pose", 10);
        uav2_peer_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/uav2/swarm/peer_pose", 10);
        s1_neut_pub_ = this->create_publisher<std_msgs::msg::Bool>("/shahed_1/neutralized", 10);
        s2_neut_pub_ = this->create_publisher<std_msgs::msg::Bool>("/shahed_2/neutralized", 10);
        status_pub_ = this->create_publisher<std_msgs::msg::String>("/swarm/status", 10);

        uav1_odom_sub_ = this->create_subscription<px4_msgs::msg::VehicleOdometry>(
            "/uav1/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            [this](const px4_msgs::msg::VehicleOdometry::SharedPtr msg) {
                uav1_pos_ = Eigen::Vector3d(
                    msg->position[1] + this->get_parameter("uav1_spawn_x").as_double(),
                    msg->position[0] + this->get_parameter("uav1_spawn_y").as_double(),
                    -msg->position[2] + this->get_parameter("uav1_spawn_z").as_double());
                has_uav1_ = true;
            });
        uav2_odom_sub_ = this->create_subscription<px4_msgs::msg::VehicleOdometry>(
            "/uav2/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            [this](const px4_msgs::msg::VehicleOdometry::SharedPtr msg) {
                uav2_pos_ = Eigen::Vector3d(
                    msg->position[1] + this->get_parameter("uav2_spawn_x").as_double(),
                    msg->position[0] + this->get_parameter("uav2_spawn_y").as_double(),
                    -msg->position[2] + this->get_parameter("uav2_spawn_z").as_double());
                has_uav2_ = true;
            });

        uav1_state_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/uav1/guidance/state", 10,
            [this](const std_msgs::msg::String::SharedPtr msg) {
                if (msg->data == "SPLASH" && uav1_state_ != "SPLASH") {
                    mark_threat_splash(uav1_assigned_);
                }
                uav1_state_ = msg->data;
            });
        uav2_state_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/uav2/guidance/state", 10,
            [this](const std_msgs::msg::String::SharedPtr msg) {
                if (msg->data == "SPLASH" && uav2_state_ != "SPLASH") {
                    mark_threat_splash(uav2_assigned_);
                }
                uav2_state_ = msg->data;
            });

        s1_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/shahed_1/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                s1_pos_ = Eigen::Vector3d(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
                has_s1_ = true;
            });
        s2_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/shahed_2/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                s2_pos_ = Eigen::Vector3d(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
                has_s2_ = true;
            });

        start_time_ = this->now();
        last_log_time_ = this->now();
        timer_ = this->create_wall_timer(100ms, std::bind(&SwarmCoordinatorNode::tick, this));
        RCLCPP_INFO(this->get_logger(), "SwarmCoordinatorNode ready (2v2 cue + min-TTI allocator)");
    }

private:
    void mark_threat_splash(int threat_id)
    {
        if (threat_id == 1) {
            s1_alive_ = false;
        } else if (threat_id == 2) {
            s2_alive_ = false;
        }
    }

    geometry_msgs::msg::PoseStamped make_pose(const Eigen::Vector3d &p, const rclcpp::Time &stamp) const
    {
        geometry_msgs::msg::PoseStamped msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = "map";
        msg.pose.position.x = p.x();
        msg.pose.position.y = p.y();
        msg.pose.position.z = p.z();
        msg.pose.orientation.w = 1.0;
        return msg;
    }

    Eigen::Vector3d noisy_cue(const Eigen::Vector3d &gt, int threat_id, double t_sec) const
    {
        const double amp = this->get_parameter("cue_noise_m").as_double();
        const double ph = (threat_id == 1) ? 0.0 : 1.7;
        return gt + Eigen::Vector3d(
            amp * std::sin(0.35 * t_sec + ph),
            amp * std::cos(0.28 * t_sec + ph),
            0.35 * amp * std::sin(0.45 * t_sec + ph));
    }

    void tick()
    {
        const auto now = this->now();
        const double t_sec = (now - start_time_).seconds();

        if (has_uav1_ && has_uav2_) {
            uav1_peer_pub_->publish(make_pose(uav2_pos_, now));
            uav2_peer_pub_->publish(make_pose(uav1_pos_, now));
        }

        std::vector<pursuit_guidance::InterceptorState> uavs = {
            {1, uav1_pos_, uav1_state_ != "SPLASH", uav1_assigned_},
            {2, uav2_pos_, uav2_state_ != "SPLASH", uav2_assigned_},
        };
        std::vector<pursuit_guidance::ThreatTrack> threats;
        if (has_s1_) {
            threats.push_back({1, s1_pos_, Eigen::Vector3d::Zero(), s1_alive_});
        }
        if (has_s2_) {
            threats.push_back({2, s2_pos_, Eigen::Vector3d::Zero(), s2_alive_});
        }

        const bool both_engaged =
            (uav1_state_ == "INTERCEPT_3D" && uav2_state_ == "INTERCEPT_3D" &&
             uav1_assigned_ > 0 && uav2_assigned_ > 0 && s1_alive_ && s2_alive_);
        if (!threats.empty() && !both_engaged) {
            const double speed = this->get_parameter("intercept_speed").as_double();
            const double hyst = this->get_parameter("switch_hysteresis_s").as_double();
            const auto assign = pursuit_guidance::assign_interceptors_min_tti(uavs, threats, speed, hyst);
            uav1_assigned_ = assign[0];
            uav2_assigned_ = assign[1];
        }

        auto publish_for_uav = [&](int assigned_id,
                                   const rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr &cue_pub,
                                   const rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr &gt_pub) {
            if (assigned_id == 1 && has_s1_) {
                cue_pub->publish(make_pose(noisy_cue(s1_pos_, 1, t_sec), now));
                gt_pub->publish(make_pose(s1_pos_, now));
            } else if (assigned_id == 2 && has_s2_) {
                cue_pub->publish(make_pose(noisy_cue(s2_pos_, 2, t_sec), now));
                gt_pub->publish(make_pose(s2_pos_, now));
            }
        };
        publish_for_uav(uav1_assigned_, uav1_cue_pub_, uav1_gt_pub_);
        publish_for_uav(uav2_assigned_, uav2_cue_pub_, uav2_gt_pub_);

        const int splash_cnt = (!s1_alive_ ? 1 : 0) + (!s2_alive_ ? 1 : 0);
        std_msgs::msg::Bool n1, n2;
        n1.data = !s1_alive_;
        n2.data = !s2_alive_;
        s1_neut_pub_->publish(n1);
        s2_neut_pub_->publish(n2);
        const double sep_m = (has_uav1_ && has_uav2_) ? (uav1_pos_ - uav2_pos_).norm() : -1.0;

        char buf[128];
        std::snprintf(
            buf, sizeof(buf), "A1=%s A2=%s SEP=%.1fm SPLASH=%d/2",
            uav1_assigned_ > 0 ? (uav1_assigned_ == 1 ? "S1" : "S2") : "--",
            uav2_assigned_ > 0 ? (uav2_assigned_ == 1 ? "S1" : "S2") : "--",
            sep_m, splash_cnt);
        std_msgs::msg::String st;
        st.data = buf;
        status_pub_->publish(st);

        if ((now - last_log_time_).seconds() >= 1.5) {
            last_log_time_ = now;
            RCLCPP_INFO(this->get_logger(), "SWARM | %s | u1=%s u2=%s", buf, uav1_state_.c_str(), uav2_state_.c_str());
        }
    }

    bool has_uav1_ = false, has_uav2_ = false, has_s1_ = false, has_s2_ = false;
    bool s1_alive_ = true, s2_alive_ = true;
    int uav1_assigned_ = -1, uav2_assigned_ = -1;
    std::string uav1_state_ = "TAKEOFF";
    std::string uav2_state_ = "TAKEOFF";
    Eigen::Vector3d uav1_pos_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d uav2_pos_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d s1_pos_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d s2_pos_ = Eigen::Vector3d::Zero();

    rclcpp::Time start_time_;
    rclcpp::Time last_log_time_;
    rclcpp::TimerBase::SharedPtr timer_;

    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr uav1_cue_pub_, uav2_cue_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr uav1_gt_pub_, uav2_gt_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr uav1_peer_pub_, uav2_peer_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr s1_neut_pub_, s2_neut_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;

    rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr uav1_odom_sub_, uav2_odom_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr uav1_state_sub_, uav2_state_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr s1_sub_, s2_sub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<SwarmCoordinatorNode>());
    rclcpp::shutdown();
    return 0;
}
