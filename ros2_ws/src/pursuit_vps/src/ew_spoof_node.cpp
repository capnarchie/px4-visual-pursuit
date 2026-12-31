#include "pursuit_vps/gnss_integrity_monitor.hpp"

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <cstdio>

using namespace std::chrono_literals;

class EwSpoofNode : public rclcpp::Node
{
public:
    EwSpoofNode() : Node("ew_spoof_node")
    {
        this->declare_parameter<double>("drift_k", 2.5);
        this->declare_parameter<double>("cusum_thresh", 14.0);
        this->declare_parameter<double>("jump_thresh_m", 22.0);
        this->declare_parameter<double>("comms_timeout_s", 1.5);

        monitor_.set_params(
            this->get_parameter("drift_k").as_double(),
            this->get_parameter("cusum_thresh").as_double(),
            this->get_parameter("jump_thresh_m").as_double(),
            this->get_parameter("comms_timeout_s").as_double());

        status_pub_ = this->create_publisher<std_msgs::msg::String>("/ew/integrity_status", 10);
        spoof_pub_ = this->create_publisher<std_msgs::msg::Bool>("/ew/spoof_detected", 10);
        nav_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/ew/active_nav_pose", 10);

        gnss_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/gnss/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                gnss_pose_ = *msg;
                has_gnss_ = true;
                last_gnss_time_ = this->now();
            });
        vps_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/vps/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                vps_pose_ = *msg;
                has_vps_ = true;
                last_vps_time_ = this->now();
            });
        hb_sub_ = this->create_subscription<std_msgs::msg::Empty>(
            "/gcs/heartbeat", 10,
            [this](const std_msgs::msg::Empty::SharedPtr) {
                last_comms_time_ = this->now();
                has_comms_ = true;
            });

        start_time_ = this->now();
        last_gnss_time_ = start_time_;
        last_vps_time_ = start_time_;
        last_comms_time_ = start_time_;
        timer_ = this->create_wall_timer(50ms, std::bind(&EwSpoofNode::tick, this));
        RCLCPP_INFO(this->get_logger(), "EwSpoofNode ready (CUSUM GNSS Integrity Monitor)");
    }

private:
    void tick()
    {
        const auto now = this->now();
        const double t_s = (now - start_time_).seconds();
        const bool gnss_valid = has_gnss_ && ((now - last_gnss_time_).seconds() < 1.0);
        const bool vis_valid = has_vps_ && ((now - last_vps_time_).seconds() < 1.0);
        const double comms_age = has_comms_ ? (now - last_comms_time_).seconds() : 0.0;

        const auto st = monitor_.update(
            t_s,
            gnss_pose_.pose.position.x,
            gnss_pose_.pose.position.y,
            vps_pose_.pose.position.x,
            vps_pose_.pose.position.y,
            gnss_valid,
            vis_valid,
            comms_age);

        if (st.spoof_detected && !logged_spoof_) {
            logged_spoof_ = true;
            RCLCPP_WARN(
                this->get_logger(),
                "EW ALERT! GNSS SPOOF DETECTED at t=%.2fs (innov=%.2fm, cusum=%.2f) -> FAILOVER TO %s",
                st.time_to_detect_s, st.innovation_m, st.cusum_stat,
                pursuit_vps::nav_source_name(st.active_source));
        }

        std_msgs::msg::Bool sb;
        sb.data = st.spoof_detected;
        spoof_pub_->publish(sb);

        char buf[192];
        std::snprintf(
            buf, sizeof(buf),
            "src=%s innov=%.2f cusum=%.2f spoof=%d comms_cut=%d jump=%d t_det=%.2f",
            pursuit_vps::nav_source_name(st.active_source),
            st.innovation_m, st.cusum_stat,
            st.spoof_detected ? 1 : 0,
            st.comms_cut ? 1 : 0,
            st.jump_detected ? 1 : 0,
            st.time_to_detect_s);
        std_msgs::msg::String sm;
        sm.data = buf;
        status_pub_->publish(sm);

        if (st.active_source == pursuit_vps::NavSource::GNSS && gnss_valid) {
            nav_pub_->publish(gnss_pose_);
        } else if (vis_valid) {
            nav_pub_->publish(vps_pose_);
        }
    }

    pursuit_vps::GnssIntegrityMonitor monitor_;
    bool has_gnss_ = false, has_vps_ = false, has_comms_ = false, logged_spoof_ = false;
    geometry_msgs::msg::PoseStamped gnss_pose_, vps_pose_;
    rclcpp::Time start_time_, last_gnss_time_, last_vps_time_, last_comms_time_;

    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr spoof_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr nav_pub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr gnss_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr vps_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr hb_sub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<EwSpoofNode>());
    rclcpp::shutdown();
    return 0;
}
