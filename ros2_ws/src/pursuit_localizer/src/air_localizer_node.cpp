#include "pursuit_localizer/air_target_ekf.hpp"

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include <chrono>
#include <cmath>

using namespace std::chrono_literals;

class AirLocalizerNode : public rclcpp::Node
{
public:
    AirLocalizerNode() : Node("air_localizer_node")
    {
        this->declare_parameter<double>("camera_pitch_rad", -0.21);  // +12 deg UP
        this->declare_parameter<double>("cam_tx", 0.12);
        this->declare_parameter<double>("cam_ty", 0.0);
        this->declare_parameter<double>("cam_tz", 0.24);
        this->declare_parameter<double>("spawn_x", 0.0);
        this->declare_parameter<double>("spawn_y", 0.0);
        this->declare_parameter<double>("spawn_z", 0.05);
        this->declare_parameter<double>("target_span_m", 2.5);
        this->declare_parameter<double>("accel_noise_std", 2.2);
        this->declare_parameter<double>("camera_latency_s", 0.05);

        K_.fx = 245.5;
        K_.fy = 245.5;
        K_.cx = 320.0;
        K_.cy = 240.0;

        odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/cuav/target_odom", 10);

        cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            "/camera/camera_info", 10,
            [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
                if (msg->k[0] > 1.0 && msg->k[4] > 1.0) {
                    K_.fx = msg->k[0];
                    K_.fy = msg->k[4];
                    K_.cx = msg->k[2];
                    K_.cy = msg->k[5];
                }
            });

        drone_odom_sub_ = this->create_subscription<px4_msgs::msg::VehicleOdometry>(
            "/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            [this](const px4_msgs::msg::VehicleOdometry::SharedPtr msg) {
                const double spawn_x = this->get_parameter("spawn_x").as_double();
                const double spawn_y = this->get_parameter("spawn_y").as_double();
                const double spawn_z = this->get_parameter("spawn_z").as_double();
                const Eigen::Vector3d p_ned(msg->position[0], msg->position[1], msg->position[2]);
                const Eigen::Quaterniond q_ned_frd(msg->q[0], msg->q[1], msg->q[2], msg->q[3]);
                const auto pose_enu = pursuit_localizer::px4_ned_to_enu(
                    p_ned, q_ned_frd, Eigen::Vector3d(spawn_x, spawn_y, spawn_z));
                pose_buf_.push(this->now().seconds(), pose_enu);
                latest_pose_ = pose_enu;
                drone_alt_m_ = -msg->position[2];
                const double wx = msg->angular_velocity[0];
                const double wy = msg->angular_velocity[1];
                const double wz = msg->angular_velocity[2];
                const double rate = std::sqrt(wx * wx + wy * wy + wz * wz);
                if (std::isfinite(rate)) {
                    body_ang_rate_rad_s_ = rate;
                }
                has_drone_pose_ = true;
            });

        tgt_gt_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/aerial_target/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                gt_pos_ = Eigen::Vector3d(
                    msg->pose.position.x,
                    msg->pose.position.y,
                    msg->pose.position.z);
                has_gt_ = true;
            });

        det_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            "/tracker/target", 10,
            [this](const vision_msgs::msg::Detection2DArray::SharedPtr msg) {
                if (msg->detections.empty() || !has_drone_pose_ || drone_alt_m_ < 3.0) {
                    return;
                }
                const auto now = this->now();
                double lag_ms = 0.0;
                pursuit_localizer::DronePoseEnu drone_pose = latest_pose_;
                const double cam_latency = this->get_parameter("camera_latency_s").as_double();
                const double query_t = now.seconds() - cam_latency;
                pose_buf_.lookup(query_t, drone_pose, lag_ms);

                pursuit_localizer::CameraExtrinsics ext;
                ext.t_flu_cam = Eigen::Vector3d(
                    this->get_parameter("cam_tx").as_double(),
                    this->get_parameter("cam_ty").as_double(),
                    this->get_parameter("cam_tz").as_double());
                ext.pitch_rad = this->get_parameter("camera_pitch_rad").as_double();

                const double span_m = this->get_parameter("target_span_m").as_double();
                const auto &d = msg->detections[0];
                const double u = d.bbox.center.position.x;
                const double v = d.bbox.center.position.y;
                const double w = d.bbox.size_x;
                const double h = d.bbox.size_y;

                if (ekf_.update_monocular(u, v, w, h, K_, ext, drone_pose, span_m, body_ang_rate_rad_s_)) {
                    last_update_time_ = now;
                    update_count_++;
                }
            });

        last_predict_time_ = this->now();
        last_update_time_ = this->now();
        last_log_time_ = this->now();
        timer_ = this->create_wall_timer(50ms, std::bind(&AirLocalizerNode::tick, this));
        RCLCPP_INFO(this->get_logger(), "AirLocalizerNode ready (6-state 3D ENU EKF)");
    }

private:
    void tick()
    {
        const auto now = this->now();
        const double dt = std::clamp((now - last_predict_time_).seconds(), 0.0, 0.25);
        last_predict_time_ = now;

        if (!ekf_.initialized()) {
            return;
        }

        const bool coasting = (now - last_update_time_).seconds() > 0.2;
        const double accel_noise = this->get_parameter("accel_noise_std").as_double();
        ekf_.predict(dt, accel_noise, coasting);

        const Eigen::Vector3d p = ekf_.position();
        const Eigen::Vector3d v = ekf_.velocity();
        const Eigen::Matrix3d P = ekf_.pos_cov();

        nav_msgs::msg::Odometry odom;
        odom.header.stamp = now;
        odom.header.frame_id = "map";
        odom.child_frame_id = "aerial_target";
        odom.pose.pose.position.x = p.x();
        odom.pose.pose.position.y = p.y();
        odom.pose.pose.position.z = p.z();
        odom.pose.pose.orientation.w = 1.0;

        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                odom.pose.covariance[r * 6 + c] = P(r, c);
            }
        }
        odom.twist.twist.linear.x = v.x();
        odom.twist.twist.linear.y = v.y();
        odom.twist.twist.linear.z = v.z();
        odom_pub_->publish(odom);

        double err_3d = -1.0;
        if (has_gt_) {
            err_3d = (p - gt_pos_).norm();
            if (!coasting && update_count_ >= 5) {
                sq_err_sum_ += err_3d * err_3d;
                err_count_++;
            }
        }

        if ((now - last_log_time_).seconds() >= 1.5) {
            last_log_time_ = now;
            const double rmse_3d = (err_count_ > 0) ? std::sqrt(sq_err_sum_ / err_count_) : -1.0;
            RCLCPP_INFO(
                this->get_logger(),
                "AIR-EKF | est=(%.1f,%.1f,%.1f) | gt=(%.1f,%.1f,%.1f) | err3d=%.2fm | RMSE3d=%.2fm | std3d=%.2fm",
                p.x(), p.y(), p.z(),
                has_gt_ ? gt_pos_.x() : 0.0,
                has_gt_ ? gt_pos_.y() : 0.0,
                has_gt_ ? gt_pos_.z() : 0.0,
                err_3d, rmse_3d, ekf_.pos_std_3d());
        }
    }

    pursuit_localizer::CameraIntrinsics K_;
    pursuit_localizer::PoseBuffer pose_buf_;
    pursuit_localizer::DronePoseEnu latest_pose_;
    pursuit_localizer::AirTargetEKF ekf_;

    bool has_drone_pose_ = false;
    bool has_gt_ = false;
    double drone_alt_m_ = 0.0;
    double body_ang_rate_rad_s_ = 0.0;
    Eigen::Vector3d gt_pos_ = Eigen::Vector3d::Zero();
    double sq_err_sum_ = 0.0;
    uint64_t err_count_ = 0;
    uint64_t update_count_ = 0;

    rclcpp::Time last_predict_time_;
    rclcpp::Time last_update_time_;
    rclcpp::Time last_log_time_;

    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr drone_odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr tgt_gt_sub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr det_sub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<AirLocalizerNode>());
    rclcpp::shutdown();
    return 0;
}
