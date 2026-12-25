#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include "pursuit_localizer/target_localizer.hpp"

#include <chrono>
#include <cmath>
#include <deque>
#include <string>

using namespace std::chrono_literals;

class LocalizerNode : public rclcpp::Node
{
public:
    LocalizerNode() : Node("localizer_node")
    {
        this->declare_parameter<double>("target_z_height", 0.05);
        this->declare_parameter<double>("process_noise", 1.0);
        this->declare_parameter<double>("meas_noise_std", 0.8);
        this->declare_parameter<double>("spawn_z", 0.2);
        this->declare_parameter<double>("camera_pitch_rad", 0.42);

        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            "/localizer/target_pose", 10);
        odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>(
            "/localizer/target_odom", 10);
        markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
            "/localizer/markers", 10);

        cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            "/camera/camera_info", rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
            [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
                if (msg->k[0] > 0.0 && msg->k[4] > 0.0) {
                    intrinsics_.fx = msg->k[0];
                    intrinsics_.fy = msg->k[4];
                    intrinsics_.cx = msg->k[2];
                    intrinsics_.cy = msg->k[5];
                }
                if (has_odom_) {
                    const double cam_t =
                        static_cast<double>(msg->header.stamp.sec) +
                        static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
                    const double sample_offset = latest_odom_t_ - cam_t;
                    if (!has_clock_offset_ || std::abs(sample_offset - cam_to_odom_offset_) > 1.0) {
                        cam_to_odom_offset_ = sample_offset;
                        has_clock_offset_ = true;
                    } else {
                        cam_to_odom_offset_ = 0.05 * sample_offset + 0.95 * cam_to_odom_offset_;
                    }
                }
            });

        odom_sub_ = this->create_subscription<px4_msgs::msg::VehicleOdometry>(
            "/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            std::bind(&LocalizerNode::odom_callback, this, std::placeholders::_1));

        target_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            "/tracker/target", 10,
            std::bind(&LocalizerNode::target_callback, this, std::placeholders::_1));

        gt_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/target/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                gt_pos_ = Eigen::Vector3d(
                    msg->pose.position.x,
                    msg->pose.position.y,
                    msg->pose.position.z);
                has_gt_ = true;
            });

        last_predict_time_ = this->now();
        last_meas_time_ = this->now();
        last_log_time_ = this->now();

        timer_ = this->create_wall_timer(
            50ms, std::bind(&LocalizerNode::timer_callback, this));

        RCLCPP_INFO(this->get_logger(), "LocalizerNode ready (ENU ray-plane + 4-state EKF + TF2)");
    }

private:
    void odom_callback(const px4_msgs::msg::VehicleOdometry::SharedPtr msg)
    {
        const double spawn_z = this->get_parameter("spawn_z").as_double();
        const Eigen::Vector3d p_ned(msg->position[0], msg->position[1], msg->position[2]);
        // PX4 quaternion order is [w, x, y, z]
        const Eigen::Quaterniond q_ned_frd(msg->q[0], msg->q[1], msg->q[2], msg->q[3]);

        drone_enu_ = pursuit_localizer::px4_ned_to_enu(
            p_ned, q_ned_frd, Eigen::Vector3d(0.0, 0.0, spawn_z));
        const uint64_t ts_us = (msg->timestamp_sample > 0) ? msg->timestamp_sample : msg->timestamp;
        latest_odom_t_ = static_cast<double>(ts_us) * 1e-6;
        pose_buffer_.push(latest_odom_t_, drone_enu_);
        has_odom_ = true;

        broadcast_tf();
    }

    void target_callback(const vision_msgs::msg::Detection2DArray::SharedPtr msg)
    {
        if (!has_odom_ || msg->detections.empty()) {
            return;
        }

        const auto &det = msg->detections[0];
        const double u = det.bbox.center.position.x;
        const double v = det.bbox.center.position.y + 0.5 * det.bbox.size_y;
        const double plane_z = this->get_parameter("target_z_height").as_double();
        const double meas_std = this->get_parameter("meas_noise_std").as_double();

        pursuit_localizer::CameraExtrinsics ext;
        ext.pitch_rad = this->get_parameter("camera_pitch_rad").as_double();

        const double det_t =
            static_cast<double>(msg->header.stamp.sec) +
            static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
        const double query_t = has_clock_offset_ ? (det_t + cam_to_odom_offset_) : det_t;
        pursuit_localizer::DronePoseEnu synced_pose = drone_enu_;
        last_sync_ok_ = pose_buffer_.lookup(query_t, synced_pose, last_sync_lag_ms_);

        Eigen::Vector3d hit_enu;
        if (!pursuit_localizer::project_pixel_to_plane(
                u, v, intrinsics_, ext, synced_pose, plane_z,
                hit_enu, last_cam_pos_, last_ray_dir_)) {
            return;
        }

        last_hit_enu_ = hit_enu;
        has_ray_ = true;
        const double range_m = (hit_enu - last_cam_pos_).norm();

        // Reset EKF cleanly on track ID switch so velocity never explodes from target jumps
        if (det.id != last_track_id_) {
            if (range_m > 25.0) {
                return;
            }
            last_track_id_ = det.id;
            ekf_.init(hit_enu.x(), hit_enu.y());
            ekf_trail_.clear();
            err_hist_.clear();
            last_meas_time_ = this->now();
            return;
        }

        // Reject single-frame outlier ray jumps on the same track ID
        if (ekf_.initialized() && (hit_enu.head<2>() - ekf_.position()).norm() > 6.0) {
            return;
        }

        ekf_.update(hit_enu.x(), hit_enu.y(), range_m, meas_std);
        last_meas_time_ = this->now();
    }

    void timer_callback()
    {
        const rclcpp::Time now = this->now();
        double dt = (now - last_predict_time_).seconds();
        last_predict_time_ = now;
        if (dt <= 0.0 || dt > 0.5) {
            dt = 0.05;
        }

        if (!has_odom_ || !ekf_.initialized()) {
            return;
        }

        const double proc_noise = this->get_parameter("process_noise").as_double();
        const bool coasting = (now - last_meas_time_).seconds() > 0.15;
        ekf_.predict(dt, proc_noise, coasting);

        const Eigen::Vector2d est = ekf_.position();
        const Eigen::Vector2d vel = ekf_.velocity();
        const double plane_z = this->get_parameter("target_z_height").as_double();

        // Publish estimated target pose in map (ENU)
        geometry_msgs::msg::PoseStamped pose_msg;
        pose_msg.header.stamp = now;
        pose_msg.header.frame_id = "map";
        pose_msg.pose.position.x = est.x();
        pose_msg.pose.position.y = est.y();
        pose_msg.pose.position.z = plane_z;
        const double heading = std::atan2(vel.y(), vel.x());
        const Eigen::Quaterniond q_yaw(Eigen::AngleAxisd(heading, Eigen::Vector3d::UnitZ()));
        pose_msg.pose.orientation.x = q_yaw.x();
        pose_msg.pose.orientation.y = q_yaw.y();
        pose_msg.pose.orientation.z = q_yaw.z();
        pose_msg.pose.orientation.w = q_yaw.w();
        pose_pub_->publish(pose_msg);

        // Publish estimated target pose + velocity + pos covariance for PN guidance
        const Eigen::Matrix2d cov = ekf_.pos_cov();
        nav_msgs::msg::Odometry target_odom;
        target_odom.header = pose_msg.header;
        target_odom.child_frame_id = "target";
        target_odom.pose.pose = pose_msg.pose;
        target_odom.pose.covariance[0] = cov(0, 0);
        target_odom.pose.covariance[7] = cov(1, 1);
        target_odom.twist.twist.linear.x = vel.x();
        target_odom.twist.twist.linear.y = vel.y();
        target_odom.twist.twist.linear.z = 0.0;
        odom_pub_->publish(target_odom);

        const double range_m = (Eigen::Vector3d(est.x(), est.y(), plane_z) - drone_enu_.position).norm();
        double err_m = -1.0;
        if (has_gt_) {
            err_m = std::hypot(est.x() - gt_pos_.x(), est.y() - gt_pos_.y());
            err_hist_.push_back(err_m * err_m);
            if (err_hist_.size() > 100) {
                err_hist_.pop_front();
            }
            if ((now - last_log_time_).seconds() >= 2.0 && err_hist_.size() >= 10) {
                last_log_time_ = now;
                double sum_sq = 0.0;
                for (double e2 : err_hist_) {
                    sum_sq += e2;
                }
                const double rmse = std::sqrt(sum_sq / static_cast<double>(err_hist_.size()));
                RCLCPP_INFO(
                    this->get_logger(),
                    "EKF id=#%s | hit=(%.2f, %.2f) | est=(%.2f, %.2f) | gt=(%.2f, %.2f) | range=%.1fm | err=%.2fm | RMSE=%.2fm | sync=%s(%.0fms)%s",
                    last_track_id_.c_str(), last_hit_enu_.x(), last_hit_enu_.y(),
                    est.x(), est.y(), gt_pos_.x(), gt_pos_.y(), range_m, err_m, rmse,
                    last_sync_ok_ ? "OK" : "FALLBACK", last_sync_lag_ms_,
                    coasting ? " [COAST]" : "");
            }
        }

        publish_markers(now, est, plane_z, range_m, err_m);
    }

    void broadcast_tf()
    {
        const rclcpp::Time stamp = this->now();
        const double pitch = this->get_parameter("camera_pitch_rad").as_double();

        // 1. map -> base_link (ENU drone pose)
        geometry_msgs::msg::TransformStamped t_map_base;
        t_map_base.header.stamp = stamp;
        t_map_base.header.frame_id = "map";
        t_map_base.child_frame_id = "base_link";
        t_map_base.transform.translation.x = drone_enu_.position.x();
        t_map_base.transform.translation.y = drone_enu_.position.y();
        t_map_base.transform.translation.z = drone_enu_.position.z();
        const Eigen::Quaterniond q_base(drone_enu_.R_enu_flu);
        t_map_base.transform.rotation.x = q_base.x();
        t_map_base.transform.rotation.y = q_base.y();
        t_map_base.transform.rotation.z = q_base.z();
        t_map_base.transform.rotation.w = q_base.w();
        tf_broadcaster_->sendTransform(t_map_base);

        // 2. base_link -> camera_link
        geometry_msgs::msg::TransformStamped t_base_cam;
        t_base_cam.header.stamp = stamp;
        t_base_cam.header.frame_id = "base_link";
        t_base_cam.child_frame_id = "camera_link";
        t_base_cam.transform.translation.x = 0.12;
        t_base_cam.transform.translation.y = 0.03;
        t_base_cam.transform.translation.z = 0.242;
        const Eigen::Quaterniond q_cam(pursuit_localizer::R_flu_cam(pitch));
        t_base_cam.transform.rotation.x = q_cam.x();
        t_base_cam.transform.rotation.y = q_cam.y();
        t_base_cam.transform.rotation.z = q_cam.z();
        t_base_cam.transform.rotation.w = q_cam.w();
        tf_broadcaster_->sendTransform(t_base_cam);

        // 3. camera_link -> camera_optical_frame
        geometry_msgs::msg::TransformStamped t_cam_opt;
        t_cam_opt.header.stamp = stamp;
        t_cam_opt.header.frame_id = "camera_link";
        t_cam_opt.child_frame_id = "camera_optical_frame";
        const Eigen::Quaterniond q_opt(pursuit_localizer::R_cam_opt());
        t_cam_opt.transform.rotation.x = q_opt.x();
        t_cam_opt.transform.rotation.y = q_opt.y();
        t_cam_opt.transform.rotation.z = q_opt.z();
        t_cam_opt.transform.rotation.w = q_opt.w();
        tf_broadcaster_->sendTransform(t_cam_opt);
    }

    void publish_markers(
        const rclcpp::Time &stamp,
        const Eigen::Vector2d &est,
        double plane_z,
        double range_m,
        double err_m)
    {
        visualization_msgs::msg::MarkerArray arr;

        // 1. Blue bearing ray (camera -> plane hit)
        if (has_ray_) {
            visualization_msgs::msg::Marker ray;
            ray.header.stamp = stamp;
            ray.header.frame_id = "map";
            ray.ns = "bearing_ray";
            ray.id = 0;
            ray.type = visualization_msgs::msg::Marker::LINE_LIST;
            ray.action = visualization_msgs::msg::Marker::ADD;
            ray.scale.x = 0.06;
            ray.color.r = 0.15f;
            ray.color.g = 0.55f;
            ray.color.b = 1.0f;
            ray.color.a = 0.85f;
            geometry_msgs::msg::Point p0, p1;
            p0.x = last_cam_pos_.x();
            p0.y = last_cam_pos_.y();
            p0.z = last_cam_pos_.z();
            p1.x = last_hit_enu_.x();
            p1.y = last_hit_enu_.y();
            p1.z = last_hit_enu_.z();
            ray.points.push_back(p0);
            ray.points.push_back(p1);
            arr.markers.push_back(ray);
        }

        // 2. Cyan EKF estimate sphere
        visualization_msgs::msg::Marker est_marker;
        est_marker.header.stamp = stamp;
        est_marker.header.frame_id = "map";
        est_marker.ns = "ekf_estimate";
        est_marker.id = 1;
        est_marker.type = visualization_msgs::msg::Marker::SPHERE;
        est_marker.action = visualization_msgs::msg::Marker::ADD;
        est_marker.pose.position.x = est.x();
        est_marker.pose.position.y = est.y();
        est_marker.pose.position.z = plane_z;
        est_marker.pose.orientation.w = 1.0;
        est_marker.scale.x = 0.8;
        est_marker.scale.y = 0.8;
        est_marker.scale.z = 0.8;
        est_marker.color.r = 0.0f;
        est_marker.color.g = 0.95f;
        est_marker.color.b = 0.95f;
        est_marker.color.a = 0.9f;
        arr.markers.push_back(est_marker);

        // 3. 95% covariance ellipse (chi2 = 5.991 for 2 DoF)
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(ekf_.pos_cov());
        const Eigen::Vector2d evals = eig.eigenvalues().cwiseMax(1e-4);
        const Eigen::Matrix2d evecs = eig.eigenvectors();
        const double kScale95 = std::sqrt(5.991);
        const double yaw_cov = std::atan2(evecs(1, 0), evecs(0, 0));
        const Eigen::Quaterniond q_cov(Eigen::AngleAxisd(yaw_cov, Eigen::Vector3d::UnitZ()));

        visualization_msgs::msg::Marker cov_marker;
        cov_marker.header.stamp = stamp;
        cov_marker.header.frame_id = "map";
        cov_marker.ns = "ekf_covariance";
        cov_marker.id = 2;
        cov_marker.type = visualization_msgs::msg::Marker::CYLINDER;
        cov_marker.action = visualization_msgs::msg::Marker::ADD;
        cov_marker.pose.position.x = est.x();
        cov_marker.pose.position.y = est.y();
        cov_marker.pose.position.z = 0.05;
        cov_marker.pose.orientation.x = q_cov.x();
        cov_marker.pose.orientation.y = q_cov.y();
        cov_marker.pose.orientation.z = q_cov.z();
        cov_marker.pose.orientation.w = q_cov.w();
        cov_marker.scale.x = std::clamp(2.0 * kScale95 * std::sqrt(evals(0)), 0.3, 6.0);
        cov_marker.scale.y = std::clamp(2.0 * kScale95 * std::sqrt(evals(1)), 0.3, 6.0);
        cov_marker.scale.z = 0.05;
        cov_marker.color.r = 0.0f;
        cov_marker.color.g = 0.85f;
        cov_marker.color.b = 0.9f;
        cov_marker.color.a = 0.30f;
        arr.markers.push_back(cov_marker);

        // 4. Green ground-truth cube + label
        if (has_gt_) {
            visualization_msgs::msg::Marker gt_marker;
            gt_marker.header.stamp = stamp;
            gt_marker.header.frame_id = "map";
            gt_marker.ns = "ground_truth";
            gt_marker.id = 3;
            gt_marker.type = visualization_msgs::msg::Marker::CUBE;
            gt_marker.action = visualization_msgs::msg::Marker::ADD;
            gt_marker.pose.position.x = gt_pos_.x();
            gt_marker.pose.position.y = gt_pos_.y();
            gt_marker.pose.position.z = plane_z;
            gt_marker.pose.orientation.w = 1.0;
            gt_marker.scale.x = 1.2;
            gt_marker.scale.y = 1.2;
            gt_marker.scale.z = 1.2;
            gt_marker.color.r = 0.1f;
            gt_marker.color.g = 0.9f;
            gt_marker.color.b = 0.2f;
            gt_marker.color.a = 0.65f;
            arr.markers.push_back(gt_marker);

            visualization_msgs::msg::Marker gt_label;
            gt_label.header.stamp = stamp;
            gt_label.header.frame_id = "map";
            gt_label.ns = "gt_label";
            gt_label.id = 15;
            gt_label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
            gt_label.action = visualization_msgs::msg::Marker::ADD;
            gt_label.pose.position.x = gt_pos_.x();
            gt_label.pose.position.y = gt_pos_.y() - 1.1;
            gt_label.pose.position.z = plane_z + 1.0;
            gt_label.pose.orientation.w = 1.0;
            gt_label.scale.z = 0.55;
            gt_label.color.r = 0.2f;
            gt_label.color.g = 1.0f;
            gt_label.color.b = 0.3f;
            gt_label.color.a = 1.0f;
            gt_label.text = "GT";
            arr.markers.push_back(gt_label);
        }

        // 5. EKF floating label
        visualization_msgs::msg::Marker text;
        text.header.stamp = stamp;
        text.header.frame_id = "map";
        text.ns = "label";
        text.id = 4;
        text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text.action = visualization_msgs::msg::Marker::ADD;
        text.pose.position.x = est.x();
        text.pose.position.y = est.y() + 1.1;
        text.pose.position.z = plane_z + 1.4;
        text.pose.orientation.w = 1.0;
        text.scale.z = 0.6;
        text.color.r = 0.2f;
        text.color.g = 1.0f;
        text.color.b = 1.0f;
        text.color.a = 1.0f;
        char buf[128];
        if (err_m >= 0.0) {
            std::snprintf(buf, sizeof(buf), "EKF | R=%.1fm Err=%.2fm", range_m, err_m);
        } else {
            std::snprintf(buf, sizeof(buf), "EKF | R=%.1fm", range_m);
        }
        text.text = buf;
        arr.markers.push_back(text);

        // 6. White drone heading arrow + label
        const Eigen::Vector3d fwd = drone_enu_.R_enu_flu * Eigen::Vector3d::UnitX();
        const double drone_yaw = std::atan2(fwd.y(), fwd.x());
        const Eigen::Quaterniond q_drone(Eigen::AngleAxisd(drone_yaw, Eigen::Vector3d::UnitZ()));

        visualization_msgs::msg::Marker drone_arrow;
        drone_arrow.header.stamp = stamp;
        drone_arrow.header.frame_id = "map";
        drone_arrow.ns = "drone_marker";
        drone_arrow.id = 10;
        drone_arrow.type = visualization_msgs::msg::Marker::ARROW;
        drone_arrow.action = visualization_msgs::msg::Marker::ADD;
        drone_arrow.pose.position.x = drone_enu_.position.x();
        drone_arrow.pose.position.y = drone_enu_.position.y();
        drone_arrow.pose.position.z = drone_enu_.position.z();
        drone_arrow.pose.orientation.x = q_drone.x();
        drone_arrow.pose.orientation.y = q_drone.y();
        drone_arrow.pose.orientation.z = q_drone.z();
        drone_arrow.pose.orientation.w = q_drone.w();
        drone_arrow.scale.x = 1.6;
        drone_arrow.scale.y = 0.35;
        drone_arrow.scale.z = 0.35;
        drone_arrow.color.r = 1.0f;
        drone_arrow.color.g = 1.0f;
        drone_arrow.color.b = 1.0f;
        drone_arrow.color.a = 0.95f;
        arr.markers.push_back(drone_arrow);

        visualization_msgs::msg::Marker drone_label;
        drone_label.header.stamp = stamp;
        drone_label.header.frame_id = "map";
        drone_label.ns = "drone_label";
        drone_label.id = 11;
        drone_label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        drone_label.action = visualization_msgs::msg::Marker::ADD;
        drone_label.pose.position.x = drone_enu_.position.x();
        drone_label.pose.position.y = drone_enu_.position.y() - 1.1;
        drone_label.pose.position.z = drone_enu_.position.z() + 0.8;
        drone_label.pose.orientation.w = 1.0;
        drone_label.scale.z = 0.55;
        drone_label.color.r = 1.0f;
        drone_label.color.g = 1.0f;
        drone_label.color.b = 1.0f;
        drone_label.color.a = 1.0f;
        drone_label.text = "DRONE";
        arr.markers.push_back(drone_label);

        // 7. Rolling path trails (max 200 pts = 10 s at 20 Hz)
        auto push_trail = [](std::deque<geometry_msgs::msg::Point> &q, double x, double y, double z) {
            geometry_msgs::msg::Point p;
            p.x = x;
            p.y = y;
            p.z = z;
            q.push_back(p);
            if (q.size() > 200) {
                q.pop_front();
            }
        };
        push_trail(drone_trail_, drone_enu_.position.x(), drone_enu_.position.y(), 0.15);
        push_trail(ekf_trail_, est.x(), est.y(), 0.12);
        if (has_gt_) {
            push_trail(gt_trail_, gt_pos_.x(), gt_pos_.y(), 0.10);
        }

        auto make_trail = [&](const char *ns, int id, const std::deque<geometry_msgs::msg::Point> &pts,
                              float r, float g, float b, float a) {
            visualization_msgs::msg::Marker line;
            line.header.stamp = stamp;
            line.header.frame_id = "map";
            line.ns = ns;
            line.id = id;
            line.type = visualization_msgs::msg::Marker::LINE_STRIP;
            line.action = visualization_msgs::msg::Marker::ADD;
            line.scale.x = 0.12;
            line.color.r = r;
            line.color.g = g;
            line.color.b = b;
            line.color.a = a;
            line.points.assign(pts.begin(), pts.end());
            return line;
        };

        if (drone_trail_.size() >= 2) {
            arr.markers.push_back(make_trail("drone_trail", 12, drone_trail_, 1.0f, 1.0f, 1.0f, 0.7f));
        }
        if (ekf_trail_.size() >= 2) {
            arr.markers.push_back(make_trail("ekf_trail", 13, ekf_trail_, 0.0f, 0.95f, 0.95f, 0.85f));
        }
        if (gt_trail_.size() >= 2) {
            arr.markers.push_back(make_trail("gt_trail", 14, gt_trail_, 0.1f, 0.95f, 0.2f, 0.85f));
        }

        markers_pub_->publish(arr);
    }

    pursuit_localizer::CameraIntrinsics intrinsics_;
    pursuit_localizer::DronePoseEnu drone_enu_;
    pursuit_localizer::PoseBuffer pose_buffer_;
    pursuit_localizer::GroundTargetEKF ekf_;

    bool has_odom_ = false;
    bool has_ray_ = false;
    bool has_gt_ = false;
    bool has_clock_offset_ = false;
    bool last_sync_ok_ = false;
    double latest_odom_t_ = 0.0;
    double cam_to_odom_offset_ = 0.0;
    double last_sync_lag_ms_ = 0.0;
    std::string last_track_id_;
    Eigen::Vector3d last_cam_pos_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_ray_dir_ = Eigen::Vector3d::UnitX();
    Eigen::Vector3d last_hit_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d gt_pos_ = Eigen::Vector3d::Zero();

    rclcpp::Time last_predict_time_;
    rclcpp::Time last_meas_time_;
    rclcpp::Time last_log_time_;
    std::deque<double> err_hist_;
    std::deque<geometry_msgs::msg::Point> drone_trail_;
    std::deque<geometry_msgs::msg::Point> ekf_trail_;
    std::deque<geometry_msgs::msg::Point> gt_trail_;

    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr target_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr gt_sub_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<LocalizerNode>());
    rclcpp::shutdown();
    return 0;
}
