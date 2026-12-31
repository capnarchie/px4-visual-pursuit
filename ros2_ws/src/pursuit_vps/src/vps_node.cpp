#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <cv_bridge/cv_bridge.hpp>

#include "pursuit_vps/map_matcher.hpp"

#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace std::chrono_literals;
using px4_msgs::msg::VehicleOdometry;

class VpsNode : public rclcpp::Node
{
public:
    VpsNode() : Node("vps_node")
    {
        this->declare_parameter<std::string>(
            "ref_map_path", "/home/dev/Documents/antigravity/epic-salk/maps/kehra_paasiku_ref.jpg");
        this->declare_parameter<double>("map_center_e", -749.39);
        this->declare_parameter<double>("map_center_n", 712.44);
        this->declare_parameter<double>("m_per_px", 1.2);
        this->declare_parameter<double>("target_east", -1498.77);
        this->declare_parameter<double>("target_north", 1424.89);
        this->declare_parameter<std::string>("matcher_type", "ncc");
        this->declare_parameter<double>("min_sat_alt", 65.0);
        this->declare_parameter<double>("search_radius_m", 140.0);
        this->declare_parameter<double>("max_innovation_m", 80.0);
        this->declare_parameter<std::string>("route_csv_path", "");
        this->declare_parameter<bool>("start_in_optflow", false);
        this->declare_parameter<double>("gt_origin_e", 0.0);
        this->declare_parameter<double>("gt_origin_n", 0.0);
        has_sat_lock_ = this->get_parameter("start_in_optflow").as_bool();
        gt_origin_e_ = this->get_parameter("gt_origin_e").as_double();
        gt_origin_n_ = this->get_parameter("gt_origin_n").as_double();

        const std::string route_csv = this->get_parameter("route_csv_path").as_string();
        if (!route_csv.empty()) {
            std::ifstream in(route_csv);
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty()) {
                    continue;
                }
                std::stringstream ss(line);
                std::string se, sn;
                if (std::getline(ss, se, ',') && std::getline(ss, sn, ',')) {
                    try {
                        route_pts_.emplace_back(std::stod(se), std::stod(sn));
                    } catch (const std::exception &) {
                        continue;
                    }
                }
            }
        }

        const std::string ref_path = this->get_parameter("ref_map_path").as_string();
        ref_bgr_ = cv::imread(ref_path, cv::IMREAD_COLOR);
        if (ref_bgr_.empty()) {
            RCLCPP_FATAL(this->get_logger(), "Failed to load reference map: %s", ref_path.c_str());
            throw std::runtime_error("Missing reference map");
        }
        cv::cvtColor(ref_bgr_, ref_gray_, cv::COLOR_BGR2GRAY);

        geo_.map_center_e = this->get_parameter("map_center_e").as_double();
        geo_.map_center_n = this->get_parameter("map_center_n").as_double();
        geo_.m_per_px = this->get_parameter("m_per_px").as_double();
        geo_.width_px = ref_bgr_.cols;
        geo_.height_px = ref_bgr_.rows;
        geo_.width_m = geo_.width_px * geo_.m_per_px;
        geo_.height_m = geo_.height_px * geo_.m_per_px;

        target_e_ = this->get_parameter("target_east").as_double();
        target_n_ = this->get_parameter("target_north").as_double();

        cv::resize(ref_bgr_, overview_base_, cv::Size(640, 480), 0, 0, cv::INTER_AREA);

        ev_pub_ = this->create_publisher<VehicleOdometry>("/fmu/in/vehicle_visual_odometry", 10);
        pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/vps/pose", 10);
        status_pub_ = this->create_publisher<std_msgs::msg::String>("/vps/status", 10);
        debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/vps/debug_image", 10);
        metrics_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>("/vps/metrics", 10);

        cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
            "/down_camera/camera_info", rclcpp::QoS(5).reliable(),
            [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
                if (msg->k[0] > 0.0 && msg->k[4] > 0.0) {
                    fx_ = msg->k[0];
                    fy_ = msg->k[4];
                    cx_ = msg->k[2];
                    cy_ = msg->k[5];
                }
            });

        odom_sub_ = this->create_subscription<VehicleOdometry>(
            "/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            std::bind(&VpsNode::odom_callback, this, std::placeholders::_1));

        gt_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/drone/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                gt_e_ = msg->pose.position.x - gt_origin_e_;
                gt_n_ = msg->pose.position.y - gt_origin_n_;
                gt_alt_ = msg->pose.position.z;
                has_gt_ = true;
                if (gt_trail_.empty() ||
                    std::hypot(gt_e_ - gt_trail_.back().x, gt_n_ - gt_trail_.back().y) > 4.0) {
                    gt_trail_.emplace_back(gt_e_, gt_n_);
                    if (gt_trail_.size() > 600) {
                        gt_trail_.pop_front();
                    }
                }
            });

        down_img_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/down_camera/image_raw", rclcpp::SensorDataQoS(),
            std::bind(&VpsNode::image_callback, this, std::placeholders::_1));

        last_log_time_ = this->now();
        ev_timer_ = this->create_wall_timer(
            50ms, std::bind(&VpsNode::publish_ev_heartbeat, this));

        RCLCPP_INFO(this->get_logger(),
            "VpsNode ready | map=%dx%d (%.2f m/px) | matcher=%s | min_sat_alt=%.1fm | target=(%.1f, %.1f)",
            geo_.width_px, geo_.height_px, geo_.m_per_px,
            this->get_parameter("matcher_type").as_string().c_str(),
            this->get_parameter("min_sat_alt").as_double(),
            target_e_, target_n_);
    }

private:
    void odom_callback(const VehicleOdometry::SharedPtr msg)
    {
        last_odom_ts_us_ = msg->timestamp;
        ekf_e_ = msg->position[1];
        ekf_n_ = msg->position[0];
        if (std::isfinite(msg->velocity[0]) && std::isfinite(msg->velocity[1])) {
            ekf_ve_ = msg->velocity[1];
            ekf_vn_ = msg->velocity[0];
        }
        alt_m_ = std::max(0.0, static_cast<double>(-msg->position[2]));
        const Eigen::Quaterniond q_ned(msg->q[0], msg->q[1], msg->q[2], msg->q[3]);
        if (std::isfinite(q_ned.w()) && q_ned.norm() > 0.1) {
            R_enu_flu_ = pursuit_vps::px4_ned_to_enu_rot(q_ned);
        }
        has_odom_ = true;
    }

    void publish_ev_pose(double e, double n, float var_xy)
    {
        VehicleOdometry msg{};
        msg.timestamp = last_odom_ts_us_;
        msg.timestamp_sample = last_odom_ts_us_;
        msg.pose_frame = VehicleOdometry::POSE_FRAME_NED;
        // PX4 NED: [North, East, Down] — EKF2 requires all 3 floats finite even when EKF2_EV_CTRL=1 (horizontal only)
        msg.position[0] = static_cast<float>(n);
        msg.position[1] = static_cast<float>(e);
        msg.position[2] = static_cast<float>(-alt_m_);
        msg.q[0] = std::numeric_limits<float>::quiet_NaN();
        msg.velocity_frame = VehicleOdometry::VELOCITY_FRAME_UNKNOWN;
        msg.velocity[0] = std::numeric_limits<float>::quiet_NaN();
        msg.velocity[1] = std::numeric_limits<float>::quiet_NaN();
        msg.velocity[2] = std::numeric_limits<float>::quiet_NaN();
        msg.position_variance[0] = var_xy;
        msg.position_variance[1] = var_xy;
        msg.position_variance[2] = 1.0f;
        msg.orientation_variance[0] = std::numeric_limits<float>::quiet_NaN();
        msg.velocity_variance[0] = std::numeric_limits<float>::quiet_NaN();
        msg.quality = 100;
        ev_pub_->publish(msg);

        geometry_msgs::msg::PoseStamped pose_msg;
        pose_msg.header.stamp = this->now();
        pose_msg.header.frame_id = "map";
        pose_msg.pose.position.x = e;
        pose_msg.pose.position.y = n;
        pose_msg.pose.position.z = alt_m_;
        pose_msg.pose.orientation.w = 1.0;
        pose_pub_->publish(pose_msg);
    }

    void publish_ev_heartbeat()
    {
        if (!has_odom_) {
            return;
        }
        const double min_sat_alt = this->get_parameter("min_sat_alt").as_double();
        // Regime 1: Launchpad anchor before first climb to satellite altitude
        if (!has_sat_lock_ && alt_m_ < min_sat_alt) {
            mode_ = "ANCHOR";
            est_e_ = 0.0;
            est_n_ = 0.0;
            publish_ev_pose(0.0, 0.0, 0.25f);
        }
    }

    bool propagate_optical_flow(const cv::Mat &bgr, double max_step_m)
    {
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        const Eigen::Matrix3d R_flu_down =
            Eigen::AngleAxisd(M_PI * 0.5, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_enu_opt =
            R_enu_flu_ * R_flu_down * pursuit_vps::R_cam_opt();

        bool flow_ok = false;
        last_flow_pts0_.clear();
        last_flow_pts1_.clear();
        if (has_prev_flow_ && !prev_flow_gray_.empty() &&
            alt_m_ >= 2.0 && prev_alt_m_ >= 2.0 && fx_ > 0.0 && fy_ > 0.0) {
            std::vector<cv::Point2f> pts0, pts1;
            cv::goodFeaturesToTrack(prev_flow_gray_, pts0, 80, 0.025, 10);
            if (pts0.size() >= 6) {
                std::vector<uchar> status;
                std::vector<float> err;
                cv::calcOpticalFlowPyrLK(prev_flow_gray_, gray, pts0, pts1, status, err);
                std::vector<double> des, dns;
                des.reserve(status.size());
                dns.reserve(status.size());
                for (std::size_t i = 0; i < status.size(); ++i) {
                    if (!status[i]) {
                        continue;
                    }
                    last_flow_pts0_.push_back(pts0[i]);
                    last_flow_pts1_.push_back(pts1[i]);
                    const Eigen::Vector3d ray0_opt(
                        (pts0[i].x - cx_) / fx_, (pts0[i].y - cy_) / fy_, 1.0);
                    const Eigen::Vector3d ray1_opt(
                        (pts1[i].x - cx_) / fx_, (pts1[i].y - cy_) / fy_, 1.0);
                    const Eigen::Vector3d ray0_enu = prev_R_enu_opt_ * ray0_opt;
                    const Eigen::Vector3d ray1_enu = R_enu_opt * ray1_opt;
                    if (ray0_enu.z() >= -0.25 || ray1_enu.z() >= -0.25) {
                        continue;
                    }
                    const Eigen::Vector2d p0 = (-prev_alt_m_ / ray0_enu.z()) * ray0_enu.head<2>();
                    const Eigen::Vector2d p1 = (-alt_m_ / ray1_enu.z()) * ray1_enu.head<2>();
                    des.push_back(p0.x() - p1.x());
                    dns.push_back(p0.y() - p1.y());
                }
                if (des.size() >= 6) {
                    std::nth_element(des.begin(), des.begin() + des.size() / 2, des.end());
                    std::nth_element(dns.begin(), dns.begin() + dns.size() / 2, dns.end());
                    const double med_de = des[des.size() / 2];
                    const double med_dn = dns[dns.size() / 2];
                    if (std::hypot(med_de, med_dn) < max_step_m) {
                        est_e_ += med_de;
                        est_n_ += med_dn;
                        flow_ok = true;
                    }
                }
            }
        }
        prev_flow_gray_ = gray.clone();
        prev_R_enu_opt_ = R_enu_opt;
        prev_alt_m_ = alt_m_;
        has_prev_flow_ = true;
        return flow_ok;
    }

    void image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (!has_odom_) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();

        cv_bridge::CvImageConstPtr cv_ptr;
        try {
            cv_ptr = cv_bridge::toCvShare(msg, "bgr8");
        } catch (const cv_bridge::Exception &) {
            return;
        }
        const cv::Mat &bgr = cv_ptr->image;
        if (bgr.empty()) {
            return;
        }

        const double min_sat_alt = this->get_parameter("min_sat_alt").as_double();
        const double search_radius_m = this->get_parameter("search_radius_m").as_double();
        const double max_innov_m = this->get_parameter("max_innovation_m").as_double();
        const std::string matcher_type = this->get_parameter("matcher_type").as_string();

        // Sharp HD left panel always displays live downward camera
        cv::Mat left_vis;
        cv::resize(bgr, left_vis, cv::Size(640, 480));
        cv::Mat inset_patch;

        const auto now_sc = this->now();
        const double dt_pred = has_last_pred_ ? (now_sc - last_pred_time_).seconds() : 0.0;
        last_pred_time_ = now_sc;
        has_last_pred_ = true;

        if (alt_m_ >= min_sat_alt) {
            // Propagate prior using PX4 inertial velocity (immune to rotational optical-flow spikes)
            if (dt_pred > 0.0 && dt_pred < 1.0) {
                est_e_ += ekf_ve_ * dt_pred;
                est_n_ += ekf_vn_ * dt_pred;
            }
            has_prev_flow_ = false;
            prev_flow_gray_.release();

            const Eigen::Matrix3d R_rect =
                Eigen::AngleAxisd(yaw_bias_rad_, Eigen::Vector3d::UnitZ()).toRotationMatrix() * R_enu_flu_;
            auto rp = pursuit_vps::rectify_nadir_frame(
                bgr, fx_, fy_, cx_, cy_, R_rect, alt_m_, geo_.m_per_px, 150);

            if (rp.valid) {
                inset_patch = rp.patch_bgr;
                cv::Mat patch_gray;
                cv::cvtColor(rp.patch_bgr, patch_gray, cv::COLOR_BGR2GRAY);

                double prior_e = est_e_ + rp.offset_e;
                double prior_n = est_n_ + rp.offset_n;
                cv::Point2d prior_px = geo_.enu_to_map_px(prior_e, prior_n);
                const int radius_px = std::max(
                    25, static_cast<int>(std::round(search_radius_m / geo_.m_per_px)));

                pursuit_vps::MatchResult mr;
                if (matcher_type == "orb") {
                    mr = pursuit_vps::match_orb(ref_gray_, patch_gray, prior_px.x, prior_px.y, radius_px);
                } else {
                    mr = pursuit_vps::match_ncc(
                        ref_gray_, patch_gray, prior_px.x, prior_px.y, radius_px, 0.42, 3.2);
                }

                // Miss-only yaw-bias recovery sweep to absorb residual compass boot noise
                if (matcher_type != "orb" && !mr.ok) {
                    const double deltas[] = {-0.14, -0.07, 0.07, 0.14};
                    double best_corr = 0.0;
                    double best_yaw_bias = yaw_bias_rad_;
                    pursuit_vps::MatchResult best_mr;
                    pursuit_vps::RectifiedPatch best_rp;
                    for (double d : deltas) {
                        const double cand_bias = std::clamp(yaw_bias_rad_ + d, -0.40, 0.40);
                        const Eigen::Matrix3d R_cand =
                            Eigen::AngleAxisd(cand_bias, Eigen::Vector3d::UnitZ()).toRotationMatrix() * R_enu_flu_;
                        const auto cand_rp = pursuit_vps::rectify_nadir_frame(
                            bgr, fx_, fy_, cx_, cy_, R_cand, alt_m_, geo_.m_per_px, 150);
                        if (!cand_rp.valid) {
                            continue;
                        }
                        cv::Mat cand_gray;
                        cv::cvtColor(cand_rp.patch_bgr, cand_gray, cv::COLOR_BGR2GRAY);
                        const cv::Point2d cand_prior_px =
                            geo_.enu_to_map_px(est_e_ + cand_rp.offset_e, est_n_ + cand_rp.offset_n);
                        const auto cand_mr = pursuit_vps::match_ncc(
                            ref_gray_, cand_gray, cand_prior_px.x, cand_prior_px.y, radius_px, 0.48, 3.8);
                        if (!cand_mr.ok) {
                            continue;
                        }
                        const Eigen::Vector2d cand_enu =
                            geo_.map_px_to_enu(cand_mr.patch_center_mx, cand_mr.patch_center_my);
                        const double cand_innov = std::hypot(
                            (cand_enu.x() - cand_rp.offset_e) - est_e_,
                            (cand_enu.y() - cand_rp.offset_n) - est_n_);
                        if (cand_innov <= max_innov_m && cand_mr.corr > best_corr) {
                            best_corr = cand_mr.corr;
                            best_yaw_bias = cand_bias;
                            best_mr = cand_mr;
                            best_rp = cand_rp;
                        }
                    }
                    if (best_mr.ok) {
                        mr = best_mr;
                        rp = best_rp;
                        inset_patch = rp.patch_bgr;
                        yaw_bias_rad_ = best_yaw_bias;
                        RCLCPP_INFO_THROTTLE(
                            this->get_logger(), *this->get_clock(), 5000,
                            "VPS yaw-bias recovered: %.2f deg (corr=%.2f psr=%.1f)",
                            yaw_bias_rad_ * 180.0 / M_PI, mr.corr, mr.psr);
                    }
                }

                last_corr_ = mr.corr;
                last_psr_ = mr.psr;
                last_inliers_ = mr.inliers;
                if (!mr.corr_heatmap.empty()) {
                    last_heatmap_ = mr.corr_heatmap.clone();
                }

                if (mr.ok) {
                    const Eigen::Vector2d patch_enu =
                        geo_.map_px_to_enu(mr.patch_center_mx, mr.patch_center_my);
                    const double cand_e = patch_enu.x() - rp.offset_e;
                    const double cand_n = patch_enu.y() - rp.offset_n;
                    const double innov = std::hypot(cand_e - est_e_, cand_n - est_n_);

                    if (innov <= max_innov_m) {
                        est_e_ = cand_e;
                        est_n_ = cand_n;
                        has_sat_lock_ = true;
                        mode_ = (matcher_type == "orb") ? "SAT-ORB" : "SAT-NCC";
                        last_match_ok_ = true;
                        publish_ev_pose(est_e_, est_n_, 2.25f);
                    } else {
                        last_match_ok_ = false;
                        mode_ = "SAT-GATE";
                        publish_ev_pose(est_e_, est_n_, 6.0f);
                    }
                } else {
                    last_match_ok_ = false;
                    mode_ = "SAT-MISS";
                    publish_ev_pose(est_e_, est_n_, 6.0f);
                }
            } else {
                last_match_ok_ = false;
                mode_ = "SAT-SKIP";
                publish_ev_pose(est_e_, est_n_, 6.0f);
            }
        } else if (has_sat_lock_) {
            // Regime 3: 3D ground-plane derotated LK optical flow down to 2m (NO velocity feedback runaway)
            const double max_step = std::max(1.5, alt_m_ * 0.25);
            const bool flow_ok = propagate_optical_flow(bgr, max_step);
            if (flow_ok) {
                mode_ = "OPTFLOW";
                publish_ev_pose(est_e_, est_n_, 1.5f);
            } else if (alt_m_ >= 10.0) {
                if (dt_pred > 0.0 && dt_pred < 1.0) {
                    est_e_ += ekf_ve_ * dt_pred;
                    est_n_ += ekf_vn_ * dt_pred;
                }
                mode_ = "DR-IMU";
                publish_ev_pose(est_e_, est_n_, 4.0f);
            } else {
                // Below 10m without flow lock: publish anchor only on ground (<2m) so PX4 arms cleanly;
                // once airborne, do NOT publish a frozen EV pose that fights velocity commands.
                mode_ = "OPTFLOW-HOLD";
                if (alt_m_ < 2.0) {
                    publish_ev_pose(est_e_, est_n_, 1.5f);
                }
            }
        } else {
            // Regime 1: ANCHOR handles EV pose cleanly during initial vertical climb
            has_prev_flow_ = false;
            prev_flow_gray_.release();
        }

        const double lat_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        last_lat_ms_ = lat_ms;

        if (vps_trail_.empty() ||
            std::hypot(est_e_ - vps_trail_.back().x, est_n_ - vps_trail_.back().y) > 4.0) {
            vps_trail_.emplace_back(est_e_, est_n_);
            if (vps_trail_.size() > 600) {
                vps_trail_.pop_front();
            }
        }

        std_msgs::msg::String st;
        st.data = mode_;
        status_pub_->publish(st);

        const double err_m = has_gt_ ? std::hypot(est_e_ - gt_e_, est_n_ - gt_n_) : -1.0;

        std_msgs::msg::Float32MultiArray met;
        met.data = {
            static_cast<float>(err_m),
            static_cast<float>(last_corr_),
            static_cast<float>(last_psr_),
            static_cast<float>(lat_ms),
            static_cast<float>(alt_m_),
            static_cast<float>(yaw_bias_rad_ * 180.0 / M_PI),
        };
        metrics_pub_->publish(met);

        const auto now = this->now();
        if ((now - last_log_time_).seconds() >= 2.0) {
            last_log_time_ = now;
            if (has_gt_) {
                RCLCPP_INFO(this->get_logger(),
                    "VPS | mode=%s | alt=%.1fm | est=(%.1f, %.1f) | gt=(%.1f, %.1f) | err=%.2fm | corr=%.2f psr=%.1f | %.1fms",
                    mode_.c_str(), alt_m_, est_e_, est_n_, gt_e_, gt_n_, err_m, last_corr_, last_psr_, lat_ms);
            } else {
                RCLCPP_INFO(this->get_logger(),
                    "VPS | mode=%s | alt=%.1fm | est=(%.1f, %.1f) | corr=%.2f psr=%.1f | %.1fms",
                    mode_.c_str(), alt_m_, est_e_, est_n_, last_corr_, last_psr_, lat_ms);
            }
        }

        publish_debug(left_vis, inset_patch, err_m, lat_ms);
    }

    cv::Point enu_to_overview(double e, double n) const
    {
        const cv::Point2d mp = geo_.enu_to_map_px(e, n);
        const int ox = static_cast<int>(std::round(mp.x * 640.0 / geo_.width_px));
        const int oy = static_cast<int>(std::round(mp.y * 480.0 / geo_.height_px));
        return cv::Point(std::clamp(ox, 0, 639), std::clamp(oy, 0, 479));
    }

    void publish_debug(const cv::Mat &left_vis, const cv::Mat &inset_patch, double err_m, double lat_ms)
    {
        if (debug_pub_->get_subscription_count() == 0) {
            return;
        }
        cv::Mat left = left_vis.clone();

        // During low-altitude optical flow, draw live green LK motion vectors (scaled 4x)
        if (alt_m_ < this->get_parameter("min_sat_alt").as_double() && !last_flow_pts0_.empty()) {
            for (std::size_t i = 0; i < last_flow_pts0_.size(); i += 2) {
                const cv::Point2f p0 = last_flow_pts0_[i];
                const cv::Point2f p1 = last_flow_pts1_[i];
                const cv::Point2f tip = p0 + (p1 - p0) * 4.0f;
                cv::arrowedLine(left, p0, tip, cv::Scalar(80, 255, 110), 1, cv::LINE_AA, 0, 0.35);
            }
        }

        // Compact 110x110 North-Up rectified patch inset in bottom-right of left panel
        if (!inset_patch.empty()) {
            const int sz = 110;
            cv::Mat inset;
            cv::resize(inset_patch, inset, cv::Size(sz, sz), 0, 0, cv::INTER_LINEAR);
            const int ix = 640 - sz - 10;
            const int iy = 448 - sz - 10;
            inset.copyTo(left(cv::Rect(ix, iy, sz, sz)));
            cv::rectangle(left, cv::Point(ix - 1, iy - 1),
                cv::Point(ix + sz, iy + sz),
                last_match_ok_ ? cv::Scalar(80, 245, 110) : cv::Scalar(245, 235, 30), 2);
            cv::putText(left, "NORTH-UP", cv::Point(ix + 12, iy - 6),
                cv::FONT_HERSHEY_SIMPLEX, 0.40, cv::Scalar(230, 240, 250), 1, cv::LINE_AA);

            // Glowing NCC correlation peak heatmap in bottom-left of left panel
            if (!last_heatmap_.empty()) {
                cv::Mat hm;
                cv::resize(last_heatmap_, hm, cv::Size(sz, sz), 0, 0, cv::INTER_LINEAR);
                const int hx = 10;
                const int hy = 448 - sz - 10;
                hm.copyTo(left(cv::Rect(hx, hy, sz, sz)));
                cv::rectangle(left, cv::Point(hx - 1, hy - 1),
                    cv::Point(hx + sz, hy + sz), cv::Scalar(255, 165, 60), 2);
                cv::putText(left, "NCC PEAK", cv::Point(hx + 16, hy - 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.40, cv::Scalar(255, 220, 140), 1, cv::LINE_AA);
            }
        }

        cv::rectangle(left, cv::Point(0, 0), cv::Point(640, 34), cv::Scalar(16, 18, 22), -1);
        char top_hud[128];
        std::snprintf(top_hud, sizeof(top_hud),
            "GPS: DENIED | %s | ALT: %.1fm | %.1fms",
            mode_.c_str(), alt_m_, lat_ms);
        cv::putText(left, top_hud, cv::Point(10, 23),
            cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(80, 235, 255), 1, cv::LINE_AA);

        cv::rectangle(left, cv::Point(0, 448), cv::Point(640, 480), cv::Scalar(16, 18, 22), -1);
        char bot_hud[128];
        if (err_m >= 0.0) {
            std::snprintf(bot_hud, sizeof(bot_hud),
                "MATCH corr=%.2f psr=%.1f | VPS err=%.1fm | est=(%.0f,%.0f)",
                last_corr_, last_psr_, err_m, est_e_, est_n_);
        } else {
            std::snprintf(bot_hud, sizeof(bot_hud),
                "MATCH corr=%.2f psr=%.1f | est=(%.0f,%.0f)",
                last_corr_, last_psr_, est_e_, est_n_);
        }
        cv::putText(left, bot_hud, cv::Point(10, 470),
            cv::FONT_HERSHEY_SIMPLEX, 0.50,
            last_match_ok_ ? cv::Scalar(120, 245, 140) : cv::Scalar(180, 210, 245),
            1, cv::LINE_AA);

        // Right panel: Home -> Salumetsa satellite overview map
        cv::Mat right = overview_base_.clone();
        const cv::Point p_start = enu_to_overview(0.0, 0.0);
        const cv::Point p_tgt = enu_to_overview(target_e_, target_n_);
        if (route_pts_.size() >= 2) {
            std::vector<cv::Point> rpts;
            rpts.reserve(route_pts_.size());
            for (const auto &p : route_pts_) {
                rpts.push_back(enu_to_overview(p.x, p.y));
            }
            cv::polylines(right, rpts, false, cv::Scalar(255, 160, 40), 2, cv::LINE_AA);
        } else {
            cv::line(right, p_start, p_tgt, cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
        }
        cv::circle(right, p_start, 6, cv::Scalar(60, 210, 80), -1, cv::LINE_AA);
        cv::putText(right, "HOME", p_start + cv::Point(8, 5),
            cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(240, 255, 240), 1, cv::LINE_AA);
        cv::circle(right, p_tgt, 7, cv::Scalar(40, 130, 255), -1, cv::LINE_AA);
        cv::putText(right, "TARGET", p_tgt + cv::Point(9, -6),
            cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(120, 200, 255), 1, cv::LINE_AA);

        if (gt_trail_.size() >= 2) {
            std::vector<cv::Point> pts;
            pts.reserve(gt_trail_.size());
            for (const auto &p : gt_trail_) {
                pts.push_back(enu_to_overview(p.x, p.y));
            }
            cv::polylines(right, pts, false, cv::Scalar(60, 235, 80), 2, cv::LINE_AA);
        }
        if (vps_trail_.size() >= 2) {
            std::vector<cv::Point> pts;
            pts.reserve(vps_trail_.size());
            for (const auto &p : vps_trail_) {
                pts.push_back(enu_to_overview(p.x, p.y));
            }
            cv::polylines(right, pts, false, cv::Scalar(245, 235, 30), 2, cv::LINE_AA);
        }

        const cv::Point p_est = enu_to_overview(est_e_, est_n_);
        const int sr_px = std::max(8, static_cast<int>(
            std::round(this->get_parameter("search_radius_m").as_double() * 640.0 / geo_.width_m)));
        cv::rectangle(right,
            cv::Point(p_est.x - sr_px, p_est.y - sr_px),
            cv::Point(p_est.x + sr_px, p_est.y + sr_px),
            cv::Scalar(245, 235, 30), 1);
        cv::circle(right, p_est, 5, cv::Scalar(245, 235, 30), -1, cv::LINE_AA);
        if (has_gt_) {
            const cv::Point p_gt = enu_to_overview(gt_e_, gt_n_);
            cv::rectangle(right,
                cv::Point(p_gt.x - 4, p_gt.y - 4),
                cv::Point(p_gt.x + 4, p_gt.y + 4),
                cv::Scalar(60, 235, 80), -1);
        }

        cv::rectangle(right, cv::Point(0, 0), cv::Point(640, 34), cv::Scalar(16, 18, 22), -1);
        cv::putText(right, "KEHRA -> SALUMETSA ROAD ROUTE (NO GPS)",
            cv::Point(10, 23), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(230, 235, 240), 1, cv::LINE_AA);

        cv::rectangle(right, cv::Point(0, 448), cv::Point(640, 480), cv::Scalar(16, 18, 22), -1);
        cv::circle(right, cv::Point(20, 464), 5, cv::Scalar(245, 235, 30), -1, cv::LINE_AA);
        cv::putText(right, "VPS (NO GPS)", cv::Point(32, 469),
            cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(245, 235, 30), 1, cv::LINE_AA);
        cv::rectangle(right, cv::Point(165, 459), cv::Point(175, 469), cv::Scalar(60, 235, 80), -1);
        cv::putText(right, "TRUE POS (EVAL ONLY)", cv::Point(184, 469),
            cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(80, 235, 95), 1, cv::LINE_AA);

        cv::Mat combined;
        cv::hconcat(left, right, combined);
        auto out_msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", combined).toImageMsg();
        out_msg->header.stamp = this->now();
        debug_pub_->publish(*out_msg);
    }

    pursuit_vps::MapGeoConfig geo_;
    cv::Mat ref_bgr_, ref_gray_, overview_base_, prev_flow_gray_, last_heatmap_;
    std::vector<cv::Point2f> last_flow_pts0_, last_flow_pts1_;

    double fx_ = 365.4, fy_ = 365.4, cx_ = 320.0, cy_ = 240.0;  // HFOV 1.45 rad at 640 px
    double target_e_ = -1498.77, target_n_ = 1424.89;

    bool has_odom_ = false;
    bool has_gt_ = false;
    bool has_sat_lock_ = false;
    bool last_match_ok_ = false;
    uint64_t last_odom_ts_us_ = 0;

    double ekf_e_ = 0.0, ekf_n_ = 0.0, alt_m_ = 0.0;
    double ekf_ve_ = 0.0, ekf_vn_ = 0.0;
    bool has_last_pred_ = false;
    rclcpp::Time last_pred_time_;
    double est_e_ = 0.0, est_n_ = 0.0;
    double gt_origin_e_ = 0.0, gt_origin_n_ = 0.0;
    double gt_e_ = 0.0, gt_n_ = 0.0, gt_alt_ = 0.0;
    double last_corr_ = 0.0, last_psr_ = 0.0, last_lat_ms_ = 0.0;
    double yaw_bias_rad_ = 0.0;
    int last_inliers_ = 0;
    std::string mode_ = "ANCHOR";
    Eigen::Matrix3d R_enu_flu_ = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d prev_R_enu_opt_ = Eigen::Matrix3d::Identity();
    double prev_alt_m_ = 0.0;
    bool has_prev_flow_ = false;

    std::vector<cv::Point2d> route_pts_;
    std::deque<cv::Point2d> vps_trail_;
    std::deque<cv::Point2d> gt_trail_;
    rclcpp::Time last_log_time_;

    rclcpp::TimerBase::SharedPtr ev_timer_;
    rclcpp::Publisher<VehicleOdometry>::SharedPtr ev_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr metrics_pub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr gt_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr down_img_sub_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<VpsNode>());
    rclcpp::shutdown();
    return 0;
}
