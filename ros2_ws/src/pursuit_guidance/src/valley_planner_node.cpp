#include "pursuit_guidance/voxel_planner_3d.hpp"
#include "pursuit_vps/gnss_integrity_monitor.hpp"
#include "pursuit_vps/map_matcher.hpp"
#include "pursuit_vps/vps_nav_filter.hpp"

#include <rclcpp/rclcpp.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/string.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using px4_msgs::msg::OffboardControlMode;
using px4_msgs::msg::TrajectorySetpoint;
using px4_msgs::msg::VehicleCommand;
using px4_msgs::msg::VehicleOdometry;
using px4_msgs::msg::VehicleStatus;

enum class ValleyState { TAKEOFF, VALLEY_3D_PLAN, VILLAGE_ACQUIRE, TERMINAL_STRIKE, IMPACT };

static const char *valley_state_name(ValleyState s)
{
    switch (s) {
        case ValleyState::TAKEOFF:         return "TAKEOFF";
        case ValleyState::VALLEY_3D_PLAN:  return "VALLEY_3D_PLAN";
        case ValleyState::VILLAGE_ACQUIRE: return "VILLAGE_ACQUIRE";
        case ValleyState::TERMINAL_STRIKE: return "TERMINAL_STRIKE";
        case ValleyState::IMPACT:          return "IMPACT";
    }
    return "UNKNOWN";
}

struct IsoVoxel {
    double depth;
    int ix, iy, iz;
    double wx, wy, wz;
    float occ;
};

class ValleyPlannerNode : public rclcpp::Node
{
public:
    ValleyPlannerNode() : Node("valley_planner_node")
    {
        this->declare_parameter<std::string>("depth_source", "rgbd");
        this->declare_parameter<std::string>("midas_model_path", "models/midas_small.onnx");
        this->declare_parameter<std::string>("dem_path", "maps/baylands_dem.bin");
        this->declare_parameter<std::string>("sat_map_path", "maps/baylands_ortho_ref.jpg");
        this->declare_parameter<double>("map_center_e", 190.0);
        this->declare_parameter<double>("map_center_n", 40.0);
        this->declare_parameter<double>("map_width_m", 740.0);
        this->declare_parameter<double>("map_height_m", 520.0);
        this->declare_parameter<double>("cruise_speed", 12.0);
        this->declare_parameter<double>("cam_pitch_rad", 0.0);
        this->declare_parameter<bool>("use_gimbal", true);
        this->declare_parameter<double>("goal_x", -95.0);
        this->declare_parameter<double>("goal_y", 82.0);
        this->declare_parameter<double>("target_alt_m", 9.0);
        this->declare_parameter<double>("impact_dist_m", 4.5);
        this->declare_parameter<std::vector<double>>("waypoints_xy", std::vector<double>{});
        this->declare_parameter<bool>("ew_spoof_enable", true);
        this->declare_parameter<double>("ew_spoof_start_s", 18.0);
        this->declare_parameter<double>("ew_spoof_rate_mps", 2.8);
        this->declare_parameter<bool>("use_yolo", true);
        this->declare_parameter<double>("viz_rate_hz", 30.0);

        const std::string dem_path = this->get_parameter("dem_path").as_string();
        if (voxel_map_.dem().load_binary(dem_path)) {
            plan_map_snap_.dem().load_binary(dem_path);
            RCLCPP_INFO(this->get_logger(), "Loaded DEM grid: %s", dem_path.c_str());
        } else {
            RCLCPP_WARN(this->get_logger(), "DEM not found (%s), using analytical fallback", dem_path.c_str());
        }

        const std::string sat_path = this->get_parameter("sat_map_path").as_string();
        cv::Mat sat_bgr = cv::imread(sat_path, cv::IMREAD_COLOR);
        if (!sat_bgr.empty()) {
            cv::cvtColor(sat_bgr, sat_ref_gray_, cv::COLOR_BGR2GRAY);
            map_cfg_.map_center_e = this->get_parameter("map_center_e").as_double();
            map_cfg_.map_center_n = this->get_parameter("map_center_n").as_double();
            map_cfg_.width_m = this->get_parameter("map_width_m").as_double();
            map_cfg_.height_m = this->get_parameter("map_height_m").as_double();
            map_cfg_.width_px = sat_bgr.cols;
            map_cfg_.height_px = sat_bgr.rows;
            map_cfg_.m_per_px = map_cfg_.width_m / static_cast<double>(sat_bgr.cols);
            RCLCPP_INFO(this->get_logger(), "Loaded ortho ref map: %s (%dx%d, %.3f m/px)",
                        sat_path.c_str(), sat_bgr.cols, sat_bgr.rows, map_cfg_.m_per_px);
        }

        // Load multi-waypoint circuit (flat [x0, y0, x1, y1, ...])
        const auto wp_flat = this->get_parameter("waypoints_xy").as_double_array();
        for (std::size_t i = 0; i + 1 < wp_flat.size(); i += 2) {
            waypoints_.emplace_back(wp_flat[i], wp_flat[i + 1]);
        }
        if (waypoints_.empty()) {
            waypoints_.emplace_back(this->get_parameter("goal_x").as_double(),
                                    this->get_parameter("goal_y").as_double());
        } else {
            // Skip starting point if drone spawns right on top of it
            if (waypoints_.size() >= 2 && waypoints_[0].norm() < 5.0) {
                wp_idx_ = 1;
            }
        }
        ew_spoof_enable_ = this->get_parameter("ew_spoof_enable").as_bool();
        ew_spoof_start_s_ = this->get_parameter("ew_spoof_start_s").as_double();
        ew_spoof_rate_mps_ = this->get_parameter("ew_spoof_rate_mps").as_double();
        use_yolo_ = this->get_parameter("use_yolo").as_bool();

        depth_source_ = this->get_parameter("depth_source").as_string();
        cam_pitch_rad_ = this->get_parameter("cam_pitch_rad").as_double();
        use_gimbal_ = this->get_parameter("use_gimbal").as_bool();
        if (depth_source_ == "mono_openvino") {
            init_midas_openvino(this->get_parameter("midas_model_path").as_string());
        }

        ocm_pub_ = this->create_publisher<OffboardControlMode>("/fmu/in/offboard_control_mode", 10);
        sp_pub_ = this->create_publisher<TrajectorySetpoint>("/fmu/in/trajectory_setpoint", 10);
        cmd_pub_ = this->create_publisher<VehicleCommand>("/fmu/in/vehicle_command", 10);
        state_pub_ = this->create_publisher<std_msgs::msg::String>("/valley/state", 10);
        mission_pub_ = this->create_publisher<std_msgs::msg::String>("/mission/state", 10);
        metrics_pub_ = this->create_publisher<std_msgs::msg::String>("/valley/metrics", 10);
        target_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/target/cmd_vel", 10);
        gimbal_roll_pub_ = this->create_publisher<std_msgs::msg::Float64>("/gimbal/roll_cmd", 10);
        gimbal_pitch_pub_ = this->create_publisher<std_msgs::msg::Float64>("/gimbal/pitch_cmd", 10);
        debug_depth_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/valley/debug_depth", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
        debug_map_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/valley/debug_map", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
        debug_vps_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/valley/debug_vps", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
        debug_fpv_ar_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/valley/fpv_ar", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());

        ctrl_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        sensor_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        plan_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        viz_cb_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

        rclcpp::SubscriptionOptions ctrl_opt;
        ctrl_opt.callback_group = ctrl_cb_group_;
        rclcpp::SubscriptionOptions sensor_opt;
        sensor_opt.callback_group = sensor_cb_group_;
        rclcpp::SubscriptionOptions plan_opt;
        plan_opt.callback_group = plan_cb_group_;

        clock_sub_ = this->create_subscription<rosgraph_msgs::msg::Clock>(
            "/clock", rclcpp::SensorDataQoS(),
            [this](const rosgraph_msgs::msg::Clock::SharedPtr msg) {
                const double t = static_cast<double>(msg->clock.sec) + static_cast<double>(msg->clock.nanosec) * 1e-9;
                std::lock_guard<std::mutex> lk(state_mtx_);
                sim_time_s_ = t;
                has_sim_clock_ = true;
            }, ctrl_opt);

        status_sub_ = this->create_subscription<VehicleStatus>(
            "/fmu/out/vehicle_status", rclcpp::SensorDataQoS(),
            [this](const VehicleStatus::SharedPtr msg) {
                is_armed_ = (msg->arming_state == VehicleStatus::ARMING_STATE_ARMED);
                is_offboard_ = (msg->nav_state == VehicleStatus::NAVIGATION_STATE_OFFBOARD);
            }, ctrl_opt);

        odom_sub_ = this->create_subscription<VehicleOdometry>(
            "/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(),
            [this](const VehicleOdometry::SharedPtr msg) {
                const Eigen::Quaterniond q_ned_frd(msg->q[0], msg->q[1], msg->q[2], msg->q[3]);
                Eigen::Matrix3d R_enu_ned;
                R_enu_ned << 0, 1, 0,  1, 0, 0,  0, 0, -1;
                Eigen::Matrix3d R_frd_flu = Eigen::Vector3d(1, -1, -1).asDiagonal();
                const double sinp = 2.0 * (msg->q[0] * msg->q[2] - msg->q[3] * msg->q[1]);
                std::lock_guard<std::mutex> lk(state_mtx_);
                const Eigen::Vector3d new_enu(msg->position[1], msg->position[0], -msg->position[2]);
                const Eigen::Vector3d new_vel(msg->velocity[1], msg->velocity[0], -msg->velocity[2]);
                const double now_s = current_time_s();
                if (has_odom_) {
                    const double dt_o = (last_odom_sim_s_ >= 0.0) ? std::clamp(now_s - last_odom_sim_s_, 0.0, 1.0) : 0.02;
                    last_odom_sim_s_ = now_s;
                    if (ew_status_.spoof_detected && vps_nav_.initialized()) {
                        const Eigen::Vector2d dp = new_enu.head<2>() - drone_enu_.head<2>();
                        if (dp.norm() < 5.0) {
                            vps_nav_.predict_delta(dp.x(), dp.y(), dt_o, true);
                        }
                    }
                } else {
                    last_odom_sim_s_ = now_s;
                }
                drone_enu_ = new_enu;
                drone_vel_enu_ = new_vel;
                R_enu_flu_ = R_enu_ned * q_ned_frd.normalized().toRotationMatrix() * R_frd_flu;
                pitch_rad_ = (std::abs(sinp) >= 1.0) ? std::copysign(M_PI * 0.5, sinp) : std::asin(sinp);
                has_odom_ = true;
                if (use_gimbal_) {
                    double q_roll = 0.0, q_pitch = 0.0;
                    compute_gimbal_angles_from_R(R_enu_flu_, q_roll, q_pitch);
                    std_msgs::msg::Float64 rm, pm;
                    rm.data = q_roll;
                    pm.data = q_pitch;
                    gimbal_roll_pub_->publish(rm);
                    gimbal_pitch_pub_->publish(pm);
                }
            }, ctrl_opt);

        gt_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/drone/ground_truth/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                const Eigen::Vector3d np(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
                std::lock_guard<std::mutex> lk(state_mtx_);
                if (has_gt_ && state_ != ValleyState::TAKEOFF) {
                    const double ds = (np - gt_enu_).norm();
                    if (ds < 5.0) dist_flown_m_ += ds;
                }
                gt_enu_ = np;
                has_gt_ = true;
            }, ctrl_opt);

        rgb_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            std::bind(&ValleyPlannerNode::rgb_callback, this, std::placeholders::_1), sensor_opt);

        depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/depth_image", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            std::bind(&ValleyPlannerNode::depth_callback, this, std::placeholders::_1), sensor_opt);

        down_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/down_camera/image_raw", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            std::bind(&ValleyPlannerNode::down_callback, this, std::placeholders::_1), plan_opt);

        det_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            "/detector/detections", 10,
            std::bind(&ValleyPlannerNode::detections_callback, this, std::placeholders::_1), sensor_opt);

        target_pos_enu_ = Eigen::Vector3d(
            this->get_parameter("goal_x").as_double(),
            this->get_parameter("goal_y").as_double(),
            voxel_map_.ground_z(this->get_parameter("goal_x").as_double(), this->get_parameter("goal_y").as_double()));

        target_pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/target/pose", 10,
            [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
                const Eigen::Vector3d np(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
                std::lock_guard<std::mutex> lk(state_mtx_);
                const double t = current_time_s();
                if (has_target_pose_ && last_target_pose_t_ >= 0.0) {
                    const double dt = t - last_target_pose_t_;
                    if (dt > 0.02 && dt < 1.0) {
                        const Eigen::Vector3d rv = (np - target_pos_enu_) / dt;
                        target_vel_enu_ = 0.72 * target_vel_enu_ + 0.28 * rv;
                    }
                }
                target_pos_enu_ = np;
                last_target_pose_t_ = t;
                has_target_pose_ = true;
            }, ctrl_opt);

        const double viz_hz = std::clamp(this->get_parameter("viz_rate_hz").as_double(), 10.0, 60.0);
        const auto viz_period = std::chrono::milliseconds(static_cast<int>(std::round(1000.0 / viz_hz)));
        plan_timer_ = this->create_wall_timer(140ms, std::bind(&ValleyPlannerNode::plan_loop, this), plan_cb_group_);
        ctrl_timer_ = this->create_wall_timer(20ms, std::bind(&ValleyPlannerNode::control_loop, this), ctrl_cb_group_);
        viz_timer_ = this->create_wall_timer(viz_period, std::bind(&ValleyPlannerNode::viz_loop, this), viz_cb_group_);

        if (depth_source_ == "mono_openvino" && midas_ready_) {
            mono_worker_ = std::thread(&ValleyPlannerNode::mono_depth_worker_loop, this);
        }

        RCLCPP_INFO(this->get_logger(), "ValleyPlannerNode v9.4 ready (depth_source=%s, wps=%zu, ew_spoof=%d, viz=%.0fHz)",
                    depth_source_.c_str(), waypoints_.size(), ew_spoof_enable_ ? 1 : 0, viz_hz);
    }

    ~ValleyPlannerNode() override
    {
        stop_mono_worker_ = true;
        mono_cv_.notify_all();
        if (mono_worker_.joinable()) {
            mono_worker_.join();
        }
    }

private:
    static void compute_gimbal_angles_from_R(const Eigen::Matrix3d &R_enu_flu, double &q_roll, double &q_pitch)
    {
        // Inverse of Z-Y-X Euler decomposition: R_enu_flu * Rx(-phi) * Ry(-theta) = Rz(yaw) (100% level horizon)
        const double theta_y = std::asin(std::clamp(-R_enu_flu(2, 0), -1.0, 1.0));
        const double phi_x = std::atan2(R_enu_flu(2, 1), R_enu_flu(2, 2));
        q_roll = std::clamp(-phi_x, -1.1, 1.1);
        q_pitch = std::clamp(-theta_y, -1.1, 0.85);
    }

    Eigen::Matrix3d camera_R_enu_flu(const Eigen::Matrix3d &R_enu_flu) const
    {
        if (use_gimbal_) {
            double q_roll = 0.0, q_pitch = 0.0;
            compute_gimbal_angles_from_R(R_enu_flu, q_roll, q_pitch);
            return R_enu_flu *
                   Eigen::AngleAxisd(q_roll, Eigen::Vector3d::UnitX()).toRotationMatrix() *
                   Eigen::AngleAxisd(q_pitch, Eigen::Vector3d::UnitY()).toRotationMatrix();
        }
        return R_enu_flu * Eigen::AngleAxisd(cam_pitch_rad_, Eigen::Vector3d::UnitY()).toRotationMatrix();
    }

    void init_midas_openvino(const std::string &model_path)
    {
        try {
            ov_model_ = ov_core_.read_model(model_path);
            ov_compiled_ = ov_core_.compile_model(
                ov_model_, "CPU",
                ov::inference_num_threads(1),
                ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
            ov_req_ = ov_compiled_.create_infer_request();
            const auto ishape = ov_req_.get_input_tensor().get_shape();
            if (ishape.size() == 4) {
                mono_in_h_ = static_cast<int>(ishape[2]);
                mono_in_w_ = static_cast<int>(ishape[3]);
            }
            ov_req_.infer();  // warm up JIT before PX4 arms
            mono_raw_rgb01_ = (model_path.find("fastdepth") != std::string::npos ||
                               model_path.find("fast_depth") != std::string::npos);
            mono_is_metric_student_ = (model_path.find("fastdepth_baylands") != std::string::npos);
            mono_invert_output_ = mono_raw_rgb01_ && !mono_is_metric_student_;
            midas_ready_ = true;
            RCLCPP_INFO(this->get_logger(), "OpenVINO mono depth loaded & warmed (%dx%d, rgb01=%d, metric_student=%d, inv_out=%d): %s",
                        mono_in_w_, mono_in_h_, mono_raw_rgb01_ ? 1 : 0, mono_is_metric_student_ ? 1 : 0, mono_invert_output_ ? 1 : 0, model_path.c_str());
        } catch (const std::exception &e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load MiDaS (%s): %s — falling back to rgbd", model_path.c_str(), e.what());
            depth_source_ = "rgbd";
        }
    }

    // Simulates MicoAir MTF-01 1D ToF rangefinder (0.1-12 m, +-3 cm ripple) with baro fallback > 12 m
    static double simulate_mtf01_agl(double true_agl, double t_s)
    {
        if (true_agl <= 12.0) {
            const double ripple = 0.03 * std::sin(t_s * 7.3) * std::cos(t_s * 3.1);
            return std::clamp(true_agl + ripple, 0.1, 12.0);
        }
        const double baro_drift = 0.12 * std::sin(t_s * 0.4);
        return std::max(12.0, true_agl + baro_drift);
    }

    double current_time_s() const
    {
        return has_sim_clock_ ? sim_time_s_ : this->now().seconds();
    }

    void transition_to(ValleyState next, const char *reason)
    {
        if (next != state_) {
            RCLCPP_INFO(this->get_logger(), "FSM %s -> %s (%s)", valley_state_name(state_), valley_state_name(next), reason);
            if (next == ValleyState::VALLEY_3D_PLAN && transit_start_s_ < 0.0) {
                transit_start_s_ = current_time_s();
            }
            state_ = next;
        }
    }

    void publish_cmd(uint16_t command, float p1 = 0.0f, float p2 = 0.0f)
    {
        VehicleCommand msg{};
        msg.param1 = p1; msg.param2 = p2;
        msg.command = command;
        msg.target_system = 1; msg.target_component = 1;
        msg.source_system = 1; msg.source_component = 1;
        msg.from_external = true;
        msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        cmd_pub_->publish(msg);
    }

    void publish_depth_viz(const cv::Mat &depth_m, const std_msgs::msg::Header &hdr)
    {
        cv::Mat norm, u8, col;
        cv::Mat clamped = depth_m.clone();
        cv::patchNaNs(clamped, 30.0);
        cv::min(clamped, 28.0, clamped);
        cv::max(clamped, 0.8, clamped);
        clamped.convertTo(norm, CV_32F, -255.0 / 27.2, 255.0 * 28.0 / 27.2);
        norm.convertTo(u8, CV_8U);
        cv::applyColorMap(u8, col, cv::COLORMAP_TURBO);
        cv_bridge::CvImage out;
        out.header = hdr;
        out.encoding = "bgr8";
        out.image = col;
        debug_depth_pub_->publish(*out.toImageMsg());
    }

    void detections_callback(const vision_msgs::msg::Detection2DArray::SharedPtr msg)
    {
        if (!use_yolo_) return;
        if (state_ != ValleyState::VILLAGE_ACQUIRE && state_ != ValleyState::TERMINAL_STRIKE) {
            return;
        }
        double best_score = 0.0;
        bool found = false;
        double bx1 = 0, by1 = 0, bx2 = 0, by2 = 0, bconf = 0, bcx = 0.0, bcy = 0.0, bfrac = 0.0;
        const int img_w = last_rgb_.empty() ? 480 : last_rgb_.cols;
        const int img_h = last_rgb_.empty() ? 360 : last_rgb_.rows;

        for (const auto &det : msg->detections) {
            if (det.results.empty()) continue;
            const auto &hyp = det.results[0].hypothesis;
            const float conf = hyp.score;
            const std::string &cid = hyp.class_id;
            // Accept COCO vehicle IDs (car=2, bus=5, truck=7) or string names
            const bool is_veh = (cid == "2" || cid == "5" || cid == "7" || cid == "car" || cid == "truck" || cid == "bus");
            if (!is_veh || conf < 0.28f) continue;

            const double w = det.bbox.size_x;
            const double h = det.bbox.size_y;
            const double cx = det.bbox.center.position.x;
            const double cy = det.bbox.center.position.y;
            const int x1 = std::clamp(static_cast<int>(cx - w * 0.5), 0, img_w - 1);
            const int y1 = std::clamp(static_cast<int>(cy - h * 0.5), 0, img_h - 1);
            const int x2 = std::clamp(static_cast<int>(cx + w * 0.5), 0, img_w - 1);
            const int y2 = std::clamp(static_cast<int>(cy + h * 0.5), 0, img_h - 1);

            double red_ratio = 0.0;
            if (!last_rgb_.empty() && x2 > x1 + 4 && y2 > y1 + 4) {
                cv::Mat crop = last_rgb_(cv::Rect(x1, y1, x2 - x1, y2 - y1));
                cv::Mat hsv, m1, m2;
                cv::cvtColor(crop, hsv, cv::COLOR_BGR2HSV);
                cv::inRange(hsv, cv::Scalar(0, 100, 55), cv::Scalar(12, 255, 255), m1);
                cv::inRange(hsv, cv::Scalar(166, 100, 55), cv::Scalar(180, 255, 255), m2);
                red_ratio = static_cast<double>(cv::countNonZero(m1 | m2)) / std::max(1, crop.rows * crop.cols);
            }
            const double score = static_cast<double>(conf) * (1.0 + 3.5 * red_ratio);
            if (score > best_score) {
                best_score = score;
                found = true;
                bx1 = x1; by1 = y1; bx2 = x2; by2 = y2;
                bconf = conf;
                bcx = (cx - img_w * 0.5) / std::max(1.0, img_w * 0.5);
                bcy = (cy - img_h * 0.5) / std::max(1.0, img_h * 0.5);
                bfrac = h / std::max(1.0, static_cast<double>(img_h));
            }
        }
        if (found) {
            yolo_locked_ = true;
            yolo_hits_++;
            yolo_conf_ = bconf;
            yolo_cx_norm_ = bcx;
            yolo_cy_norm_ = bcy;
            yolo_bbox_frac_ = bfrac;
            yolo_box_ = {bx1, by1, bx2, by2};
            last_yolo_time_ = this->now();
        }
    }

    void rgb_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        cv::Mat bgr;
        try {
            bgr = cv_bridge::toCvCopy(msg, "bgr8")->image;
        } catch (const std::exception &) {
            return;
        }
        if (bgr.empty()) return;
        last_rgb_ = bgr;
        Eigen::Vector3d raw_p_now, v0_now, v_des_now;
        Eigen::Matrix3d R_flu_now;
        std::string intent_now;
        std::vector<Eigen::Vector3d> path_copy_ar;
        bool draw_rails = false;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            raw_p_now = has_gt_ ? gt_enu_ : drone_enu_;
            R_flu_now = R_enu_flu_;
            rgb_raw_p_ = raw_p_now;
            rgb_R_flu_ = R_flu_now;
            has_rgb_pose_ = true;
            v0_now = (drone_vel_enu_.norm() > 0.5) ? drone_vel_enu_ : v_cmd_enu_;
            v_des_now = v_des_smooth_;
            intent_now = intent_;
            draw_rails = has_v_des_smooth_ && (state_ == ValleyState::VALLEY_3D_PLAN || state_ == ValleyState::VILLAGE_ACQUIRE) && v0_now.norm() > 1.5;
            if (draw_rails) path_copy_ar = path_;
        }
        // 0 ms frame-synced curved A* + kinematic AR rails rendered directly onto incoming RGB frame
        if (debug_fpv_ar_pub_->get_subscription_count() > 0) {
            cv::Mat fpv_out = draw_rails
                ? render_kinematic_rails_fpv(bgr, raw_p_now + R_flu_now * Eigen::Vector3d(0.14, 0.0, 0.20),
                                             R_flu_now, v0_now, v_des_now, intent_now, path_copy_ar)
                : bgr;
            cv_bridge::CvImage out_msg;
            out_msg.header = msg->header;
            out_msg.encoding = "bgr8";
            out_msg.image = fpv_out;
            debug_fpv_ar_pub_->publish(*out_msg.toImageMsg());
        }

        // Lightweight HSV red fallback (only during acquire/strike to keep cruise RGB at 60 Hz)
        if (state_ == ValleyState::VILLAGE_ACQUIRE || state_ == ValleyState::TERMINAL_STRIKE) {
            cv::Mat hsv, m1, m2, mask;
            cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
            cv::inRange(hsv, cv::Scalar(0, 115, 70), cv::Scalar(10, 255, 255), m1);
            cv::inRange(hsv, cv::Scalar(168, 115, 70), cv::Scalar(180, 255, 255), m2);
            mask = m1 | m2;
            std::vector<std::vector<cv::Point>> cnts;
            cv::findContours(mask, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            red_found_ = false;
            double best_area = 40.0;
            for (const auto &c : cnts) {
                const double a = cv::contourArea(c);
                if (a > best_area) {
                    best_area = a;
                    const cv::Rect r = cv::boundingRect(c);
                    red_cx_norm_ = ((r.x + r.width * 0.5) - bgr.cols * 0.5) / std::max(1.0, bgr.cols * 0.5);
                    red_found_ = true;
                }
            }
            if (red_found_) {
                red_hits_++;
            }
        }

        // Non-blocking 1-slot handoff to background FastDepth worker with shutter-synced pose
        if (depth_source_ == "mono_openvino" && midas_ready_ && has_odom_ &&
            state_ != ValleyState::TAKEOFF && state_ != ValleyState::IMPACT) {
            Eigen::Vector3d p_shut;
            Eigen::Matrix3d R_shut;
            double pitch_shut = 0.0;
            {
                std::lock_guard<std::mutex> lk(state_mtx_);
                const Eigen::Vector3d raw_p = has_gt_ ? gt_enu_ : drone_enu_;
                p_shut = (ew_status_.spoof_detected && vps_nav_.initialized())
                    ? Eigen::Vector3d(vps_nav_.x(), vps_nav_.y(), raw_p.z()) : raw_p;
                R_shut = R_enu_flu_;
                pitch_shut = pitch_rad_;
            }
            std::lock_guard<std::mutex> mk(mono_mtx_);
            mono_pending_bgr_ = bgr;
            mono_pending_hdr_ = msg->header;
            mono_pending_p_ = p_shut;
            mono_pending_R_ = R_shut;
            mono_pending_pitch_ = pitch_shut;
            mono_has_pending_ = true;
            mono_cv_.notify_one();
        }
    }

    void mono_depth_worker_loop()
    {
        while (!stop_mono_worker_) {
            cv::Mat bgr;
            std_msgs::msg::Header hdr;
            Eigen::Vector3d p;
            Eigen::Matrix3d R_enu_flu;
            double pitch = 0.0;
            {
                std::unique_lock<std::mutex> mk(mono_mtx_);
                mono_cv_.wait(mk, [this]() { return mono_has_pending_ || stop_mono_worker_; });
                if (stop_mono_worker_) break;
                bgr = std::move(mono_pending_bgr_);
                hdr = mono_pending_hdr_;
                p = mono_pending_p_;
                R_enu_flu = mono_pending_R_;
                pitch = mono_pending_pitch_;
                mono_has_pending_ = false;
            }
            if (bgr.empty() || !has_odom_ ||
                state_ == ValleyState::TAKEOFF || state_ == ValleyState::IMPACT) {
                continue;
            }
            double now_s = 0.0;
            {
                std::lock_guard<std::mutex> lk(state_mtx_);
                now_s = current_time_s();
            }
            const double min_dt = mono_raw_rgb01_ ? 0.05 : 0.15;
            if ((now_s - last_mono_sim_s_) < min_dt) continue;
            last_mono_sim_s_ = now_s;

            const auto t0 = std::chrono::steady_clock::now();
            cv::Mat rgb, resized, flt;
            cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
            cv::resize(rgb, resized, cv::Size(mono_in_w_, mono_in_h_));
            resized.convertTo(flt, CV_32FC3, 1.0 / 255.0);

            ov::Tensor inp = ov_req_.get_input_tensor();
            float *dst = inp.data<float>();
            const float mean[3] = {0.485f, 0.456f, 0.406f};
            const float stdv[3] = {0.229f, 0.224f, 0.225f};
            const int plane = mono_in_h_ * mono_in_w_;
            for (int y = 0; y < mono_in_h_; ++y) {
                const cv::Vec3f *row = flt.ptr<cv::Vec3f>(y);
                for (int x = 0; x < mono_in_w_; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        dst[c * plane + y * mono_in_w_ + x] =
                            mono_raw_rgb01_ ? row[x][c] : ((row[x][c] - mean[c]) / stdv[c]);
                    }
                }
            }
            ov_req_.infer();
            const ov::Tensor out_t = ov_req_.get_output_tensor();
            const auto oshape = out_t.get_shape();
            const int out_h = (oshape.size() >= 2) ? static_cast<int>(oshape[oshape.size() - 2]) : mono_in_h_;
            const int out_w = (oshape.size() >= 2) ? static_cast<int>(oshape[oshape.size() - 1]) : mono_in_w_;
            const float *src = out_t.data<float>();
            cv::Mat inv_small(out_h, out_w, CV_32FC1);
            if (mono_invert_output_) {
                cv::Mat raw_d(out_h, out_w, CV_32FC1, const_cast<float *>(src));
                cv::divide(1.0, cv::max(raw_d, 0.25f), inv_small);
            } else {
                inv_small = cv::Mat(out_h, out_w, CV_32FC1, const_cast<float *>(src));
            }
            cv::Mat inv_resized;
            cv::resize(inv_small, inv_resized, cv::Size(320, 240));

            // Horizon-locked 2-axis gimbal keeps optical pitch ~0.0 rad (cleanest FastDepth & unprojection geometry)
            const Eigen::Matrix3d R_cam_enu = camera_R_enu_flu(R_enu_flu);
            const double cam_optical_pitch = use_gimbal_ ? 0.0 : (pitch - cam_pitch_rad_);
            const double true_agl = std::max(0.8, p.z() - voxel_map_.ground_z(p.x(), p.y()));
            const double mtf_agl = simulate_mtf01_agl(true_agl, now_s);
            cv::Mat metric = mono_is_metric_student_
                ? pursuit_guidance::calibrate_metric_inv_depth_tof(inv_resized, mtf_agl, cam_optical_pitch, 160.0, 120.0, mono_tof_gain_, 1.0, 36.0)
                : pursuit_guidance::align_mono_depth_to_metric(inv_resized, mtf_agl, cam_optical_pitch, 160.0, 120.0, mono_scale_, 1.0, 30.0, &mono_shift_);
            infer_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            std::vector<Eigen::Vector3d> frame_pts;
            frame_pts.reserve(240);
            int mu = -1, mv = -1;
            Eigen::Vector3d rep_now;
            bool below_hit = false;
            Eigen::Vector2d vel_xy_now = Eigen::Vector2d::Zero();
            {
                std::lock_guard<std::mutex> lk(state_mtx_);
                vel_xy_now = (drone_vel_enu_.head<2>().norm() > 1.5) ? drone_vel_enu_.head<2>() : v_cmd_enu_.head<2>();
            }
            {
                std::lock_guard<std::mutex> mlk(map_mtx_);
                // Responsive 2-frame confirm (occ_weight=0.56f) on horizon-locked gimbal + free-space raycast carving
                min_depth_ = voxel_map_.insert_depth_image(metric, 160.0, 160.0, 160.0, 120.0, p, R_cam_enu, 36.0, 1.4, 6, true, 2.0, &frame_pts, &mu, &mv, 0.0, 0.56f, true, 0.24);
                rep_now = voxel_map_.compute_3d_repulsion(p, 4.8, 4.2);
                Eigen::Vector2d sweep_xy = (vel_xy_now.norm() > 1.5) ? vel_xy_now : R_enu_flu.col(0).head<2>();
                const double fn = sweep_xy.norm();
                if (fn > 1e-3) sweep_xy /= fn;
                else sweep_xy = Eigen::Vector2d(1.0, 0.0);
                for (double s = 0.0; s <= 12.01 && !below_hit; s += 3.0) {
                    const Eigen::Vector3d probe(p.x() + sweep_xy.x() * s, p.y() + sweep_xy.y() * s, p.z());
                    int cx, cy, cz;
                    if (!voxel_map_.world_to_idx(probe, cx, cy, cz)) continue;
                    for (int dz = -7; dz <= 2 && !below_hit; ++dz) {
                        for (int dy = -4; dy <= 4 && !below_hit; ++dy) {
                            for (int dx = -4; dx <= 4; ++dx) {
                                if (voxel_map_.is_occupied(cx + dx, cy + dy, cz + dz, 0.75f)) {
                                    below_hit = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(state_mtx_);
                const double now_t = has_sim_clock_ ? sim_time_s_ : this->now().seconds();
                min_uv_ = {mu, mv};
                cached_rep_raw_ = rep_now;
                obs_below_drone_ = below_hit;
                lidar_cloud_.erase(
                    std::remove_if(lidar_cloud_.begin(), lidar_cloud_.end(),
                                   [&](const LidarPt &lp) { return (now_t - lp.t) > 7.5 || (lp.pos - p).norm() > 44.0; }),
                    lidar_cloud_.end());
                for (const auto &pt : frame_pts) lidar_cloud_.push_back({pt, now_t});
                if (lidar_cloud_.size() > 3200) {
                    lidar_cloud_.erase(lidar_cloud_.begin(), lidar_cloud_.begin() + (lidar_cloud_.size() - 3200));
                }
            }
            publish_depth_viz(metric, hdr);
        }
    }

    void depth_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (depth_source_ != "rgbd" || !has_odom_) return;
        cv::Mat depth;
        try {
            depth = cv_bridge::toCvCopy(msg, "32FC1")->image;
        } catch (const std::exception &) {
            return;
        }
        if (depth.empty()) return;

        Eigen::Vector3d p;
        Eigen::Matrix3d R_enu_flu;
        Eigen::Vector2d vel_xy_now = Eigen::Vector2d::Zero();
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            const Eigen::Vector3d raw_p = has_gt_ ? gt_enu_ : drone_enu_;
            p = (ew_status_.spoof_detected && vps_nav_.initialized())
                ? Eigen::Vector3d(vps_nav_.x(), vps_nav_.y(), raw_p.z()) : raw_p;
            R_enu_flu = R_enu_flu_;
            vel_xy_now = (drone_vel_enu_.head<2>().norm() > 1.5) ? drone_vel_enu_.head<2>() : v_cmd_enu_.head<2>();
        }
        std::vector<Eigen::Vector3d> frame_pts;
        frame_pts.reserve(320);
        int mu = -1, mv = -1;
        Eigen::Vector3d rep_now;
        bool below_hit = false;
        {
            std::lock_guard<std::mutex> mlk(map_mtx_);
            // Depth camera is pitched downward -4.6 deg (+0.08 rad about Y in FLU) to preserve +20 deg upward canopy FOV in cruise
            min_depth_ = voxel_map_.insert_depth_image(depth, 160.0, 160.0, 160.0, 120.0, p, R_enu_flu, 38.0, 0.9, 4, true, 1.8, &frame_pts, &mu, &mv, 0.08);
            rep_now = voxel_map_.compute_3d_repulsion(p, 5.4, 5.2);
            Eigen::Vector2d sweep_xy = (vel_xy_now.norm() > 1.5) ? vel_xy_now : R_enu_flu.col(0).head<2>();
            const double fn = sweep_xy.norm();
            if (fn > 1e-3) sweep_xy /= fn;
            else sweep_xy = Eigen::Vector2d(1.0, 0.0);
            for (double s = 0.0; s <= 12.01 && !below_hit; s += 3.0) {
                const Eigen::Vector3d probe(p.x() + sweep_xy.x() * s, p.y() + sweep_xy.y() * s, p.z());
                int cx, cy, cz;
                if (!voxel_map_.world_to_idx(probe, cx, cy, cz)) continue;
                for (int dz = -7; dz <= 2 && !below_hit; ++dz) {
                    for (int dy = -4; dy <= 4 && !below_hit; ++dy) {
                        for (int dx = -4; dx <= 4; ++dx) {
                            if (voxel_map_.is_occupied(cx + dx, cy + dy, cz + dz, 0.75f)) {
                                below_hit = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            const double now_t = has_sim_clock_ ? sim_time_s_ : this->now().seconds();
            min_uv_ = {mu, mv};
            cached_rep_raw_ = rep_now;
            obs_below_drone_ = below_hit;
            lidar_cloud_.erase(
                std::remove_if(lidar_cloud_.begin(), lidar_cloud_.end(),
                               [&](const LidarPt &lp) { return (now_t - lp.t) > 7.5 || (lp.pos - p).norm() > 44.0; }),
                lidar_cloud_.end());
            for (const auto &pt : frame_pts) lidar_cloud_.push_back({pt, now_t});
            if (lidar_cloud_.size() > 3200) {
                lidar_cloud_.erase(lidar_cloud_.begin(), lidar_cloud_.begin() + (lidar_cloud_.size() - 3200));
            }
        }
        infer_ms_ = 0.0;
        publish_depth_viz(depth, msg->header);
    }

    void down_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (sat_ref_gray_.empty() || !has_odom_) return;
        cv::Mat bgr;
        try {
            bgr = cv_bridge::toCvCopy(msg, "bgr8")->image;
        } catch (const std::exception &) {
            return;
        }
        if (bgr.empty()) return;

        Eigen::Vector3d p, gt_now;
        Eigen::Matrix3d R_flu;
        double nav_sig = 1.5;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            gt_now = has_gt_ ? gt_enu_ : drone_enu_;
            p = (ew_status_.spoof_detected && vps_nav_.initialized())
                ? Eigen::Vector3d(vps_nav_.x(), vps_nav_.y(), gt_now.z()) : gt_now;
            R_flu = R_enu_flu_;
            nav_sig = vps_nav_.initialized() ? vps_nav_.sigma_m() : 1.5;
        }
        const double zg = voxel_map_.ground_z(p.x(), p.y());
        const double alt_agl = std::max(2.5, p.z() - zg);
        const auto rect = pursuit_vps::rectify_nadir_frame(
            bgr, 122.77, 122.77, 160.0, 120.0, R_flu, alt_agl, map_cfg_.m_per_px, 120);

        cv::Mat vis(160, 320, CV_8UC3, cv::Scalar(16, 20, 28));
        if (rect.valid) {
            cv::Mat p_gray;
            cv::cvtColor(rect.patch_bgr, p_gray, cv::COLOR_BGR2GRAY);
            const cv::Point2d prior = map_cfg_.enu_to_map_px(p.x() + rect.offset_e, p.y() + rect.offset_n);
            const int search_r_px = std::clamp(
                static_cast<int>(std::ceil((nav_sig * 2.5 + 4.0) / map_cfg_.m_per_px)), 16, 44);
            const auto res = pursuit_vps::match_ncc(sat_ref_gray_, p_gray, prior.x, prior.y, search_r_px, 0.22, 1.8);
            vps_corr_ = res.corr;
            vps_psr_ = res.psr;
            if (res.ok) {
                const Eigen::Vector2d matched = map_cfg_.map_px_to_enu(res.patch_center_mx, res.patch_center_my);
                vps_est_enu_ = Eigen::Vector2d(matched.x() - rect.offset_e, matched.y() - rect.offset_n);
                vps_err_m_ = (vps_est_enu_ - gt_now.head<2>()).norm();
                vps_ok_ = true;
                if (res.corr >= 0.56 && res.psr >= 3.0) {
                    std::lock_guard<std::mutex> lk(state_mtx_);
                    vps_nav_.update_vps(vps_est_enu_.x(), vps_est_enu_.y(), res.corr, res.psr);
                }
            }
            cv::Mat p_rs;
            cv::resize(rect.patch_bgr, p_rs, cv::Size(156, 152));
            p_rs.copyTo(vis(cv::Rect(2, 4, 156, 152)));
            if (!res.corr_heatmap.empty()) {
                res.corr_heatmap.copyTo(last_heatmap_);
            }
            if (!last_heatmap_.empty()) {
                cv::Mat hm_rs;
                cv::resize(last_heatmap_, hm_rs, cv::Size(156, 152));
                hm_rs.copyTo(vis(cv::Rect(162, 4, 156, 152)));
            }
        } else {
            cv::Mat p_rs;
            cv::resize(bgr, p_rs, cv::Size(156, 152));
            p_rs.copyTo(vis(cv::Rect(2, 4, 156, 152)));
        }
        cv_bridge::CvImage dbg;
        dbg.header = msg->header;
        dbg.encoding = "bgr8";
        dbg.image = vis;
        debug_vps_pub_->publish(*dbg.toImageMsg());
    }

    // Closed-form C-infinity Tesla/Skydio kinematic rails rendered directly onto synced RGB frame (0 ms lag).
    cv::Mat render_kinematic_rails_fpv(
        const cv::Mat &bgr,
        const Eigen::Vector3d &cam_p,
        const Eigen::Matrix3d &R_flu,
        const Eigen::Vector3d &v0,
        const Eigen::Vector3d &v_des,
        const std::string &intent,
        const std::vector<Eigen::Vector3d> &path_copy = {})
    {
        const int W = bgr.cols;
        const int H = bgr.rows;
        cv::Mat out = bgr.clone();
        const double fx = W * 0.5, fy = W * 0.5, cx = W * 0.5, cy = H * 0.5;
        const Eigen::Matrix3d R_opt_enu = (camera_R_enu_flu(R_flu) * pursuit_guidance::valley_R_cam_opt()).transpose();
        Eigen::Vector3d flu_right(-R_flu(0, 1), -R_flu(1, 1), 0.0);
        if (flu_right.norm() > 0.05) flu_right.normalize();
        else flu_right = Eigen::Vector3d(0.0, -1.0, 0.0);

        cv::Scalar fill_c(90, 230, 130), line_c(140, 255, 175);
        if (intent == "CLIMB") {
            fill_c = cv::Scalar(248, 210, 65);  line_c = cv::Scalar(255, 240, 145);
        } else if (intent == "DESCEND") {
            fill_c = cv::Scalar(175, 235, 110); line_c = cv::Scalar(215, 255, 165);
        } else if (intent == "CAUTION") {
            fill_c = cv::Scalar(50, 175, 250);  line_c = cv::Scalar(115, 215, 255);
        } else if (intent == "EVADE") {
            fill_c = cv::Scalar(245, 115, 235); line_c = cv::Scalar(255, 185, 250);
        }

        // Anchor 1.2m below nose so rails sweep naturally up from bottom of FPV screen into the turn
        const Eigen::Vector3d p0 = cam_p - Eigen::Vector3d(0.0, 0.0, 1.2);
        constexpr int N = 20;
        constexpr double T0 = 0.06, T1 = 1.45, TAU = 0.35, HALF_W = 0.80, Z_NEAR = 1.6;
        std::vector<Eigen::Vector3d> cL(N), cR(N), cM(N);
        std::vector<double> arc(N, 0.0);

        // Precompute arc-length table for curved A* spline blending when available
        std::vector<double> p_arc;
        if (path_copy.size() >= 2) {
            p_arc.resize(path_copy.size(), 0.0);
            for (std::size_t k = 1; k < path_copy.size(); ++k) {
                p_arc[k] = p_arc[k - 1] + (path_copy[k] - path_copy[k - 1]).norm();
            }
        }
        auto sample_spline_at = [&](double s_req) -> Eigen::Vector3d {
            if (p_arc.back() < 1e-3 || s_req <= 0.0) return path_copy.front();
            if (s_req >= p_arc.back()) return path_copy.back();
            for (std::size_t k = 1; k < p_arc.size(); ++k) {
                if (p_arc[k] >= s_req) {
                    const double den = std::max(1e-4, p_arc[k] - p_arc[k - 1]);
                    const double u = (s_req - p_arc[k - 1]) / den;
                    return path_copy[k - 1] * (1.0 - u) + path_copy[k] * u;
                }
            }
            return path_copy.back();
        };
        const bool use_spline = (path_copy.size() >= 2 && p_arc.back() > 3.0);

        // Find arc offset on spline closest to p0 so we sample forward (2..32 m)
        double s_start = 0.0;
        if (use_spline) {
            double best_d2 = 1e12;
            for (std::size_t k = 0; k < path_copy.size(); ++k) {
                const double d2 = (path_copy[k] - p0).squaredNorm();
                if (d2 < best_d2) { best_d2 = d2; s_start = p_arc[k]; }
            }
        }

        Eigen::Vector3d prev_pm = p0;
        std::vector<Eigen::Vector3d> pts_w(N);
        for (int i = 0; i < N; ++i) {
            const double frac = static_cast<double>(i) / static_cast<double>(N - 1);
            const double t = T0 + frac * (T1 - T0);
            const double e = std::exp(-t / TAU);
            const Eigen::Vector3d kin_pt = p0 + v_des * t + (v0 - v_des) * (TAU * (1.0 - e));
            if (use_spline) {
                const double s_rel = 2.0 + frac * std::min(30.0, std::max(10.0, p_arc.back() - s_start));
                const Eigen::Vector3d sp_pt = sample_spline_at(std::min(p_arc.back(), s_start + s_rel)) - Eigen::Vector3d(0.0, 0.0, 0.8);
                const double w_sp = s_rel / (s_rel + 6.0);
                pts_w[i] = kin_pt * (1.0 - w_sp) + sp_pt * w_sp;
            } else {
                pts_w[i] = kin_pt;
            }
            arc[i] = (i == 0) ? 0.0 : (arc[i - 1] + (pts_w[i] - prev_pm).norm());
            prev_pm = pts_w[i];
        }

        for (int i = 0; i < N; ++i) {
            const Eigen::Vector3d tang = (i + 1 < N) ? (pts_w[i + 1] - pts_w[i]) : (pts_w[i] - pts_w[i - 1]);
            Eigen::Vector3d rt(tang.y(), -tang.x(), 0.0);
            if (rt.norm() > 0.08) rt.normalize();
            else rt = flu_right;
            cL[i] = R_opt_enu * ((pts_w[i] - HALF_W * rt) - cam_p);
            cR[i] = R_opt_enu * ((pts_w[i] + HALF_W * rt) - cam_p);
            cM[i] = R_opt_enu * (pts_w[i] - cam_p);
        }

        auto clip_seg = [&](Eigen::Vector3d a, Eigen::Vector3d b, cv::Point &pa, cv::Point &pb) -> bool {
            if (a.z() <= Z_NEAR && b.z() <= Z_NEAR) return false;
            if (a.z() < Z_NEAR) a = a + ((Z_NEAR - a.z()) / (b.z() - a.z())) * (b - a);
            else if (b.z() < Z_NEAR) b = b + ((Z_NEAR - b.z()) / (a.z() - b.z())) * (a - b);
            pa = cv::Point(static_cast<int>(std::round(cx + fx * a.x() / a.z())),
                           static_cast<int>(std::round(cy + fy * a.y() / a.z())));
            pb = cv::Point(static_cast<int>(std::round(cx + fx * b.x() / b.z())),
                           static_cast<int>(std::round(cy + fy * b.y() / b.z())));
            return true;
        };

        // 1) Translucent gradient corridor carpet
        for (int i = 0; i + 1 < N; ++i) {
            cv::Point l0, l1, r0, r1;
            if (!clip_seg(cL[i], cL[i + 1], l0, l1) || !clip_seg(cR[i], cR[i + 1], r0, r1)) continue;
            const double frac = static_cast<double>(i) / static_cast<double>(N - 1);
            const double alpha = 0.24 * (1.0 - 0.72 * frac);
            cv::Mat ov = out.clone();
            const cv::Point quad[4] = {l0, r0, r1, l1};
            cv::fillConvexPoly(ov, quad, 4, fill_c, cv::LINE_AA);
            cv::addWeighted(ov, alpha, out, 1.0 - alpha, 0.0, out);
        }

        // 2) Two sleek tapered rails (dark contrast outline + bright core)
        for (int i = 0; i + 1 < N; ++i) {
            cv::Point l0, l1, r0, r1;
            const int tw_out = (i < N / 2) ? 3 : 2;
            const int tw_in  = (i < N / 2) ? 2 : 1;
            if (clip_seg(cL[i], cL[i + 1], l0, l1)) {
                cv::line(out, l0, l1, cv::Scalar(16, 20, 26), tw_out, cv::LINE_AA);
                cv::line(out, l0, l1, line_c, tw_in, cv::LINE_AA);
            }
            if (clip_seg(cR[i], cR[i + 1], r0, r1)) {
                cv::line(out, r0, r1, cv::Scalar(16, 20, 26), tw_out, cv::LINE_AA);
                cv::line(out, r0, r1, line_c, tw_in, cv::LINE_AA);
            }
        }

        // 3) Crisp 10m and 20m cross-ticks + track jitter of the 10m midpoint
        for (const double tick_m : {10.0, 20.0}) {
            for (int i = 1; i < N; ++i) {
                if (arc[i] >= tick_m && arc[i - 1] < tick_m) {
                    if (cL[i].z() > Z_NEAR && cR[i].z() > Z_NEAR) {
                        const cv::Point pl(static_cast<int>(std::round(cx + fx * cL[i].x() / cL[i].z())),
                                           static_cast<int>(std::round(cy + fy * cL[i].y() / cL[i].z())));
                        const cv::Point pr(static_cast<int>(std::round(cx + fx * cR[i].x() / cR[i].z())),
                                           static_cast<int>(std::round(cy + fy * cR[i].y() / cR[i].z())));
                        const int span = std::abs(pr.x - pl.x);
                        if (span >= 18 && pl.y >= 10 && pl.y <= H - 10 && pr.x >= 8 && pl.x <= W - 8) {
                            cv::line(out, pl, pr, cv::Scalar(16, 20, 26), 3, cv::LINE_AA);
                            cv::line(out, pl, pr, cv::Scalar(240, 250, 255), 1, cv::LINE_AA);
                        }
                        if (tick_m == 10.0) {
                            const cv::Point2f mid(0.5f * (pl.x + pr.x), 0.5f * (pl.y + pr.y));
                            if (prev_rail_mid_.x >= 0.0f) {
                                const double d = std::hypot(mid.x - prev_rail_mid_.x, mid.y - prev_rail_mid_.y);
                                if (d < 150.0) {
                                    std::lock_guard<std::mutex> lk(state_mtx_);
                                    last_ar_jitter_px_ = d;
                                }
                            }
                            prev_rail_mid_ = mid;
                        }
                    }
                    break;
                }
            }
        }

        // 4) Aviation Flight Path Vector (exact live velocity direction symbol)
        const Eigen::Vector3d cv_dir = R_opt_enu * (v0.normalized() * 20.0);
        if (cv_dir.z() > 2.0) {
            const int vx = static_cast<int>(std::round(cx + fx * cv_dir.x() / cv_dir.z()));
            const int vy = static_cast<int>(std::round(cy + fy * cv_dir.y() / cv_dir.z()));
            if (vx >= 14 && vx <= W - 14 && vy >= 14 && vy <= H - 14) {
                const cv::Scalar col_v(255, 250, 220), col_bg(16, 20, 26);
                cv::circle(out, cv::Point(vx, vy), 6, col_bg, 3, cv::LINE_AA);
                cv::line(out, cv::Point(vx - 13, vy), cv::Point(vx - 6, vy), col_bg, 3, cv::LINE_AA);
                cv::line(out, cv::Point(vx + 6, vy), cv::Point(vx + 13, vy), col_bg, 3, cv::LINE_AA);
                cv::line(out, cv::Point(vx, vy - 6), cv::Point(vx, vy - 11), col_bg, 3, cv::LINE_AA);
                cv::circle(out, cv::Point(vx, vy), 6, col_v, 1, cv::LINE_AA);
                cv::line(out, cv::Point(vx - 13, vy), cv::Point(vx - 6, vy), col_v, 1, cv::LINE_AA);
                cv::line(out, cv::Point(vx + 6, vy), cv::Point(vx + 13, vy), col_v, 1, cv::LINE_AA);
                cv::line(out, cv::Point(vx, vy - 6), cv::Point(vx, vy - 11), col_v, 1, cv::LINE_AA);
            }
        }
        // 5) HUD edge turn-chevron when the ~14m lookahead exits the 90 deg FPV FOV
        int look_i = N / 2;
        for (int i = 1; i < N; ++i) {
            if (arc[i] >= 14.0) { look_i = i; break; }
        }
        const Eigen::Vector3d c_look = cM[look_i];
        bool off_left = false, off_right = false;
        if (c_look.z() <= Z_NEAR) {
            if (c_look.x() < -0.1) off_left = true;
            else if (c_look.x() > 0.1) off_right = true;
        } else {
            const double px_l = cx + fx * c_look.x() / c_look.z();
            if (px_l < 24.0) off_left = true;
            else if (px_l > W - 24.0) off_right = true;
        }
        if (off_left || off_right) {
            const int cy_ch = static_cast<int>(std::round(H * 0.46));
            const int dir = off_right ? 1 : -1;
            const int bx = off_right ? (W - 22) : 22;
            const cv::Scalar col_bg(16, 20, 26);
            for (int k = 0; k < 2; ++k) {
                const int ox = bx - dir * (k * 12);
                const cv::Point p_top(ox - dir * 9, cy_ch - 14);
                const cv::Point p_tip(ox, cy_ch);
                const cv::Point p_bot(ox - dir * 9, cy_ch + 14);
                cv::line(out, p_top, p_tip, col_bg, 5, cv::LINE_AA);
                cv::line(out, p_tip, p_bot, col_bg, 5, cv::LINE_AA);
                cv::line(out, p_top, p_tip, line_c, 2, cv::LINE_AA);
                cv::line(out, p_tip, p_bot, line_c, 2, cv::LINE_AA);
            }
        }
        return out;
    }

    // Native 640x521 Hybrid 3D LiDAR Point Cloud + Translucent Canopy Shells + Radar Range Rings + Animated Intent Ribbon
    void publish_voxel_map_viz(
        const Eigen::Vector3d &p,
        const Eigen::Matrix3d &R_enu_flu,
        const std::vector<Eigen::Vector3d> &path_copy,
        const std::vector<Eigen::Vector3d> &lidar_pts,
        const std::vector<Eigen::Vector3d> &shell_pts,
        const std::string &intent,
        double anim_phase,
        const Eigen::Vector3d &vel_enu = Eigen::Vector3d::Zero())
    {
        constexpr int W = 640;
        constexpr int H = 521;
        cv::Mat img(H, W, CV_8UC3, cv::Scalar(16, 20, 28));
        const double zg_here = voxel_map_.ground_z(p.x(), p.y());

        // Subtle deep-slate sky-to-ground gradient backdrop
        for (int y = 0; y < H; y += 2) {
            const float t = static_cast<float>(y) / static_cast<float>(H);
            cv::line(img, cv::Point(0, y), cv::Point(W - 1, y),
                     cv::Scalar(static_cast<uchar>(26 + t * 8), static_cast<uchar>(20 + t * 7), static_cast<uchar>(15 + t * 6)), 2);
        }

        // Smoothly yaw-filtered horizon-stabilized basis in ENU (blend nose + velocity for fast turns)
        Eigen::Vector3d fwd_nose(R_enu_flu(0, 0), R_enu_flu(1, 0), 0.0);
        if (fwd_nose.norm() < 0.05) fwd_nose = Eigen::Vector3d(1.0, 0.0, 0.0);
        else fwd_nose.normalize();
        Eigen::Vector3d vel_xy(vel_enu.x(), vel_enu.y(), 0.0);
        Eigen::Vector3d fwd_raw = fwd_nose;
        if (vel_xy.norm() > 2.0) {
            fwd_raw = 0.60 * fwd_nose + 0.40 * vel_xy.normalized();
            if (fwd_raw.norm() < 0.05) fwd_raw = fwd_nose;
            else fwd_raw.normalize();
        }
        if (!viz_fwd_init_) {
            viz_fwd_ = fwd_raw;
            viz_fwd_init_ = true;
        } else {
            viz_fwd_ = 0.55 * viz_fwd_ + 0.45 * fwd_raw;
            if (viz_fwd_.norm() < 0.05) viz_fwd_ = fwd_raw;
            else viz_fwd_.normalize();
        }
        const Eigen::Vector3d fwd = viz_fwd_;
        const Eigen::Vector3d up(0.0, 0.0, 1.0);
        const Eigen::Vector3d right(fwd.y(), -fwd.x(), 0.0);

        const double v_xy_n = vel_xy.norm();
        const double cam_back = 15.0 + std::clamp((v_xy_n - 12.0) * 0.25, 0.0, 5.0);
        const double cam_up = 11.5 + std::clamp((v_xy_n - 12.0) * 0.15, 0.0, 3.0);
        const Eigen::Vector3d cam_pos = p - cam_back * fwd + 8.0 * right + cam_up * up;
        const Eigen::Vector3d look_at = p + 12.0 * fwd - 1.5 * up;
        const Eigen::Vector3d cam_fwd = (look_at - cam_pos).normalized();
        const Eigen::Vector3d cam_right = cam_fwd.cross(up).normalized();
        const Eigen::Vector3d cam_down = cam_fwd.cross(cam_right);

        constexpr double FX = 460.0, FY = 460.0, CX = W * 0.5, CY = 265.0, NEAR_Z = 1.0;
        auto to_cam = [&](const Eigen::Vector3d &w) -> Eigen::Vector3d {
            const Eigen::Vector3d d = w - cam_pos;
            return Eigen::Vector3d(d.dot(cam_right), d.dot(cam_down), d.dot(cam_fwd));
        };
        auto cam_to_px = [&](const Eigen::Vector3d &c) -> cv::Point {
            return cv::Point(static_cast<int>(std::round(CX + FX * c.x() / c.z())),
                             static_cast<int>(std::round(CY + FY * c.y() / c.z())));
        };
        auto draw_line_3d = [&](const Eigen::Vector3d &a, const Eigen::Vector3d &b, const cv::Scalar &col, int thick = 1) {
            Eigen::Vector3d ca = to_cam(a);
            Eigen::Vector3d cb = to_cam(b);
            if (ca.z() <= NEAR_Z && cb.z() <= NEAR_Z) return;
            if (ca.z() < NEAR_Z) ca = ca + ((NEAR_Z - ca.z()) / (cb.z() - ca.z())) * (cb - ca);
            else if (cb.z() < NEAR_Z) cb = cb + ((NEAR_Z - cb.z()) / (ca.z() - cb.z())) * (ca - cb);
            cv::line(img, cam_to_px(ca), cam_to_px(cb), col, thick, cv::LINE_AA);
        };

        // 1) Scrolling ENU ground grid (8m spacing)
        const double step = 8.0;
        const double gx0 = std::floor(p.x() / step) * step;
        const double gy0 = std::floor(p.y() / step) * step;
        constexpr double HALF = 40.0;
        for (double off = -HALF; off <= HALF; off += step) {
            draw_line_3d(Eigen::Vector3d(gx0 + off, gy0 - HALF, zg_here),
                         Eigen::Vector3d(gx0 + off, gy0 + HALF, zg_here), cv::Scalar(34, 42, 54), 1);
            draw_line_3d(Eigen::Vector3d(gx0 - HALF, gy0 + off, zg_here),
                         Eigen::Vector3d(gx0 + HALF, gy0 + off, zg_here), cv::Scalar(34, 42, 54), 1);
        }

        // 2) Concentric radar range rings on ground plane (10m, 20m, 30m)
        for (double rr : {10.0, 20.0, 30.0}) {
            constexpr int NSEG = 36;
            for (int k = 0; k < NSEG; ++k) {
                const double a0 = 2.0 * M_PI * k / NSEG;
                const double a1 = 2.0 * M_PI * (k + 1) / NSEG;
                draw_line_3d(Eigen::Vector3d(p.x() + rr * std::cos(a0), p.y() + rr * std::sin(a0), zg_here),
                             Eigen::Vector3d(p.x() + rr * std::cos(a1), p.y() + rr * std::sin(a1), zg_here),
                             cv::Scalar(58, 76, 98), 1);
            }
        }

        // 3) 3D tactical obstacle columns (ground base ring + trunk line + translucent canopy cap)
        if (!shell_pts.empty()) {
            cv::Mat sov = img.clone();
            for (const auto &sc : shell_pts) {
                const Eigen::Vector3d cc = to_cam(sc);
                if (cc.z() < 3.0 || cc.z() > 58.0) continue;
                const double dz = sc.z() - p.z();
                const cv::Scalar scol = (dz < -2.0) ? cv::Scalar(175, 118, 38)
                                      : (dz <= 2.0) ? cv::Scalar(56, 96, 224)
                                                    : cv::Scalar(40, 165, 225);
                const Eigen::Vector3d sc_gnd(sc.x(), sc.y(), zg_here);
                draw_line_3d(sc_gnd, sc, scol * 0.55, 1);
                const Eigen::Vector3d cg = to_cam(sc_gnd);
                if (cg.z() > 2.0 && cg.z() < 58.0) {
                    const int rg = std::clamp(static_cast<int>(std::round(FX * 1.1 / cg.z())), 3, 18);
                    cv::ellipse(img, cam_to_px(cg), cv::Size(rg, std::max(2, rg / 2)), 0, 0, 360, scol * 0.65, 1, cv::LINE_AA);
                }
                const int rad = std::clamp(static_cast<int>(std::round(FX * 1.8 / cc.z())), 4, 34);
                cv::circle(sov, cam_to_px(cc), rad, scol, -1, cv::LINE_AA);
                cv::circle(img, cam_to_px(cc), rad, scol * 0.85, 1, cv::LINE_AA);
            }
            cv::addWeighted(sov, 0.22, img, 0.78, 0.0, img);
        }

        // 4) Crisp height-graded 3D LiDAR point cloud (sorted far-to-near)
        struct LPt { double zc; cv::Point px; cv::Scalar col; int r; };
        std::vector<LPt> lpts;
        lpts.reserve(lidar_pts.size());
        for (const auto &pt : lidar_pts) {
            const Eigen::Vector3d cc = to_cam(pt);
            if (cc.z() < 1.8 || cc.z() > 56.0) continue;
            const cv::Point px = cam_to_px(cc);
            if (px.x < 0 || px.x >= W || px.y < 0 || px.y >= H) continue;
            const double dz = pt.z() - p.z();
            cv::Scalar bcol = (dz < -2.0) ? cv::Scalar(210, 145, 45)
                            : (dz <= 2.0) ? cv::Scalar(68, 118, 250)
                                          : cv::Scalar(48, 200, 252);
            const double fog = std::clamp((cc.z() - 20.0) / 40.0, 0.0, 0.58);
            cv::Scalar c(bcol[0] * (1.0 - fog) + 24 * fog,
                         bcol[1] * (1.0 - fog) + 20 * fog,
                         bcol[2] * (1.0 - fog) + 16 * fog);
            const int r = (cc.z() < 12.0) ? 3 : (cc.z() < 26.0 ? 2 : 1);
            lpts.push_back({cc.z(), px, c, r});
        }
        std::sort(lpts.begin(), lpts.end(), [](const LPt &a, const LPt &b) { return a.zc > b.zc; });
        for (const auto &lp : lpts) {
            cv::circle(img, lp.px, lp.r, lp.col, -1, cv::LINE_AA);
        }

        // 5) Intent-colored Catmull-Rom 3D spline ribbon + animated forward chevrons
        cv::Scalar rib_col(90, 230, 120), ctr_col(125, 255, 148), shd_col(42, 108, 62);
        if (intent == "CLIMB") {
            rib_col = cv::Scalar(248, 210, 56);  ctr_col = cv::Scalar(255, 240, 120); shd_col = cv::Scalar(115, 98, 28);
        } else if (intent == "DESCEND") {
            rib_col = cv::Scalar(185, 232, 95);  ctr_col = cv::Scalar(210, 255, 140); shd_col = cv::Scalar(82, 112, 46);
        } else if (intent == "CAUTION") {
            rib_col = cv::Scalar(40, 168, 250);  ctr_col = cv::Scalar(95, 210, 255);  shd_col = cv::Scalar(28, 78, 120);
        } else if (intent == "STRIKE") {
            rib_col = cv::Scalar(68, 68, 245);   ctr_col = cv::Scalar(110, 125, 255); shd_col = cv::Scalar(34, 34, 118);
        } else if (intent == "EVADE") {
            rib_col = cv::Scalar(255, 110, 235); ctr_col = cv::Scalar(255, 170, 250); shd_col = cv::Scalar(115, 45, 110);
        }

        if (path_copy.size() >= 2) {
            for (std::size_t i = 0; i + 1 < path_copy.size(); ++i) {
                draw_line_3d(Eigen::Vector3d(path_copy[i].x(), path_copy[i].y(), zg_here),
                             Eigen::Vector3d(path_copy[i + 1].x(), path_copy[i + 1].y(), zg_here), shd_col, 2);
            }
            cv::Mat ov = img.clone();
            for (std::size_t i = 0; i + 1 < path_copy.size(); ++i) {
                Eigen::Vector3d seg = path_copy[i + 1] - path_copy[i];
                seg.z() = 0.0;
                const Eigen::Vector3d sr = (seg.norm() > 0.1) ? Eigen::Vector3d(seg.y(), -seg.x(), 0.0).normalized() : right;
                const Eigen::Vector3d c0 = to_cam(path_copy[i] - 0.65 * sr);
                const Eigen::Vector3d c1 = to_cam(path_copy[i] + 0.65 * sr);
                const Eigen::Vector3d c2 = to_cam(path_copy[i + 1] + 0.65 * sr);
                const Eigen::Vector3d c3 = to_cam(path_copy[i + 1] - 0.65 * sr);
                if (c0.z() > 1.1 && c1.z() > 1.1 && c2.z() > 1.1 && c3.z() > 1.1) {
                    const cv::Point q[4] = {cam_to_px(c0), cam_to_px(c1), cam_to_px(c2), cam_to_px(c3)};
                    cv::fillConvexPoly(ov, q, 4, rib_col, cv::LINE_AA);
                }
            }
            cv::addWeighted(ov, 0.30, img, 0.70, 0.0, img);
            for (std::size_t i = 0; i + 1 < path_copy.size(); ++i) {
                draw_line_3d(path_copy[i], path_copy[i + 1], ctr_col, 3);
                if (i % 3 == 0) {
                    draw_line_3d(path_copy[i], Eigen::Vector3d(path_copy[i].x(), path_copy[i].y(), zg_here), shd_col, 1);
                }
            }
            // Animated forward chevrons flowing smoothly along the 3D spline
            const int ch_off = static_cast<int>(std::floor(anim_phase * 4.0));
            for (std::size_t i = static_cast<std::size_t>(ch_off); i + 1 < path_copy.size(); i += 4) {
                Eigen::Vector3d seg = path_copy[i + 1] - path_copy[i];
                const double sn = seg.norm();
                if (sn < 0.15) continue;
                const Eigen::Vector3d su = seg / sn;
                const Eigen::Vector3d sr = Eigen::Vector3d(su.y(), -su.x(), 0.0);
                const double srn = sr.norm();
                const Eigen::Vector3d lat = (srn > 0.05) ? Eigen::Vector3d(sr / srn) : right;
                const Eigen::Vector3d tip = path_copy[i] + 0.75 * su;
                draw_line_3d(path_copy[i] - 0.55 * lat, tip, cv::Scalar(255, 255, 255), 2);
                draw_line_3d(path_copy[i] + 0.55 * lat, tip, cv::Scalar(255, 255, 255), 2);
            }
        }

        // 6) 3D quadrotor icon + vertical stem to ground crosshair
        const Eigen::Vector3d p_gnd(p.x(), p.y(), zg_here);
        draw_line_3d(p, p_gnd, cv::Scalar(248, 189, 56), 2);
        draw_line_3d(p_gnd - 0.7 * fwd, p_gnd + 0.7 * fwd, cv::Scalar(180, 145, 50), 1);
        draw_line_3d(p_gnd - 0.7 * right, p_gnd + 0.7 * right, cv::Scalar(180, 145, 50), 1);
        const Eigen::Vector3d arm_fl = p + 0.52 * fwd - 0.52 * right;
        const Eigen::Vector3d arm_fr = p + 0.52 * fwd + 0.52 * right;
        const Eigen::Vector3d arm_bl = p - 0.52 * fwd - 0.52 * right;
        const Eigen::Vector3d arm_br = p - 0.52 * fwd + 0.52 * right;
        draw_line_3d(arm_fl, arm_br, cv::Scalar(230, 238, 248), 2);
        draw_line_3d(arm_fr, arm_bl, cv::Scalar(230, 238, 248), 2);
        for (const auto &rc : {arm_fl, arm_fr, arm_bl, arm_br}) {
            const Eigen::Vector3d cc = to_cam(rc);
            if (cc.z() > 1.0) cv::circle(img, cam_to_px(cc), 6, cv::Scalar(248, 189, 56), 2, cv::LINE_AA);
        }
        const Eigen::Vector3d dh = to_cam(p);
        if (dh.z() > 1.0) {
            cv::circle(img, cam_to_px(dh), 5, cv::Scalar(248, 189, 56), -1, cv::LINE_AA);
            cv::circle(img, cam_to_px(dh), 7, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
        // Sleek live 3D velocity vector arrow (heading + climb relative to B-spline)
        if (vel_enu.norm() > 1.0) {
            const Eigen::Vector3d p_tip = p + vel_enu * 0.35;
            draw_line_3d(p, p_tip, cv::Scalar(255, 245, 145), 2);
            const Eigen::Vector3d cd = to_cam(p);
            const Eigen::Vector3d ct = to_cam(p_tip);
            if (cd.z() > 1.0 && ct.z() > 1.0) {
                const cv::Point a = cam_to_px(cd);
                const cv::Point b = cam_to_px(ct);
                cv::arrowedLine(img, a, b, cv::Scalar(255, 248, 175), 2, cv::LINE_AA, 0, 0.25);
            }
        }

        cv_bridge::CvImage dbg;
        dbg.header.stamp = this->now();
        dbg.encoding = "bgr8";
        dbg.image = img;
        debug_map_pub_->publish(*dbg.toImageMsg());
    }

    Eigen::Vector2d current_target_xy() const
    {
        if (waypoints_.empty()) {
            return Eigen::Vector2d(this->get_parameter("goal_x").as_double(),
                                   this->get_parameter("goal_y").as_double());
        }
        return waypoints_[std::min(wp_idx_, waypoints_.size() - 1)];
    }

    void plan_loop()
    {
        if (!has_odom_) return;
        Eigen::Vector3d p, v_now;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            const Eigen::Vector3d raw_p = has_gt_ ? gt_enu_ : drone_enu_;
            p = (ew_status_.spoof_detected && vps_nav_.initialized())
                ? Eigen::Vector3d(vps_nav_.x(), vps_nav_.y(), raw_p.z()) : raw_p;
            v_now = (drone_vel_enu_.norm() > 0.5) ? drone_vel_enu_ : v_cmd_enu_;
        }
        if (state_ == ValleyState::TAKEOFF || state_ == ValleyState::IMPACT) {
            {
                std::lock_guard<std::mutex> mlk(map_mtx_);
                voxel_map_.recenter(p);
            }
            return;
        }
        Eigen::Vector3d p_pred = p + v_now * 0.12;
        const double zg_pred = voxel_map_.ground_z(p_pred.x(), p_pred.y());
        p_pred.z() = std::clamp(p_pred.z(), zg_pred + 4.8, zg_pred + 22.0);
        const Eigen::Vector2d tgt = current_target_xy();
        const double target_alt = this->get_parameter("target_alt_m").as_double();
        const double gz = voxel_map_.ground_z(tgt.x(), tgt.y()) + target_alt;

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<Eigen::Vector3d> new_path;
        std::vector<Eigen::Vector3d> new_shells;
        const bool refresh_shells = ((++plan_tick_ % 4) == 1);
        int occ_cnt = 0;
        if (refresh_shells) new_shells.reserve(96);
        constexpr double RES = pursuit_guidance::LocalVoxelMap3D::RES;
        {
            std::lock_guard<std::mutex> mlk(map_mtx_);
            voxel_map_.copy_planning_snapshot_into(plan_map_snap_);
        }

        // Battlefield Commit-and-Track: lock onto the current trajectory until blocked, <rem_min left, or WP changed
        std::vector<Eigen::Vector3d> cur_path;
        std::size_t cur_wp = 0;
        std::size_t prev_locked_wp = 99999;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            cur_path = path_;
            cur_wp = wp_idx_;
            prev_locked_wp = locked_wp_idx_;
        }
        bool need_replan = (cur_path.size() < 4 || prev_locked_wp != cur_wp);
        bool blocked_replan = false;
        if (!need_replan) {
            std::size_t s_idx = 0;
            double best_d2 = 1e12;
            for (std::size_t i = 0; i < cur_path.size(); ++i) {
                const double dx = cur_path[i].x() - p.x();
                const double dy = cur_path[i].y() - p.y();
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; s_idx = i; }
            }
            if (std::sqrt(best_d2) > 6.5) {
                need_replan = true;
            } else {
                double rem_len = 0.0;
                for (std::size_t i = s_idx; i + 1 < cur_path.size(); ++i) {
                    rem_len += (cur_path[i + 1] - cur_path[i]).head<2>().norm();
                }
                const double rem_min = std::clamp(v_now.head<2>().norm() * 0.70, 12.0, 18.0);
                const double dist_tgt_xy = (tgt - p.head<2>()).norm();
                if (rem_len < rem_min && dist_tgt_xy > 14.0) {
                    need_replan = true;
                }
            }
            if (!need_replan) {
                for (std::size_t i = s_idx; i < cur_path.size(); ++i) {
                    const Eigen::Vector3d &pt = cur_path[i];
                    int ix, iy, iz;
                    if (!plan_map_snap_.world_to_idx(pt, ix, iy, iz) ||
                        (pt.z() - plan_map_snap_.ground_z(pt.x(), pt.y())) < 4.2) {
                        need_replan = true;
                        blocked_replan = true;
                        break;
                    }
                    bool blk = false;
                    for (int dz = -2; dz <= 2 && !blk; ++dz) {
                        for (int dy = -3; dy <= 3 && !blk; ++dy) {
                            for (int dx = -3; dx <= 3; ++dx) {
                                if (plan_map_snap_.is_occupied(ix + dx, iy + dy, iz + dz, 0.78f)) {
                                    blk = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (blk) {
                        need_replan = true;
                        blocked_replan = true;
                        break;
                    }
                }
            }
        }

        double now_replan_s = 0.0;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            now_replan_s = current_time_s();
        }
        // Only apply cooldown to non-blocked refreshes; REAL obstacles always bypass cooldown immediately!
        if (need_replan && !blocked_replan && cur_path.size() >= 4 && prev_locked_wp == cur_wp &&
            (now_replan_s - last_replan_sim_s_) < 0.35 && min_depth_filt_ > 7.5) {
            need_replan = false;
        }

        if (need_replan) {
            last_replan_sim_s_ = now_replan_s;
            const double c_spd_plan = this->get_parameter("cruise_speed").as_double();
            const int inf_xy = (depth_source_ == "mono_openvino" && (c_spd_plan > 20.0 || !mono_is_metric_student_)) ? 5 : 4;
            const int inf_z = (depth_source_ == "mono_openvino")
                ? ((c_spd_plan > 22.0) ? 4 : 3) : 2;
            new_path = pursuit_guidance::plan_3d_astar(
                plan_map_snap_, p_pred, Eigen::Vector3d(tgt.x(), tgt.y(), gz), 4.8, 28.0, inf_xy, inf_z, target_alt, &v_now);
        }
        if (refresh_shells) {
            occ_cnt = plan_map_snap_.count_occupied();
            // Coarse 4x4x4 canopy cluster shells for soft translucent clearance domes in TR view
            const Eigen::Vector3d orig = plan_map_snap_.origin();
            for (int iz = 0; iz < pursuit_guidance::LocalVoxelMap3D::NZ; iz += 4) {
                for (int iy = 0; iy < pursuit_guidance::LocalVoxelMap3D::NY; iy += 4) {
                    for (int ix = 0; ix < pursuit_guidance::LocalVoxelMap3D::NX; ix += 4) {
                        int hits = 0;
                        Eigen::Vector3d acc = Eigen::Vector3d::Zero();
                        for (int dz = 0; dz < 4 && iz + dz < pursuit_guidance::LocalVoxelMap3D::NZ; ++dz) {
                            for (int dy = 0; dy < 4 && iy + dy < pursuit_guidance::LocalVoxelMap3D::NY; ++dy) {
                                for (int dx = 0; dx < 4 && ix + dx < pursuit_guidance::LocalVoxelMap3D::NX; ++dx) {
                                    if (plan_map_snap_.get_voxel(ix + dx, iy + dy, iz + dz) >= 0.85f) {
                                        hits++;
                                        acc += Eigen::Vector3d(orig.x() + (ix + dx + 0.5) * RES,
                                                               orig.y() + (iy + dy + 0.5) * RES,
                                                               orig.z() + (iz + dz + 0.5) * RES);
                                    }
                                }
                            }
                        }
                        if (hits >= 3) {
                            new_shells.push_back(acc / static_cast<double>(hits));
                        }
                    }
                }
            }
        }
        plan_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            if (need_replan) {
                if (new_path.size() >= 2) {
                    path_ = std::move(new_path);
                    locked_wp_idx_ = cur_wp;
                } else {
                    // Guard against disappearing 3D spline: retain untraversed tail or synthesize climb-and-proceed escape
                    std::vector<Eigen::Vector3d> tail;
                    for (const auto &wp : path_) {
                        if (std::hypot(wp.x() - p.x(), wp.y() - p.y()) > 2.0) tail.push_back(wp);
                    }
                    if (tail.size() >= 2) {
                        path_ = std::move(tail);
                    } else {
                        const double z_esc = std::min(zg_pred + 22.0, std::max(p.z() + 4.0, gz));
                        Eigen::Vector2d dir = tgt - p.head<2>();
                        const double dn = std::max(1.0, dir.norm());
                        dir /= dn;
                        const double step_m = std::min(dn, 24.0) / 5.0;
                        std::vector<Eigen::Vector3d> esc;
                        esc.reserve(6);
                        for (int k = 0; k < 6; ++k) {
                            const double f = static_cast<double>(k) / 5.0;
                            esc.emplace_back(p.x() + dir.x() * step_m * k,
                                             p.y() + dir.y() * step_m * k,
                                             p.z() + (z_esc - p.z()) * f);
                        }
                        path_ = std::move(esc);
                        locked_wp_idx_ = cur_wp;
                    }
                }
            }
            if (refresh_shells) {
                cached_shells_ = std::move(new_shells);
                cached_occ_count_ = occ_cnt;
            }
        }
    }

    void viz_loop()
    {
        if (!has_odom_) return;
        Eigen::Vector3d p, raw_p_copy, vel_copy, ar_cam_raw_p;
        Eigen::Matrix3d R_flu, ar_R_flu;
        double alt_err_copy = 0.0;
        std::vector<Eigen::Vector3d> path_copy, lidar_copy, shell_copy;
        std::array<int, 2> mu_mv{-1, -1};
        std::string intent_copy;
        int occ_cnt = 0;
        double anim_phase = 0.0;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            raw_p_copy = has_gt_ ? gt_enu_ : drone_enu_;
            p = (ew_status_.spoof_detected && vps_nav_.initialized())
                ? Eigen::Vector3d(vps_nav_.x(), vps_nav_.y(), raw_p_copy.z()) : raw_p_copy;
            vel_copy = (drone_vel_enu_.norm() > 0.5) ? drone_vel_enu_ : v_cmd_enu_;
            R_flu = R_enu_flu_;
            ar_cam_raw_p = has_rgb_pose_ ? rgb_raw_p_ : raw_p_copy;
            ar_R_flu = has_rgb_pose_ ? rgb_R_flu_ : R_flu;
            alt_err_copy = spline_alt_err_m_;
            path_copy = path_;
            lidar_copy.reserve(lidar_cloud_.size());
            for (const auto &lp : lidar_cloud_) lidar_copy.push_back(lp.pos);
            shell_copy = cached_shells_;
            mu_mv = min_uv_;
            intent_copy = intent_;
            occ_cnt = cached_occ_count_;
            const double clk_t = has_sim_clock_ ? sim_time_s_ : this->now().seconds();
            anim_phase = std::fmod(std::max(0.0, clk_t) * 2.5, 1.0);
        }

        publish_voxel_map_viz(p, R_flu, path_copy, lidar_copy, shell_copy, intent_copy, anim_phase, vel_copy);

        // Aviation Highway-in-the-Sky AR: forward centerline + 2 non-overlapping range gates + FPV velocity vector
        std::string ar_json = "[]";
        std::string gates_json = "[]";
        std::string fpv_vel_json = "[]";
        if ((state_ == ValleyState::VALLEY_3D_PLAN || state_ == ValleyState::VILLAGE_ACQUIRE) && path_copy.size() >= 2) {
            const Eigen::Vector3d p_shift = ar_cam_raw_p - p;
            const Eigen::Vector3d cam_p = ar_cam_raw_p + ar_R_flu * Eigen::Vector3d(0.14, 0.0, 0.20);
            const Eigen::Matrix3d R_opt_enu = (camera_R_enu_flu(ar_R_flu) * pursuit_guidance::valley_R_cam_opt()).transpose();
            Eigen::Vector3d fwd(ar_R_flu(0, 0), ar_R_flu(1, 0), 0.0);
            if (fwd.norm() > 0.05) fwd.normalize();
            else fwd = Eigen::Vector3d(1.0, 0.0, 0.0);
            const Eigen::Vector3d right_u(fwd.y(), -fwd.x(), 0.0);

            ar_json = "[";
            bool first = true;
            int emitted = 0;
            for (std::size_t i = 0; i < path_copy.size() && emitted < 28; ++i) {
                const Eigen::Vector3d wp_cam = path_copy[i] + p_shift;
                if ((wp_cam - ar_cam_raw_p).dot(fwd) <= 2.5) continue;
                const Eigen::Vector3d pc = R_opt_enu * (wp_cam - cam_p);
                if (pc.z() < 4.5) continue;
                const int u = static_cast<int>(std::round(240.0 + 240.0 * pc.x() / pc.z()));
                const int v = static_cast<int>(std::round(180.0 + 240.0 * pc.y() / pc.z()));
                if (u < -40 || u > 520 || v < -40 || v > 400) continue;
                if (!first) ar_json += ",";
                first = false;
                char pbuf[48];
                std::snprintf(pbuf, sizeof(pbuf), "[%d,%d]", u, v);
                ar_json += pbuf;
                emitted++;
            }
            ar_json += "]";

            gates_json = "[";
            bool gfirst = true;
            int prev_um = -9999, prev_vm = -9999;
            for (const double d_target : {14.0, 28.0}) {
                Eigen::Vector3d wp_g = path_copy.back();
                bool found_g = false;
                for (const auto &wp : path_copy) {
                    if ((wp - p).norm() >= d_target && (wp + p_shift - ar_cam_raw_p).dot(fwd) > 4.0) {
                        wp_g = wp;
                        found_g = true;
                        break;
                    }
                }
                if (!found_g) continue;
                const Eigen::Vector3d wg = wp_g + p_shift;
                const Eigen::Vector3d c_mid = R_opt_enu * (wg - cam_p);
                const Eigen::Vector3d c_tl = R_opt_enu * (wg - 0.85 * right_u + Eigen::Vector3d(0.0, 0.0, 0.55) - cam_p);
                const Eigen::Vector3d c_br = R_opt_enu * (wg + 0.85 * right_u - Eigen::Vector3d(0.0, 0.0, 0.55) - cam_p);
                if (c_mid.z() <= 4.0 || c_tl.z() <= 3.5 || c_br.z() <= 3.5) continue;
                const int um = static_cast<int>(std::round(240.0 + 240.0 * c_mid.x() / c_mid.z()));
                const int vm = static_cast<int>(std::round(180.0 + 240.0 * c_mid.y() / c_mid.z()));
                if (um < -20 || um > 500 || vm < -20 || vm > 380) continue;
                if (!gfirst && std::hypot(um - prev_um, vm - prev_vm) < 42.0) continue;
                prev_um = um;
                prev_vm = vm;
                const int ul = static_cast<int>(std::round(240.0 + 240.0 * c_tl.x() / c_tl.z()));
                const int vt = static_cast<int>(std::round(180.0 + 240.0 * c_tl.y() / c_tl.z()));
                const int ur = static_cast<int>(std::round(240.0 + 240.0 * c_br.x() / c_br.z()));
                const int vb = static_cast<int>(std::round(180.0 + 240.0 * c_br.y() / c_br.z()));
                if (!gfirst) gates_json += ",";
                gfirst = false;
                char gbuf[64];
                std::snprintf(gbuf, sizeof(gbuf), "[%d,%d,%d,%d,%d]", ul, vt, ur, vb, static_cast<int>(std::round(d_target)));
                gates_json += gbuf;
            }
            gates_json += "]";

            if (vel_copy.norm() >= 2.0) {
                const Eigen::Vector3d cv = R_opt_enu * (vel_copy.normalized() * 20.0);
                if (cv.z() > 2.0) {
                    const int vu = static_cast<int>(std::round(240.0 + 240.0 * cv.x() / cv.z()));
                    const int vv = static_cast<int>(std::round(180.0 + 240.0 * cv.y() / cv.z()));
                    if (vu >= 10 && vu <= 470 && vv >= 10 && vv <= 350) {
                        char vbuf[32];
                        std::snprintf(vbuf, sizeof(vbuf), "[%d,%d]", vu, vv);
                        fpv_vel_json = vbuf;
                    }
                }
            }
        }

        double clk_t_now = 0.0;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            clk_t_now = current_time_s();
        }
        const double t_flight = (transit_start_s_ >= 0.0) ? (clk_t_now - transit_start_s_) : 0.0;
        const double agl = p.z() - voxel_map_.ground_z(p.x(), p.y());
        char mbuf[3072];
        std::snprintf(
            mbuf, sizeof(mbuf),
            "{\"source\":\"%s\",\"infer_ms\":%.2f,\"plan_ms\":%.2f,\"occ\":%d,\"min_depth\":%.2f,\"min_uv\":[%d,%d],"
            "\"intent\":\"%s\",\"anim_phase\":%.3f,\"dem_z\":%.2f,\"agl\":%.2f,\"alt_err_m\":%.2f,"
            "\"vps_err_m\":%.2f,\"nav_err_m\":%.2f,\"vps_corr\":%.2f,\"vps_psr\":%.2f,\"vps_ok\":%s,"
            "\"wp_idx\":%zu,\"wp_tot\":%zu,\"dist_m\":%.1f,\"wind_mps\":3.5,\"tgt_xy\":[%.2f,%.2f],"
            "\"ew_state\":\"%s\",\"nav_source\":\"%s\",\"gnss_innov_m\":%.2f,\"cusum\":%.2f,\"spoof_x\":%.2f,\"spoof_y\":%.2f,"
            "\"yolo_ok\":%s,\"yolo_conf\":%.2f,\"yolo_box\":[%.0f,%.0f,%.0f,%.0f],\"t_flight\":%.1f,\"ar_jitter_px\":%.1f,\"ar_path\":%s,\"ar_gates\":%s,\"fpv_vel\":%s}",
            depth_source_.c_str(), infer_ms_, plan_ms_, occ_cnt, min_depth_, mu_mv[0], mu_mv[1],
            intent_copy.c_str(), anim_phase,
            voxel_map_.ground_z(p.x(), p.y()), agl, alt_err_copy,
            vps_err_m_, nav_err_m_, vps_corr_, vps_psr_, vps_ok_ ? "true" : "false",
            wp_idx_, waypoints_.size(), dist_flown_m_, target_pos_enu_.x(), target_pos_enu_.y(),
            ew_status_.spoof_detected ? "SPOOF" : "NOMINAL",
            pursuit_vps::nav_source_name(ew_status_.active_source),
            ew_status_.innovation_m, ew_status_.cusum_stat,
            spoof_gnss_xy_.x(), spoof_gnss_xy_.y(),
            yolo_fresh() ? "true" : "false", yolo_conf_,
            yolo_box_[0], yolo_box_[1], yolo_box_[2], yolo_box_[3], t_flight, last_ar_jitter_px_, ar_json.c_str(), gates_json.c_str(), fpv_vel_json.c_str());
        std_msgs::msg::String mm;
        mm.data = mbuf;
        metrics_pub_->publish(mm);
    }

    bool yolo_fresh() const
    {
        if (!yolo_locked_) return false;
        return (this->now() - last_yolo_time_).seconds() < 1.2;
    }

    void control_loop()
    {
        double dt = 0.02;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            if (has_sim_clock_) {
                if (last_ctrl_sim_s_ >= 0.0) {
                    const double ds = sim_time_s_ - last_ctrl_sim_s_;
                    if (ds >= 0.005) dt = std::clamp(ds, 0.005, 0.04);
                }
                last_ctrl_sim_s_ = sim_time_s_;
            }
        }
        OffboardControlMode ocm{};
        ocm.position = true;
        ocm.velocity = true;
        ocm.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        ocm_pub_->publish(ocm);

        if (setpoint_counter_ >= 10 && (setpoint_counter_ % 10 == 0)) {
            if (!is_offboard_) publish_cmd(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
            if (!is_armed_) publish_cmd(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
        }
        setpoint_counter_++;

        const double cruise_speed = this->get_parameter("cruise_speed").as_double();
        const double gx = this->get_parameter("goal_x").as_double();
        const double gy = this->get_parameter("goal_y").as_double();
        const double target_alt = this->get_parameter("target_alt_m").as_double();
        const double impact_dist = this->get_parameter("impact_dist_m").as_double();

        const Eigen::Vector3d gt_p = has_gt_ ? gt_enu_ : drone_enu_;
        Eigen::Vector3d tgt_p, tgt_v;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            if (!ew_status_.spoof_detected) {
                vps_nav_.sync_gnss(gt_p.x(), gt_p.y());
                if (has_sim_clock_) last_nav_sim_s_ = sim_time_s_;
            }
            tgt_p = target_pos_enu_;
            tgt_v = target_vel_enu_;
        }
        // True closed-loop VPS navigation: once spoofed, fly on fused visual-inertial-VPS estimate (NO gt XY!)
        const Eigen::Vector3d p = (ew_status_.spoof_detected && vps_nav_.initialized())
            ? Eigen::Vector3d(vps_nav_.x(), vps_nav_.y(), gt_p.z()) : gt_p;
        nav_err_m_ = (p.head<2>() - gt_p.head<2>()).norm();

        // Drive moving red hatchback target around smooth oval patrol loop in NW Baylands asphalt lot
        {
            geometry_msgs::msg::Twist tw;
            if (state_ != ValleyState::IMPACT) {
                const double t_clk = has_sim_clock_ ? sim_time_s_ : this->now().seconds();
                const double theta = 0.28 * t_clk;
                const double des_x = gx + 11.0 * std::cos(theta);
                const double des_y = gy + 4.0 * std::sin(theta);
                const double ex = des_x - tgt_p.x();
                const double ey = des_y - tgt_p.y();
                const double tx_v = -11.0 * 0.28 * std::sin(theta) + 0.9 * ex;
                const double ty_v =   4.0 * 0.28 * std::cos(theta) + 0.9 * ey;
                tw.linear.x = std::clamp(std::hypot(tx_v, ty_v), 0.5, 4.2);
                const double des_h = std::atan2(ty_v, tx_v);
                const double cur_h = std::atan2(tgt_v.y(), tgt_v.x());
                const double dh = std::atan2(std::sin(des_h - cur_h), std::cos(des_h - cur_h));
                tw.angular.z = std::clamp(dh * 1.8, -1.2, 1.2);
            }
            target_vel_pub_->publish(tw);
        }

        const double gz_goal = voxel_map_.ground_z(tgt_p.x(), tgt_p.y());
        const double dist_goal = (Eigen::Vector3d(tgt_p.x(), tgt_p.y(), gz_goal + 1.0) - gt_p).norm();

        // Update live EW Spoof Guard during active mission
        if (state_ != ValleyState::TAKEOFF && transit_start_s_ >= 0.0) {
            double t_now_sim = 0.0;
            {
                std::lock_guard<std::mutex> lk(state_mtx_);
                t_now_sim = current_time_s();
            }
            const double t_fl = t_now_sim - transit_start_s_;
            Eigen::Vector2d spoof_off(0.0, 0.0);
            if (ew_spoof_enable_ && t_fl >= ew_spoof_start_s_) {
                const double te = t_fl - ew_spoof_start_s_;
                const double step = (te > 5.0) ? 12.0 : 0.0;
                spoof_off = (ew_spoof_rate_mps_ * te + step) * Eigen::Vector2d(0.6, 0.8);
            }
            spoof_gnss_xy_ = gt_p.head<2>() + spoof_off;
            const bool vps_trusted = vps_ok_ && (vps_corr_ >= 0.45);
            const Eigen::Vector2d vis_xy = vps_trusted ? vps_est_enu_ : gt_p.head<2>();
            const bool prev_spoof = ew_status_.spoof_detected;
            if (t_fl >= 6.0 && (vps_trusted || (ew_spoof_enable_ && t_fl >= ew_spoof_start_s_))) {
                ew_status_ = ew_monitor_.update(t_fl, spoof_gnss_xy_.x(), spoof_gnss_xy_.y(),
                                                vis_xy.x(), vis_xy.y(), true, true, 0.0);
            }
            if (!prev_spoof && ew_status_.spoof_detected) {
                RCLCPP_WARN(this->get_logger(), "EW SPOOF DETECTED at T+%.1fs (gap=%.1fm, meter=%.1f) -> CLOSED-LOOP VISUAL_VPS!",
                            t_fl, ew_status_.innovation_m, ew_status_.cusum_stat);
            }
        } else {
            spoof_gnss_xy_ = gt_p.head<2>();
        }

        // Advance waypoint circuit
        const bool on_final_leg = (wp_idx_ + 1 >= waypoints_.size());
        if (state_ == ValleyState::VALLEY_3D_PLAN && !on_final_leg) {
            const Eigen::Vector2d wp = waypoints_[wp_idx_];
            const double cur_spd_wp = std::hypot(v_cmd_enu_.x(), v_cmd_enu_.y());
            const double wp_rad = std::clamp(16.0 + cur_spd_wp * 1.1, 16.0, 28.0);
            if ((wp - p.head<2>()).norm() < wp_rad) {
                RCLCPP_INFO(this->get_logger(), "Reached WP %zu/%zu (%.0f, %.0f) | dist=%.0fm",
                            wp_idx_, waypoints_.size() - 1, wp.x(), wp.y(), dist_flown_m_);
                wp_idx_++;
            }
        }

        TrajectorySetpoint sp{};
        sp.position = {NAN, NAN, NAN};
        sp.velocity = {0.0f, 0.0f, 0.0f};
        sp.yaw = yaw_cmd_ned_;
        sp.yawspeed = NAN;

        switch (state_) {
            case ValleyState::TAKEOFF: {
                const double take_z = voxel_map_.ground_z(0.0, 0.0) + target_alt;
                sp.position = {0.0f, 0.0f, -static_cast<float>(target_alt)};
                sp.velocity = {NAN, NAN, NAN};
                sp.yaw = 1.5708f;
                if (p.z() >= take_z - 1.8) {
                    v_cmd_enu_.setZero();
                    a_cmd_enu_.setZero();
                    rep_filt_.setZero();
                    has_v_des_smooth_ = false;
                    prev_rail_mid_ = cv::Point2f(-1.0f, -1.0f);
                    yaw_rate_ned_ = 0.0;
                    canopy_clear_hold_s_ = 0.0;
                    min_depth_filt_ = min_depth_;
                    transition_to(ValleyState::VALLEY_3D_PLAN, "cruise alt stabilized");
                }
                break;
            }

            case ValleyState::VALLEY_3D_PLAN:
            case ValleyState::VILLAGE_ACQUIRE: {
                if (on_final_leg && dist_goal <= impact_dist) {
                    transition_to(ValleyState::IMPACT, "direct strike on convoy target");
                    break;
                }
                if (state_ == ValleyState::VALLEY_3D_PLAN && on_final_leg && dist_goal < 120.0) {
                    transition_to(ValleyState::VILLAGE_ACQUIRE, "approaching convoy lot -> waking YOLO26n");
                }
                if (state_ == ValleyState::VILLAGE_ACQUIRE && yolo_hits_ >= 2 && yolo_fresh()) {
                    ibvs_lost_s_ = 0.0;
                    transition_to(ValleyState::TERMINAL_STRIKE, "YOLO26n locked -> vision-only IBVS dive");
                    break;
                }

                const Eigen::Vector2d tgt = current_target_xy();
                const double zg_here = voxel_map_.ground_z(p.x(), p.y());
                std::vector<Eigen::Vector3d> path_copy;
                {
                    std::lock_guard<std::mutex> lk(state_mtx_);
                    path_copy = path_;
                }

                // Dynamic horizontal lookahead (5.2 - 18.0 m) prevents chord-cutting while staying smooth at max pace
                const bool fast_mode = (cruise_speed > 10.5);
                const bool hyper_mode = (cruise_speed > 14.5);
                const bool mach_mode = (cruise_speed > 22.0);
                const double cur_spd = std::hypot(v_cmd_enu_.x(), v_cmd_enu_.y());
                const double look_xy = std::clamp(cur_spd * 0.78, 5.2, mach_mode ? 18.0 : (hyper_mode ? 14.0 : 11.5));
                Eigen::Vector3d aim(tgt.x(), tgt.y(), zg_here + target_alt);
                if (path_copy.size() >= 2) {
                    aim = path_copy.back();
                    for (const auto &wp : path_copy) {
                        if (std::hypot(wp.x() - p.x(), wp.y() - p.y()) >= look_xy) {
                            aim = wp;
                            break;
                        }
                    }
                }

                // Follow the spline's true altitude at lookahead; only raise target_z for points strictly RISING ahead
                // (avoids canceling downward slopes with the spline start point near p_pred!).
                double z_aim = aim.z();
                const double z_look = std::min(look_xy, 10.0);
                for (const auto &wp : path_copy) {
                    if (std::hypot(wp.x() - p.x(), wp.y() - p.y()) >= z_look) {
                        z_aim = wp.z();
                        break;
                    }
                }
                double target_z = z_aim;
                for (const auto &wp : path_copy) {
                    const double d_wp = std::hypot(wp.x() - p.x(), wp.y() - p.y());
                    if (d_wp >= 4.5 && d_wp <= look_xy && wp.z() > p.z() + 0.35) {
                        const double crest_buf = (min_depth_filt_ < 18.0 && wp.z() > zg_here + 8.5) ? 1.2 : 0.0;
                        target_z = std::max(target_z, wp.z() + crest_buf);
                    }
                    if (d_wp >= 4.5 && d_wp <= 28.0 && wp.z() > p.z() + 0.6) {
                        const double z_proactive = p.z() + (wp.z() - p.z()) * std::clamp(18.0 / std::max(4.5, d_wp), 0.55, 1.0);
                        target_z = std::max(target_z, z_proactive);
                    }
                }
                target_z = std::clamp(target_z, zg_here + 4.8, zg_here + 22.0);
                {
                    std::lock_guard<std::mutex> lk(state_mtx_);
                    spline_alt_err_m_ = p.z() - z_aim;
                }
                const double z_err = target_z - p.z();
                const double vz_des = (z_err >= 0.0)
                    ? std::clamp(z_err * 2.4, 0.0, mach_mode ? 8.0 : 6.8)
                    : std::clamp(z_err * 1.8, mach_mode ? -3.6 : -3.2, 0.0);

                // Asymmetric low-pass depth filter: drops fast for safety, recovers smoothly to prevent chatter
                if (min_depth_ < min_depth_filt_) {
                    min_depth_filt_ = 0.35 * min_depth_filt_ + 0.65 * min_depth_;
                } else {
                    min_depth_filt_ = 0.65 * min_depth_filt_ + 0.35 * min_depth_;
                }

                Eigen::Vector2d dir_xy(aim.x() - p.x(), aim.y() - p.y());
                const double d_xy = dir_xy.norm();
                const Eigen::Vector2d u_xy = (d_xy > 0.2) ? Eigen::Vector2d(dir_xy / d_xy) : Eigen::Vector2d::Zero();

                // Battlefield curvature slowdown: A* spline curvature (~3m, ~10m, ~20m) + upcoming waypoint corner angle
                double turn_scale = 1.0;
                double max_corner_theta = 0.0;
                if (path_copy.size() >= 6) {
                    Eigen::Vector2d p0 = p.head<2>(), p1 = aim.head<2>(), p2 = path_copy.back().head<2>();
                    bool got0 = false, got1 = false;
                    for (const auto &wp : path_copy) {
                        const double dw = std::hypot(wp.x() - p.x(), wp.y() - p.y());
                        if (!got0 && dw >= 3.0) { p0 = wp.head<2>(); got0 = true; }
                        else if (got0 && !got1 && dw >= 10.0) { p1 = wp.head<2>(); got1 = true; }
                        else if (got1 && dw >= 20.0) { p2 = wp.head<2>(); break; }
                    }
                    const Eigen::Vector2d v01 = p1 - p0;
                    const Eigen::Vector2d v12 = p2 - p1;
                    if (v01.norm() > 0.5 && v12.norm() > 0.5) {
                        max_corner_theta = std::acos(std::clamp(v01.normalized().dot(v12.normalized()), -1.0, 1.0));
                    }
                }
                // Look ahead to upcoming waypoint turn when within 36m
                const double dist_tgt = (tgt - p.head<2>()).norm();
                if (wp_idx_ + 1 < waypoints_.size() && dist_tgt < 36.0) {
                    const Eigen::Vector2d vin = tgt - p.head<2>();
                    const Eigen::Vector2d vout = waypoints_[wp_idx_ + 1] - tgt;
                    if (vin.norm() > 0.5 && vout.norm() > 0.5) {
                        const double wp_theta = std::acos(std::clamp(vin.normalized().dot(vout.normalized()), -1.0, 1.0));
                        // Ramp up smoothly as we approach the corner
                        const double w_app = std::clamp((36.0 - dist_tgt) / 17.0, 0.0, 1.0);
                        max_corner_theta = std::max(max_corner_theta, wp_theta * w_app);
                    }
                }
                if (max_corner_theta > 0.14) {
                    // Realistic lateral-accel speed cap (a_lat = 8.5 m/s^2) over ~12m arc chord
                    const double r_turn = 12.0 / std::max(0.15, 2.0 * std::sin(std::min(max_corner_theta, 2.4) * 0.5));
                    const double v_lat_cap = std::sqrt(8.5 * r_turn);
                    const double s_lat = std::clamp(v_lat_cap / std::max(1.0, cruise_speed), 0.34, 1.0);
                    const double s_ang = std::clamp(1.0 - 0.58 * (max_corner_theta / 1.25), 0.34, 1.0);
                    turn_scale = std::min(s_lat, s_ang);
                }

                // Early physics-based braking-distance clearance scaling (open air >=22m stays unthrottled at 1.0)
                const double a_brake = mach_mode ? 9.8 : (hyper_mode ? 9.0 : (fast_mode ? 7.5 : 6.5));
                const double d_stop = std::min(22.0, (cur_spd * cur_spd) / (2.0 * a_brake) + cur_spd * 0.17 + 2.7);
                const double clr_scale = (min_depth_filt_ >= 22.0)
                    ? 1.0
                    : std::clamp((min_depth_filt_ - 4.0) / std::max(6.0, d_stop - 4.0), 0.18, 1.0);
                const double danger_start = std::clamp(cur_spd * 0.56, 9.0, 15.0);
                const double danger_ramp = std::max(3.5, danger_start * 0.35);
                const double danger = std::clamp((danger_start - min_depth_filt_) / danger_ramp, 0.0, 1.0);
                const double danger2 = danger * danger;
                double cos_ang = 1.0;
                if (cur_spd > 1.0 && d_xy > 0.2) {
                    cos_ang = std::clamp(v_cmd_enu_.head<2>().normalized().dot(u_xy), -1.0, 1.0);
                }
                const double curv_scale = std::clamp(0.5 + 0.5 * cos_ang, 0.34, 1.0);
                // Physics-matched climb-rate speed scaling: ease forward speed while ramping over tall canopies
                const double climb_scale = hyper_mode
                    ? std::clamp(1.0 - 0.07 * std::max(0.0, target_z - p.z() - 1.4), 0.45, 1.0)
                    : std::clamp(1.0 - 0.08 * std::max(0.0, target_z - p.z() - 1.2), 0.45, 1.0);
                double speed_cap = std::min({clr_scale, curv_scale, turn_scale, climb_scale, 1.0 - 0.72 * danger2});
                if (min_depth_filt_ < 3.6) {
                    speed_cap *= std::clamp((min_depth_filt_ - 2.0) / 1.6, 0.08, 1.0);
                }
                const double eff_speed = cruise_speed * speed_cap;

                // Crisp vertical pull-up escape
                const double vz_cmd = (danger > 0.08) ? std::max(vz_des, 6.5 * danger2) : vz_des;

                // Critically damped cross-track PD lateral controller along locked Commit-and-Track path
                Eigen::Vector2d v_meas_xy = v_cmd_enu_.head<2>();
                {
                    std::lock_guard<std::mutex> lk(state_mtx_);
                    if (drone_vel_enu_.head<2>().norm() > 0.3) {
                        v_meas_xy = drone_vel_enu_.head<2>();
                    }
                }
                Eigen::Vector3d v_des(u_xy.x() * eff_speed, u_xy.y() * eff_speed, vz_cmd);
                if (path_copy.size() >= 2) {
                    std::size_t best_i = 0;
                    double best_u = 0.0;
                    double best_d2 = 1e12;
                    Eigen::Vector2d p_proj = path_copy.front().head<2>();
                    const Eigen::Vector2d p_xy = p.head<2>();
                    for (std::size_t i = 0; i + 1 < path_copy.size(); ++i) {
                        const Eigen::Vector2d a = path_copy[i].head<2>();
                        const Eigen::Vector2d ab = path_copy[i + 1].head<2>() - a;
                        const double len2 = ab.squaredNorm();
                        const double u = (len2 > 1e-4) ? std::clamp((p_xy - a).dot(ab) / len2, 0.0, 1.0) : 0.0;
                        const Eigen::Vector2d q = a + u * ab;
                        const double d2 = (p_xy - q).squaredNorm();
                        if (d2 < best_d2) { best_d2 = d2; best_i = i; best_u = u; p_proj = q; }
                    }
                    const double look_tan = std::clamp(cur_spd * 0.55, 7.0, 14.0);
                    double acc_s = (1.0 - best_u) * (path_copy[best_i + 1] - path_copy[best_i]).head<2>().norm();
                    Eigen::Vector2d p_ahead = path_copy[best_i + 1].head<2>();
                    if (acc_s < look_tan) {
                        for (std::size_t i = best_i + 1; i + 1 < path_copy.size(); ++i) {
                            const double seg = (path_copy[i + 1] - path_copy[i]).head<2>().norm();
                            if (acc_s + seg >= look_tan && seg > 1e-3) {
                                const double frac = (look_tan - acc_s) / seg;
                                p_ahead = path_copy[i].head<2>() + frac * (path_copy[i + 1] - path_copy[i]).head<2>();
                                break;
                            }
                            acc_s += seg;
                            p_ahead = path_copy[i + 1].head<2>();
                        }
                    } else {
                        const Eigen::Vector2d ab = path_copy[best_i + 1].head<2>() - p_proj;
                        const double abn = ab.norm();
                        if (abn > 1e-3) p_ahead = p_proj + ab * (look_tan / abn);
                    }
                    Eigen::Vector2d t_hat = p_ahead - p_proj;
                    if (t_hat.norm() > 0.2) t_hat.normalize();
                    else t_hat = u_xy;
                    const Eigen::Vector2d n_hat(-t_hat.y(), t_hat.x());
                    const double e_ct = (p_xy - p_proj).dot(n_hat);
                    const double max_v_lat = std::min(5.0, 0.40 * eff_speed);
                    const double v_lat = std::clamp(-0.45 * e_ct, -max_v_lat, max_v_lat);
                    const double v_along = std::sqrt(std::max(0.0, eff_speed * eff_speed - v_lat * v_lat));
                    v_des = Eigen::Vector3d(t_hat.x() * v_along + n_hat.x() * v_lat,
                                            t_hat.y() * v_along + n_hat.y() * v_lat,
                                            vz_cmd);
                }

                // Update live flight-intent label for AR ribbon & 3D voxel view
                {
                    std::string next_intent = "NOE";
                    if (danger > 0.25) next_intent = "CAUTION";
                    else if (v_cmd_enu_.z() > 0.55 || (target_z - p.z()) > 1.8) next_intent = "CLIMB";
                    else if (v_cmd_enu_.z() < -0.50 || (target_z - p.z()) < -1.8) next_intent = "DESCEND";
                    std::lock_guard<std::mutex> lk(state_mtx_);
                    intent_ = next_intent;
                }

                // Close-range 3D safety-bubble repulsion + vertical-only TTC pull-up (zero lateral kicks!)
                Eigen::Vector3d rep_raw;
                bool obs_below_now = false;
                {
                    std::lock_guard<std::mutex> lk(state_mtx_);
                    rep_raw = cached_rep_raw_;
                    obs_below_now = obs_below_drone_;
                }
                if (rep_raw.z() < 0.0) rep_raw.z() = 0.0;
                if (min_depth_filt_ >= 9.5) {
                    rep_raw.x() = 0.0;
                    rep_raw.y() = 0.0;
                }
                double ttc_u = 0.0;
                Eigen::Vector3d ttc_evade = Eigen::Vector3d::Zero();
                if (ttc_hold_s_ > 0.0) ttc_hold_s_ = std::max(0.0, ttc_hold_s_ - dt);
                const double ttc_act_dist = std::clamp(cur_spd * 0.90, 12.5, 20.5);
                const double ttc_thresh = mach_mode ? 1.32 : 1.08;
                if (depth_source_ == "mono_openvino" && cur_spd > 2.5 && min_depth_filt_ < ttc_act_dist) {
                    const double ttc = min_depth_filt_ / std::max(0.5, cur_spd);
                    ttc_u = std::clamp((ttc_thresh - ttc) / 0.55, 0.0, 1.0);
                    if (ttc_u > 0.01) {
                        const double u2 = ttc_u * ttc_u;
                        ttc_evade = Eigen::Vector3d(0.0, 0.0, (mach_mode ? 5.2 : 3.8) * u2);
                        if (ttc_u > 0.35) {
                            std::lock_guard<std::mutex> lk(state_mtx_);
                            intent_ = "EVADE";
                        }
                    }
                }
                const double rep_alpha = (ttc_u > 0.30) ? 0.42 : 0.20;
                rep_filt_ = (1.0 - rep_alpha) * rep_filt_ + rep_alpha * (rep_raw + ttc_evade);
                v_des += rep_filt_;
                if (p.z() < zg_here + 4.8) {
                    v_des.z() = std::max(v_des.z(), (zg_here + 5.2 - p.z()) * 1.4);
                } else if (p.z() > zg_here + 21.5 && !obs_below_now) {
                    v_des.z() = std::min(v_des.z(), -std::clamp((p.z() - (zg_here + 20.0)) * 1.4, 1.5, 3.2));
                }
                // Canopy-clear & blind-turn descent hold-off: never dive onto canopies or during sharp monocular corner turns
                const bool turning_blind = (std::abs(yaw_rate_ned_) > 0.35 || max_corner_theta > 0.35);
                if (obs_below_now || min_depth_filt_ < 17.5 || turning_blind) {
                    canopy_clear_hold_s_ = 0.85;
                } else if (canopy_clear_hold_s_ > 0.0) {
                    canopy_clear_hold_s_ = std::max(0.0, canopy_clear_hold_s_ - dt);
                }
                if (canopy_clear_hold_s_ > 0.0) {
                    v_des.z() = std::max(0.0, v_des.z());
                }
                if (p.z() > zg_here + 25.5 && !obs_below_now && min_depth_filt_ >= 14.0) {
                    v_des.z() = std::min(v_des.z(), 0.0);
                }
                const double vz_up = mach_mode ? 8.0 : (hyper_mode ? 7.2 : (fast_mode ? 6.2 : 5.0));
                const double vz_dn = mach_mode ? -3.6 : (hyper_mode ? -3.4 : (fast_mode ? -3.1 : -2.8));
                v_des.z() = std::clamp(v_des.z(), vz_dn, vz_up);
                {
                    std::lock_guard<std::mutex> lk(state_mtx_);
                    if (!has_v_des_smooth_) {
                        v_des_smooth_ = v_des;
                        has_v_des_smooth_ = true;
                    } else if (mach_mode) {
                        v_des_smooth_ = 0.62 * v_des_smooth_ + 0.38 * v_des;
                    } else {
                        v_des_smooth_ = 0.82 * v_des_smooth_ + 0.18 * v_des;
                    }
                }

                // Crisp vertical climb & guarded descent (computed first to feed 3D tilt-cone + thrust-sphere envelope)
                const double az_hi = (z_err > 1.0 || danger > 0.15) ? (mach_mode ? 8.0 : 7.0) : 5.5;
                const double az_lo = (!obs_below_now && z_err < -1.0) ? (mach_mode ? -4.0 : -3.6) : -3.0;
                const double a_des_z = std::clamp((v_des.z() - v_cmd_enu_.z()) / 0.18, az_lo, az_hi);
                const double da_z = a_des_z - a_cmd_enu_.z();
                a_cmd_enu_.z() += std::clamp(da_z, -16.0 * dt, 20.0 * dt);
                v_cmd_enu_.z() = std::clamp(v_cmd_enu_.z() + a_cmd_enu_.z() * dt, vz_dn, vz_up);

                // Asymmetric horizontal velocity filter coupled to 3D tilt cone (atan(1.05)=46.4 deg) AND total thrust sphere (18.5 m/s^2 = 1.88G)
                // Prevents both descent+braking flips and peak climb+braking motor saturation that cause PX4 attitude overshoot >62 deg.
                const bool is_braking = (v_des.head<2>().norm() + 2.5 < v_cmd_enu_.head<2>().norm()) || (danger > 0.25);
                const double tau_xy = is_braking ? 0.16 : (mach_mode ? 0.22 : (hyper_mode ? 0.22 : (fast_mode ? 0.22 : 0.26)));
                const double a_max_xy_base = is_braking ? 10.8 : (mach_mode ? 10.0 : (hyper_mode ? 9.5 : (fast_mode ? 8.5 : 6.5)));
                const double g_eff = std::max(5.0, 9.81 + a_cmd_enu_.z());
                const double a_tilt_cap = g_eff * 1.05;
                const double a_thrust_cap = std::sqrt(std::max(16.0, 18.5 * 18.5 - g_eff * g_eff));
                const double a_max_xy = std::min({a_max_xy_base, a_tilt_cap, a_thrust_cap});
                const double j_max_xy = is_braking ? 18.0 : (mach_mode ? 16.0 : (hyper_mode ? 15.0 : (fast_mode ? 14.0 : 12.0)));
                Eigen::Vector2d a_des_xy = (v_des.head<2>() - v_cmd_enu_.head<2>()) / tau_xy;
                const double a_xy_n = a_des_xy.norm();
                if (a_xy_n > a_max_xy) a_des_xy *= (a_max_xy / a_xy_n);
                Eigen::Vector2d da_xy = a_des_xy - a_cmd_enu_.head<2>();
                const double max_da_xy = j_max_xy * dt;
                if (da_xy.norm() > max_da_xy) a_cmd_enu_.head<2>() += da_xy * (max_da_xy / da_xy.norm());
                else a_cmd_enu_.head<2>() = a_des_xy;
                const double a_cmd_cap = std::min(a_tilt_cap, a_thrust_cap);
                const double a_cmd_n = a_cmd_enu_.head<2>().norm();
                if (a_cmd_n > a_cmd_cap) a_cmd_enu_.head<2>() *= (a_cmd_cap / a_cmd_n);
                v_cmd_enu_.head<2>() += a_cmd_enu_.head<2>() * dt;

                // Progressive yaw with 5 deg deadband (calm on straights, full 1.85 rad/s snap on >20 deg turns)
                const double yaw_look = mach_mode ? 20.0 : (hyper_mode ? 24.0 : (fast_mode ? 18.0 : 14.0));
                Eigen::Vector3d yaw_aim = path_copy.empty() ? Eigen::Vector3d(tgt.x(), tgt.y(), p.z()) : path_copy.back();
                for (const auto &wp : path_copy) {
                    if (std::hypot(wp.x() - p.x(), wp.y() - p.y()) >= yaw_look) {
                        yaw_aim = wp;
                        break;
                    }
                }
                const double des_yaw_ned = std::atan2(yaw_aim.x() - p.x(), yaw_aim.y() - p.y());
                double dyaw = std::atan2(std::sin(des_yaw_ned - yaw_cmd_ned_), std::cos(des_yaw_ned - yaw_cmd_ned_));
                const double abs_dy = std::abs(dyaw);
                const double dyaw_soft = (abs_dy > 0.035) ? std::copysign(abs_dy - 0.035, dyaw) : 0.0;
                const double max_yr = mach_mode ? 1.45 : (hyper_mode ? 1.00 : (fast_mode ? 0.90 : 0.60));
                const double max_ya = mach_mode ? 3.0 : (hyper_mode ? 2.2 : (fast_mode ? 2.0 : 1.25));
                const double t_yaw = std::clamp((abs_dy - 0.14) / 0.30, 0.0, 1.0);
                const double yaw_gain = (1.0 - t_yaw) * 0.60 + t_yaw * (mach_mode ? 1.50 : 1.25);
                const double des_yr = std::clamp(dyaw_soft * yaw_gain, -max_yr, max_yr);
                yaw_rate_ned_ += std::clamp(des_yr - yaw_rate_ned_, -max_ya * dt, max_ya * dt);
                yaw_cmd_ned_ += static_cast<float>(yaw_rate_ned_ * dt);

                sp.velocity = {static_cast<float>(v_cmd_enu_.y()), static_cast<float>(v_cmd_enu_.x()), static_cast<float>(-v_cmd_enu_.z())};
                sp.yaw = yaw_cmd_ned_;
                break;
            }

            case ValleyState::TERMINAL_STRIKE: {
                if (dist_goal <= impact_dist) {
                    RCLCPP_INFO(this->get_logger(), "IMPACT! dist=%.2fm total_dist=%.0fm yolo_hits=%d", dist_goal, dist_flown_m_, yolo_hits_);
                    transition_to(ValleyState::IMPACT, "direct strike achieved");
                    break;
                }
                {
                    std::lock_guard<std::mutex> lk(state_mtx_);
                    intent_ = "STRIKE";
                }
                // TRUE VISION-ONLY IBVS (Option A): ZERO ground-truth tgt_p / tgt_v used for steering!
                const double zg_here = voxel_map_.ground_z(p.x(), p.y());
                if (yolo_fresh()) {
                    ibvs_lost_s_ = 0.0;
                    // Camera intrinsics: HFOV=1.5708 rad (tan=1.0), aspect=360/480=0.75
                    const Eigen::Vector3d ray_cam_flu(1.0, -yolo_cx_norm_, -yolo_cy_norm_ * 0.75);
                    ibvs_last_dir_enu_ = (camera_R_enu_flu(R_enu_flu_) * ray_cam_flu).normalized();
                    const double az_err = std::atan(yolo_cx_norm_);
                    const double des_yr = std::clamp(az_err * 2.2, -1.8, 1.8);
                    yaw_cmd_ned_ += static_cast<float>(des_yr * dt);
                } else {
                    ibvs_lost_s_ += dt;
                    if (ibvs_lost_s_ > 0.50) {
                        transition_to(ValleyState::VILLAGE_ACQUIRE, "YOLO lock lost > 0.5s -> aborting dive to reacquire");
                        break;
                    }
                }
                const double term_spd = (yolo_bbox_frac_ > 0.25) ? 12.0 : 16.0;
                Eigen::Vector3d v_des = ibvs_last_dir_enu_ * term_spd;
                // Keep from diving into terrain far short of target when only flying by ray
                if (p.z() < zg_here + 1.0 && v_des.z() < 0.0) {
                    v_des.z() = 0.0;
                }
                // Smooth terminal strike slew (zero sudden velocity snaps!)
                const Eigen::Vector3d dv = v_des - v_cmd_enu_;
                const double max_dv = 18.0 * dt;
                if (dv.norm() > max_dv) v_cmd_enu_ += dv * (max_dv / dv.norm());
                else v_cmd_enu_ = v_des;
                sp.velocity = {static_cast<float>(v_cmd_enu_.y()), static_cast<float>(v_cmd_enu_.x()), static_cast<float>(-v_cmd_enu_.z())};
                sp.yaw = yaw_cmd_ned_;
                break;
            }

            case ValleyState::IMPACT:
                sp.position = {NAN, NAN, -static_cast<float>(std::max(1.2, p.z() - voxel_map_.ground_z(0.0, 0.0)))};
                sp.velocity = {0.0f, 0.0f, 0.0f};
                break;
        }

        sp.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        sp_pub_->publish(sp);

        std_msgs::msg::String sm;
        sm.data = valley_state_name(state_);
        state_pub_->publish(sm);

        // Drive yolo_detector idle gating: 0% CPU during cruise, full rate during TARGET_ACQUIRE/TERMINAL_STRIKE
        std_msgs::msg::String mm;
        if (state_ == ValleyState::TAKEOFF || state_ == ValleyState::VALLEY_3D_PLAN) {
            mm.data = "GPS_DENIED_TRANSIT";
        } else {
            mm.data = "TARGET_ACQUIRE";
        }
        mission_pub_->publish(mm);
    }

    std::string depth_source_;
    ValleyState state_ = ValleyState::TAKEOFF;
    bool is_armed_ = false, is_offboard_ = false, has_odom_ = false, has_gt_ = false;
    bool midas_ready_ = false, red_found_ = false, yolo_locked_ = false;
    bool ew_spoof_enable_ = true, use_yolo_ = true;
    int red_hits_ = 0, yolo_hits_ = 0, setpoint_counter_ = 0;
    double red_cx_norm_ = 0.0, yolo_cx_norm_ = 0.0, yolo_cy_norm_ = 0.0, yolo_bbox_frac_ = 0.0, yolo_conf_ = 0.0;
    double ibvs_lost_s_ = 0.0;
    Eigen::Vector3d ibvs_last_dir_enu_ = Eigen::Vector3d(1.0, 0.0, 0.0);
    std::array<double, 4> yolo_box_{0, 0, 0, 0};
    double pitch_rad_ = 0.0, cam_pitch_rad_ = 0.0, mono_scale_ = -1.0, mono_shift_ = -1e9, last_mono_sim_s_ = -1.0;
    bool use_gimbal_ = true;
    int mono_in_h_ = 256, mono_in_w_ = 256;
    bool mono_raw_rgb01_ = false;
    bool mono_invert_output_ = false;
    bool mono_is_metric_student_ = false;
    double mono_tof_gain_ = 1.0;
    double infer_ms_ = 0.0, plan_ms_ = 0.0, min_depth_ = 38.0, min_depth_filt_ = 38.0;
    int plan_tick_ = 0;
    double dist_flown_m_ = 0.0, transit_start_s_ = -1.0;
    double sim_time_s_ = 0.0, last_ctrl_sim_s_ = -1.0, last_nav_sim_s_ = -1.0, last_odom_sim_s_ = -1.0;
    bool has_sim_clock_ = false;
    double ew_spoof_start_s_ = 18.0, ew_spoof_rate_mps_ = 2.8;
    float yaw_cmd_ned_ = 1.5708f;
    double yaw_rate_ned_ = 0.0;
    double ttc_side_sign_ = 1.0, ttc_hold_s_ = 0.0;
    double canopy_clear_hold_s_ = 0.0;

    std::vector<Eigen::Vector2d> waypoints_;
    std::size_t wp_idx_ = 0;

    Eigen::Vector3d drone_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d drone_vel_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d gt_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_cmd_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d a_cmd_enu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_des_smooth_ = Eigen::Vector3d::Zero();
    bool has_v_des_smooth_ = false;
    bool obs_below_drone_ = false;
    cv::Point2f prev_rail_mid_{-1.0f, -1.0f};
    double last_ar_jitter_px_ = 0.0;
    Eigen::Vector3d rep_filt_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d cached_rep_raw_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d viz_fwd_ = Eigen::Vector3d(1.0, 0.0, 0.0);
    bool viz_fwd_init_ = false;
    Eigen::Matrix3d R_enu_flu_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d rgb_raw_p_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d rgb_R_flu_ = Eigen::Matrix3d::Identity();
    bool has_rgb_pose_ = false;
    double spline_alt_err_m_ = 0.0;
    Eigen::Vector2d vps_est_enu_ = Eigen::Vector2d::Zero();
    Eigen::Vector2d spoof_gnss_xy_ = Eigen::Vector2d::Zero();

    pursuit_guidance::LocalVoxelMap3D voxel_map_;
    pursuit_guidance::LocalVoxelMap3D plan_map_snap_;
    pursuit_vps::MapGeoConfig map_cfg_;
    pursuit_vps::GnssIntegrityMonitor ew_monitor_{2.5, 14.0, 22.0, 1.5};
    pursuit_vps::IntegrityStatus ew_status_;
    pursuit_vps::VpsNavFilter vps_nav_;
    double nav_err_m_ = 0.0;
    Eigen::Vector3d target_pos_enu_ = Eigen::Vector3d(-95.0, 82.0, -1.5);
    Eigen::Vector3d target_vel_enu_ = Eigen::Vector3d::Zero();
    bool has_target_pose_ = false;
    double last_target_pose_t_ = -1.0;
    cv::Mat sat_ref_gray_, last_rgb_, last_heatmap_;
    double vps_err_m_ = -1.0, vps_corr_ = 0.0, vps_psr_ = 0.0;
    bool vps_ok_ = false;
    std::vector<Eigen::Vector3d> path_;
    std::size_t locked_wp_idx_ = 99999;
    double last_replan_sim_s_ = -10.0;
    struct LidarPt { Eigen::Vector3d pos; double t; };
    std::vector<LidarPt> lidar_cloud_;
    std::vector<Eigen::Vector3d> cached_shells_;
    std::array<int, 2> min_uv_{-1, -1};
    std::string intent_ = "NOE";
    int cached_occ_count_ = 0;
    rclcpp::Time last_mono_time_{0, 0, RCL_ROS_TIME};
    rclcpp::Time last_yolo_time_{0, 0, RCL_ROS_TIME};

    ov::Core ov_core_;
    std::shared_ptr<ov::Model> ov_model_;
    ov::CompiledModel ov_compiled_;
    ov::InferRequest ov_req_;

    rclcpp::CallbackGroup::SharedPtr ctrl_cb_group_, sensor_cb_group_, plan_cb_group_, viz_cb_group_;
    std::mutex map_mtx_, state_mtx_, mono_mtx_;
    std::condition_variable mono_cv_;
    cv::Mat mono_pending_bgr_;
    std_msgs::msg::Header mono_pending_hdr_;
    Eigen::Vector3d mono_pending_p_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d mono_pending_R_ = Eigen::Matrix3d::Identity();
    double mono_pending_pitch_ = 0.0;
    bool mono_has_pending_ = false;
    std::atomic<bool> stop_mono_worker_{false};
    std::thread mono_worker_;
    rclcpp::TimerBase::SharedPtr plan_timer_, ctrl_timer_, viz_timer_;
    rclcpp::Subscription<rosgraph_msgs::msg::Clock>::SharedPtr clock_sub_;
    rclcpp::Publisher<OffboardControlMode>::SharedPtr ocm_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr sp_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr cmd_pub_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr target_vel_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr gimbal_roll_pub_, gimbal_pitch_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_pub_, mission_pub_, metrics_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_depth_pub_, debug_map_pub_, debug_vps_pub_, debug_fpv_ar_pub_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr status_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr gt_sub_, target_pose_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgb_sub_, depth_sub_, down_sub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr det_sub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ValleyPlannerNode>();
    rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 5);
    exec.add_node(node);
    exec.spin();
    rclcpp::shutdown();
    return 0;
}
