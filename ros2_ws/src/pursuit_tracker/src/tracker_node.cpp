#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>

#include "pursuit_tracker/sort_tracker.hpp"

#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

namespace {

cv::Scalar id_color(int id)
{
    static const cv::Scalar palette[] = {
        cv::Scalar(80, 220, 80),
        cv::Scalar(220, 140, 60),
        cv::Scalar(180, 80, 220),
        cv::Scalar(80, 160, 255),
        cv::Scalar(255, 120, 180),
        cv::Scalar(120, 220, 200),
    };
    return palette[id % 6];
}

}  // namespace

class TrackerNode : public rclcpp::Node
{
public:
    TrackerNode() : Node("tracker_node")
    {
        this->declare_parameter<double>("iou_threshold", 0.30);
        this->declare_parameter<double>("max_center_dist_ratio", 1.5);
        this->declare_parameter<int>("min_hits", 3);
        this->declare_parameter<int>("max_age", 20);
        this->declare_parameter<double>("process_noise", 1.0);
        this->declare_parameter<double>("measurement_noise", 10.0);
        this->declare_parameter<double>("min_motion_px_s", 15.0);
        this->declare_parameter<double>("min_lock_area", 2200.0);
        this->declare_parameter<bool>("require_motion_to_lock", true);
        this->declare_parameter<double>("static_lock_min_area", 3500.0);
        this->declare_parameter<std::string>("target_class", "car");

        target_pub_ = this->create_publisher<vision_msgs::msg::Detection2DArray>(
            "/tracker/target", 10);
        debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/tracker/debug_image", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());

        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            [this](const sensor_msgs::msg::Image::ConstSharedPtr msg) {
                std::lock_guard<std::mutex> lock(img_mutex_);
                latest_image_ = msg;
            });

        det_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            "/detector/detections", 10,
            std::bind(&TrackerNode::detections_callback, this, std::placeholders::_1));

        RCLCPP_INFO(this->get_logger(), "SORT TrackerNode ready (Eigen 8-state KF)");
    }

private:
    void detections_callback(const vision_msgs::msg::Detection2DArray::SharedPtr msg)
    {
        pursuit_tracker::TrackerConfig cfg;
        cfg.iou_threshold = static_cast<float>(
            this->get_parameter("iou_threshold").as_double());
        cfg.max_center_dist_ratio = static_cast<float>(
            this->get_parameter("max_center_dist_ratio").as_double());
        cfg.min_hits = static_cast<int>(
            this->get_parameter("min_hits").as_int());
        cfg.max_age = static_cast<int>(
            this->get_parameter("max_age").as_int());
        cfg.process_noise = static_cast<float>(
            this->get_parameter("process_noise").as_double());
        cfg.measurement_noise = static_cast<float>(
            this->get_parameter("measurement_noise").as_double());
        cfg.min_motion_px_s = static_cast<float>(
            this->get_parameter("min_motion_px_s").as_double());
        cfg.min_lock_area = static_cast<float>(
            this->get_parameter("min_lock_area").as_double());
        cfg.require_motion_to_lock = this->get_parameter("require_motion_to_lock").as_bool();
        cfg.static_lock_min_area = static_cast<float>(
            this->get_parameter("static_lock_min_area").as_double());
        cfg.target_class = this->get_parameter("target_class").as_string();

        // Compute dt from message timestamps (fallback to ~30 Hz)
        const rclcpp::Time stamp(msg->header.stamp);
        float dt = 1.0f / 30.0f;
        if (has_last_stamp_) {
            const double raw_dt = (stamp - last_stamp_).seconds();
            if (raw_dt > 1e-4 && raw_dt < 1.0) {
                dt = static_cast<float>(raw_dt);
            }
        }
        last_stamp_ = stamp;
        has_last_stamp_ = true;

        std::vector<pursuit_tracker::DetBox> dets;
        dets.reserve(msg->detections.size());
        for (const auto &d : msg->detections) {
            std::string cls = "car";
            float score = 0.0f;
            if (!d.results.empty()) {
                cls = d.results[0].hypothesis.class_id;
                score = static_cast<float>(d.results[0].hypothesis.score);
            }
            dets.push_back(pursuit_tracker::DetBox{
                static_cast<float>(d.bbox.center.position.x),
                static_cast<float>(d.bbox.center.position.y),
                static_cast<float>(d.bbox.size_x),
                static_cast<float>(d.bbox.size_y),
                score,
                cls
            });
        }

        const pursuit_tracker::KalmanBoxTracker *locked = tracker_.step(dets, dt, cfg);
        publish_target(msg->header, locked);
        publish_debug(msg->header, locked);
    }

    void publish_target(
        const std_msgs::msg::Header &header,
        const pursuit_tracker::KalmanBoxTracker *locked)
    {
        vision_msgs::msg::Detection2DArray out;
        out.header = header;

        if (locked != nullptr && locked->time_since_update <= 3) {
            vision_msgs::msg::Detection2D det;
            det.header = header;
            det.id = std::to_string(locked->id);
            det.bbox.center.position.x = locked->x(0);
            det.bbox.center.position.y = locked->x(1);
            det.bbox.size_x = locked->x(2);
            det.bbox.size_y = locked->x(3);

            vision_msgs::msg::ObjectHypothesisWithPose hyp;
            hyp.hypothesis.class_id = locked->class_id;
            hyp.hypothesis.score = locked->last_score;
            det.results.push_back(hyp);

            out.detections.push_back(det);
        }
        target_pub_->publish(out);
    }

    void publish_debug(
        const std_msgs::msg::Header &header,
        const pursuit_tracker::KalmanBoxTracker *locked)
    {
        if (debug_pub_->get_subscription_count() == 0) {
            return;
        }
        sensor_msgs::msg::Image::ConstSharedPtr img_msg;
        {
            std::lock_guard<std::mutex> lock(img_mutex_);
            img_msg = latest_image_;
        }
        if (!img_msg) {
            return;
        }

        cv_bridge::CvImageConstPtr cv_ptr;
        try {
            cv_ptr = cv_bridge::toCvShare(img_msg, "bgr8");
        } catch (const cv_bridge::Exception &e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
            return;
        }

        cv::Mat vis = cv_ptr->image.clone();
        for (const auto &trk : tracker_.tracks()) {
            const pursuit_tracker::Box2f r = trk.bbox();
            const cv::Rect rect(
                static_cast<int>(r.x), static_cast<int>(r.y),
                static_cast<int>(r.width), static_cast<int>(r.height));
            const bool is_locked = (locked != nullptr && trk.id == locked->id);
            const bool is_coasting = (trk.time_since_update > 0);

            cv::Scalar color = id_color(trk.id);
            int thickness = 2;
            std::string label = "#" + std::to_string(trk.id);
            if (!trk.confirmed) {
                label += " ?";
                thickness = 1;
            }
            if (is_coasting) {
                color = cv::Scalar(0, 220, 255);  // yellow = predicting through miss
                label += cv::format(" (coast %d)", trk.time_since_update);
            }
            if (is_locked) {
                color = cv::Scalar(255, 255, 0);  // cyan highlight for primary target
                thickness = 3;
                label = "[LOCKED #" + std::to_string(trk.id) + "]";
                if (is_coasting) {
                    label += cv::format(" coast %d", trk.time_since_update);
                }
            }

            cv::rectangle(vis, rect, color, thickness);
            cv::putText(vis, label,
                        cv::Point(rect.x, std::max(18, rect.y - 6)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.52, color, 2);

            // Velocity arrow (scaled 0.25 s lookahead)
            const cv::Point p0(static_cast<int>(trk.x(0)), static_cast<int>(trk.x(1)));
            const cv::Point p1(
                static_cast<int>(trk.x(0) + trk.x(4) * 0.25f),
                static_cast<int>(trk.x(1) + trk.x(5) * 0.25f));
            if (trk.speed_px_s() > 5.0f) {
                cv::arrowedLine(vis, p0, p1, color, 2, cv::LINE_AA, 0, 0.25);
            }
        }

        const std::string locked_str = (locked != nullptr)
            ? ("#" + std::to_string(locked->id))
            : "none";
        const std::string hud = cv::format(
            "SORT | tracks: %zu | locked: %s",
            tracker_.tracks().size(), locked_str.c_str());
        cv::rectangle(vis, cv::Rect(6, 6, 360, 26), cv::Scalar(0, 0, 0), -1);
        cv::putText(vis, hud, cv::Point(12, 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(0, 255, 255), 1);

        cv_bridge::CvImage out_msg;
        out_msg.header = header;
        out_msg.encoding = "bgr8";
        out_msg.image = vis;
        debug_pub_->publish(*out_msg.toImageMsg());
    }

    bool has_last_stamp_ = false;
    rclcpp::Time last_stamp_;
    pursuit_tracker::SortTracker tracker_;

    std::mutex img_mutex_;
    sensor_msgs::msg::Image::ConstSharedPtr latest_image_;

    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr det_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr target_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TrackerNode>());
    rclcpp::shutdown();
    return 0;
}
