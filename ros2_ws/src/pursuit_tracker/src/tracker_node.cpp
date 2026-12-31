#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/tracking.hpp>

#include "pursuit_tracker/sort_tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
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

// Compute a normalized 16x16 HxS color histogram from the inner 70% of box
// to minimize background asphalt contamination.
cv::Mat compute_hsv_hist(const cv::Mat &bgr, const cv::Rect &box)
{
    cv::Mat hist;
    if (bgr.empty() || box.width < 6 || box.height < 6) {
        return hist;
    }

    const int margin_x = static_cast<int>(box.width * 0.15);
    const int margin_y = static_cast<int>(box.height * 0.15);
    cv::Rect inner(
        box.x + margin_x,
        box.y + margin_y,
        std::max(4, box.width - 2 * margin_x),
        std::max(4, box.height - 2 * margin_y));
    inner &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (inner.width < 4 || inner.height < 4) {
        return hist;
    }

    cv::Mat hsv;
    cv::cvtColor(bgr(inner), hsv, cv::COLOR_BGR2HSV);

    // Mask low-saturation / dark pixels (asphalt, shadows) when enough colored pixels exist
    cv::Mat mask;
    cv::inRange(hsv, cv::Scalar(0, 30, 30), cv::Scalar(180, 255, 255), mask);
    const cv::Mat *use_mask = &mask;
    if (cv::countNonZero(mask) < 15) {
        use_mask = nullptr;
    }

    const int hist_size[] = {16, 16};
    const float h_range[] = {0.0f, 180.0f};
    const float s_range[] = {0.0f, 256.0f};
    const float *ranges[] = {h_range, s_range};
    const int channels[] = {0, 1};

    cv::calcHist(
        &hsv, 1, channels,
        (use_mask != nullptr) ? *use_mask : cv::Mat(),
        hist, 2, hist_size, ranges, true, false);
    if (!hist.empty()) {
        cv::normalize(hist, hist, 1.0, 0.0, cv::NORM_L1);
    }
    return hist;
}

float compare_hsv(const cv::Mat &ref_hist, const cv::Mat &cur_hist)
{
    if (ref_hist.empty() || cur_hist.empty()) {
        return 0.0f;
    }
    return static_cast<float>(cv::compareHist(ref_hist, cur_hist, cv::HISTCMP_CORREL));
}

pursuit_tracker::Box2f rect_to_box2f(const cv::Rect &r)
{
    return pursuit_tracker::Box2f{
        static_cast<float>(r.x),
        static_cast<float>(r.y),
        static_cast<float>(r.width),
        static_cast<float>(r.height)};
}

}  // namespace

class TrackerNode : public rclcpp::Node
{
public:
    TrackerNode() : Node("tracker_node")
    {
        // SORT + CMC parameters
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
        this->declare_parameter<bool>("enable_cmc", true);

        // Camera-driven CSRT terminal lock + HSV drift guard parameters
        this->declare_parameter<bool>("enable_csrt_lock", true);
        this->declare_parameter<double>("csrt_rate_hz", 20.0);
        this->declare_parameter<double>("hsv_min_corr", 0.35);
        this->declare_parameter<int>("max_hsv_bad_frames", 10);
        this->declare_parameter<double>("reanchor_iou_threshold", 0.25);
        this->declare_parameter<double>("reanchor_interval_s", 0.5);
        this->declare_parameter<double>("csrt_filter_lr", 0.005);
        this->declare_parameter<double>("max_unconfirmed_s", 2.5);
        this->declare_parameter<double>("reid_min_corr", 0.45);
        this->declare_parameter<bool>("show_hud_window", false);

        target_pub_ = this->create_publisher<vision_msgs::msg::Detection2DArray>(
            "/tracker/target", 10);
        debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/tracker/debug_image", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
        csrt_lock_pub_ = this->create_publisher<std_msgs::msg::Bool>(
            "/tracker/csrt_locked", rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local());
        dive_cmd_pub_ = this->create_publisher<std_msgs::msg::Bool>(
            "/guidance/dive_cmd", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
        publish_csrt_lock_state(false);

        guidance_state_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/guidance/state", 10,
            [this](const std_msgs::msg::String::SharedPtr msg) {
                std::lock_guard<std::mutex> lock(state_mutex_);
                guidance_state_ = msg->data;
            });

        handoff_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "/mission/handoff", 10,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                (void)msg;  // Preserve high-altitude aerial CSRT lock seamlessly into DIVE
            });

        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            std::bind(&TrackerNode::image_callback, this, std::placeholders::_1));

        det_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            "/detector/detections", 10,
            std::bind(&TrackerNode::detections_callback, this, std::placeholders::_1));

        RCLCPP_INFO(
            this->get_logger(),
            "TrackerNode ready (SORT+CMC acquire -> Camera-driven CSRT + HSV drift guard)");
    }

    ~TrackerNode() override
    {
        if (hud_window_open_) {
            cv::destroyWindow("FPV Terminal Lock HUD");
        }
    }

private:
    void publish_csrt_lock_state(bool locked)
    {
        std_msgs::msg::Bool msg;
        msg.data = locked;
        csrt_lock_pub_->publish(msg);
    }

    bool want_hud_window() const
    {
        return this->get_parameter("show_hud_window").as_bool() &&
               (std::getenv("DISPLAY") != nullptr);
    }

    void publish_dive_cmd(bool engage)
    {
        std_msgs::msg::Bool msg;
        msg.data = engage;
        dive_cmd_pub_->publish(msg);
    }

    static void on_hud_mouse(int event, int x, int y, int /*flags*/, void *userdata)
    {
        auto *self = static_cast<TrackerNode *>(userdata);
        if (self == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(self->input_mutex_);
        if (event == cv::EVENT_LBUTTONDOWN) {
            self->pending_click_ = true;
            self->pending_click_pt_ = cv::Point(x, y);
        } else if (event == cv::EVENT_RBUTTONDOWN) {
            self->pending_clear_ = true;
        }
    }

    void draw_tactical_overlay(cv::Mat &vis, const std::string &gstate)
    {
        const int w = vis.cols;
        const int h = vis.rows;
        // Bottom keybar
        cv::rectangle(vis, cv::Rect(0, h - 24, w, 24), cv::Scalar(0, 0, 0), -1);
        cv::putText(
            vis,
            "[L-Click] Lock | [R-Click/C] Clear | [D/Space] Dive/Abort",
            cv::Point(10, h - 7),
            cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(200, 200, 200), 1);

        if (gstate == "DIVE" || gstate == "INTERCEPT_3D") {
            const cv::Scalar red(40, 40, 255);
            const int len = 36;
            const int pad = 16;
            cv::line(vis, {pad, pad}, {pad + len, pad}, red, 3);
            cv::line(vis, {pad, pad}, {pad, pad + len}, red, 3);
            cv::line(vis, {w - pad, pad}, {w - pad - len, pad}, red, 3);
            cv::line(vis, {w - pad, pad}, {w - pad, pad + len}, red, 3);
            cv::line(vis, {pad, h - 32}, {pad + len, h - 32}, red, 3);
            cv::line(vis, {pad, h - 32}, {pad, h - 32 - len}, red, 3);
            cv::line(vis, {w - pad, h - 32}, {w - pad - len, h - 32}, red, 3);
            cv::line(vis, {w - pad, h - 32}, {w - pad, h - 32 - len}, red, 3);
            if (((hud_frame_count_ / 10) % 2) == 0) {
                const char *banner = (gstate == "INTERCEPT_3D")
                    ? "3D INTERCEPT ACTIVE"
                    : "TERMINAL DIVE ACTIVE";
                cv::rectangle(vis, cv::Rect(w / 2 - 140, 40, 280, 28), cv::Scalar(0, 0, 180), -1);
                cv::putText(
                    vis, banner,
                    cv::Point(w / 2 - 122, 60),
                    cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(255, 255, 255), 2);
            }
        } else if (gstate == "IMPACT" || gstate == "SPLASH") {
            const char *banner = (gstate == "SPLASH")
                ? "*** SPLASH! TARGET DESTROYED ***"
                : "*** IMPACT! (Press D to reset) ***";
            cv::rectangle(vis, cv::Rect(w / 2 - 210, h / 2 - 26, 420, 46), cv::Scalar(0, 0, 200), -1);
            cv::putText(
                vis, banner,
                cv::Point(w / 2 - 196, h / 2 + 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.66, cv::Scalar(255, 255, 255), 2);
        }
    }

    void show_hud(cv::Mat &vis)
    {
        if (!hud_window_open_) {
            cv::namedWindow("FPV Terminal Lock HUD", cv::WINDOW_NORMAL);
            cv::resizeWindow("FPV Terminal Lock HUD", 960, 720);
            cv::setMouseCallback("FPV Terminal Lock HUD", TrackerNode::on_hud_mouse, this);
            hud_window_open_ = true;
        }
        cv::imshow("FPV Terminal Lock HUD", vis);
        const int key = cv::waitKey(1) & 0xFF;
        if (key == 'd' || key == 'D' || key == ' ') {
            dive_armed_ = !dive_armed_;
            publish_dive_cmd(dive_armed_);
            RCLCPP_INFO(
                this->get_logger(),
                "Operator hotkey D -> dive_cmd=%s", dive_armed_ ? "ENGAGE" : "ABORT/RESET");
        } else if (key == 'c' || key == 'C') {
            {
                std::lock_guard<std::mutex> lock(input_mutex_);
                pending_clear_ = true;
            }
            if (dive_armed_) {
                dive_armed_ = false;
                publish_dive_cmd(false);
            }
        }
    }
    void init_csrt_locked(
        const cv::Mat &bgr,
        const cv::Rect &box_full,
        int id,
        const std::string &cls,
        const rclcpp::Time &stamp)
    {
        cv::Mat half_bgr;
        cv::resize(bgr, half_bgr, cv::Size(), 0.5, 0.5, cv::INTER_AREA);

        cv::Rect box_half(
            static_cast<int>(std::round(box_full.x * 0.5)),
            static_cast<int>(std::round(box_full.y * 0.5)),
            std::max(6, static_cast<int>(std::round(box_full.width * 0.5))),
            std::max(6, static_cast<int>(std::round(box_full.height * 0.5))));
        box_half &= cv::Rect(0, 0, half_bgr.cols, half_bgr.rows);
        if (box_half.width < 6 || box_half.height < 6) {
            return;
        }

        cv::TrackerCSRT::Params params;
        params.template_size = 128.0f;
        params.use_hog = true;
        params.use_color_names = true;
        params.use_gray = true;
        params.filter_lr = static_cast<float>(
            this->get_parameter("csrt_filter_lr").as_double());

        csrt_tracker_ = cv::TrackerCSRT::create(params);
        csrt_tracker_->init(half_bgr, box_half);
        csrt_box_ = box_full;
        csrt_id_ = id;
        csrt_class_ = cls;
        csrt_active_ = true;
        csrt_bad_hsv_streak_ = 0;
        last_reanchor_stamp_ = stamp;
        has_last_reanchor_stamp_ = true;
        last_yolo_confirm_stamp_ = stamp;
        has_yolo_confirm_stamp_ = true;
    }

    void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        {
            std::lock_guard<std::mutex> lock(img_mutex_);
            latest_image_ = msg;
        }

        const bool enable_csrt = this->get_parameter("enable_csrt_lock").as_bool();
        if (!enable_csrt) {
            return;
        }

        const double csrt_rate_hz = std::max(5.0, this->get_parameter("csrt_rate_hz").as_double());
        const double min_period_s = 1.0 / csrt_rate_hz;
        const float hsv_min_corr = static_cast<float>(
            this->get_parameter("hsv_min_corr").as_double());
        const int max_hsv_bad_frames = static_cast<int>(
            this->get_parameter("max_hsv_bad_frames").as_int());
        const double max_unconfirmed_s =
            this->get_parameter("max_unconfirmed_s").as_double();

        cv::Mat frame_bgr;
        try {
            frame_bgr = cv_bridge::toCvShare(msg, "bgr8")->image;
        } catch (const cv_bridge::Exception &e) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 5000,
                "cv_bridge exception: %s", e.what());
            return;
        }
        if (frame_bgr.empty()) {
            return;
        }

        const rclcpp::Time stamp(msg->header.stamp);

        // Handle operator click-to-lock / clear lock events first
        bool do_click = false;
        bool do_clear = false;
        cv::Point click_pt;
        {
            std::lock_guard<std::mutex> lock(input_mutex_);
            if (pending_clear_) {
                do_clear = true;
                pending_clear_ = false;
            }
            if (pending_click_) {
                do_click = true;
                click_pt = pending_click_pt_;
                pending_click_ = false;
            }
        }
        if (do_clear) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            csrt_active_ = false;
            has_reid_signature_ = false;
            csrt_tracker_.release();
            ref_hsv_hist_.release();
            publish_csrt_lock_state(false);
            if (dive_armed_) {
                dive_armed_ = false;
                publish_dive_cmd(false);
            }
            RCLCPP_INFO(this->get_logger(), "Operator cleared lock");
        }
        if (do_click) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            cv::Rect manual_box(click_pt.x - 28, click_pt.y - 22, 56, 44);
            std::string cls = "car";
            float best_d = 45.0f;
            for (const auto &d : last_dets_) {
                const float dist = std::hypot(d.cx - click_pt.x, d.cy - click_pt.y);
                if (dist < best_d) {
                    best_d = dist;
                    manual_box = cv::Rect(
                        static_cast<int>(d.cx - d.w * 0.5f),
                        static_cast<int>(d.cy - d.h * 0.5f),
                        std::max(14, static_cast<int>(d.w)),
                        std::max(14, static_cast<int>(d.h)));
                    cls = d.class_id;
                }
            }
            manual_box &= cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
            if (manual_box.width >= 14 && manual_box.height >= 14) {
                const cv::Mat hist = compute_hsv_hist(frame_bgr, manual_box);
                const int mid = next_manual_id_++;
                ref_hsv_hist_ = hist;
                has_reid_signature_ = !hist.empty();
                reid_id_ = mid;
                csrt_reanchors_ = 0;
                reanchor_flash_frames_ = 6;
                init_csrt_locked(frame_bgr, manual_box, mid, cls, stamp);
                publish_csrt_lock_state(true);
                RCLCPP_INFO(
                    this->get_logger(),
                    "Operator CLICK-LOCKED #%d at (%d,%d) [%dx%d]",
                    mid, click_pt.x, click_pt.y, manual_box.width, manual_box.height);
            }
        }

        cv::Rect pub_box;
        int pub_id = -1;
        std::string pub_class;
        float pub_hsv = 0.0f;
        int pub_bad_streak = 0;
        int pub_reanchors = 0;
        int flash_left = 0;
        int reid_flash_left = 0;
        double pub_unconf_s = 0.0;
        float fps_hz = 0.0f;
        bool should_publish = false;
        bool show_idle_hud = false;

        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (!csrt_active_ || csrt_tracker_.empty()) {
                if (want_hud_window()) {
                    const double since_hud = has_last_idle_hud_stamp_
                        ? (stamp - last_idle_hud_stamp_).seconds()
                        : 1.0;
                    if (since_hud >= 1.0 / 30.0) {
                        last_idle_hud_stamp_ = stamp;
                        has_last_idle_hud_stamp_ = true;
                        show_idle_hud = true;
                    }
                }
            } else {

            if (has_last_csrt_stamp_) {
                const double elapsed = (stamp - last_csrt_stamp_).seconds();
                if (elapsed >= 0.0 && elapsed < min_period_s) {
                    return;
                }
                if (elapsed > 1e-4 && elapsed < 2.0) {
                    const float inst_hz = static_cast<float>(1.0 / elapsed);
                    csrt_fps_ema_ = (csrt_fps_ema_ <= 0.0f)
                        ? inst_hz
                        : (0.85f * csrt_fps_ema_ + 0.15f * inst_hz);
                }
            }
            last_csrt_stamp_ = stamp;
            has_last_csrt_stamp_ = true;

            cv::Mat half_bgr;
            cv::resize(frame_bgr, half_bgr, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
            cv::Rect rect_half;
            const bool ok = csrt_tracker_->update(half_bgr, rect_half);

            const cv::Rect full_box(
                rect_half.x * 2,
                rect_half.y * 2,
                rect_half.width * 2,
                rect_half.height * 2);
            const float cx = full_box.x + full_box.width * 0.5f;
            const float cy = full_box.y + full_box.height * 0.5f;
            const bool in_bounds =
                (full_box.width >= 10 && full_box.height >= 10 &&
                 full_box.width <= 440 && full_box.height <= 380 &&
                 cx >= 0.0f && cx < static_cast<float>(frame_bgr.cols) &&
                 cy >= 0.0f && cy < static_cast<float>(frame_bgr.rows));

            const cv::Rect clamped = full_box & cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
            const cv::Mat cur_hist = compute_hsv_hist(frame_bgr, clamped);
            const float hsv_corr = compare_hsv(ref_hsv_hist_, cur_hist);
            last_hsv_corr_ = hsv_corr;

            if (ok && in_bounds && hsv_corr >= hsv_min_corr) {
                csrt_bad_hsv_streak_ = 0;
            } else {
                csrt_bad_hsv_streak_++;
            }

            const double unconfirmed_s = has_yolo_confirm_stamp_
                ? std::max(0.0, (stamp - last_yolo_confirm_stamp_).seconds())
                : 0.0;
            const bool in_dive = (guidance_state_ == "DIVE");

            if (!ok || !in_bounds || csrt_bad_hsv_streak_ >= max_hsv_bad_frames ||
                (!in_dive && unconfirmed_s > max_unconfirmed_s))
            {
                RCLCPP_INFO(
                    this->get_logger(),
                    "CSRT lock released (ok=%d, in_bounds=%d, hsv=%.2f, streak=%d, unconf=%.1fs) -> RE-ID/ACQUIRE",
                    ok ? 1 : 0, in_bounds ? 1 : 0, hsv_corr, csrt_bad_hsv_streak_, unconfirmed_s);
                csrt_active_ = false;
                csrt_tracker_.release();
                publish_csrt_lock_state(false);
                return;
            }

            csrt_box_ = full_box;
            pub_box = csrt_box_;
            pub_id = csrt_id_;
            pub_class = csrt_class_;
            pub_hsv = hsv_corr;
            pub_bad_streak = csrt_bad_hsv_streak_;
            pub_reanchors = csrt_reanchors_;
            pub_unconf_s = unconfirmed_s;
            if (reanchor_flash_frames_ > 0) {
                flash_left = reanchor_flash_frames_;
                reanchor_flash_frames_--;
            }
            if (reid_snap_flash_frames_ > 0) {
                reid_flash_left = reid_snap_flash_frames_;
                reid_snap_flash_frames_--;
            }
            fps_hz = csrt_fps_ema_;
            should_publish = true;
            }
        }

        if (show_idle_hud) {
            cv::Mat vis = frame_bgr.clone();
            cv::rectangle(vis, cv::Rect(6, 6, 420, 26), cv::Scalar(0, 0, 0), -1);
            cv::putText(
                vis, "ACQUIRE | Click any target to lock",
                cv::Point(12, 24),
                cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(0, 255, 255), 1);
            std::string gstate;
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                gstate = guidance_state_;
            }
            hud_frame_count_++;
            draw_tactical_overlay(vis, gstate);
            show_hud(vis);
            return;
        }

        if (should_publish) {
            vision_msgs::msg::Detection2DArray out;
            out.header = msg->header;

            vision_msgs::msg::Detection2D det;
            det.header = msg->header;
            det.id = std::to_string(pub_id);
            det.bbox.center.position.x = pub_box.x + pub_box.width * 0.5;
            det.bbox.center.position.y = pub_box.y + pub_box.height * 0.5;
            det.bbox.size_x = pub_box.width;
            det.bbox.size_y = pub_box.height;

            vision_msgs::msg::ObjectHypothesisWithPose hyp;
            hyp.hypothesis.class_id = pub_class;
            hyp.hypothesis.score = std::clamp(static_cast<double>(pub_hsv), 0.30, 0.99);
            det.results.push_back(hyp);
            out.detections.push_back(det);
            target_pub_->publish(out);

            if (debug_pub_->get_subscription_count() > 0 || want_hud_window()) {
                publish_csrt_debug(
                    msg->header, frame_bgr, pub_box, pub_id, pub_hsv,
                    pub_bad_streak, pub_reanchors, flash_left, reid_flash_left,
                    pub_unconf_s, fps_hz, hsv_min_corr);
            }
        }
    }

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
        const bool enable_cmc = this->get_parameter("enable_cmc").as_bool();
        const bool enable_csrt = this->get_parameter("enable_csrt_lock").as_bool();
        const float hsv_min_corr = static_cast<float>(
            this->get_parameter("hsv_min_corr").as_double());
        const float reanchor_iou = static_cast<float>(
            this->get_parameter("reanchor_iou_threshold").as_double());
        const double reanchor_interval_s =
            this->get_parameter("reanchor_interval_s").as_double();
        const float reid_min_corr = static_cast<float>(
            this->get_parameter("reid_min_corr").as_double());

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

        // Grab latest BGR frame for CMC + CSRT init / HSV re-anchor check
        cv::Mat frame_bgr;
        cv::Mat curr_gray_half;
        {
            sensor_msgs::msg::Image::ConstSharedPtr img_msg;
            {
                std::lock_guard<std::mutex> lock(img_mutex_);
                img_msg = latest_image_;
            }
            if (img_msg) {
                try {
                    frame_bgr = cv_bridge::toCvShare(img_msg, "bgr8")->image;
                    if (enable_cmc && !frame_bgr.empty()) {
                        cv::Mat gray;
                        cv::cvtColor(frame_bgr, gray, cv::COLOR_BGR2GRAY);
                        cv::resize(gray, curr_gray_half, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
                    }
                } catch (const cv_bridge::Exception &) {
                    // Already throttled in image_callback
                }
            }
        }

        // 1. Background-only optical-flow CMC before SORT step
        last_cmc_dx_ = 0.0f;
        last_cmc_dy_ = 0.0f;
        if (enable_cmc && !curr_gray_half.empty() && !prev_gray_half_.empty() &&
            curr_gray_half.size() == prev_gray_half_.size() && !tracker_.tracks().empty())
        {
            cv::Mat bg_mask(prev_gray_half_.size(), CV_8UC1, cv::Scalar(255));
            for (const auto &trk : tracker_.tracks()) {
                const pursuit_tracker::Box2f b = trk.bbox();
                const int pad = 8;
                const int x1 = std::max(0, static_cast<int>(b.x * 0.5f) - pad);
                const int y1 = std::max(0, static_cast<int>(b.y * 0.5f) - pad);
                const int x2 = std::min(bg_mask.cols, static_cast<int>((b.x + b.width) * 0.5f) + pad);
                const int y2 = std::min(bg_mask.rows, static_cast<int>((b.y + b.height) * 0.5f) + pad);
                if (x2 > x1 && y2 > y1) {
                    cv::rectangle(bg_mask, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0), -1);
                }
            }

            std::vector<cv::Point2f> prev_pts;
            cv::goodFeaturesToTrack(prev_gray_half_, prev_pts, 80, 0.02, 12.0, bg_mask);
            if (prev_pts.size() >= 8) {
                std::vector<cv::Point2f> curr_pts;
                std::vector<unsigned char> status;
                std::vector<float> err;
                cv::calcOpticalFlowPyrLK(
                    prev_gray_half_, curr_gray_half, prev_pts, curr_pts, status, err);

                std::vector<cv::Point2f> good_prev;
                std::vector<cv::Point2f> good_curr;
                for (size_t i = 0; i < status.size(); ++i) {
                    if (status[i]) {
                        good_prev.push_back(prev_pts[i]);
                        good_curr.push_back(curr_pts[i]);
                    }
                }
                if (good_prev.size() >= 8) {
                    cv::Mat inliers;
                    const cv::Mat M = cv::estimateAffinePartial2D(
                        good_prev, good_curr, inliers, cv::RANSAC, 3.0);
                    if (!M.empty() && !inliers.empty() && cv::countNonZero(inliers) >= 8) {
                        const float a00 = static_cast<float>(M.at<double>(0, 0));
                        const float a01 = static_cast<float>(M.at<double>(0, 1));
                        const float tx = static_cast<float>(M.at<double>(0, 2)) * 2.0f;
                        const float a10 = static_cast<float>(M.at<double>(1, 0));
                        const float a11 = static_cast<float>(M.at<double>(1, 1));
                        const float ty = static_cast<float>(M.at<double>(1, 2)) * 2.0f;
                        const float scale = std::hypot(a00, a10);
                        if (std::hypot(tx, ty) < 90.0f && scale >= 0.85f && scale <= 1.15f) {
                            tracker_.apply_camera_motion(a00, a01, tx, a10, a11, ty);
                            last_cmc_dx_ = tx;
                            last_cmc_dy_ = ty;
                        }
                    }
                }
            }
        }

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

        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            last_dets_ = dets;
        }

        if (!curr_gray_half.empty()) {
            prev_gray_half_ = curr_gray_half.clone();
        }

        // 2. Coordinate with Camera-Driven CSRT Terminal Lock + Global HSV Re-ID
        if (enable_csrt && !frame_bgr.empty()) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (csrt_active_) {
                const pursuit_tracker::Box2f csrt_b = rect_to_box2f(csrt_box_);
                const float csrt_cx = csrt_box_.x + csrt_box_.width * 0.5f;
                const float csrt_cy = csrt_box_.y + csrt_box_.height * 0.5f;
                const float csrt_scale = std::max(
                    1.0f, static_cast<float>(std::max(csrt_box_.width, csrt_box_.height)));

                // 2a. Local overlapping YOLO confirmation / re-anchor
                float best_local_score = -1.0f;
                float best_local_hsv = 0.0f;
                int best_local_idx = -1;
                cv::Mat best_local_hist;
                for (size_t i = 0; i < dets.size(); ++i) {
                    if (!cfg.target_class.empty() && dets[i].class_id != cfg.target_class) {
                        continue;
                    }
                    const float iou = pursuit_tracker::compute_iou(csrt_b, dets[i].to_rect());
                    const float dist = std::hypot(dets[i].cx - csrt_cx, dets[i].cy - csrt_cy);
                    if (iou < reanchor_iou && dist > 1.2f * csrt_scale) {
                        continue;
                    }
                    cv::Rect det_rect(
                        static_cast<int>(dets[i].cx - dets[i].w * 0.5f),
                        static_cast<int>(dets[i].cy - dets[i].h * 0.5f),
                        static_cast<int>(dets[i].w),
                        static_cast<int>(dets[i].h));
                    det_rect &= cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
                    if (det_rect.width < 10 || det_rect.height < 10) {
                        continue;
                    }
                    const cv::Mat cand_hist = compute_hsv_hist(frame_bgr, det_rect);
                    const float hsv_sim = compare_hsv(ref_hsv_hist_, cand_hist);
                    if (hsv_sim < hsv_min_corr) {
                        continue;
                    }
                    const float match_score = iou + 0.5f * hsv_sim;
                    if (match_score > best_local_score) {
                        best_local_score = match_score;
                        best_local_hsv = hsv_sim;
                        best_local_idx = static_cast<int>(i);
                        best_local_hist = cand_hist;
                    }
                }

                if (best_local_idx >= 0) {
                    last_yolo_confirm_stamp_ = stamp;
                    has_yolo_confirm_stamp_ = true;
                    const double since_reanchor = has_last_reanchor_stamp_
                        ? (stamp - last_reanchor_stamp_).seconds()
                        : 999.0;
                    if (since_reanchor >= reanchor_interval_s) {
                        const auto &d = dets[best_local_idx];
                        const cv::Rect det_rect(
                            static_cast<int>(d.cx - d.w * 0.5f),
                            static_cast<int>(d.cy - d.h * 0.5f),
                            std::max(10, static_cast<int>(d.w)),
                            std::max(10, static_cast<int>(d.h)));
                        init_csrt_locked(frame_bgr, det_rect, csrt_id_, d.class_id, stamp);
                        if (best_local_hsv >= 0.65f && !ref_hsv_hist_.empty() && !best_local_hist.empty()) {
                            ref_hsv_hist_ = 0.97 * ref_hsv_hist_ + 0.03 * best_local_hist;
                            cv::normalize(ref_hsv_hist_, ref_hsv_hist_, 1.0, 0.0, cv::NORM_L1);
                        }
                        csrt_reanchors_++;
                        reanchor_flash_frames_ = 4;
                    }
                } else {
                    // 2b. Global HSV Re-ID rescue when unconfirmed >= 1.0 s (drifted off car)
                    const double unconfirmed_s = has_yolo_confirm_stamp_
                        ? std::max(0.0, (stamp - last_yolo_confirm_stamp_).seconds())
                        : 0.0;
                    if (unconfirmed_s >= 1.0 && !ref_hsv_hist_.empty()) {
                        float best_reid_hsv = -1.0f;
                        int best_reid_idx = -1;
                        for (size_t i = 0; i < dets.size(); ++i) {
                            if (!cfg.target_class.empty() && dets[i].class_id != cfg.target_class) {
                                continue;
                            }
                            if (dets[i].w < 14.0f || dets[i].h < 14.0f) {
                                continue;
                            }
                            cv::Rect det_rect(
                                static_cast<int>(dets[i].cx - dets[i].w * 0.5f),
                                static_cast<int>(dets[i].cy - dets[i].h * 0.5f),
                                static_cast<int>(dets[i].w),
                                static_cast<int>(dets[i].h));
                            det_rect &= cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
                            if (det_rect.width < 14 || det_rect.height < 14) {
                                continue;
                            }
                            const float hsv_sim = compare_hsv(
                                ref_hsv_hist_, compute_hsv_hist(frame_bgr, det_rect));
                            if (hsv_sim >= reid_min_corr && hsv_sim > best_reid_hsv) {
                                best_reid_hsv = hsv_sim;
                                best_reid_idx = static_cast<int>(i);
                            }
                        }
                        if (best_reid_idx >= 0) {
                            const auto &d = dets[best_reid_idx];
                            const cv::Rect det_rect(
                                static_cast<int>(d.cx - d.w * 0.5f),
                                static_cast<int>(d.cy - d.h * 0.5f),
                                std::max(14, static_cast<int>(d.w)),
                                std::max(14, static_cast<int>(d.h)));
                            init_csrt_locked(frame_bgr, det_rect, csrt_id_, d.class_id, stamp);
                            csrt_reanchors_++;
                            reid_snap_flash_frames_ = 8;
                            RCLCPP_INFO(
                                this->get_logger(),
                                "CSRT global Re-ID rescue snap on #%d (hsv=%.2f)",
                                csrt_id_, best_reid_hsv);
                        }
                    }
                }
                // image_callback owns publishing /tracker/target and /tracker/debug_image while locked
                return;
            }

            // 2c. 1-frame Global HSV Re-ID snap-back when CSRT is inactive
            if (has_reid_signature_ && !ref_hsv_hist_.empty()) {
                float best_reid_hsv = -1.0f;
                int best_reid_idx = -1;
                for (size_t i = 0; i < dets.size(); ++i) {
                    if (!cfg.target_class.empty() && dets[i].class_id != cfg.target_class) {
                        continue;
                    }
                    if (dets[i].w < 14.0f || dets[i].h < 14.0f) {
                        continue;
                    }
                    cv::Rect det_rect(
                        static_cast<int>(dets[i].cx - dets[i].w * 0.5f),
                        static_cast<int>(dets[i].cy - dets[i].h * 0.5f),
                        static_cast<int>(dets[i].w),
                        static_cast<int>(dets[i].h));
                    det_rect &= cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
                    if (det_rect.width < 14 || det_rect.height < 14) {
                        continue;
                    }
                    const float hsv_sim = compare_hsv(
                        ref_hsv_hist_, compute_hsv_hist(frame_bgr, det_rect));
                    if (hsv_sim >= reid_min_corr && hsv_sim > best_reid_hsv) {
                        best_reid_hsv = hsv_sim;
                        best_reid_idx = static_cast<int>(i);
                    }
                }
                if (best_reid_idx >= 0) {
                    const auto &d = dets[best_reid_idx];
                    const cv::Rect det_rect(
                        static_cast<int>(d.cx - d.w * 0.5f),
                        static_cast<int>(d.cy - d.h * 0.5f),
                        std::max(14, static_cast<int>(d.w)),
                        std::max(14, static_cast<int>(d.h)));
                    init_csrt_locked(frame_bgr, det_rect, reid_id_, d.class_id, stamp);
                    publish_csrt_lock_state(true);
                    csrt_reanchors_++;
                    reid_snap_flash_frames_ = 8;
                    RCLCPP_INFO(
                        this->get_logger(),
                        "CSRT 1-frame Re-ID re-acquired #%d (hsv=%.2f)",
                        reid_id_, best_reid_hsv);
                    return;
                }
            }

            // ACQUIRE mode -> engage CSRT terminal lock on first confirmed fresh YOLO track
            if (locked != nullptr && locked->confirmed && locked->time_since_update == 0 &&
                locked->x(2) >= 14.0f && locked->x(3) >= 14.0f)
            {
                const pursuit_tracker::Box2f b = locked->bbox();
                cv::Rect box(
                    static_cast<int>(b.x),
                    static_cast<int>(b.y),
                    static_cast<int>(b.width),
                    static_cast<int>(b.height));
                box &= cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
                if (box.width >= 14 && box.height >= 14) {
                    const cv::Mat hist = compute_hsv_hist(frame_bgr, box);
                    if (!hist.empty()) {
                        ref_hsv_hist_ = hist;
                        has_reid_signature_ = true;
                        reid_id_ = locked->id;
                        csrt_reanchors_ = 0;
                        reanchor_flash_frames_ = 4;
                        init_csrt_locked(frame_bgr, box, locked->id, locked->class_id, stamp);
                        publish_csrt_lock_state(true);
                        RCLCPP_INFO(
                            this->get_logger(),
                            "CSRT terminal lock ENGAGED on #%d (%dx%d)",
                            locked->id, box.width, box.height);
                    }
                }
            }
        }

        // Fallback / ACQUIRE publishing via SORT
        publish_sort_target(msg->header, locked);
        publish_sort_debug(msg->header, locked, frame_bgr);
    }

    void publish_sort_target(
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

    void publish_csrt_debug(
        const std_msgs::msg::Header &header,
        const cv::Mat &frame_bgr,
        const cv::Rect &box,
        int id,
        float hsv_corr,
        int bad_streak,
        int reanchors,
        int flash_left,
        int reid_flash_left,
        double unconf_s,
        float fps_hz,
        float hsv_min_corr)
    {
        cv::Mat vis = frame_bgr.clone();
        cv::Scalar color(80, 255, 80);  // green = solid CSRT lock
        std::string label = cv::format("[CSRT #%d | HSV %.2f]", id, hsv_corr);
        if (reid_flash_left > 0) {
            color = cv::Scalar(0, 140, 255);  // orange = global Re-ID snap-back
            label = cv::format("[CSRT #%d RE-ID SNAP]", id);
        } else if (flash_left > 0) {
            color = cv::Scalar(255, 255, 0);  // cyan = fresh YOLO re-anchor
            label = cv::format("[CSRT #%d RE-ANCHOR]", id);
        } else if (hsv_corr < hsv_min_corr || bad_streak > 0) {
            color = cv::Scalar(0, 220, 255);  // yellow = possible drift warning
            label = cv::format("[CSRT #%d DRIFT? %.2f]", id, hsv_corr);
        }

        cv::rectangle(vis, box, color, 3);
        cv::putText(
            vis, label, cv::Point(box.x, std::max(20, box.y - 6)),
            cv::FONT_HERSHEY_SIMPLEX, 0.52, color, 2);

        // Crosshair at target center
        const cv::Point c(box.x + box.width / 2, box.y + box.height / 2);
        cv::drawMarker(vis, c, color, cv::MARKER_CROSS, 14, 2);

        const std::string hud = cv::format(
            "CSRT-LOCK | id:#%d | hsv:%.2f | unconf:%.1fs | re:%d | %.1f Hz",
            id, hsv_corr, unconf_s, reanchors, fps_hz);
        cv::rectangle(vis, cv::Rect(6, 6, 560, 26), cv::Scalar(0, 0, 0), -1);
        cv::putText(
            vis, hud, cv::Point(12, 24),
            cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(80, 255, 80), 1);

        std::string gstate;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            gstate = guidance_state_;
        }
        hud_frame_count_++;
        draw_tactical_overlay(vis, gstate);

        const bool want_ros = (debug_pub_->get_subscription_count() > 0);
        const bool want_win = want_hud_window();
        if (want_ros) {
            cv_bridge::CvImage out_msg;
            out_msg.header = header;
            out_msg.encoding = "bgr8";
            out_msg.image = vis;
            debug_pub_->publish(*out_msg.toImageMsg());
        }
        if (want_win) {
            show_hud(vis);
        }
    }

    void publish_sort_debug(
        const std_msgs::msg::Header &header,
        const pursuit_tracker::KalmanBoxTracker *locked,
        const cv::Mat &frame_bgr)
    {
        const bool want_ros = (debug_pub_->get_subscription_count() > 0);
        const bool want_win = want_hud_window();
        if ((!want_ros && !want_win) || frame_bgr.empty()) {
            return;
        }

        cv::Mat vis = frame_bgr.clone();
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
                color = cv::Scalar(0, 220, 255);
                label += cv::format(" (coast %d)", trk.time_since_update);
            }
            if (is_locked) {
                color = cv::Scalar(255, 255, 0);
                thickness = 3;
                label = cv::format("[ACQUIRE #%d]", trk.id);
            }

            cv::rectangle(vis, rect, color, thickness);
            cv::putText(
                vis, label, cv::Point(rect.x, std::max(18, rect.y - 6)),
                cv::FONT_HERSHEY_SIMPLEX, 0.52, color, 2);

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
            "ACQUIRE (SORT+CMC) | trk:%zu | locked:%s | cmc:(%+.0f,%+.0f)",
            tracker_.tracks().size(), locked_str.c_str(), last_cmc_dx_, last_cmc_dy_);
        cv::rectangle(vis, cv::Rect(6, 6, 510, 26), cv::Scalar(0, 0, 0), -1);
        cv::putText(
            vis, hud, cv::Point(12, 24),
            cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(0, 255, 255), 1);

        std::string gstate;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            gstate = guidance_state_;
        }
        hud_frame_count_++;
        draw_tactical_overlay(vis, gstate);

        if (want_ros) {
            cv_bridge::CvImage out_msg;
            out_msg.header = header;
            out_msg.encoding = "bgr8";
            out_msg.image = vis;
            debug_pub_->publish(*out_msg.toImageMsg());
        }
        if (want_win) {
            show_hud(vis);
        }
    }

    bool has_last_stamp_ = false;
    rclcpp::Time last_stamp_;
    pursuit_tracker::SortTracker tracker_;

    cv::Mat prev_gray_half_;
    float last_cmc_dx_ = 0.0f;
    float last_cmc_dy_ = 0.0f;

    std::mutex state_mutex_;
    cv::Ptr<cv::TrackerCSRT> csrt_tracker_;
    cv::Rect csrt_box_;
    cv::Mat ref_hsv_hist_;
    int csrt_id_ = -1;
    std::string csrt_class_ = "car";
    bool csrt_active_ = false;
    bool has_reid_signature_ = false;
    int reid_id_ = -1;
    int csrt_bad_hsv_streak_ = 0;
    int csrt_reanchors_ = 0;
    int reanchor_flash_frames_ = 0;
    int reid_snap_flash_frames_ = 0;
    float last_hsv_corr_ = 0.0f;
    float csrt_fps_ema_ = 0.0f;
    bool has_last_csrt_stamp_ = false;
    rclcpp::Time last_csrt_stamp_;
    bool has_last_reanchor_stamp_ = false;
    rclcpp::Time last_reanchor_stamp_;
    bool has_yolo_confirm_stamp_ = false;
    rclcpp::Time last_yolo_confirm_stamp_;

    std::mutex img_mutex_;
    sensor_msgs::msg::Image::ConstSharedPtr latest_image_;

    bool hud_window_open_ = false;
    int hud_frame_count_ = 0;
    bool handoff_reset_done_ = false;
    bool dive_armed_ = false;
    int next_manual_id_ = 100;
    std::string guidance_state_ = "TAKEOFF";
    std::vector<pursuit_tracker::DetBox> last_dets_;
    bool has_last_idle_hud_stamp_ = false;
    rclcpp::Time last_idle_hud_stamp_;

    std::mutex input_mutex_;
    bool pending_click_ = false;
    bool pending_clear_ = false;
    cv::Point pending_click_pt_;

    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr det_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr guidance_state_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr handoff_sub_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr target_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr csrt_lock_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr dive_cmd_pub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TrackerNode>());
    rclcpp::shutdown();
    return 0;
}
