#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

/**
 * ============================================================================
 * LESSON 4: Real-Time C++ Inference (OpenVINO, Threads & Zero-Queue Buffers)
 * ============================================================================
 * Key systems patterns used in production robotics perception nodes:
 *
 * 1. SINGLE-SLOT "LATEST FRAME" BUFFER:
 *    If inference is slower than the camera (say 25 Hz vs 30 Hz), queueing
 *    frames causes latency to grow unboundedly! Instead, the ROS callback
 *    OVERWRITES a single `latest_frame_` slot under a mutex and wakes the
 *    worker thread. Old frames are dropped so the tracker always sees fresh data.
 *
 * 2. PRE-ALLOCATED BUFFERS (no malloc in the hot loop):
 *    `letterbox_buf_`, `input_blob_`, and `candidates_` are reused across
 *    every frame so we avoid repeated heap allocations at 30 Hz.
 *
 * 3. MOVE SEMANTICS (`std::move`):
 *    Handing the frame from callback -> worker moves the header/pointer instead
 *    of copying pixel data.
 *
 * OpenVINO Model Contract (models/yolo11n_416_fp32.xml):
 *   - Input  "images"  : [1, 3, 416, 416] float32, RGB normalized to [0, 1], CHW
 *   - Output "output0" : [1, 84, 3549]   float32
 *       rows 0..3  : cx, cy, w, h (in letterboxed 416x416 pixel coords)
 *       rows 4..83 : 80 COCO class scores (already sigmoid'd in [0, 1])
 *       COCO vehicle IDs: car = 2, bus = 5, truck = 7
 * ============================================================================
 */

struct Detection {
    cv::Rect2f box;  // x, y, w, h in ORIGINAL image pixel coordinates
    int class_id;
    float confidence;
};

struct LetterboxInfo {
    float scale = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
    int orig_w = 0;
    int orig_h = 0;
};

class YoloDetector : public rclcpp::Node
{
public:
    YoloDetector()
    : Node("yolo_detector"), running_(true), has_new_frame_(false)
    {
        this->declare_parameter<std::string>(
            "model_path", "/home/dev/Documents/antigravity/epic-salk/models/yolo11s_416_fp32.xml");
        this->declare_parameter<double>("conf_threshold", 0.45);
        this->declare_parameter<double>("iou_threshold", 0.45);
        this->declare_parameter<bool>("publish_debug", true);
        this->declare_parameter<int>("num_threads", 3);
        this->declare_parameter<bool>("idle_during_transit", false);
        this->declare_parameter<double>("csrt_locked_hz", 2.0);

        const std::string model_path = this->get_parameter("model_path").as_string();
        const int num_threads = static_cast<int>(this->get_parameter("num_threads").as_int());

        // -------------------------------------------------------------
        // Load & compile OpenVINO model ONCE at startup
        // -------------------------------------------------------------
        RCLCPP_INFO(this->get_logger(), "Loading OpenVINO model: %s", model_path.c_str());
        auto model = core_.read_model(model_path);

        // Read static square input size from model shape [1, 3, H, W]
        const auto input_shape = model->input().get_shape();
        input_h_ = static_cast<int>(input_shape[2]);
        input_w_ = static_cast<int>(input_shape[3]);

        const auto output_shape = model->output().get_shape();
        num_channels_ = static_cast<int>(output_shape[1]);    // 84
        num_proposals_ = static_cast<int>(output_shape[2]);   // 3549 for 416x416

        compiled_model_ = core_.compile_model(
            model, "CPU",
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::inference_num_threads(num_threads));
        infer_request_ = compiled_model_.create_infer_request();

        // Pre-allocate reusable buffers (avoid heap churn in the 30 Hz loop)
        input_blob_.resize(static_cast<size_t>(3 * input_h_ * input_w_));
        letterbox_buf_.create(input_h_, input_w_, CV_8UC3);
        candidates_.reserve(256);

        // Publishers & Subscriber
        detections_pub_ = this->create_publisher<vision_msgs::msg::Detection2DArray>(
            "/detector/detections", 10);
        debug_image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/detector/debug_image", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());
        latency_pub_ = this->create_publisher<std_msgs::msg::Float32>(
            "/detector/latency_ms", 10);

        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            std::bind(&YoloDetector::image_callback, this, std::placeholders::_1));
        mission_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/mission/state", 10,
            [this](const std_msgs::msg::String::SharedPtr msg) {
                if (msg->data == "TAKEOFF_CLIMB" || msg->data == "GPS_DENIED_TRANSIT") {
                    in_transit_.store(true, std::memory_order_relaxed);
                } else {
                    in_transit_.store(false, std::memory_order_relaxed);
                }
            });
        csrt_lock_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "/tracker/csrt_locked", 10,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                csrt_locked_.store(msg->data, std::memory_order_relaxed);
            });

        // Start dedicated inference thread so ROS executor stays responsive
        worker_thread_ = std::thread(&YoloDetector::inference_worker, this);

        RCLCPP_INFO(
            this->get_logger(),
            "YoloDetector ready! input=[1,3,%d,%d] output=[1,%d,%d]",
            input_h_, input_w_, num_channels_, num_proposals_);
    }

    ~YoloDetector() override
    {
        running_.store(false);
        frame_cv_.notify_all();
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
    }

private:
    // -----------------------------------------------------------------
    // ROS Callback: stores ONLY the latest frame (drops stale frames!)
    // -----------------------------------------------------------------
    void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            latest_msg_ = msg;
            has_new_frame_ = true;
        }
        frame_cv_.notify_one();
    }

    // -----------------------------------------------------------------
    // Dedicated Worker Thread: preprocess -> infer -> postprocess -> pub
    // -----------------------------------------------------------------
    void inference_worker()
    {
        while (running_.load()) {
            sensor_msgs::msg::Image::ConstSharedPtr msg;
            {
                std::unique_lock<std::mutex> lock(frame_mutex_);
                frame_cv_.wait(lock, [this]() {
                    return has_new_frame_ || !running_.load();
                });
                if (!running_.load()) {
                    break;
                }
                msg = std::move(latest_msg_);
                has_new_frame_ = false;
            }

            if (!msg) {
                continue;
            }

            cv_bridge::CvImageConstPtr cv_ptr;
            try {
                cv_ptr = cv_bridge::toCvShare(msg, "bgr8");
            } catch (const cv_bridge::Exception &e) {
                RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
                continue;
            }

            const cv::Mat &bgr = cv_ptr->image;
            if (bgr.empty()) {
                continue;
            }

            const float conf_thresh = static_cast<float>(
                this->get_parameter("conf_threshold").as_double());
            const float iou_thresh = static_cast<float>(
                this->get_parameter("iou_threshold").as_double());
            const bool publish_debug = this->get_parameter("publish_debug").as_bool();

            if (this->get_parameter("idle_during_transit").as_bool() &&
                in_transit_.load(std::memory_order_relaxed)) {
                publish_results(msg->header, bgr, {}, publish_debug, 0.0f);
                continue;
            }

            using Clock = std::chrono::steady_clock;
            if (csrt_locked_.load(std::memory_order_relaxed) && has_inferred_) {
                const double locked_hz = std::max(
                    0.5, this->get_parameter("csrt_locked_hz").as_double());
                const double elapsed_s =
                    std::chrono::duration<double>(Clock::now() - last_infer_tp_).count();
                if (elapsed_s < (1.0 / locked_hz)) {
                    continue;
                }
            }
            const auto t0 = Clock::now();
            last_infer_tp_ = t0;
            has_inferred_ = true;

            // 1. Preprocess (Exercise 1)
            const LetterboxInfo lb = preprocess(bgr);
            const auto t1 = Clock::now();

            // 2. OpenVINO CPU inference (zero-copy wrapper around input_blob_)
            ov::Tensor input_tensor(
                ov::element::f32,
                {1, 3, static_cast<size_t>(input_h_), static_cast<size_t>(input_w_)},
                input_blob_.data());
            infer_request_.set_input_tensor(input_tensor);
            infer_request_.infer();
            const ov::Tensor output_tensor = infer_request_.get_output_tensor();
            const float *raw_output = output_tensor.data<const float>();
            const auto t2 = Clock::now();

            // 3. Decode + NMS
            std::vector<Detection> detections = decode_output(
                raw_output, lb, conf_thresh, iou_thresh);
            const auto t3 = Clock::now();

            // 4. Latency instrumentation + publish detections & live HUD overlay
            const float pre_ms = ms_between(t0, t1);
            const float inf_ms = ms_between(t1, t2);
            const float post_ms = ms_between(t2, t3);
            const float total_ms = ms_between(t0, t3);
            publish_results(msg->header, bgr, detections, publish_debug, total_ms);
            record_latency(pre_ms, inf_ms, post_ms, total_ms);
        }
    }

    // =================================================================
    // YOUR EXERCISES START HERE (Exercises 1–4)
    // =================================================================

    // -----------------------------------------------------------------
    // EXERCISE 1: Letterbox Resize + BGR->RGB + Normalize + HWC->CHW
    // -----------------------------------------------------------------
    // Steps:
    //   1. Compute uniform scale: min(input_w_ / orig_w, input_h_ / orig_h).
    //   2. Compute resized size: nw = round(orig_w * scale), nh = round(orig_h * scale).
    //   3. Compute padding offsets: pad_x = (input_w_ - nw) / 2, pad_y = (input_h_ - nh) / 2.
    //   4. Fill `letterbox_buf_` with gray `cv::Scalar(114, 114, 114)`.
    //   5. Resize `bgr` into the ROI `letterbox_buf_(cv::Rect(pad_x, pad_y, nw, nh))`.
    //   6. Convert BGR -> RGB (`cv::cvtColor` into `rgb_buf_` or swap channels manually).
    //   7. Copy into `input_blob_` in CHW layout normalized by 1/255.0f:
    //        plane_size = input_h_ * input_w_
    //        input_blob_[0 * plane_size + y * input_w_ + x] = R / 255.0f
    //        input_blob_[1 * plane_size + y * input_w_ + x] = G / 255.0f
    //        input_blob_[2 * plane_size + y * input_w_ + x] = B / 255.0f
    LetterboxInfo preprocess(const cv::Mat &bgr)
    {
        LetterboxInfo info;
        info.orig_w = bgr.cols;
        info.orig_h = bgr.rows;

        // 1. Uniform letterbox scale so the car isn't stretched
        info.scale = std::min(
            static_cast<float>(input_w_) / info.orig_w,
            static_cast<float>(input_h_) / info.orig_h);
        const int nw = static_cast<int>(std::lround(info.orig_w * info.scale));
        const int nh = static_cast<int>(std::lround(info.orig_h * info.scale));
        info.pad_x = (input_w_ - nw) / 2;
        info.pad_y = (input_h_ - nh) / 2;

        // 2. Fill gray canvas and resize image into centered ROI
        letterbox_buf_.setTo(cv::Scalar(114, 114, 114));
        cv::Mat roi = letterbox_buf_(cv::Rect(info.pad_x, info.pad_y, nw, nh));
        cv::resize(bgr, roi, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);

        // 3. BGR->RGB, normalize [0,1], and HWC->CHW via OpenCV SIMD helper
        cv::Mat blob = cv::dnn::blobFromImage(
            letterbox_buf_, 1.0 / 255.0,
            cv::Size(input_w_, input_h_),
            cv::Scalar(), /*swapRB=*/true, /*crop=*/false, CV_32F);
        std::memcpy(input_blob_.data(), blob.ptr<float>(),
                    input_blob_.size() * sizeof(float));
        return info;
    }

    // -----------------------------------------------------------------
    // EXERCISE 2: Intersection-over-Union (IoU)
    // -----------------------------------------------------------------
    // Given two boxes `a` and `b` (x, y, width, height):
    //   inter_x1 = max(a.x, b.x),  inter_y1 = max(a.y, b.y)
    //   inter_x2 = min(a.x + a.width, b.x + b.width)
    //   inter_y2 = min(a.y + a.height, b.y + b.height)
    //   inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    //   union_area = a.area() + b.area() - inter_area
    //   return (union_area > 0) ? (inter_area / union_area) : 0.0f
    static float compute_iou(const cv::Rect2f &a, const cv::Rect2f &b)
    {
        const float inter_x1 = std::max(a.x, b.x);
        const float inter_y1 = std::max(a.y, b.y);
        const float inter_x2 = std::min(a.x + a.width, b.x + b.width);
        const float inter_y2 = std::min(a.y + a.height, b.y + b.height);

        const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
        const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
        const float inter_area = inter_w * inter_h;
        const float union_area = a.area() + b.area() - inter_area;
        return (union_area > 0.0f) ? (inter_area / union_area) : 0.0f;
    }

    // -----------------------------------------------------------------
    // EXERCISE 3: Custom Non-Maximum Suppression (NMS) — Interview Favourite!
    // -----------------------------------------------------------------
    // Steps:
    //   1. Sort `candidates` in descending order of `confidence`.
    //   2. Maintain `std::vector<bool> suppressed(candidates.size(), false)`.
    //   3. For each i:
    //        if suppressed[i], continue;
    //        keep candidates[i];
    //        for each j > i:
    //          if !suppressed[j] && compute_iou(candidates[i].box, candidates[j].box) > iou_thresh:
    //            suppressed[j] = true;
    static std::vector<Detection> run_nms(
        std::vector<Detection> &candidates, float iou_thresh)
    {
        std::vector<Detection> kept;
        std::sort(candidates.begin(), candidates.end(),
                  [](const Detection &a, const Detection &b) {
                      return a.confidence > b.confidence;
                  });

        std::vector<bool> suppressed(candidates.size(), false);
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (suppressed[i]) {
                continue;
            }
            kept.push_back(candidates[i]);
            for (size_t j = i + 1; j < candidates.size(); ++j) {
                if (!suppressed[j] &&
                    compute_iou(candidates[i].box, candidates[j].box) > iou_thresh) {
                    suppressed[j] = true;
                }
            }
        }
        return kept;
    }

    // -----------------------------------------------------------------
    // EXERCISE 4: Decode YOLO11 [1, 84, 3549] Tensor + Undo Letterbox
    // -----------------------------------------------------------------
    // Tensor memory layout is ROW-MAJOR [num_channels_, num_proposals_]:
    //   value at (channel c, proposal p) is:
    //     raw_output[c * num_proposals_ + p]
    //
    // Steps:
    //   1. Clear `candidates_` (keeps allocated capacity!).
    //   2. For p in [0, num_proposals_):
    //        Find best class score among COCO vehicle classes {2: car, 5: bus, 7: truck}
    //        (or all 80 classes c in [4, 84) and then filter to {2, 5, 7}).
    //        If best_score < conf_thresh, continue.
    //        Read cx, cy, w, h from channels 0, 1, 2, 3.
    //        Undo letterbox:
    //          x1 = (cx - w * 0.5f - lb.pad_x) / lb.scale
    //          y1 = (cy - h * 0.5f - lb.pad_y) / lb.scale
    //          bw = w / lb.scale
    //          bh = h / lb.scale
    //        Clamp x1, y1, bw, bh to [0, lb.orig_w] / [0, lb.orig_h].
    //        Push back Detection{{x1, y1, bw, bh}, best_cls, best_score}.
    //   3. Return run_nms(candidates_, iou_thresh).
    std::vector<Detection> decode_output(
        const float *raw_output,
        const LetterboxInfo &lb,
        float conf_thresh,
        float iou_thresh)
    {
        candidates_.clear();

        // Fast path A: YOLO26 end-to-end NMS-free [1, 300, 6] -> [x1, y1, x2, y2, conf, cls]
        if (num_proposals_ == 6 && num_channels_ > 0) {
            std::vector<Detection> kept;
            kept.reserve(16);
            for (int i = 0; i < num_channels_; ++i) {
                const float *row = raw_output + i * 6;
                const float score = row[4];
                if (score < conf_thresh) {
                    continue;
                }
                float x1 = (row[0] - lb.pad_x) / lb.scale;
                float y1 = (row[1] - lb.pad_y) / lb.scale;
                float x2 = (row[2] - lb.pad_x) / lb.scale;
                float y2 = (row[3] - lb.pad_y) / lb.scale;
                x1 = std::clamp(x1, 0.0f, static_cast<float>(lb.orig_w));
                y1 = std::clamp(y1, 0.0f, static_cast<float>(lb.orig_h));
                x2 = std::clamp(x2, 0.0f, static_cast<float>(lb.orig_w));
                y2 = std::clamp(y2, 0.0f, static_cast<float>(lb.orig_h));
                if (x2 <= x1 || y2 <= y1) {
                    continue;
                }
                kept.push_back(Detection{
                    cv::Rect2f(x1, y1, x2 - x1, y2 - y1),
                    static_cast<int>(row[5]),
                    score});
            }
            return kept;
        }

        // Fast path B: Custom 1-class YOLO [1, 5, N] -> [cx, cy, w, h, conf]
        if (num_channels_ == 5) {
            for (int p = 0; p < num_proposals_; ++p) {
                const float score = raw_output[4 * num_proposals_ + p];
                if (score < conf_thresh) {
                    continue;
                }
                const float cx = raw_output[0 * num_proposals_ + p];
                const float cy = raw_output[1 * num_proposals_ + p];
                const float bw_lb = raw_output[2 * num_proposals_ + p];
                const float bh_lb = raw_output[3 * num_proposals_ + p];
                float x1 = (cx - bw_lb * 0.5f - lb.pad_x) / lb.scale;
                float y1 = (cy - bh_lb * 0.5f - lb.pad_y) / lb.scale;
                float bw = bw_lb / lb.scale;
                float bh = bh_lb / lb.scale;
                x1 = std::clamp(x1, 0.0f, static_cast<float>(lb.orig_w));
                y1 = std::clamp(y1, 0.0f, static_cast<float>(lb.orig_h));
                bw = std::clamp(bw, 0.0f, static_cast<float>(lb.orig_w) - x1);
                bh = std::clamp(bh, 0.0f, static_cast<float>(lb.orig_h) - y1);
                candidates_.push_back(Detection{cv::Rect2f(x1, y1, bw, bh), 2, score});
            }
            return run_nms(candidates_, iou_thresh);
        }

        const int num_classes = num_channels_ - 4;
        const int vehicle_ids[] = {2, 5, 7};  // COCO: car, bus, truck

        for (int p = 0; p < num_proposals_; ++p) {
            // Fast path: check only the 3 vehicle classes first (~95% of proposals skip here)
            int best_cls = -1;
            float best_score = 0.0f;
            for (int vid : vehicle_ids) {
                const float score = raw_output[(4 + vid) * num_proposals_ + p];
                if (score > best_score) {
                    best_score = score;
                    best_cls = vid;
                }
            }
            if (best_score < conf_thresh) {
                continue;
            }
            // Verify no non-vehicle class scored higher for this candidate
            bool vehicle_is_best = true;
            for (int c = 0; c < num_classes; ++c) {
                if (c == vehicle_ids[0] || c == vehicle_ids[1] || c == vehicle_ids[2]) {
                    continue;
                }
                if (raw_output[(4 + c) * num_proposals_ + p] > best_score) {
                    vehicle_is_best = false;
                    break;
                }
            }
            if (!vehicle_is_best) {
                continue;
            }

            const float cx = raw_output[0 * num_proposals_ + p];
            const float cy = raw_output[1 * num_proposals_ + p];
            const float bw = raw_output[2 * num_proposals_ + p];
            const float bh = raw_output[3 * num_proposals_ + p];

            float x1 = (cx - bw * 0.5f - lb.pad_x) / lb.scale;
            float y1 = (cy - bh * 0.5f - lb.pad_y) / lb.scale;
            float w = bw / lb.scale;
            float h = bh / lb.scale;

            x1 = std::clamp(x1, 0.0f, static_cast<float>(lb.orig_w));
            y1 = std::clamp(y1, 0.0f, static_cast<float>(lb.orig_h));
            w = std::clamp(w, 0.0f, static_cast<float>(lb.orig_w) - x1);
            h = std::clamp(h, 0.0f, static_cast<float>(lb.orig_h) - y1);

            candidates_.push_back(Detection{cv::Rect2f(x1, y1, w, h), best_cls, best_score});
        }

        return run_nms(candidates_, iou_thresh);
    }

    // =================================================================
    // Boilerplate Helpers: Publishing & Latency Profiling
    // =================================================================
    void publish_results(
        const std_msgs::msg::Header &header,
        const cv::Mat &bgr,
        const std::vector<Detection> &detections,
        bool publish_debug,
        float total_ms)
    {
        vision_msgs::msg::Detection2DArray det_array;
        det_array.header = header;
        det_array.detections.reserve(detections.size());

        for (const auto &d : detections) {
            vision_msgs::msg::Detection2D msg;
            msg.header = header;
            msg.bbox.center.position.x = d.box.x + d.box.width * 0.5f;
            msg.bbox.center.position.y = d.box.y + d.box.height * 0.5f;
            msg.bbox.size_x = d.box.width;
            msg.bbox.size_y = d.box.height;

            vision_msgs::msg::ObjectHypothesisWithPose hyp;
            hyp.hypothesis.class_id = class_name(d.class_id);
            hyp.hypothesis.score = d.confidence;
            msg.results.push_back(hyp);

            det_array.detections.push_back(msg);
        }
        detections_pub_->publish(det_array);

        if (publish_debug && debug_image_pub_->get_subscription_count() > 0) {
            cv::Mat vis = bgr.clone();
            for (const auto &d : detections) {
                const cv::Rect rect(
                    static_cast<int>(d.box.x),
                    static_cast<int>(d.box.y),
                    static_cast<int>(d.box.width),
                    static_cast<int>(d.box.height));
                cv::rectangle(vis, rect, cv::Scalar(0, 255, 0), 2);
                const std::string label =
                    class_name(d.class_id) + " " +
                    cv::format("%.2f", d.confidence);
                cv::putText(
                    vis, label,
                    cv::Point(rect.x, std::max(18, rect.y - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 2);
            }
            const std::string hud = cv::format(
                "YOLO11n FP32 | %.1f ms (%.0f FPS) | dets: %zu",
                total_ms, 1000.0f / std::max(0.1f, total_ms), detections.size());
            cv::rectangle(vis, cv::Rect(6, 6, 410, 26), cv::Scalar(0, 0, 0), -1);
            cv::putText(
                vis, hud, cv::Point(12, 24),
                cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(0, 255, 255), 1);
            cv_bridge::CvImage out_msg;
            out_msg.header = header;
            out_msg.encoding = "bgr8";
            out_msg.image = vis;
            debug_image_pub_->publish(*out_msg.toImageMsg());
        }
    }

    static std::string class_name(int id)
    {
        if (id == 2) return "car";
        if (id == 5) return "bus";
        if (id == 7) return "truck";
        return std::to_string(id);
    }

    static float ms_between(
        std::chrono::steady_clock::time_point a,
        std::chrono::steady_clock::time_point b)
    {
        return std::chrono::duration<float, std::milli>(b - a).count();
    }

    void record_latency(float pre_ms, float inf_ms, float post_ms, float total_ms)
    {
        std_msgs::msg::Float32 lat_msg;
        lat_msg.data = total_ms;
        latency_pub_->publish(lat_msg);

        pre_hist_.push_back(pre_ms);
        inf_hist_.push_back(inf_ms);
        post_hist_.push_back(post_ms);
        tot_hist_.push_back(total_ms);

        constexpr size_t kMaxWindow = 120;
        if (tot_hist_.size() > kMaxWindow) {
            pre_hist_.pop_front();
            inf_hist_.pop_front();
            post_hist_.pop_front();
            tot_hist_.pop_front();
        }

        frames_since_log_++;
        const auto now = std::chrono::steady_clock::now();
        const float elapsed_ms = ms_between(last_log_time_, now);
        if (elapsed_ms >= 2000.0f && tot_hist_.size() >= 10) {
            const float real_fps = static_cast<float>(frames_since_log_) / (elapsed_ms / 1000.0f);
            frames_since_log_ = 0;
            last_log_time_ = now;
            RCLCPP_INFO(
                this->get_logger(),
                "Latency (ms) | pre p50=%.1f | infer p50=%.1f p95=%.1f | "
                "post p50=%.1f | total p50=%.1f p95=%.1f | real=%.1f FPS",
                percentile(pre_hist_, 0.50f),
                percentile(inf_hist_, 0.50f), percentile(inf_hist_, 0.95f),
                percentile(post_hist_, 0.50f),
                percentile(tot_hist_, 0.50f), percentile(tot_hist_, 0.95f),
                real_fps);
        }
    }

    static float percentile(const std::deque<float> &vals, float q)
    {
        std::vector<float> sorted(vals.begin(), vals.end());
        std::sort(sorted.begin(), sorted.end());
        const size_t idx = std::min(
            sorted.size() - 1,
            static_cast<size_t>(std::round(q * (sorted.size() - 1))));
        return sorted[idx];
    }

    // OpenVINO state
    ov::Core core_;
    ov::CompiledModel compiled_model_;
    ov::InferRequest infer_request_;
    int input_w_ = 416;
    int input_h_ = 416;
    int num_channels_ = 84;
    int num_proposals_ = 3549;

    // Pre-allocated buffers
    cv::Mat letterbox_buf_;
    std::vector<float> input_blob_;
    std::vector<Detection> candidates_;

    // Single-slot latest-frame handoff
    std::mutex frame_mutex_;
    std::condition_variable frame_cv_;
    sensor_msgs::msg::Image::ConstSharedPtr latest_msg_;
    bool has_new_frame_;
    std::atomic<bool> running_;
    std::atomic<bool> in_transit_{false};
    std::atomic<bool> csrt_locked_{false};
    std::chrono::steady_clock::time_point last_infer_tp_{};
    bool has_inferred_ = false;
    std::thread worker_thread_;

    // Latency history
    std::deque<float> pre_hist_, inf_hist_, post_hist_, tot_hist_;
    size_t frames_since_log_ = 0;
    std::chrono::steady_clock::time_point last_log_time_{std::chrono::steady_clock::now()};

    // ROS 2 comms
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr mission_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr csrt_lock_sub_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr detections_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_image_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr latency_pub_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<YoloDetector>());
    rclcpp::shutdown();
    return 0;
}
