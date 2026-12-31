#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <vector>

class SkySilhouetteDetector : public rclcpp::Node
{
public:
    SkySilhouetteDetector() : Node("sky_detector")
    {
        this->declare_parameter<int>("dark_thresh", 135);
        this->declare_parameter<double>("min_area", 25.0);
        this->declare_parameter<double>("max_area", 25000.0);
        this->declare_parameter<double>("max_aspect", 6.5);
        this->declare_parameter<int>("horizon_pad_px", 6);

        det_pub_ = this->create_publisher<vision_msgs::msg::Detection2DArray>(
            "/detector/detections", 10);
        debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/detector/debug_image", rclcpp::QoS(rclcpp::KeepLast(1)).reliable());

        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
            std::bind(&SkySilhouetteDetector::image_callback, this, std::placeholders::_1));

        RCLCPP_INFO(this->get_logger(), "SkySilhouetteDetector ready (class_id='uav')");
    }

private:
    void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        cv::Mat bgr;
        try {
            bgr = cv_bridge::toCvShare(msg, "bgr8")->image;
        } catch (const cv_bridge::Exception &e) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(), *this->get_clock(), 5000,
                "cv_bridge exception: %s", e.what());
            return;
        }
        if (bgr.empty()) {
            return;
        }

        const int dark_thresh = static_cast<int>(this->get_parameter("dark_thresh").as_int());
        const double min_area = this->get_parameter("min_area").as_double();
        const double max_area = this->get_parameter("max_area").as_double();
        const double max_aspect = this->get_parameter("max_aspect").as_double();

        std::vector<cv::Mat> ch;
        cv::split(bgr, ch);  // ch[0]=B, ch[1]=G, ch[2]=R
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

        // Exclude green steppe ground pixels (G clearly exceeds B)
        cv::Mat non_ground;
        cv::compare(ch[1], ch[0] + 10, non_ground, cv::CMP_LE);

        // Dark silhouette candidates against bright blue sky
        cv::Mat dark_mask;
        cv::threshold(gray, dark_mask, dark_thresh, 255, cv::THRESH_BINARY_INV);

        // Very-dark charcoal UAV body (detects Shahed even below horizon against green steppe)
        cv::Mat very_dark_mask;
        cv::threshold(gray, very_dark_mask, 78, 255, cv::THRESH_BINARY_INV);

        // Also detect bright orange nosecone pixels (R high, B low) anywhere in frame
        cv::Mat hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        cv::Mat orange_mask;
        cv::inRange(hsv, cv::Scalar(5, 130, 130), cv::Scalar(25, 255, 255), orange_mask);

        // Build a sky mask for above-horizon dark silhouettes
        cv::Mat sky_mask;
        cv::compare(ch[0], 145, sky_mask, cv::CMP_GT);
        cv::Mat sky_near;
        cv::dilate(sky_mask, sky_near, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15)));

        cv::Mat mask;
        cv::bitwise_and(dark_mask, non_ground, mask);
        cv::bitwise_and(mask, sky_near, mask);
        // Union ground-invariant masks (charcoal fuselage + orange nosecone)
        cv::bitwise_or(mask, very_dark_mask, mask);
        cv::bitwise_or(mask, orange_mask, mask);

        cv::morphologyEx(
            mask, mask, cv::MORPH_CLOSE,
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        struct Cand {
            cv::Rect rect;
            double area;
        };
        std::vector<Cand> cands;
        for (const auto &c : contours) {
            const double area = cv::contourArea(c);
            if (area < min_area || area > max_area) {
                continue;
            }
            const cv::Rect r = cv::boundingRect(c);
            const double aspect = std::max(
                static_cast<double>(r.width) / std::max(1, r.height),
                static_cast<double>(r.height) / std::max(1, r.width));
            if (aspect > max_aspect) {
                continue;
            }
            // Reject ground-edge strips touching the bottom 15% of the frame unless very large
            if (r.y + r.height > static_cast<int>(bgr.rows * 0.90) && r.width > bgr.cols * 0.5) {
                continue;
            }
            cands.push_back({r, area});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
            return a.area > b.area;
        });

        vision_msgs::msg::Detection2DArray out;
        out.header = msg->header;
        for (const auto &cand : cands) {
            vision_msgs::msg::Detection2D d;
            d.header = msg->header;
            d.bbox.center.position.x = cand.rect.x + cand.rect.width * 0.5;
            d.bbox.center.position.y = cand.rect.y + cand.rect.height * 0.5;
            d.bbox.size_x = cand.rect.width;
            d.bbox.size_y = cand.rect.height;

            vision_msgs::msg::ObjectHypothesisWithPose hyp;
            hyp.hypothesis.class_id = "uav";
            hyp.hypothesis.score = 0.85;
            d.results.push_back(hyp);
            out.detections.push_back(d);
        }
        det_pub_->publish(out);

        if (debug_pub_->get_subscription_count() > 0) {
            cv::Mat vis = bgr.clone();
            for (const auto &cand : cands) {
                cv::rectangle(vis, cand.rect, cv::Scalar(0, 165, 255), 2);
                cv::putText(
                    vis, "uav 0.85",
                    cv::Point(cand.rect.x, std::max(16, cand.rect.y - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(0, 165, 255), 1);
            }
            cv_bridge::CvImage dbg;
            dbg.header = msg->header;
            dbg.encoding = "bgr8";
            dbg.image = vis;
            debug_pub_->publish(*dbg.toImageMsg());
        }
    }

    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr det_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<SkySilhouetteDetector>());
    rclcpp::shutdown();
    return 0;
}
