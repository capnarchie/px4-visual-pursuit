#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>
#include <vector>

/**
 * ============================================================================
 * LESSON 1: C++ Memory & OpenCV cv::Mat
 * ============================================================================
 * - cv::Mat consists of two parts:
 *     1. A header (fixed size: rows, cols, type, step, data pointer).
 *     2. A data buffer (stores raw pixel bytes).
 * - cv::Mat uses Reference Counting. When you write:
 *       cv::Mat b = a;  // SHALLOW COPY! Copies only the header.
 *   Both 'a' and 'b' point to the SAME pixels in RAM. Modifying 'b' modifies 'a'.
 * - Deep copy:
 *       cv::Mat c = a.clone(); // Allocates new memory and copies pixels.
 * - Passing to functions:
 *   Always pass large objects like cv::Mat as:
 *       const cv::Mat& mat   (constant reference)
 *   - '&' prevents copying the object.
 *   - 'const' promises you will not modify the caller's image and lets the
 *     compiler catch accidental mutations.
 * ============================================================================
 */

class ColorDetector : public rclcpp::Node
{
public:
    ColorDetector() : Node("color_detector")
    {
        // -------------------------------------------------------------
        // ROS 2 Parameters: Live-tunable HSV Thresholds & Min Area
        // -------------------------------------------------------------
        // In OpenCV HSV:
        //   H (Hue): 0 to 180 (color wheel halved to fit in a uint8)
        //   S (Saturation): 0 to 255 (color purity/richness)
        //   V (Value): 0 to 255 (brightness)
        // Red wraps around 0 and 180!
        //   Lower red: H in [0, 10]
        //   Upper red: H in [170, 180]
        this->declare_parameter<int>("h_low1", 0);
        this->declare_parameter<int>("h_high1", 15);
        this->declare_parameter<int>("h_low2", 165);
        this->declare_parameter<int>("h_high2", 180);
        this->declare_parameter<int>("s_min", 70);
        this->declare_parameter<int>("v_min", 50);
        this->declare_parameter<double>("min_area", 40.0); // Allow smaller bounding boxes from far away
        this->declare_parameter<bool>("publish_debug", true);

        // -------------------------------------------------------------
        // Subscriber: Drone onboard camera image
        // -------------------------------------------------------------
        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", 10,
            std::bind(&ColorDetector::image_callback, this, std::placeholders::_1));

        // -------------------------------------------------------------
        // Publishers:
        // 1. Detection2DArray (bounding boxes sent to tracker/guidance)
        // 2. Debug Image (viewable in rqt_image_view with overlays)
        // -------------------------------------------------------------
        detections_pub_ = this->create_publisher<vision_msgs::msg::Detection2DArray>(
            "/detector/detections", 10);
        debug_image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/detector/debug_image", 10);

        RCLCPP_INFO(this->get_logger(), "ColorDetector node initialized!");
    }

private:
    void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
        // Convert ROS Image msg to OpenCV cv::Mat
        cv_bridge::CvImageConstPtr cv_ptr;
        try {
            cv_ptr = cv_bridge::toCvShare(msg, "bgr8");
        } catch (const cv_bridge::Exception &e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
            return;
        }

        const cv::Mat &bgr_image = cv_ptr->image;
        if (bgr_image.empty()) {
            return;
        }

        // ====================================================================
        // YOUR STUDY & CODING EXERCISES START HERE:
        // ====================================================================

        // Read current parameters
        int h_low1 = this->get_parameter("h_low1").as_int();
        int h_high1 = this->get_parameter("h_high1").as_int();
        int h_low2 = this->get_parameter("h_low2").as_int();
        int h_high2 = this->get_parameter("h_high2").as_int();
        int s_min = this->get_parameter("s_min").as_int();
        int v_min = this->get_parameter("v_min").as_int();
        double min_area = this->get_parameter("min_area").as_double();
        bool publish_debug = this->get_parameter("publish_debug").as_bool();

        // --------------------------------------------------------------------
        // EXERCISE 1: Color Space Conversion
        // --------------------------------------------------------------------
        // BGR is sensitive to light changes. In HSV, color (Hue) is separated
        // from illumination (Value).
        // TASK: Convert 'bgr_image' to HSV format using cv::cvtColor().
        // Function signature:
        //   cv::cvtColor(src, dst, cv::COLOR_BGR2HSV);
        cv::Mat hsv_image;
        // >>> TODO 1: Convert bgr_image to hsv_image <<<
        cv::cvtColor(bgr_image, hsv_image, cv::COLOR_BGR2HSV);

        // --------------------------------------------------------------------
        // EXERCISE 2: Dual-Range Red Thresholding
        // --------------------------------------------------------------------
        // In OpenCV HSV, red wraps around 0 and 180.
        // We create two masks and combine them with bitwise OR:
        //   mask1: Hue in [h_low1, h_high1], Saturation in [s_min, 255], Value in [v_min, 255]
        //   mask2: Hue in [h_low2, h_high2], Saturation in [s_min, 255], Value in [v_min, 255]
        // Function signature:
        //   cv::inRange(src, cv::Scalar(h_min, s_min, v_min), cv::Scalar(h_max, s_max, v_max), dst);
        // Combine masks:
        //   cv::Mat red_mask = mask1 | mask2;
        cv::Mat red_mask;
        // >>> TODO 2: Compute mask1, mask2, and red_mask <<<
        cv::Mat mask1, mask2;
        cv::inRange(hsv_image, cv::Scalar(h_low1, s_min, v_min), cv::Scalar(h_high1, 255, 255), mask1);
        cv::inRange(hsv_image, cv::Scalar(h_low2, s_min, v_min), cv::Scalar(h_high2, 255, 255), mask2);
        red_mask = mask1 | mask2;

        // --------------------------------------------------------------------
        // EXERCISE 3: Morphological Filtering (Noise Removal)
        // --------------------------------------------------------------------
        // Thresholding often leaves isolated noise pixels (salt) and small holes.
        // - "Opening" (Erosion then Dilation): removes small noise blobs.
        // - "Closing" (Dilation then Erosion): fills small holes inside the car.
        // Hint:
        //   cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
        //   cv::morphologyEx(red_mask, red_mask, cv::MORPH_OPEN, kernel);
        //   cv::morphologyEx(red_mask, red_mask, cv::MORPH_CLOSE, kernel);
        // >>> TODO 3: Apply opening and closing to clean red_mask <<<
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5,5));
        cv::morphologyEx(red_mask, red_mask, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(red_mask, red_mask, cv::MORPH_CLOSE, kernel);

        // --------------------------------------------------------------------
        // EXERCISE 4: Find Contours and Select the Largest Contour
        // --------------------------------------------------------------------
        // Contours are boundaries of binary blobs.
        // Function signature:
        //   std::vector<std::vector<cv::Point>> contours;
        //   cv::findContours(red_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        //
        // Then iterate through 'contours' to find the one with the maximum
        // area (cv::contourArea(c)) that also exceeds 'min_area'.
        // >>> TODO 4: Find contours and track the largest contour <<<
        std::vector<std::vector<cv::Point>> contours;
        double max_area = 0.0;
        int best_contour_idx = -1;
        cv::findContours(red_mask, contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

        for (size_t i = 0; i < contours.size(); ++i)
        {
            double area = cv::contourArea(contours[i]);
            if (area > max_area && area >= min_area)
            {
                max_area = area;
                best_contour_idx = static_cast<int>(i);
            }
        }

        // --------------------------------------------------------------------
        // EXERCISE 5: Extract Bounding Box & Build Detection2D Message
        // --------------------------------------------------------------------
        vision_msgs::msg::Detection2DArray det_array_msg;
        det_array_msg.header = msg->header;

        cv::Mat debug_img;
        if (publish_debug) {
            debug_img = bgr_image.clone(); // Deep copy so we can draw on it
        }

        if (best_contour_idx >= 0) {
            // Found a valid target!
            // Get upright bounding box:
            //   cv::Rect bbox = cv::boundingRect(contours[best_contour_idx]);
            // Center coordinates:
            //   float cx = bbox.x + bbox.width / 2.0f;
            //   float cy = bbox.y + bbox.height / 2.0f;
            //
            // Fill vision_msgs::msg::Detection2D:
            //   vision_msgs::msg::Detection2D det;
            //   det.header = msg->header;
            //   det.bbox.center.position.x = cx;
            //   det.bbox.center.position.y = cy;
            //   det.bbox.size_x = bbox.width;
            //   det.bbox.size_y = bbox.height;
            //
            // Add hypothesis:
            //   vision_msgs::msg::ObjectHypothesisWithPose hyp;
            //   hyp.hypothesis.class_id = "target_car";
            //   hyp.hypothesis.score = 1.0;
            //   det.results.push_back(hyp);
            //
            // Add to det_array_msg.detections.push_back(det);
            //
            // In debug_img, draw bounding box & center:
            //   cv::rectangle(debug_img, bbox, cv::Scalar(0, 255, 0), 2);
            //   cv::circle(debug_img, cv::Point(cx, cy), 4, cv::Scalar(0, 0, 255), -1);
            // >>> TODO 5: Construct Detection2D and draw debug overlays <<<
            cv::Rect bbox = cv::boundingRect(contours[best_contour_idx]);
            float cx = static_cast<float>(bbox.x) + bbox.width / 2.0f;
            float cy = static_cast<float>(bbox.y) + bbox.height / 2.0f;
            vision_msgs::msg::Detection2D det;
            det.header = msg->header;
            det.bbox.center.position.x = cx;
            det.bbox.center.position.y = cy;
            det.bbox.size_x = bbox.width;
            det.bbox.size_y = bbox.height;
            vision_msgs::msg::ObjectHypothesisWithPose hyp;
            hyp.hypothesis.class_id = "target_car";
            hyp.hypothesis.score = 1.0;
            det.results.push_back(hyp);
            det_array_msg.detections.push_back(det);
            cv::rectangle(debug_img, bbox, cv::Scalar(0,255,0), 2);
            cv::circle(debug_img, cv::Point(cx, cy), 4, cv::Scalar(0,0,255), -1);
        }

        // Publish detections message
        detections_pub_->publish(det_array_msg);

        // Publish debug image if enabled
        if (publish_debug && !debug_img.empty()) {
            cv_bridge::CvImage out_msg;
            out_msg.header = msg->header;
            out_msg.encoding = "bgr8";
            out_msg.image = debug_img;
            debug_image_pub_->publish(*out_msg.toImageMsg());
        }
    }

    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr detections_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_image_pub_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<ColorDetector>());
    rclcpp::shutdown();
    return 0;
}
