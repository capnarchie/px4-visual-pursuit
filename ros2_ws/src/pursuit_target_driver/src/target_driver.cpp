#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <std_msgs/msg/bool.hpp>
#include <chrono>
#include <cmath>

using namespace std::chrono_literals;

/**
 * @class TargetDriver
 * @brief Drives the ground target vehicle in Gazebo along a circle or figure-8 path.
 */
class TargetDriver : public rclcpp::Node
{
public:
    TargetDriver() : Node("target_driver")
    {
        // -------------------------------------------------------------
        // STUDY STEP 1: ROS 2 Parameters
        // Declaring parameters allows users to change them live via CLI
        // (e.g. `ros2 param set /target_driver speed 2.0`)
        // -------------------------------------------------------------
        this->declare_parameter<std::string>("pattern", "circle"); // "circle", "figure8", "evasive", "zigzag"
        this->declare_parameter<double>("speed", 1.8);              // Forward speed (m/s)
        this->declare_parameter<double>("turn_rate", 0.6);          // Turn rate (rad/s)
        this->declare_parameter<double>("start_delay_s", 17.0);     // Hold car at spawn until PX4/Gazebo boot & drone takes off
        this->declare_parameter<bool>("wait_for_handoff", false);   // Hold car at spawn until /mission/handoff is true

        handoff_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "/mission/handoff", 10,
            [this](const std_msgs::msg::Bool::SharedPtr msg) {
                if (msg->data && !handoff_received_) {
                    handoff_received_ = true;
                    start_time_ = this->get_clock()->now();
                    RCLCPP_INFO(this->get_logger(), "Mission handoff received; starting target timer.");
                }
            });

        // -------------------------------------------------------------
        // STUDY STEP 2: The Publisher
        // Create publisher to send Twist velocity commands to the car
        // Topic: "/target/cmd_vel"
        // -------------------------------------------------------------
        cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/target/cmd_vel", 10);

        // Record start time so we have a clean t = 0
        start_time_ = this->get_clock()->now();

        // -------------------------------------------------------------
        // STUDY STEP 3: Control Loop Timer
        // Runs at 20 Hz (every 50 milliseconds)
        // -------------------------------------------------------------
        timer_ = this->create_wall_timer(
            50ms, std::bind(&TargetDriver::drive_loop, this));

        RCLCPP_INFO(this->get_logger(), "Target Driver Node initialized!");
    }

private:
    /**
     * @brief Main driving loop called by the timer every 50ms.
     *        YOUR TASK: Implement the math to fill the twist message!
     */
    void drive_loop()
    {
        // Read current parameter values
        std::string pattern = this->get_parameter("pattern").as_string();
        double speed = this->get_parameter("speed").as_double();
        double turn_rate = this->get_parameter("turn_rate").as_double();

        // Calculate elapsed time 't' in seconds since node started
        geometry_msgs::msg::Twist twist{};
        if (this->get_parameter("wait_for_handoff").as_bool() && !handoff_received_) {
            cmd_vel_pub_->publish(twist);
            return;
        }
        double t = (this->get_clock()->now() - start_time_).seconds();
        double start_delay_s = this->get_parameter("start_delay_s").as_double();

        if (t < start_delay_s) {
            cmd_vel_pub_->publish(twist);
            return;
        }
        double t_drive = t - start_delay_s;

        // ============================================================
        // YOUR STUDY & CODING EXERCISE:
        // ============================================================
        // A Twist message has:
        //   twist.linear.x, twist.linear.y, twist.linear.z
        //   twist.angular.x, twist.angular.y, twist.angular.z
        //
        // Ground cars move forward along X (linear.x) and turn around Z (angular.z).
        //
        // 1. If pattern == "circle":
        //    - Set linear.x = speed
        //    - Set angular.z = turn_rate (constant turn makes a circle!)
        //
        // 2. If pattern == "figure8":
        //    - Set linear.x = speed
        //    - Use std::sin(frequency * t) to oscillate angular.z between +turn_rate and -turn_rate!
        //    - (Hint: std::sin(0.4 * t) provides a nice wide curve)
        // ============================================================

        // --- WRITE YOUR CODE HERE ---
        if (pattern == "circle")
        {
            twist.linear.x = speed;
            twist.angular.z = turn_rate;
        }
        else if (pattern == "figure8")
        {
            // True closed two-lobe figure-8: exact 360° left loop, then exact 360° right loop
            const double omega = std::max(0.1, std::abs(turn_rate));
            const double lobe_period = (2.0 * M_PI) / omega;
            const double phase = std::fmod(t_drive, 2.0 * lobe_period);
            twist.linear.x = speed;
            twist.angular.z = (phase < lobe_period) ? omega : -omega;
        }
        else if (pattern == "evasive")
        {
            // Dynamic pursuit: variable sprint speeds with compound, organic turns
            double speed_mod = speed * (1.0 + 0.3 * std::sin(0.4 * t_drive));
            double turn_mod = turn_rate * (std::sin(0.35 * t_drive) + 0.7 * std::cos(0.8 * t_drive));
            twist.linear.x = std::max(0.6, speed_mod);
            twist.angular.z = turn_mod;
        }
        else if (pattern == "zigzag" || pattern == "slalom")
        {
            // Rapid S-curve weaving
            twist.linear.x = speed;
            twist.angular.z = turn_rate * 1.5 * std::sin(0.75 * t_drive);
        }


        // -----------------------------

        // Publish the command to Gazebo
        cmd_vel_pub_->publish(twist);
    }

    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr handoff_sub_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Time start_time_;
    bool handoff_received_ = false;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TargetDriver>());
    rclcpp::shutdown();
    return 0;
}
