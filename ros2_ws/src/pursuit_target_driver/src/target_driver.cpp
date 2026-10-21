#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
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
        this->declare_parameter<std::string>("pattern", "circle"); // "circle" or "figure8"
        this->declare_parameter<double>("speed", 1.2);              // Forward speed (m/s)
        this->declare_parameter<double>("turn_rate", 0.4);          // Turn rate (rad/s)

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
        double t = (this->get_clock()->now() - start_time_).seconds();

        geometry_msgs::msg::Twist twist{};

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
            twist.linear.x = speed;
            twist.angular.z = turn_rate * std::sin(0.4 * t);
        }


        // -----------------------------

        // Publish the command to Gazebo
        cmd_vel_pub_->publish(twist);
    }

    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Time start_time_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TargetDriver>());
    rclcpp::shutdown();
    return 0;
}
