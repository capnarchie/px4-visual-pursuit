#include <rclcpp/rclcpp.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <chrono>
#include <cmath>
#include <algorithm>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;

/**
 * ============================================================================
 * LESSON 2: C++ State Machines & Visual Servoing (IBVS)
 * ============================================================================
 * An 'enum class' is strongly typed: unlike plain C enums, values do not
 * implicitly convert to integers or collide with other enum names.
 */
enum class FlightState {
    TAKEOFF,    // Ascend to target altitude
    SEARCH,     // Target lost: rotate in place to sweep horizon
    TRACK       // Target in sight: visual servoing (IBVS) to pursue
};

class PursuitGuidance : public rclcpp::Node
{
public:
    PursuitGuidance() : Node("pursuit_guidance"),
        current_state_(FlightState::TAKEOFF),
        offboard_setpoint_counter_(0),
        is_armed_(false),
        is_offboard_(false),
        current_altitude_(0.0f),
        current_yaw_(0.0f),
        target_detected_(false),
        target_cx_(320.0f),
        target_cy_(240.0f),
        target_box_area_(0.0f),
        last_detection_time_(this->now())
    {
        // -------------------------------------------------------------
        // ROS 2 Parameters: Live-tunable Flight & Guidance Gains
        // -------------------------------------------------------------
        this->declare_parameter<double>("target_altitude", 2.5);  // Hover height (meters)
        this->declare_parameter<double>("takeoff_yaw", 1.5708);   // Takeoff heading (rad): 1.5708 = 90° East facing cars
        this->declare_parameter<std::string>("target_topic", "/tracker/target");
        this->declare_parameter<double>("target_box_area", 4000.0);// Desired box area in pixels (~5m distance)
        this->declare_parameter<double>("kp_yaw", 1.2);           // Yaw rate proportional gain
        this->declare_parameter<double>("kp_vel", 1.5);           // Forward velocity proportional gain
        this->declare_parameter<double>("max_forward_vel", 3);   // Max forward speed (m/s)
        this->declare_parameter<double>("search_yaw_rate", 0.35);  // Search rotation speed (rad/s)

        // -------------------------------------------------------------
        // Publishers to PX4
        // -------------------------------------------------------------
        offboard_control_mode_pub_ = this->create_publisher<OffboardControlMode>(
            "/fmu/in/offboard_control_mode", 10);
        trajectory_setpoint_pub_ = this->create_publisher<TrajectorySetpoint>(
            "/fmu/in/trajectory_setpoint", 10);
        vehicle_command_pub_ = this->create_publisher<VehicleCommand>(
            "/fmu/in/vehicle_command", 10);

        // -------------------------------------------------------------
        // Subscribers: Vision Detections, Drone Odometry, Status
        // -------------------------------------------------------------
        const std::string target_topic = this->get_parameter("target_topic").as_string();
        detections_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
            target_topic, 10,
            std::bind(&PursuitGuidance::detection_callback, this, std::placeholders::_1));

        vehicle_status_sub_ = this->create_subscription<VehicleStatus>(
            "/fmu/out/vehicle_status",
            rclcpp::SensorDataQoS(),
            [this](const VehicleStatus::SharedPtr msg) {
                is_armed_ = (msg->arming_state == VehicleStatus::ARMING_STATE_ARMED);
                is_offboard_ = (msg->nav_state == VehicleStatus::NAVIGATION_STATE_OFFBOARD);
            });

        odometry_sub_ = this->create_subscription<VehicleOdometry>(
            "/fmu/out/vehicle_odometry",
            rclcpp::SensorDataQoS(),
            std::bind(&PursuitGuidance::odometry_callback, this, std::placeholders::_1));

        // -------------------------------------------------------------
        // Control Loop Timer: 20 Hz (50 ms)
        // -------------------------------------------------------------
        timer_ = this->create_wall_timer(
            50ms, std::bind(&PursuitGuidance::control_loop, this));

        RCLCPP_INFO(this->get_logger(), "PursuitGuidance Node initialized in TAKEOFF state!");
    }

private:
    void detection_callback(const vision_msgs::msg::Detection2DArray::SharedPtr msg)
    {
        if (!msg->detections.empty()) {
            const auto &det = msg->detections[0];
            target_cx_ = static_cast<float>(det.bbox.center.position.x);
            target_cy_ = static_cast<float>(det.bbox.center.position.y);
            target_box_area_ = static_cast<float>(det.bbox.size_x * det.bbox.size_y);
            last_detection_time_ = this->now();
            target_detected_ = true;
        }
    }

    void odometry_callback(const VehicleOdometry::SharedPtr msg)
    {
        // In NED, z is negative altitude
        current_altitude_ = -msg->position[2];

        // ============================================================
        // EXERCISE 1: Quaternion to Yaw Angle
        // ============================================================
        // PX4 orientation quaternion: q = [w, x, y, z]
        // Formula for yaw (rotation around Down/Z axis):
        //   yaw = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z))
        float w = msg->q[0];
        float x = msg->q[1];
        float y = msg->q[2];
        float z = msg->q[3];

        // >>> TODO 1: Compute current_yaw_ from quaternion <<<
        current_yaw_ = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    }

    void control_loop()
    {
        // 1. Offboard Heartbeat: PX4 requires streaming setpoints before switching mode
        publish_offboard_control_mode();

        double target_alt = this->get_parameter("target_altitude").as_double();
        float target_z = -static_cast<float>(std::abs(target_alt));

        // Arm and enter Offboard mode once heartbeat is streaming
        if (offboard_setpoint_counter_ >= 10) {
            if (!is_offboard_) {
                publish_vehicle_command(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
            }
            if (!is_armed_) {
                publish_vehicle_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
            }
        }
        if (offboard_setpoint_counter_ < 100) {
            offboard_setpoint_counter_++;
        }

        // Check detection timeout (if no detection for 0.8s, target is lost)
        if (target_detected_) {
            double time_since_detection = (this->now() - last_detection_time_).seconds();
            if (time_since_detection > 0.8) {
                target_detected_ = false;
            }
        }

        // ============================================================
        // YOUR EXERCISES START HERE:
        // ============================================================

        // Desired body-frame commands
        float body_vx = 0.0f;    // Forward speed (+X forward, m/s)
        float body_vy = 0.0f;    // Lateral speed (+Y right, m/s)
        float yaw_rate = 0.0f;   // Turn rate (rad/s)

        // Read parameter gains
        double kp_yaw = this->get_parameter("kp_yaw").as_double();
        double kp_vel = this->get_parameter("kp_vel").as_double();
        double max_fwd_vel = this->get_parameter("max_forward_vel").as_double();
        double search_yaw = this->get_parameter("search_yaw_rate").as_double();
        double desired_box_area = this->get_parameter("target_box_area").as_double();

        // ------------------------------------------------------------
        // EXERCISE 2: State Transitions & State Actions
        // ------------------------------------------------------------
        // Switch between TAKEOFF, SEARCH, and TRACK:
        switch (current_state_)
        {
        case FlightState::TAKEOFF:
            // Condition to leave TAKEOFF: drone reached target altitude (e.g. current_altitude_ >= target_alt - 0.3)
            // If target_detected_, transition to TRACK. Otherwise, transition to SEARCH.
            if (current_altitude_ >= target_alt - 0.3) {
                current_state_ = target_detected_ ? FlightState::TRACK : FlightState::SEARCH;
                RCLCPP_INFO(this->get_logger(), "Takeoff complete! Switching state...");
            }
            break;

        case FlightState::SEARCH:
            // --------------------------------------------------------
            // EXERCISE 3: SEARCH Behavior
            // --------------------------------------------------------
            // If target_detected_ becomes true, transition to TRACK!
            // While searching, rotate in place at 'search_yaw' (rad/s) to scan the field.
            // >>> TODO 3: Implement SEARCH state logic <<<
            if (target_detected_) {
                current_state_ = FlightState::TRACK;
                RCLCPP_INFO(this->get_logger(), "Target acquired! Switching to TRACK.");
            } else {
                body_vx = 0.0f;
                yaw_rate = static_cast<float>(search_yaw);
            }
            break;

        case FlightState::TRACK:
            // --------------------------------------------------------
            // EXERCISE 4: TRACK Behavior (Image-Based Visual Servoing)
            // --------------------------------------------------------
            // If !target_detected_, transition to SEARCH!
            // When tracking:
            // 1. Horizontal Error (Image center is 320.0 for 640-wide image):
            //      error_x = (target_cx_ - 320.0f) / 320.0f;  // Normalized [-1, 1]
            //      yaw_rate = kp_yaw * error_x;
            //
            // 2. Distance Error via Bounding Box Area:
            //      error_area = (desired_box_area - target_box_area_) / desired_box_area;
            //      body_vx = kp_vel * error_area;
            //
            // >>> TODO 4: Implement TRACK IBVS calculations <<<
            if (!target_detected_) {
                current_state_ = FlightState::SEARCH;
                RCLCPP_WARN(this->get_logger(), "Target lost! Returning to SEARCH.");
            } else {
                // Horizontal pixel error -> Yaw rate
                float error_x = (target_cx_ - 320.0f) / 320.0f;
                yaw_rate = static_cast<float>(kp_yaw * error_x);

                // Box area error -> Forward speed
                float error_area = static_cast<float>((desired_box_area - target_box_area_) / desired_box_area);
                body_vx = static_cast<float>(kp_vel * error_area);
            }
            break;
        }

        // ------------------------------------------------------------
        // EXERCISE 5: Velocity Clamping & Body-to-World NED Transformation
        // ------------------------------------------------------------
        // A. Clamp body_vx to [0.0, max_fwd_vel]:
        //    (We don't want the drone flying backwards rapidly in v0)
        body_vx = std::clamp(body_vx, 0.0f, static_cast<float>(max_fwd_vel));

        // Clamp yaw_rate to [-1.0, 1.0] rad/s:
        yaw_rate = std::clamp(yaw_rate, -2.0f, 2.0f);

        // B. Project body velocity (vx forward, vy right) into world NED:
        //    In NED:
        //      vel_north = body_vx * cos(current_yaw_) - body_vy * sin(current_yaw_)
        //      vel_east  = body_vx * sin(current_yaw_) + body_vy * cos(current_yaw_)
        float vel_north = body_vx * std::cos(current_yaw_) - body_vy * std::sin(current_yaw_);
        float vel_east  = body_vx * std::sin(current_yaw_) + body_vy * std::cos(current_yaw_);

        // Send Setpoint to PX4:
        // - During TAKEOFF: hold position (0, 0, target_z) and yaw 0.0 to ensure solid offboard takeoff
        // - During TRACK / SEARCH: hold target_z, velocity-steer horizontally via IBVS, yaw at yaw_rate
        TrajectorySetpoint sp{};
        if (current_state_ == FlightState::TAKEOFF) {
            sp.position = {0.0f, 0.0f, target_z};
            sp.velocity = {NAN, NAN, NAN};
            sp.yaw = static_cast<float>(this->get_parameter("takeoff_yaw").as_double());
            sp.yawspeed = NAN;
        } else {
            sp.position = {NAN, NAN, target_z};
            sp.velocity = {vel_north, vel_east, NAN};
            sp.yaw = NAN;
            sp.yawspeed = yaw_rate;
        }
        sp.timestamp = this->now().nanoseconds() / 1000;
        trajectory_setpoint_pub_->publish(sp);
    }

    void publish_offboard_control_mode()
    {
        OffboardControlMode ocm{};
        // In visual pursuit, we control Position in Z (altitude hold),
        // and Velocity in X/Y (visual tracking)!
        ocm.position = true;
        ocm.velocity = true;
        ocm.acceleration = false;
        ocm.attitude = false;
        ocm.body_rate = false;
        ocm.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        offboard_control_mode_pub_->publish(ocm);
    }

    void publish_vehicle_command(uint16_t command, float param1 = 0.0f, float param2 = 0.0f)
    {
        VehicleCommand msg{};
        msg.param1 = param1;
        msg.param2 = param2;
        msg.command = command;
        msg.target_system = 1;
        msg.target_component = 1;
        msg.source_system = 1;
        msg.source_component = 1;
        msg.from_external = true;
        msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
        vehicle_command_pub_->publish(msg);
    }

    // Node state & data
    FlightState current_state_;
    uint64_t offboard_setpoint_counter_;
    bool is_armed_;
    bool is_offboard_;
    float current_altitude_;
    float current_yaw_;

    // Target tracking state
    bool target_detected_;
    float target_cx_;
    float target_cy_;
    float target_box_area_;
    rclcpp::Time last_detection_time_;

    // ROS 2 communication
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<OffboardControlMode>::SharedPtr offboard_control_mode_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr trajectory_setpoint_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr vehicle_command_pub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_sub_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr vehicle_status_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr odometry_sub_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PursuitGuidance>());
    rclcpp::shutdown();
    return 0;
}
