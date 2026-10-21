#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <chrono>
#include <cmath>

using namespace std::chrono_literals;
using namespace px4_msgs::msg;

class OffboardHover : public rclcpp::Node
{
public:
    OffboardHover() : Node("offboard_hover"), offboard_setpoint_counter_(0), is_armed_(false), is_offboard_(false)
    {
        this->declare_parameter<double>("altitude", 2.5);
        this->declare_parameter<double>("yaw", 0.0);

        offboard_control_mode_publisher_ = this->create_publisher<OffboardControlMode>(
            "/fmu/in/offboard_control_mode", 10);
        trajectory_setpoint_publisher_ = this->create_publisher<TrajectorySetpoint>(
            "/fmu/in/trajectory_setpoint", 10);
        vehicle_command_publisher_ = this->create_publisher<VehicleCommand>(
            "/fmu/in/vehicle_command", 10);

        // Listen to vehicle status to monitor arming and nav_state
        vehicle_status_subscriber_ = this->create_subscription<VehicleStatus>(
            "/fmu/out/vehicle_status",
            rclcpp::SensorDataQoS(),
            [this](const VehicleStatus::SharedPtr msg) {
                is_armed_ = (msg->arming_state == VehicleStatus::ARMING_STATE_ARMED);
                is_offboard_ = (msg->nav_state == VehicleStatus::NAVIGATION_STATE_OFFBOARD);
            });

        timer_ = this->create_wall_timer(100ms, [this]() {
            double alt = this->get_parameter("altitude").as_double();
            float target_z = -static_cast<float>(std::abs(alt));

            // Stream offboard control mode
            OffboardControlMode ocm{};
            ocm.position = true;
            ocm.velocity = false;
            ocm.acceleration = false;
            ocm.attitude = false;
            ocm.body_rate = false;
            ocm.timestamp = this->get_clock()->now().nanoseconds() / 1000;
            offboard_control_mode_publisher_->publish(ocm);

            // Stream hover setpoint at (0, 0, target_z)
            TrajectorySetpoint sp{};
            sp.position = {0.0f, 0.0f, target_z};
            double yaw = this->get_parameter("yaw").as_double();
            sp.yaw = static_cast<float>(yaw);
            sp.timestamp = this->get_clock()->now().nanoseconds() / 1000;
            trajectory_setpoint_publisher_->publish(sp);

            // Once 10 setpoints are streamed, repeatedly command mode switch & arming until confirmed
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
        });
    }

private:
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
        vehicle_command_publisher_->publish(msg);
    }

    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<OffboardControlMode>::SharedPtr offboard_control_mode_publisher_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr trajectory_setpoint_publisher_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr vehicle_command_publisher_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr vehicle_status_subscriber_;

    uint64_t offboard_setpoint_counter_;
    bool is_armed_;
    bool is_offboard_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<OffboardHover>());
    rclcpp::shutdown();
    return 0;
}
