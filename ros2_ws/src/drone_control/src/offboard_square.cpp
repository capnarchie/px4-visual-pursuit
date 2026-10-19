#include <rclcpp/rclcpp.hpp>

// TODO: Include necessary PX4 message headers:
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <atomic>
#include <rclcpp/rclcpp.hpp>
#include <stdint.h>
#include <chrono>
#include <iostream>
using namespace std::chrono;
using namespace std::chrono_literals;
using namespace px4_msgs::msg;
class OffboardSquareFlight : public rclcpp::Node
{
public:
    OffboardSquareFlight() : Node("offboard_square_flight")
    {
        // STEP 1: Set up publishers for offboard control mode, trajectory setpoint, and vehicle command.
        // Hint: Topics are typically:
        //   - "/fmu/in/offboard_control_mode"
        //   - "/fmu/in/trajectory_setpoint"
        //   - "/fmu/in/vehicle_command"
        offboard_control_mode_publisher_ = this->create_publisher<OffboardControlMode>("/fmu/in/offboard_control_mode", 10);
        trajectory_setpoint_publisher_ = this->create_publisher<TrajectorySetpoint>("/fmu/in/trajectory_setpoint", 10);
		vehicle_command_publisher_ = this->create_publisher<VehicleCommand>("/fmu/in/vehicle_command", 10);

        // STEP 2: (Optional) Set up a subscriber for vehicle odometry:
        //   - "/fmu/out/vehicle_odometry" (with Best Effort / sensor QoS)
        // to read the drone's live position (x, y, z in NED).
        vehicle_odometry_subscriber_ = this->create_subscription<VehicleOdometry>("/fmu/out/vehicle_odometry", rclcpp::SensorDataQoS(), [this](const VehicleOdometry::SharedPtr msg) {
        current_x_ = msg->position[0];
        current_y_ = msg->position[1];
        current_z_ = msg->position[2];
    });
        // STEP 3: Create a timer (e.g. 100ms / 10Hz) to drive the control loop.
        offboard_setpoint_counter_ = 0;

		auto timer_callback = [this]() -> void {

			if (offboard_setpoint_counter_ == 10) {
				// Change to Offboard mode after 10 setpoints
				this->publish_vehicle_command(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1, 6);

				// Arm the vehicle
				this->arm();
			}
            // offboard_control_mode needs to be paired with trajectory_setpoint
            publish_offboard_control_mode();

            if (offboard_setpoint_counter_ < 100){
                publish_trajectory_setpoint(0.0f, 0.0f, -5.0f);
            }
            else if (offboard_setpoint_counter_ < 200){
                publish_trajectory_setpoint(10.0f, 0.0f, -5.0f);
            }
            else if (offboard_setpoint_counter_ < 300){
                publish_trajectory_setpoint(10.0f, 10.0f, -5.0f);
            }
            else if (offboard_setpoint_counter_ < 400){
                publish_trajectory_setpoint(0.0f, 10.0f, -5.0f);
            }
            else if (offboard_setpoint_counter_ < 500){
                publish_trajectory_setpoint(0.0f, 0.0f, -5.0f);
            }
            

			// stop the counter after reaching 11
			if (offboard_setpoint_counter_ < 501) {
				offboard_setpoint_counter_++;
			}
            else if (offboard_setpoint_counter_ >= 500)
            {
                publish_vehicle_command(VehicleCommand::VEHICLE_CMD_NAV_LAND);
            }
		};
		timer_ = this->create_wall_timer(100ms, timer_callback);
    }
    void arm();
	void disarm();

private:
    // Write your flight logic, state machine, waypoint tracking, arming, and landing functions here.
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<OffboardControlMode>::SharedPtr offboard_control_mode_publisher_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr trajectory_setpoint_publisher_;
	rclcpp::Publisher<VehicleCommand>::SharedPtr vehicle_command_publisher_;

    rclcpp::Subscription<VehicleOdometry>::SharedPtr vehicle_odometry_subscriber_;

	std::atomic<uint64_t> timestamp_;   //!< common synced timestamped
	uint64_t offboard_setpoint_counter_; 
    void publish_offboard_control_mode();
	void publish_trajectory_setpoint(float x, float y, float z);
	void publish_vehicle_command(uint16_t command, float param1 = 0.0, float param2 = 0.0);
    float current_x_ = 0.0f;
    float current_y_ = 0.0f;
    float current_z_ = 0.0f;
};


/**
 * @brief Send a command to Arm the vehicle
 */
void OffboardSquareFlight::arm()
{
	publish_vehicle_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0);

	RCLCPP_INFO(this->get_logger(), "Arm command send");
}

/**
 * @brief Send a command to Disarm the vehicle
 */
void OffboardSquareFlight::disarm()
{
	publish_vehicle_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0);

	RCLCPP_INFO(this->get_logger(), "Disarm command send");
}

void OffboardSquareFlight::publish_offboard_control_mode()
{
	OffboardControlMode msg{};
	msg.position = true;
	msg.velocity = false;
	msg.acceleration = false;
	msg.attitude = false;
	msg.body_rate = false;
	msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
	offboard_control_mode_publisher_->publish(msg);
}

void OffboardSquareFlight::publish_trajectory_setpoint(float x, float y, float z)
{
	TrajectorySetpoint msg{};
	msg.position = {x, y, z};
	msg.yaw = 0;
	msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
	trajectory_setpoint_publisher_->publish(msg);
}


/**
 * @brief Publish vehicle commands
 * @param command   Command code (matches VehicleCommand and MAVLink MAV_CMD codes)
 * @param param1    Command parameter 1
 * @param param2    Command parameter 2
 */
void OffboardSquareFlight::publish_vehicle_command(uint16_t command, float param1, float param2)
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


int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<OffboardSquareFlight>());
    rclcpp::shutdown();
    return 0;
}
