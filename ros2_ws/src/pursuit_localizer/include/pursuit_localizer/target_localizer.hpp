#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <deque>

namespace pursuit_localizer {

struct CameraIntrinsics {
    double fx = 269.6;
    double fy = 269.6;
    double cx = 320.0;
    double cy = 240.0;
};

struct CameraExtrinsics {
    Eigen::Vector3d t_flu_cam{0.12, 0.03, 0.242};
    double pitch_rad = 0.42;  // positive pitch around +Y (left) tilts camera down
};

struct DronePoseEnu {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_enu_flu = Eigen::Matrix3d::Identity();
};

struct StampedDronePose {
    double t_sec = 0.0;
    DronePoseEnu pose;
};

class PoseBuffer
{
public:
    explicit PoseBuffer(std::size_t max_size = 120) : max_size_(max_size) {}

    void push(double t_sec, const DronePoseEnu &pose)
    {
        if (!buf_.empty()) {
            if (t_sec == buf_.back().t_sec) {
                buf_.back().pose = pose;
                return;
            }
            if (t_sec < buf_.back().t_sec) {
                return;
            }
        }
        buf_.push_back(StampedDronePose{t_sec, pose});
        while (buf_.size() > max_size_) {
            buf_.pop_front();
        }
    }

    bool lookup(double query_t, DronePoseEnu &out, double &lag_ms) const
    {
        if (buf_.empty()) {
            lag_ms = 0.0;
            return false;
        }
        lag_ms = (buf_.back().t_sec - query_t) * 1000.0;

        // Clock mismatch fallback (e.g. PX4 monotonic vs ROS/Gazebo wall clock)
        if (std::abs(buf_.back().t_sec - query_t) > 2.0) {
            out = buf_.back().pose;
            return false;
        }
        if (query_t <= buf_.front().t_sec) {
            out = buf_.front().pose;
            return true;
        }
        if (query_t >= buf_.back().t_sec) {
            out = buf_.back().pose;
            return true;
        }

        for (std::size_t i = 0; i + 1 < buf_.size(); ++i) {
            const auto &a = buf_[i];
            const auto &b = buf_[i + 1];
            if (a.t_sec <= query_t && query_t <= b.t_sec) {
                const double alpha = (query_t - a.t_sec) / std::max(1e-9, b.t_sec - a.t_sec);
                out.position = (1.0 - alpha) * a.pose.position + alpha * b.pose.position;
                const Eigen::Quaterniond qa(a.pose.R_enu_flu);
                const Eigen::Quaterniond qb(b.pose.R_enu_flu);
                out.R_enu_flu = qa.slerp(alpha, qb).toRotationMatrix();
                return true;
            }
        }
        out = buf_.back().pose;
        return true;
    }

    std::size_t size() const { return buf_.size(); }

private:
    std::size_t max_size_;
    std::deque<StampedDronePose> buf_;
};

inline Eigen::Matrix3d R_enu_ned()
{
    Eigen::Matrix3d R;
    R << 0.0, 1.0,  0.0,
         1.0, 0.0,  0.0,
         0.0, 0.0, -1.0;
    return R;
}

inline Eigen::Matrix3d R_frd_flu()
{
    return Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
}

// Maps a vector in OpenCV optical frame (X right, Y down, Z fwd)
// into Gazebo/ROS camera frame (X fwd, Y left, Z up).
inline Eigen::Matrix3d R_cam_opt()
{
    Eigen::Matrix3d R;
    R <<  0.0,  0.0, 1.0,
         -1.0,  0.0, 0.0,
          0.0, -1.0, 0.0;
    return R;
}

inline Eigen::Matrix3d R_flu_cam(double pitch_rad)
{
    return Eigen::AngleAxisd(pitch_rad, Eigen::Vector3d::UnitY()).toRotationMatrix();
}

inline DronePoseEnu px4_ned_to_enu(
    const Eigen::Vector3d &p_ned,
    const Eigen::Quaterniond &q_ned_frd,
    const Eigen::Vector3d &spawn_enu = Eigen::Vector3d(0.0, 0.0, 0.2))
{
    DronePoseEnu out;
    out.position = R_enu_ned() * p_ned + spawn_enu;
    out.R_enu_flu = R_enu_ned() * q_ned_frd.normalized().toRotationMatrix() * R_frd_flu();
    return out;
}

inline bool project_pixel_to_plane(
    double u,
    double v,
    const CameraIntrinsics &K,
    const CameraExtrinsics &ext,
    const DronePoseEnu &drone,
    double plane_z,
    Eigen::Vector3d &hit_enu,
    Eigen::Vector3d &cam_pos_enu,
    Eigen::Vector3d &ray_dir_enu)
{
    if (K.fx <= 0.0 || K.fy <= 0.0) {
        return false;
    }

    const Eigen::Vector3d ray_opt(
        (u - K.cx) / K.fx,
        (v - K.cy) / K.fy,
        1.0);
    const Eigen::Vector3d ray_opt_unit = ray_opt.normalized();

    cam_pos_enu = drone.position + drone.R_enu_flu * ext.t_flu_cam;
    const Eigen::Matrix3d R_enu_opt =
        drone.R_enu_flu * R_flu_cam(ext.pitch_rad) * R_cam_opt();
    ray_dir_enu = (R_enu_opt * ray_opt_unit).normalized();

    // Reject grazing horizon rays so small pitch errors don't throw range to 70-80 m
    if (ray_dir_enu.z() >= -0.05) {
        return false;
    }

    const double t = (plane_z - cam_pos_enu.z()) / ray_dir_enu.z();
    if (t < 0.5 || t > 45.0) {
        return false;
    }

    hit_enu = cam_pos_enu + t * ray_dir_enu;
    return true;
}

class GroundTargetEKF
{
public:
    GroundTargetEKF()
    {
        x_.setZero();
        P_.setIdentity();
        H_.setZero();
        H_(0, 0) = 1.0;
        H_(1, 1) = 1.0;
    }

    void init(double x0, double y0)
    {
        x_ << x0, y0, 0.0, 0.0;
        P_.setZero();
        P_(0, 0) = 1.0;
        P_(1, 1) = 1.0;
        P_(2, 2) = 4.0;
        P_(3, 3) = 4.0;
        initialized_ = true;
    }

    void predict(double dt, double process_noise, bool coasting)
    {
        if (!initialized_ || dt <= 0.0) {
            return;
        }
        Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
        F(0, 2) = dt;
        F(1, 3) = dt;

        Eigen::Matrix4d Q = Eigen::Matrix4d::Zero();
        const double q_pos = process_noise * 0.25 * dt * dt;
        const double q_vel = process_noise * dt;
        Q(0, 0) = q_pos;
        Q(1, 1) = q_pos;
        Q(2, 2) = q_vel;
        Q(3, 3) = q_vel;

        if (coasting) {
            // Mild damping during dropouts prevents runaway drift
            x_(2) *= 0.98;
            x_(3) *= 0.98;
        }
        x_ = F * x_;
        P_ = F * P_ * F.transpose() + Q;
    }

    void update(double meas_x, double meas_y, double range_m, double base_meas_std)
    {
        if (!initialized_) {
            init(meas_x, meas_y);
            return;
        }

        const double scale = std::max(0.5, range_m / 10.0);
        const double var = (base_meas_std * scale) * (base_meas_std * scale);
        Eigen::Matrix2d R = Eigen::Matrix2d::Identity() * var;

        Eigen::Vector2d z(meas_x, meas_y);
        Eigen::Vector2d y = z - H_ * x_;
        Eigen::Matrix2d S = H_ * P_ * H_.transpose() + R;
        Eigen::Matrix<double, 4, 2> K = P_ * H_.transpose() * S.inverse();

        x_ = x_ + K * y;
        const double v_norm = x_.tail<2>().norm();
        if (v_norm > 4.0) {
            x_.tail<2>() *= (4.0 / v_norm);
        }
        const Eigen::Matrix4d I = Eigen::Matrix4d::Identity();
        P_ = (I - K * H_) * P_;
    }

    bool initialized() const { return initialized_; }
    Eigen::Vector2d position() const { return x_.head<2>(); }
    Eigen::Vector2d velocity() const { return x_.tail<2>(); }
    Eigen::Matrix2d pos_cov() const { return P_.topLeftCorner<2, 2>(); }

private:
    bool initialized_ = false;
    Eigen::Vector4d x_;
    Eigen::Matrix4d P_;
    Eigen::Matrix<double, 2, 4> H_;
};

}  // namespace pursuit_localizer
