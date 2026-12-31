#pragma once

#include "pursuit_localizer/target_localizer.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace pursuit_localizer {

class AirTargetEKF
{
public:
    AirTargetEKF()
    {
        x_.setZero();
        P_.setIdentity();
        H_.setZero();
        H_.topLeftCorner<3, 3>().setIdentity();
    }

    void init(const Eigen::Vector3d &p0, const Eigen::Vector3d &v0 = Eigen::Vector3d::Zero())
    {
        x_.head<3>() = p0;
        x_.tail<3>() = v0;
        P_.setZero();
        P_(0, 0) = 100.0;
        P_(1, 1) = 100.0;
        P_(2, 2) = 100.0;
        P_(3, 3) = 25.0;
        P_(4, 4) = 25.0;
        P_(5, 5) = 25.0;
        initialized_ = true;
    }

    void predict(double dt, double accel_noise_std, bool coasting)
    {
        if (!initialized_ || dt <= 0.0) {
            return;
        }
        Eigen::Matrix<double, 6, 6> F = Eigen::Matrix<double, 6, 6>::Identity();
        F(0, 3) = dt;
        F(1, 4) = dt;
        F(2, 5) = dt;

        const double a2 = accel_noise_std * accel_noise_std;
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt3 * dt;
        const double q_pp = 0.25 * a2 * dt4;
        const double q_pv = 0.5 * a2 * dt3;
        const double q_vv = a2 * dt2;

        Eigen::Matrix<double, 6, 6> Q = Eigen::Matrix<double, 6, 6>::Zero();
        for (int i = 0; i < 3; ++i) {
            Q(i, i) = q_pp;
            Q(i, i + 3) = q_pv;
            Q(i + 3, i) = q_pv;
            Q(i + 3, i + 3) = q_vv;
        }

        if (coasting) {
            x_.tail<3>() *= 0.985;
        }
        x_ = F * x_;
        P_ = F * P_ * F.transpose() + Q;
    }

    bool update_monocular(
        double u,
        double v,
        double bbox_w,
        double bbox_h,
        const CameraIntrinsics &K,
        const CameraExtrinsics &ext,
        const DronePoseEnu &drone,
        double target_span_m = 2.5,
        double body_ang_rate_rad_s = 0.0)
    {
        if (K.fx <= 0.0 || K.fy <= 0.0) {
            return false;
        }

        const Eigen::Vector3d ray_opt(
            (u - K.cx) / K.fx,
            (v - K.cy) / K.fy,
            1.0);
        const Eigen::Vector3d ray_opt_unit = ray_opt.normalized();

        const Eigen::Vector3d cam_pos_enu = drone.position + drone.R_enu_flu * ext.t_flu_cam;
        const Eigen::Matrix3d R_enu_opt =
            drone.R_enu_flu * R_flu_cam(ext.pitch_rad) * R_cam_opt();
        const Eigen::Vector3d d = (R_enu_opt * ray_opt_unit).normalized();

        const double span_px = std::max(10.0, std::max(bbox_w, bbox_h));
        const double R_meas = std::clamp(K.fx * target_span_m / span_px, 2.5, 110.0);
        const Eigen::Vector3d z = cam_pos_enu + R_meas * d;

        if (!initialized_) {
            init(z);
            return true;
        }

        // Anisotropic covariance: large variance along LOS (noisy wingspan range),
        // bearing variance scaled with body angular rate to absorb attitude lag.
        const double sigma_r = 0.30 * R_meas + 2.0;
        const double sigma_ang = 0.045 + 0.08 * std::min(4.0, std::max(0.0, body_ang_rate_rad_s));
        const double sigma_perp = std::max(0.4, sigma_ang * R_meas);
        const Eigen::Matrix3d ddT = d * d.transpose();
        Eigen::Matrix3d R_cov =
            (sigma_r * sigma_r) * ddT +
            (sigma_perp * sigma_perp) * (Eigen::Matrix3d::Identity() - ddT);

        const Eigen::Vector3d y = z - H_ * x_;
        Eigen::Matrix3d S = H_ * P_ * H_.transpose() + R_cov;

        // Chi-square innovation gating: reject transient lag spikes / false contours
        // while the track is healthy; open gate automatically after prolonged coasting.
        const double d2 = y.transpose() * S.inverse() * y;
        if (d2 > 16.0 && pos_std_3d() < 12.0) {
            return false;
        }
        if (d2 > 16.0) {
            R_cov *= (d2 / 9.0);
            S = H_ * P_ * H_.transpose() + R_cov;
        }

        const Eigen::Matrix<double, 6, 3> K_gain = P_ * H_.transpose() * S.inverse();

        x_ = x_ + K_gain * y;

        // Clamp physically unreasonable velocities and ground penetration
        const double v_norm = x_.tail<3>().norm();
        if (v_norm > 20.0) {
            x_.tail<3>() *= (20.0 / v_norm);
        }
        if (x_(2) < 2.0) {
            x_(2) = 2.0;
        }

        const Eigen::Matrix<double, 6, 6> I = Eigen::Matrix<double, 6, 6>::Identity();
        const Eigen::Matrix<double, 6, 6> I_KH = I - K_gain * H_;
        P_ = I_KH * P_ * I_KH.transpose() + K_gain * R_cov * K_gain.transpose();
        return true;
    }

    bool initialized() const { return initialized_; }
    Eigen::Vector3d position() const { return x_.head<3>(); }
    Eigen::Vector3d velocity() const { return x_.tail<3>(); }
    Eigen::Matrix3d pos_cov() const { return P_.topLeftCorner<3, 3>(); }
    double pos_std_3d() const { return std::sqrt(std::max(0.0, pos_cov().trace())); }

private:
    bool initialized_ = false;
    Eigen::Matrix<double, 6, 1> x_;
    Eigen::Matrix<double, 6, 6> P_;
    Eigen::Matrix<double, 3, 6> H_;
};

inline Eigen::Vector3d compute_pn3d_step(
    const Eigen::Vector3d &p_d,
    const Eigen::Vector3d &v_d,
    const Eigen::Vector3d &p_t,
    const Eigen::Vector3d &v_t,
    const Eigen::Vector3d &v_cmd_prev,
    double dt,
    double nav_gain = 3.5,
    double intercept_speed = 18.0,
    double max_vz = 8.5,
    double max_accel = 14.0)
{
    const Eigen::Vector3d r = p_t - p_d;
    const double R = std::max(0.5, r.norm());
    const Eigen::Vector3d u_los = r / R;
    const Eigen::Vector3d v_t_perp = v_t - v_t.dot(u_los) * u_los;
    const Eigen::Vector3d v_rel = v_t - v_d;
    const Eigen::Vector3d Omega = r.cross(v_rel) / (R * R);

    // Zero-lag exact 3D collision-course velocity + PN LOS-rate nulling
    Eigen::Vector3d v_perp = v_t_perp + (nav_gain - 1.0) * 0.25 * (Omega.cross(u_los) * R);
    const double max_perp = 0.85 * intercept_speed;
    if (v_perp.norm() > max_perp) {
        v_perp *= (max_perp / v_perp.norm());
    }
    const double v_along = std::sqrt(std::max(16.0, intercept_speed * intercept_speed - v_perp.squaredNorm()));
    Eigen::Vector3d v_cmd = v_along * u_los + v_perp;

    // Mild rate limit only when v_cmd_prev is active
    const Eigen::Vector3d dv = v_cmd - v_cmd_prev;
    const double max_dv = std::max(1.0, max_accel * dt);
    if (v_cmd_prev.norm() > 0.5 && dv.norm() > max_dv) {
        v_cmd = v_cmd_prev + dv * (max_dv / dv.norm());
    }

    const double v_xy = v_cmd.head<2>().norm();
    if (v_xy > intercept_speed) {
        v_cmd.head<2>() *= (intercept_speed / v_xy);
    }
    v_cmd.z() = std::clamp(v_cmd.z(), -max_vz, max_vz);
    return v_cmd;
}

}  // namespace pursuit_localizer
