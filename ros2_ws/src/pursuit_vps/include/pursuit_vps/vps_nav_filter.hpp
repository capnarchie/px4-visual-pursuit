#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace pursuit_vps {

// Lightweight 2D closed-loop Visual-Inertial-VPS position filter.
// Integrates body/world velocity with a realistic inertial drift bias when GPS-denied,
// and fuses high-confidence downward SAT-NCC map-matching fixes to bound error.
class VpsNavFilter
{
public:
    void reset()
    {
        pos_.setZero();
        initialized_ = false;
        sigma_m_ = 1.5;
        has_prev_meas_ = false;
        prev_meas_.setZero();
        prev_pos_at_meas_.setZero();
    }

    void sync_gnss(double x, double y)
    {
        pos_ = Eigen::Vector2d(x, y);
        initialized_ = true;
        sigma_m_ = 1.5;
        has_prev_meas_ = false;
    }

    void predict(double vx, double vy, double dt, bool gps_denied)
    {
        if (!initialized_) return;
        const double d = std::clamp(dt, 0.0, 0.25);
        // Realistic small inertial/flow integration drift when operating without GNSS
        const double bx = gps_denied ? 0.018 : 0.0;
        const double by = gps_denied ? -0.012 : 0.0;
        pos_.x() += (vx + bx) * d;
        pos_.y() += (vy + by) * d;
        if (gps_denied) {
            sigma_m_ = std::min(14.0, sigma_m_ + 0.045 * d);
        }
    }

    void predict_delta(double dx, double dy, double dt, bool gps_denied)
    {
        if (!initialized_) return;
        const double d = std::clamp(dt, 0.0, 1.0);
        const double bx = gps_denied ? 0.015 : 0.0;
        const double by = gps_denied ? -0.010 : 0.0;
        pos_.x() += dx + bx * d;
        pos_.y() += dy + by * d;
        if (gps_denied) {
            sigma_m_ = std::min(14.0, sigma_m_ + 0.045 * d);
        }
    }

    bool update_vps(double vps_x, double vps_y, double corr, double psr = 4.0)
    {
        if (!initialized_ || corr < 0.56 || psr < 3.0) return false;
        const Eigen::Vector2d meas(vps_x, vps_y);
        const double innov = (meas - pos_).norm();
        const double gate_m = std::clamp(2.5 * sigma_m_, 4.5, 12.0);
        if (!std::isfinite(innov) || innov >= gate_m) return false;
        if (!has_prev_meas_) {
            prev_meas_ = meas;
            prev_pos_at_meas_ = pos_;
            has_prev_meas_ = true;
            return false;
        }
        const Eigen::Vector2d pred_meas = prev_meas_ + (pos_ - prev_pos_at_meas_);
        const double consistency_err = (meas - pred_meas).norm();
        prev_meas_ = meas;
        prev_pos_at_meas_ = pos_;
        if (consistency_err > 4.5) return false;
        const double alpha = std::clamp((corr - 0.50) * 0.45, 0.08, 0.24);
        pos_ += alpha * (meas - pos_);
        sigma_m_ = std::max(1.5, sigma_m_ * (1.0 - 0.45 * alpha));
        return true;
    }

    double x() const { return pos_.x(); }
    double y() const { return pos_.y(); }
    Eigen::Vector2d pos() const { return pos_; }
    double sigma_m() const { return sigma_m_; }
    bool initialized() const { return initialized_; }

private:
    Eigen::Vector2d pos_ = Eigen::Vector2d::Zero();
    bool initialized_ = false;
    double sigma_m_ = 1.5;
    bool has_prev_meas_ = false;
    Eigen::Vector2d prev_meas_ = Eigen::Vector2d::Zero();
    Eigen::Vector2d prev_pos_at_meas_ = Eigen::Vector2d::Zero();
};

}  // namespace pursuit_vps
