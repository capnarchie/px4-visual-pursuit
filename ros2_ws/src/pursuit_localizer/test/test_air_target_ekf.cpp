#include <gtest/gtest.h>

#include "pursuit_localizer/air_target_ekf.hpp"

#include <cmath>

namespace {

bool project_enu_to_pixel(
    const Eigen::Vector3d &p_target_enu,
    const pursuit_localizer::CameraIntrinsics &K,
    const pursuit_localizer::CameraExtrinsics &ext,
    const pursuit_localizer::DronePoseEnu &drone,
    double target_span_m,
    double &u_out,
    double &v_out,
    double &bbox_px_out)
{
    const Eigen::Vector3d cam_pos = drone.position + drone.R_enu_flu * ext.t_flu_cam;
    const Eigen::Matrix3d R_enu_opt =
        drone.R_enu_flu * pursuit_localizer::R_flu_cam(ext.pitch_rad) * pursuit_localizer::R_cam_opt();
    const Eigen::Vector3d p_opt = R_enu_opt.transpose() * (p_target_enu - cam_pos);
    if (p_opt.z() <= 0.5) {
        return false;
    }
    u_out = K.fx * (p_opt.x() / p_opt.z()) + K.cx;
    v_out = K.fy * (p_opt.y() / p_opt.z()) + K.cy;
    bbox_px_out = K.fx * target_span_m / p_opt.z();
    return true;
}

TEST(AirTargetEKFTest, ConvergesOnClimbingCrossingTarget)
{
    pursuit_localizer::CameraIntrinsics K{245.5, 245.5, 320.0, 240.0};
    pursuit_localizer::CameraExtrinsics ext;
    ext.t_flu_cam = Eigen::Vector3d(0.12, 0.0, 0.24);
    ext.pitch_rad = -0.21;  // +12 deg UP

    pursuit_localizer::AirTargetEKF ekf;
    Eigen::Vector3d p_t(35.0, -10.0, 18.0);
    const Eigen::Vector3d v_t(6.0, 8.0, 2.0);
    const double dt = 0.05;

    for (int i = 0; i < 80; ++i) {
        const double t = i * dt;
        pursuit_localizer::DronePoseEnu drone;
        drone.position = Eigen::Vector3d(4.0 * t, 2.0 * t, 14.0 + 1.0 * t);
        drone.R_enu_flu = Eigen::Matrix3d::Identity();

        ekf.predict(dt, 1.5, false);
        double u = 0.0, v = 0.0, bbox_px = 0.0;
        ASSERT_TRUE(project_enu_to_pixel(p_t, K, ext, drone, 2.5, u, v, bbox_px));
        ASSERT_TRUE(ekf.update_monocular(u, v, bbox_px, bbox_px * 0.5, K, ext, drone, 2.5));

        p_t += v_t * dt;
    }

    const double pos_err = (ekf.position() - p_t).norm();
    const double vel_err = (ekf.velocity() - v_t).norm();
    EXPECT_LT(pos_err, 2.5);
    EXPECT_LT(vel_err, 2.0);
}

TEST(AirTargetEKFTest, AnisotropicBearingRejectsRangeNoise)
{
    pursuit_localizer::CameraIntrinsics K{245.5, 245.5, 320.0, 240.0};
    pursuit_localizer::CameraExtrinsics ext;
    ext.t_flu_cam = Eigen::Vector3d(0.12, 0.0, 0.24);
    ext.pitch_rad = -0.21;

    pursuit_localizer::DronePoseEnu drone;
    drone.position = Eigen::Vector3d(0.0, 0.0, 16.0);
    drone.R_enu_flu = Eigen::Matrix3d::Identity();

    const Eigen::Vector3d p_t(35.0, 0.0, 22.0);
    pursuit_localizer::AirTargetEKF ekf;
    const double dt = 0.05;

    for (int i = 0; i < 80; ++i) {
        ekf.predict(dt, 1.0, false);
        double u = 0.0, v = 0.0, bbox_px = 0.0;
        ASSERT_TRUE(project_enu_to_pixel(p_t, K, ext, drone, 2.5, u, v, bbox_px));
        const double noisy_scale = (i % 2 == 0) ? 1.30 : 0.70;
        ASSERT_TRUE(ekf.update_monocular(u, v, bbox_px * noisy_scale, bbox_px * 0.5 * noisy_scale, K, ext, drone, 2.5));
    }

    const double raw_noise_err = std::abs(35.0 * (1.0 / 0.70 - 1.0));  // ~15 m
    const double ekf_err = (ekf.position() - p_t).norm();
    EXPECT_LT(ekf_err, 0.35 * raw_noise_err);
}

TEST(AirTargetEKFTest, CoastingGrowsCovarianceAndReacquires)
{
    pursuit_localizer::CameraIntrinsics K{245.5, 245.5, 320.0, 240.0};
    pursuit_localizer::CameraExtrinsics ext;
    ext.t_flu_cam = Eigen::Vector3d(0.12, 0.0, 0.24);
    ext.pitch_rad = -0.21;

    pursuit_localizer::DronePoseEnu drone;
    drone.position = Eigen::Vector3d(0.0, 0.0, 16.0);
    drone.R_enu_flu = Eigen::Matrix3d::Identity();

    Eigen::Vector3d p_t(30.0, 2.0, 21.0);
    const Eigen::Vector3d v_t(0.0, 2.0, 0.5);
    pursuit_localizer::AirTargetEKF ekf;
    const double dt = 0.05;

    for (int i = 0; i < 30; ++i) {
        ekf.predict(dt, 2.0, false);
        double u = 0.0, v = 0.0, bbox_px = 0.0;
        ASSERT_TRUE(project_enu_to_pixel(p_t, K, ext, drone, 2.5, u, v, bbox_px));
        ASSERT_TRUE(ekf.update_monocular(u, v, bbox_px, bbox_px * 0.5, K, ext, drone, 2.5));
        p_t += v_t * dt;
    }
    const double std_before_coast = ekf.pos_std_3d();

    // Drop detections for 1.5 s (30 steps)
    for (int i = 0; i < 30; ++i) {
        ekf.predict(dt, 2.0, true);
        p_t += v_t * dt;
    }
    const double std_after_coast = ekf.pos_std_3d();
    EXPECT_GT(std_after_coast, std_before_coast * 1.25);

    // Re-acquire for 1.0 s
    for (int i = 0; i < 20; ++i) {
        ekf.predict(dt, 2.0, false);
        double u = 0.0, v = 0.0, bbox_px = 0.0;
        ASSERT_TRUE(project_enu_to_pixel(p_t, K, ext, drone, 2.5, u, v, bbox_px));
        ASSERT_TRUE(ekf.update_monocular(u, v, bbox_px, bbox_px * 0.5, K, ext, drone, 2.5));
        p_t += v_t * dt;
    }
    const double std_after_reacq = ekf.pos_std_3d();
    EXPECT_LT(std_after_reacq, std_after_coast);
}

TEST(AirTargetEKFTest, TruePn3dInterceptsCrossingClimbingTarget)
{
    Eigen::Vector3d p_d(0.0, 0.0, 16.0);
    Eigen::Vector3d v_d(0.0, 0.0, 0.0);
    Eigen::Vector3d v_cmd(0.0, 0.0, 0.0);

    Eigen::Vector3d p_t(50.0, -15.0, 20.0);
    const Eigen::Vector3d v_t(0.0, 10.0, 2.5);

    const double dt = 0.02;
    double min_miss = 1e9;
    for (int i = 0; i < 600; ++i) {
        v_cmd = pursuit_localizer::compute_pn3d_step(
            p_d, v_d, p_t, v_t, v_cmd, dt, 3.5, 18.0, 8.5, 14.0);
        // Simple first-order vehicle lag
        v_d += (v_cmd - v_d) * std::min(1.0, dt * 8.0);
        p_d += v_d * dt;
        p_t += v_t * dt;
        min_miss = std::min(min_miss, (p_t - p_d).norm());
        if (min_miss < 0.5) {
            break;
        }
    }
    EXPECT_LT(min_miss, 1.0);
}

TEST(AirTargetEKFTest, RejectsTransientOutlierWithoutCollapse)
{
    pursuit_localizer::CameraIntrinsics K{245.5, 245.5, 320.0, 240.0};
    pursuit_localizer::CameraExtrinsics ext;
    ext.t_flu_cam = Eigen::Vector3d(0.12, 0.0, 0.24);
    ext.pitch_rad = -0.21;

    pursuit_localizer::DronePoseEnu drone;
    drone.position = Eigen::Vector3d(0.0, 0.0, 16.0);
    drone.R_enu_flu = Eigen::Matrix3d::Identity();

    const Eigen::Vector3d p_t(35.0, 0.0, 22.0);
    pursuit_localizer::AirTargetEKF ekf;
    const double dt = 0.05;

    for (int i = 0; i < 40; ++i) {
        ekf.predict(dt, 1.5, false);
        double u = 0.0, v = 0.0, bbox_px = 0.0;
        ASSERT_TRUE(project_enu_to_pixel(p_t, K, ext, drone, 2.5, u, v, bbox_px));
        ASSERT_TRUE(ekf.update_monocular(u, v, bbox_px, bbox_px * 0.5, K, ext, drone, 2.5, 0.0));
    }

    // Inject 2-frame glitch (5x bbox width + 120 px lateral jump)
    for (int i = 0; i < 2; ++i) {
        ekf.predict(dt, 1.5, false);
        double u = 0.0, v = 0.0, bbox_px = 0.0;
        ASSERT_TRUE(project_enu_to_pixel(p_t, K, ext, drone, 2.5, u, v, bbox_px));
        EXPECT_FALSE(ekf.update_monocular(u + 120.0, v, bbox_px * 5.0, bbox_px * 2.5, K, ext, drone, 2.5, 1.5));
        EXPECT_LT((ekf.position() - p_t).norm(), 4.0);
    }

    // Recovery frames
    for (int i = 0; i < 20; ++i) {
        ekf.predict(dt, 1.5, false);
        double u = 0.0, v = 0.0, bbox_px = 0.0;
        ASSERT_TRUE(project_enu_to_pixel(p_t, K, ext, drone, 2.5, u, v, bbox_px));
        ASSERT_TRUE(ekf.update_monocular(u, v, bbox_px, bbox_px * 0.5, K, ext, drone, 2.5, 0.0));
    }
    EXPECT_LT((ekf.position() - p_t).norm(), 2.0);
}

}  // namespace
