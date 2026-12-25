#include <gtest/gtest.h>

#include "pursuit_localizer/target_localizer.hpp"

#include <cmath>
#include <random>

using pursuit_localizer::CameraExtrinsics;
using pursuit_localizer::CameraIntrinsics;
using pursuit_localizer::DronePoseEnu;
using pursuit_localizer::GroundTargetEKF;
using pursuit_localizer::R_cam_opt;
using pursuit_localizer::R_flu_cam;
using pursuit_localizer::project_pixel_to_plane;
using pursuit_localizer::px4_ned_to_enu;

TEST(TargetLocalizerTest, Px4NedToEnuHeadingEast)
{
    const Eigen::Vector3d p_ned(2.0, 5.0, -3.0);  // 2m N, 5m E, 3m up
    const Eigen::Quaterniond q_ned_frd(Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()));

    const DronePoseEnu enu = px4_ned_to_enu(p_ned, q_ned_frd, Eigen::Vector3d(0.0, 0.0, 0.2));

    EXPECT_NEAR(enu.position.x(), 5.0, 1e-6);   // East
    EXPECT_NEAR(enu.position.y(), 2.0, 1e-6);   // North
    EXPECT_NEAR(enu.position.z(), 3.2, 1e-6);   // Up + spawn_z

    const Eigen::Vector3d fwd_enu = enu.R_enu_flu * Eigen::Vector3d::UnitX();
    EXPECT_NEAR(fwd_enu.x(), 1.0, 1e-6);
    EXPECT_NEAR(fwd_enu.y(), 0.0, 1e-6);
    EXPECT_NEAR(fwd_enu.z(), 0.0, 1e-6);
}

TEST(TargetLocalizerTest, SyntheticProjectionRecoversExactGroundPoint)
{
    CameraIntrinsics K;
    CameraExtrinsics ext;
    ext.pitch_rad = 0.42;

    const Eigen::Quaterniond q_east(Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()));
    const DronePoseEnu drone = px4_ned_to_enu(
        Eigen::Vector3d(0.0, 0.0, -2.3), q_east, Eigen::Vector3d(0.0, 0.0, 0.2));

    const Eigen::Vector3d true_pt(9.0, 1.5, 0.75);

    // Forward-project known 3D point into pixel (u, v)
    const Eigen::Vector3d cam_pos = drone.position + drone.R_enu_flu * ext.t_flu_cam;
    const Eigen::Matrix3d R_enu_opt =
        drone.R_enu_flu * R_flu_cam(ext.pitch_rad) * R_cam_opt();
    const Eigen::Vector3d p_opt = R_enu_opt.transpose() * (true_pt - cam_pos);
    ASSERT_GT(p_opt.z(), 0.0);
    const double u = K.fx * (p_opt.x() / p_opt.z()) + K.cx;
    const double v = K.fy * (p_opt.y() / p_opt.z()) + K.cy;

    // Back-project pixel onto z = 0.75 plane
    Eigen::Vector3d hit, out_cam, out_ray;
    ASSERT_TRUE(project_pixel_to_plane(u, v, K, ext, drone, 0.75, hit, out_cam, out_ray));
    EXPECT_NEAR(hit.x(), true_pt.x(), 1e-3);
    EXPECT_NEAR(hit.y(), true_pt.y(), 1e-3);
    EXPECT_NEAR(hit.z(), true_pt.z(), 1e-3);
}

TEST(TargetLocalizerTest, EkfConvergesAndCoastsThroughDropout)
{
    GroundTargetEKF ekf;
    const double dt = 0.05;
    const double vx = 1.5;
    const double vy = -0.5;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.15);

    for (int i = 0; i < 20; ++i) {
        const double t = i * dt;
        const double true_x = 8.0 + vx * t;
        const double true_y = 1.0 + vy * t;
        if (i > 0) {
            ekf.predict(dt, 1.5, false);
        }
        ekf.update(true_x + noise(rng), true_y + noise(rng), 9.0, 0.4);
    }

    EXPECT_NEAR(ekf.velocity().x(), vx, 0.35);
    EXPECT_NEAR(ekf.velocity().y(), vy, 0.35);

    // Coast 1.0 s (20 steps) with zero measurements
    for (int i = 0; i < 20; ++i) {
        ekf.predict(dt, 1.5, true);
    }
    const double t_end = 39 * dt;
    const double gt_x = 8.0 + vx * t_end;
    const double gt_y = 1.0 + vy * t_end;
    EXPECT_NEAR(ekf.position().x(), gt_x, 0.8);
    EXPECT_NEAR(ekf.position().y(), gt_y, 0.8);
}

TEST(TargetLocalizerTest, PoseBufferInterpolatesPositionAndAttitudeSlerp)
{
    pursuit_localizer::PoseBuffer buf;

    DronePoseEnu p0;
    p0.position = Eigen::Vector3d(0.0, 0.0, 4.0);
    p0.R_enu_flu = Eigen::AngleAxisd(0.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();

    DronePoseEnu p1;
    p1.position = Eigen::Vector3d(2.0, 0.0, 4.0);
    p1.R_enu_flu = Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();

    buf.push(10.0, p0);
    buf.push(10.1, p1);

    DronePoseEnu interp;
    double lag_ms = 0.0;
    ASSERT_TRUE(buf.lookup(10.05, interp, lag_ms));
    EXPECT_NEAR(lag_ms, 50.0, 1e-6);
    EXPECT_NEAR(interp.position.x(), 1.0, 1e-6);
    EXPECT_NEAR(interp.position.y(), 0.0, 1e-6);
    EXPECT_NEAR(interp.position.z(), 4.0, 1e-6);

    const Eigen::Vector3d fwd = interp.R_enu_flu * Eigen::Vector3d::UnitX();
    EXPECT_NEAR(fwd.x(), std::sqrt(2.0) * 0.5, 1e-6);
    EXPECT_NEAR(fwd.y(), std::sqrt(2.0) * 0.5, 1e-6);
    EXPECT_NEAR(fwd.z(), 0.0, 1e-6);

    // Clock mismatch falls back to latest pose and returns false
    DronePoseEnu fallback;
    double mismatch_lag = 0.0;
    EXPECT_FALSE(buf.lookup(9999.0, fallback, mismatch_lag));
    EXPECT_NEAR(fallback.position.x(), 2.0, 1e-6);
}
