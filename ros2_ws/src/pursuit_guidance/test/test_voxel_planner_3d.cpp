#include <gtest/gtest.h>

#include "pursuit_guidance/voxel_planner_3d.hpp"

using pursuit_guidance::LocalVoxelMap3D;
using pursuit_guidance::plan_3d_astar;
using pursuit_guidance::align_mono_depth_to_metric;

TEST(VoxelPlanner3DTest, OpenSpaceDirectPath)
{
    LocalVoxelMap3D map;
    map.reset(Eigen::Vector3d(0.0, 0.0, 5.0));
    const auto path = plan_3d_astar(map, Eigen::Vector3d(0.0, 0.0, 5.0), Eigen::Vector3d(18.0, 0.0, 5.0));
    ASSERT_GE(path.size(), 2u);
    EXPECT_LT((path.back() - Eigen::Vector3d(18.0, 0.0, 5.0)).norm(), 2.0);
    for (const auto &p : path) {
        EXPECT_LT(std::abs(p.y()), 1.5);
    }
}

TEST(VoxelPlanner3DTest, DenseForestMazeAvoidance)
{
    LocalVoxelMap3D map;
    map.reset(Eigen::Vector3d(10.0, 0.0, 5.0));
    // Place thick tree trunk/canopy blocking straight center line at x=10, y=[-3, 3]
    for (double y = -3.2; y <= 3.2; y += 0.6) {
        for (double z = 2.0; z <= 12.0; z += 0.8) {
            map.mark_occupied_world(Eigen::Vector3d(10.0, y, z), 2.0f);
        }
    }
    const auto path = plan_3d_astar(map, Eigen::Vector3d(0.0, 0.0, 5.0), Eigen::Vector3d(20.0, 0.0, 5.0));
    ASSERT_GE(path.size(), 3u);
    EXPECT_LT((path.back() - Eigen::Vector3d(20.0, 0.0, 5.0)).norm(), 2.5);
    double max_lat = 0.0;
    for (const auto &p : path) {
        max_lat = std::max(max_lat, std::abs(p.y()));
    }
    EXPECT_GT(max_lat, 4.0);
}

TEST(VoxelPlanner3DTest, DeadEndEscapeAroundWall)
{
    LocalVoxelMap3D map;
    map.reset(Eigen::Vector3d(10.0, 0.0, 5.0));
    // U-shaped wall open on +Y side
    for (double y = -6.0; y <= 4.0; y += 0.6) {
        for (double z = 2.0; z <= 12.0; z += 0.8) {
            map.mark_occupied_world(Eigen::Vector3d(12.0, y, z), 2.0f);
        }
    }
    const auto path = plan_3d_astar(map, Eigen::Vector3d(2.0, 0.0, 5.0), Eigen::Vector3d(18.0, 0.0, 5.0));
    ASSERT_GE(path.size(), 3u);
    double max_y = -100.0;
    for (const auto &p : path) max_y = std::max(max_y, p.y());
    EXPECT_GT(max_y, 4.5);
}

TEST(VoxelPlanner3DTest, ClimbOverLowBarrier3D)
{
    LocalVoxelMap3D map;
    map.reset(Eigen::Vector3d(10.0, 0.0, 5.0));
    // Wide low wall across entire corridor from z=0..5.2m (can climb over at z>=7.5m)
    for (double y = -20.0; y <= 20.0; y += 0.7) {
        for (double z = 2.0; z <= 5.2; z += 0.7) {
            map.mark_occupied_world(Eigen::Vector3d(10.0, y, z), 2.0f);
        }
    }
    const auto path = plan_3d_astar(map, Eigen::Vector3d(0.0, 0.0, 4.5), Eigen::Vector3d(20.0, 0.0, 4.5), 2.5, 11.5, 1, 1);
    ASSERT_GE(path.size(), 3u);
    double max_z = 0.0;
    for (const auto &p : path) max_z = std::max(max_z, p.z());
    EXPECT_GT(max_z, 6.2);
}

TEST(VoxelPlanner3DTest, AlignMonoDepthToMetricAccuracy)
{
    // Synthesize exact inverse depth for a flat ground plane at alt=5.0m, pitch=0
    const int W = 320, H = 240;
    const double fy = 160.0, cy = 120.0, alt = 5.0, true_scale = 180.0;
    cv::Mat inv(H, W, CV_32FC1, cv::Scalar(10.0f));
    for (int y = 140; y < H; ++y) {
        const double ang = std::atan2(static_cast<double>(y) - cy, fy);
        const double z_true = alt / std::sin(ang);
        const float r = static_cast<float>(true_scale / z_true);
        inv.row(y).setTo(r);
    }
    double ema = -1.0;
    const cv::Mat metric = align_mono_depth_to_metric(inv, alt, 0.0, fy, cy, ema, 0.8, 30.0);
    EXPECT_NEAR(ema, true_scale, 5.0);
    const double ang_test = std::atan2(190.0 - cy, fy);
    const double z_expected = alt / std::sin(ang_test);
    EXPECT_NEAR(metric.at<float>(190, 160), z_expected, 0.5);
}

TEST(VoxelPlanner3DTest, DemGridBilinearTerrainFollowing)
{
    LocalVoxelMap3D map;
    // Simple 2x2 ramp rising from z=0 at x=0 to z=10 at x=20
    std::vector<float> heights = {0.0f, 10.0f, 0.0f, 10.0f};
    map.dem().set_grid(2, 2, 0.0, 20.0, -10.0, 10.0, heights);
    EXPECT_TRUE(map.dem().loaded());
    EXPECT_NEAR(map.ground_z(0.0, 0.0), 0.0, 1e-4);
    EXPECT_NEAR(map.ground_z(10.0, 0.0), 5.0, 1e-4);
    EXPECT_NEAR(map.ground_z(20.0, 0.0), 10.0, 1e-4);

    map.reset(Eigen::Vector3d(10.0, 0.0, 10.0));
    const auto path = plan_3d_astar(map, Eigen::Vector3d(0.0, 0.0, 4.5), Eigen::Vector3d(18.0, 0.0, 13.5), 2.5, 12.0);
    ASSERT_GE(path.size(), 2u);
    EXPECT_GT(path.back().z(), 11.0);
}

TEST(VoxelPlanner3DTest, CanopyPopOverAndDropBackToNOE)
{
    LocalVoxelMap3D map;
    map.reset(Eigen::Vector3d(10.0, 0.0, 5.8));
    // Wide solid tree wall spanning y=[-16, 16], x=[9, 13], z=[0, 10]
    for (double x = 9.0; x <= 13.0; x += 0.7) {
        for (double y = -16.0; y <= 16.0; y += 0.7) {
            for (double z = 0.0; z <= 10.0; z += 0.7) {
                map.mark_occupied_world(Eigen::Vector3d(x, y, z), 2.0f);
            }
        }
    }
    const auto path = plan_3d_astar(map, Eigen::Vector3d(0.0, 0.0, 5.8), Eigen::Vector3d(20.0, 0.0, 5.8), 3.0, 22.0, 2, 1, 5.8);
    ASSERT_GE(path.size(), 4u);
    double max_z = 0.0;
    for (const auto &p : path) {
        max_z = std::max(max_z, p.z());
    }
    EXPECT_GE(max_z, 11.0);
    // Goal drops back down near NOE baseline beyond the tree wall
    EXPECT_LT(path.back().z(), 8.5);
}

TEST(VoxelPlanner3DTest, ProactiveEarlyClimbRamp)
{
    LocalVoxelMap3D map;
    map.reset(Eigen::Vector3d(15.0, 0.0, 6.0));
    // Wide solid tree wall at x=[21, 25], y=[-24, 24], z=[0, 12] (22m ahead of start)
    for (double x = 21.0; x <= 25.0; x += 0.8) {
        for (double y = -24.0; y <= 24.0; y += 0.8) {
            for (double z = 0.0; z <= 12.0; z += 0.8) {
                map.mark_occupied_world(Eigen::Vector3d(x, y, z), 2.0f);
            }
        }
    }
    const auto path = plan_3d_astar(map, Eigen::Vector3d(0.0, 0.0, 6.0), Eigen::Vector3d(30.0, 0.0, 6.0), 3.0, 26.0, 3, 2, 6.0);
    ASSERT_GE(path.size(), 6u);
    double max_z = 0.0;
    double z_at_12m = 6.0;
    for (const auto &p : path) {
        max_z = std::max(max_z, p.z());
        if (p.x() >= 11.5 && p.x() <= 13.5) {
            z_at_12m = std::max(z_at_12m, p.z());
        }
    }
    // Must clear canopy comfortably AND already be climbing >= 8m before the wall (x=12..13 vs wall at x=21)
    EXPECT_GE(max_z, 13.5);
    EXPECT_GT(z_at_12m, 7.2);
}

TEST(VoxelPlanner3DTest, CatmullRomSplineSmoothAndCollisionSafe)
{
    LocalVoxelMap3D map;
    map.reset(Eigen::Vector3d(12.0, 0.0, 6.0));
    // Place pillar forcing a curved lateral bypass
    for (double y = -2.5; y <= 2.5; y += 0.8) {
        for (double z = 1.0; z <= 12.0; z += 0.8) {
            map.mark_occupied_world(Eigen::Vector3d(12.0, y, z), 2.0f);
        }
    }
    const auto path = plan_3d_astar(map, Eigen::Vector3d(0.0, 0.0, 6.0), Eigen::Vector3d(24.0, 0.0, 6.0), 2.8, 22.0, 2, 1, 6.0);
    ASSERT_GE(path.size(), 12u);
    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        EXPECT_LT((path[i + 1] - path[i]).norm(), 2.2);
    }
    for (const auto &pt : path) {
        int ix, iy, iz;
        if (map.world_to_idx(pt, ix, iy, iz)) {
            EXPECT_FALSE(map.is_occupied(ix, iy, iz));
        }
    }
}

TEST(VoxelPlanner3DTest, TiltedDepthCameraUnprojection)
{
    LocalVoxelMap3D map;
    map.reset(Eigen::Vector3d(0.0, 0.0, 10.0));
    cv::Mat depth(240, 320, CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    // Single center pixel at 10.0 m with camera pitched downward 0.21 rad (~12 deg)
    depth.at<float>(120, 160) = 10.0f;
    std::vector<Eigen::Vector3d> pts;
    map.insert_depth_image(depth, 160.0, 160.0, 160.0, 120.0,
                           Eigen::Vector3d(0.0, 0.0, 10.0), Eigen::Matrix3d::Identity(),
                           38.0, 0.9, 4, false, 0.0, &pts, nullptr, nullptr, 0.21);
    ASSERT_EQ(pts.size(), 1u);
    // Expected Z = cam_z (10.20) - 10 * sin(0.21) (~2.085) = ~8.115 m
    EXPECT_NEAR(pts[0].z(), 10.20 - 10.0 * std::sin(0.21), 0.10);
    EXPECT_NEAR(pts[0].x(), 0.14 + 10.0 * std::cos(0.21), 0.10);
}
