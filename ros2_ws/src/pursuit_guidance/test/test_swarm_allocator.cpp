#include <gtest/gtest.h>

#include "pursuit_guidance/swarm_allocator.hpp"

namespace {

TEST(SwarmAllocatorTest, AssignsDistinctThreatsByMinTTI)
{
    std::vector<pursuit_guidance::InterceptorState> uavs = {
        {1, Eigen::Vector3d(0.0, -6.0, 16.0), true, -1},
        {2, Eigen::Vector3d(0.0, 6.0, 16.0), true, -1},
    };
    std::vector<pursuit_guidance::ThreatTrack> threats = {
        {101, Eigen::Vector3d(45.0, -12.0, 22.0), Eigen::Vector3d::Zero(), true},
        {102, Eigen::Vector3d(45.0, 12.0, 22.0), Eigen::Vector3d::Zero(), true},
    };

    const auto assign = pursuit_guidance::assign_interceptors_min_tti(uavs, threats, 18.0, 0.6);
    ASSERT_EQ(assign.size(), 2u);
    EXPECT_EQ(assign[0], 101);
    EXPECT_EQ(assign[1], 102);
}

TEST(SwarmAllocatorTest, ReassignsOnTeammateInactive)
{
    std::vector<pursuit_guidance::InterceptorState> uavs = {
        {1, Eigen::Vector3d(0.0, -6.0, 16.0), false, 101},
        {2, Eigen::Vector3d(10.0, 0.0, 18.0), true, 102},
    };
    std::vector<pursuit_guidance::ThreatTrack> threats = {
        {101, Eigen::Vector3d(20.0, 0.0, 18.0), Eigen::Vector3d::Zero(), true},
        {102, Eigen::Vector3d(45.0, 12.0, 22.0), Eigen::Vector3d::Zero(), true},
    };

    const auto assign = pursuit_guidance::assign_interceptors_min_tti(uavs, threats, 18.0, 0.6);
    ASSERT_EQ(assign.size(), 2u);
    EXPECT_EQ(assign[0], -1);
    EXPECT_EQ(assign[1], 101);
}

TEST(SwarmAllocatorTest, HysteresisPreventsChatter)
{
    // Threat 102 is only 3.6m (0.2s @ 18 m/s) closer than threat 101;
    // with 0.6s hysteresis, UAV-1 should keep threat 101.
    std::vector<pursuit_guidance::InterceptorState> uavs = {
        {1, Eigen::Vector3d(0.0, 0.0, 16.0), true, 101},
    };
    std::vector<pursuit_guidance::ThreatTrack> threats = {
        {101, Eigen::Vector3d(33.6, 0.0, 16.0), Eigen::Vector3d::Zero(), true},
        {102, Eigen::Vector3d(30.0, 0.0, 16.0), Eigen::Vector3d::Zero(), true},
    };

    const auto assign = pursuit_guidance::assign_interceptors_min_tti(uavs, threats, 18.0, 0.6);
    ASSERT_EQ(assign.size(), 1u);
    EXPECT_EQ(assign[0], 101);
}

TEST(SwarmAllocatorTest, SeparationRepulsionActivatesInsideBubble)
{
    const Eigen::Vector3d p_self(10.0, 0.0, 20.0);

    // Outside 5 m bubble -> zero repulsion
    const auto v_far = pursuit_guidance::compute_separation_velocity(
        p_self, Eigen::Vector3d(4.0, 0.0, 20.0), 5.0, 4.0);
    EXPECT_NEAR(v_far.norm(), 0.0, 1e-6);

    // Inside bubble at 2.5 m -> half max repel (2.0 m/s) along +X
    const auto v_close = pursuit_guidance::compute_separation_velocity(
        p_self, Eigen::Vector3d(7.5, 0.0, 20.0), 5.0, 4.0);
    EXPECT_NEAR(v_close.x(), 2.0, 1e-6);
    EXPECT_NEAR(v_close.y(), 0.0, 1e-6);
    EXPECT_NEAR(v_close.z(), 0.0, 1e-6);
}

}  // namespace
