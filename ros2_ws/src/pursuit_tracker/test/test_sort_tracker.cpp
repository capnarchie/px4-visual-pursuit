#include <gtest/gtest.h>

#include "pursuit_tracker/sort_tracker.hpp"

using pursuit_tracker::Box2f;
using pursuit_tracker::DetBox;
using pursuit_tracker::KalmanBoxTracker;
using pursuit_tracker::SortTracker;
using pursuit_tracker::TrackerConfig;
using pursuit_tracker::compute_iou;

TEST(SortTrackerTest, IoUExactPartialDisjointZeroArea)
{
    const Box2f a{0.0f, 0.0f, 10.0f, 10.0f};
    const Box2f same{0.0f, 0.0f, 10.0f, 10.0f};
    const Box2f partial{5.0f, 0.0f, 10.0f, 10.0f};
    const Box2f disjoint{20.0f, 20.0f, 10.0f, 10.0f};
    const Box2f zero{0.0f, 0.0f, 0.0f, 10.0f};

    EXPECT_FLOAT_EQ(compute_iou(a, same), 1.0f);
    EXPECT_FLOAT_EQ(compute_iou(a, disjoint), 0.0f);
    // Intersection = 5*10 = 50, union = 100 + 100 - 50 = 150 -> 1/3
    EXPECT_NEAR(compute_iou(a, partial), 1.0f / 3.0f, 1e-5f);
    EXPECT_FLOAT_EQ(compute_iou(a, zero), 0.0f);
    EXPECT_FLOAT_EQ(compute_iou(zero, zero), 0.0f);
}

TEST(SortTrackerTest, KalmanConvergesToConstantVelocity)
{
    const float dt = 1.0f / 20.0f;
    const float vx_true = 120.0f;
    const float vy_true = -60.0f;

    KalmanBoxTracker trk(1, DetBox{100.0f, 300.0f, 60.0f, 40.0f, 0.9f, "car"});
    for (int i = 1; i <= 20; ++i) {
        trk.predict(dt, 1.0f);
        DetBox meas{
            100.0f + vx_true * dt * i,
            300.0f + vy_true * dt * i,
            60.0f, 40.0f, 0.9f, "car"};
        trk.update(meas, 10.0f, 3);
    }

    EXPECT_NEAR(trk.x(4), vx_true, 10.0f);
    EXPECT_NEAR(trk.x(5), vy_true, 10.0f);

    const float prev_x = trk.x(0);
    const float prev_y = trk.x(1);
    trk.predict(dt, 1.0f);
    EXPECT_NEAR(trk.x(0), prev_x + vx_true * dt, 2.0f);
    EXPECT_NEAR(trk.x(1), prev_y + vy_true * dt, 2.0f);
}

TEST(SortTrackerTest, CoastDampsVelocityAndKeepsPositiveSize)
{
    KalmanBoxTracker trk(1, DetBox{200.0f, 200.0f, 20.0f, 16.0f, 0.8f, "car"});
    trk.x(4) = 100.0f;
    trk.x(5) = 50.0f;
    trk.x(6) = -200.0f;
    trk.x(7) = -200.0f;

    // First miss marks time_since_update = 1; subsequent misses damp velocity
    trk.predict(0.05f, 1.0f);
    const float initial_speed = trk.speed_px_s();
    for (int i = 0; i < 14; ++i) {
        trk.predict(0.05f, 1.0f);
    }

    EXPECT_LT(trk.speed_px_s(), initial_speed * 0.5f);
    EXPECT_GE(trk.x(2), 4.0f);
    EXPECT_GE(trk.x(3), 4.0f);
}

TEST(SortTrackerTest, LifecycleSurvivesBriefOcclusionAndPrunesAfterMaxAge)
{
    TrackerConfig cfg;
    cfg.min_hits = 3;
    cfg.max_age = 10;

    SortTracker tracker;
    const DetBox det{300.0f, 240.0f, 80.0f, 50.0f, 0.9f, "car"};

    // Frame 1 & 2: tentative
    EXPECT_EQ(tracker.step({det}, 0.05f, cfg), nullptr);
    EXPECT_EQ(tracker.step({det}, 0.05f, cfg), nullptr);

    // Frame 3: confirmed and locked
    const auto *locked = tracker.step({det}, 0.05f, cfg);
    ASSERT_NE(locked, nullptr);
    const int original_id = locked->id;
    EXPECT_TRUE(locked->confirmed);

    // Coast through max_age - 2 missed frames
    for (int i = 0; i < cfg.max_age - 2; ++i) {
        const auto *coasting = tracker.step({}, 0.05f, cfg);
        ASSERT_NE(coasting, nullptr);
        EXPECT_EQ(coasting->id, original_id);
        EXPECT_EQ(coasting->time_since_update, i + 1);
    }

    // Re-detection retains the same ID
    const auto *reacquired = tracker.step({det}, 0.05f, cfg);
    ASSERT_NE(reacquired, nullptr);
    EXPECT_EQ(reacquired->id, original_id);
    EXPECT_EQ(reacquired->time_since_update, 0);

    // Drop for max_age + 1 frames -> track pruned
    for (int i = 0; i < cfg.max_age + 1; ++i) {
        tracker.step({}, 0.05f, cfg);
    }
    EXPECT_TRUE(tracker.tracks().empty());
    EXPECT_EQ(tracker.locked_id(), -1);
}

TEST(SortTrackerTest, LocksOntoMovingTargetOverParkedDistractors)
{
    TrackerConfig cfg;
    cfg.min_hits = 3;
    cfg.min_motion_px_s = 15.0f;

    SortTracker tracker;
    const DetBox parked_a{100.0f, 200.0f, 80.0f, 60.0f, 0.9f, "car"};
    const DetBox parked_b{500.0f, 220.0f, 90.0f, 65.0f, 0.9f, "truck"};

    const float dt = 0.05f;
    int moving_id = -1;
    for (int i = 0; i < 12; ++i) {
        const DetBox moving{260.0f + 8.0f * i, 260.0f, 50.0f, 40.0f, 0.85f, "car"};
        const auto *locked = tracker.step({parked_a, parked_b, moving}, dt, cfg);
        if (i >= 4) {
            ASSERT_NE(locked, nullptr);
            if (moving_id < 0) {
                moving_id = locked->id;
            }
            // Locked track stays on the same moving car with zero switches
            EXPECT_EQ(locked->id, moving_id);
            EXPECT_GT(locked->speed_px_s(), cfg.min_motion_px_s);
        }
    }
}

TEST(SortTrackerTest, CenterDistanceFallbackRetainsIdWhenIoUZero)
{
    const float dt = 0.05f;
    const DetBox initial{100.0f, 200.0f, 40.0f, 30.0f, 0.9f, "car"};
    // Shift by exactly 1.0 * width (40 px): IoU == 0, center dist ratio == 1.0
    const DetBox shifted{140.0f, 200.0f, 40.0f, 30.0f, 0.9f, "car"};

    ASSERT_FLOAT_EQ(compute_iou(initial.to_rect(), shifted.to_rect()), 0.0f);

    // Hybrid IoU + center-distance keeps the same ID
    TrackerConfig hybrid_cfg;
    hybrid_cfg.min_hits = 2;
    hybrid_cfg.max_center_dist_ratio = 1.5f;
    hybrid_cfg.min_lock_area = 0.0f;
    SortTracker hybrid_tracker;
    hybrid_tracker.step({initial}, dt, hybrid_cfg);
    ASSERT_NE(hybrid_tracker.step({initial}, dt, hybrid_cfg), nullptr);
    const int hybrid_id0 = hybrid_tracker.locked_id();
    const auto *hybrid_after = hybrid_tracker.step({shifted}, dt, hybrid_cfg);
    ASSERT_NE(hybrid_after, nullptr);
    EXPECT_EQ(hybrid_after->id, hybrid_id0);
    EXPECT_EQ(hybrid_after->hits, 3);

    // Pure IoU spawns a second track instead of matching
    TrackerConfig iou_only_cfg;
    iou_only_cfg.min_hits = 2;
    iou_only_cfg.max_center_dist_ratio = 0.0f;
    iou_only_cfg.min_lock_area = 0.0f;
    SortTracker iou_only_tracker;
    iou_only_tracker.step({initial}, dt, iou_only_cfg);
    ASSERT_NE(iou_only_tracker.step({initial}, dt, iou_only_cfg), nullptr);
    iou_only_tracker.step({shifted}, dt, iou_only_cfg);
    EXPECT_EQ(iou_only_tracker.tracks().size(), 2u);
}

TEST(SortTrackerTest, IgnoresNonTargetClassDistractors)
{
    TrackerConfig cfg;
    cfg.min_hits = 2;
    cfg.target_class = "car";

    SortTracker tracker;
    const DetBox truck{320.0f, 200.0f, 90.0f, 60.0f, 0.95f, "truck"};
    const DetBox car{180.0f, 260.0f, 70.0f, 50.0f, 0.85f, "car"};

    // Even when a truck is confirmed alone, tracker refuses to lock onto it
    tracker.step({truck}, 0.05f, cfg);
    EXPECT_EQ(tracker.step({truck}, 0.05f, cfg), nullptr);
    EXPECT_EQ(tracker.step({truck}, 0.05f, cfg), nullptr);
    EXPECT_EQ(tracker.tracks().size(), 1u);

    // Once a car appears and confirms, lock snaps straight onto the car
    tracker.step({truck, car}, 0.05f, cfg);
    const auto *locked = tracker.step({truck, car}, 0.05f, cfg);
    ASSERT_NE(locked, nullptr);
    EXPECT_EQ(locked->class_id, "car");
}

TEST(SortTrackerTest, RequireMotionToLockRejectsDistantParkedDistractor)
{
    TrackerConfig cfg;
    cfg.min_hits = 2;
    cfg.min_motion_px_s = 15.0f;
    cfg.min_lock_area = 2200.0f;
    cfg.require_motion_to_lock = true;
    cfg.static_lock_min_area = 3500.0f;
    cfg.target_class = "car";

    SortTracker tracker;
    const DetBox parked{200.0f, 200.0f, 60.0f, 40.0f, 0.9f, "car"};  // 2400 px^2 (< 3500)
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(tracker.step({parked}, 0.05f, cfg), nullptr);
    }

    // Moving target of the same 2400 px^2 area locks cleanly
    const int moving_frames = 10;
    const pursuit_tracker::KalmanBoxTracker *locked = nullptr;
    for (int i = 0; i < moving_frames; ++i) {
        const DetBox moving{350.0f + i * 4.0f, 220.0f, 60.0f, 40.0f, 0.9f, "car"};
        locked = tracker.step({parked, moving}, 0.05f, cfg);
    }
    ASSERT_NE(locked, nullptr);
    EXPECT_GT(locked->speed_px_s(), cfg.min_motion_px_s);
}

TEST(SortTrackerTest, CameraMotionCompensationKeepsLockOnFastPan)
{
    TrackerConfig cfg;
    cfg.min_hits = 2;
    cfg.iou_threshold = 0.30f;
    cfg.max_center_dist_ratio = 0.5f;  // tight gate so uncompensated 60 px pan would miss
    cfg.min_lock_area = 0.0f;
    cfg.target_class = "car";

    SortTracker tracker;
    const DetBox initial{200.0f, 240.0f, 40.0f, 30.0f, 0.9f, "car"};
    tracker.step({initial}, 0.05f, cfg);
    const auto *locked = tracker.step({initial}, 0.05f, cfg);
    ASSERT_NE(locked, nullptr);
    const int original_id = locked->id;

    // Simulate a +60 px horizontal camera pan compensated via CMC before step()
    tracker.apply_camera_motion(1.0f, 0.0f, 60.0f, 0.0f, 1.0f, 0.0f);
    const DetBox panned{260.0f, 240.0f, 40.0f, 30.0f, 0.9f, "car"};
    const auto *after = tracker.step({panned}, 0.05f, cfg);
    ASSERT_NE(after, nullptr);
    EXPECT_EQ(after->id, original_id);
    EXPECT_EQ(after->time_since_update, 0);
    EXPECT_EQ(tracker.tracks().size(), 1u);
}
