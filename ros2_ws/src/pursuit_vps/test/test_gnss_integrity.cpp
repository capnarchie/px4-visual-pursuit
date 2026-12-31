#include <gtest/gtest.h>

#include "pursuit_vps/gnss_integrity_monitor.hpp"

namespace {

TEST(GnssIntegrityTest, NormalGnssJitterNoFalseAlarm)
{
    pursuit_vps::GnssIntegrityMonitor mon(2.5, 14.0, 22.0, 1.5);
    pursuit_vps::IntegrityStatus st;
    for (int i = 0; i < 600; ++i) {
        const double t = i * 0.1;  // 60 s
        const double jitter = (i % 2 == 0) ? 2.0 : -2.0;
        st = mon.update(t, 10.0 * t + jitter, 0.0, 10.0 * t, 0.0, true, true, 0.1);
        EXPECT_FALSE(st.spoof_detected);
        EXPECT_FALSE(st.jump_detected);
        EXPECT_EQ(st.active_source, pursuit_vps::NavSource::GNSS);
    }
}

TEST(GnssIntegrityTest, DetectsGradualMeaconingRampFast)
{
    pursuit_vps::GnssIntegrityMonitor mon(2.5, 14.0, 22.0, 1.5);
    const double spoof_start_t = 5.0;
    double detect_t = -1.0;
    pursuit_vps::IntegrityStatus st;

    for (int i = 0; i < 200; ++i) {
        const double t = i * 0.1;
        const double drift = (t >= spoof_start_t) ? (4.0 * (t - spoof_start_t)) : 0.0;
        st = mon.update(t, 10.0 * t + drift, 0.0, 10.0 * t, 0.0, true, true, 0.1);
        if (st.spoof_detected && detect_t < 0.0) {
            detect_t = t;
        }
    }
    ASSERT_TRUE(st.spoof_detected);
    EXPECT_LT(detect_t - spoof_start_t, 4.5);
    EXPECT_EQ(st.active_source, pursuit_vps::NavSource::VISUAL_VPS);
}

TEST(GnssIntegrityTest, RejectsInstantStepTeleport)
{
    pursuit_vps::GnssIntegrityMonitor mon(2.5, 14.0, 22.0, 1.5);
    auto st = mon.update(0.0, 0.0, 0.0, 0.0, 0.0, true, true, 0.1);
    EXPECT_FALSE(st.spoof_detected);

    st = mon.update(0.1, 80.0, 0.0, 0.0, 0.0, true, true, 0.1);
    EXPECT_TRUE(st.jump_detected);
    EXPECT_TRUE(st.spoof_detected);
    EXPECT_EQ(st.active_source, pursuit_vps::NavSource::VISUAL_VPS);
}

TEST(GnssIntegrityTest, CommsCutSetsFlagAndKeepsVisualNav)
{
    pursuit_vps::GnssIntegrityMonitor mon(2.5, 14.0, 22.0, 1.5);
    mon.update(0.0, 0.0, 0.0, 0.0, 0.0, true, true, 0.1);
    const auto st = mon.update(0.1, 50.0, 0.0, 0.0, 0.0, true, true, 2.0);
    EXPECT_TRUE(st.comms_cut);
    EXPECT_TRUE(st.spoof_detected);
    EXPECT_EQ(st.active_source, pursuit_vps::NavSource::VISUAL_VPS);
}

TEST(GnssIntegrityTest, LatchPreventsReturnToSpoofedGnss)
{
    pursuit_vps::GnssIntegrityMonitor mon(2.5, 14.0, 22.0, 1.5);
    mon.update(0.0, 0.0, 0.0, 0.0, 0.0, true, true, 0.1);
    mon.update(0.1, 60.0, 0.0, 0.0, 0.0, true, true, 0.1);  // latch spoofed

    // Attacker returns fake GNSS to match visual position; monitor must stay latched
    const auto st = mon.update(5.0, 50.0, 0.0, 50.0, 0.0, true, true, 0.1);
    EXPECT_TRUE(st.spoof_detected);
    EXPECT_EQ(st.active_source, pursuit_vps::NavSource::VISUAL_VPS);
}

}  // namespace
