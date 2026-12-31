#include <gtest/gtest.h>

#include "pursuit_guidance/noe_optical_flow.hpp"

namespace {

cv::Mat make_sky_frame(int w = 160, int h = 120)
{
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(120, 175, 110));  // green ground
    cv::rectangle(img, cv::Rect(0, 0, w, h / 2), cv::Scalar(235, 205, 175), -1);  // blue sky
    return img;
}

void draw_textured_pillar(cv::Mat &img, const cv::Rect &r, int freq = 6)
{
    for (int y = std::max(0, r.y); y < std::min(img.rows, r.y + r.height); ++y) {
        for (int x = std::max(0, r.x); x < std::min(img.cols, r.x + r.width); ++x) {
            const uchar v = (((x / freq + y / freq) % 2) == 0) ? 55 : 130;
            img.at<cv::Vec3b>(y, x) = cv::Vec3b(v, v, v);
        }
    }
}

TEST(NoeOpticalFlowTest, OpenCorridorProducesZeroSteer)
{
    const cv::Mat frame = make_sky_frame();
    const auto res = pursuit_guidance::compute_noe_avoidance(frame, frame, 0.0, 0.05, 61.4, 1.1);
    EXPECT_LT(std::abs(res.steer_lat_cmd), 0.05);
    EXPECT_FALSE(res.avoid_active);
    EXPECT_FALSE(res.emergency_brake);
}

TEST(NoeOpticalFlowTest, LeftObstacleSteersRight)
{
    cv::Mat prev = make_sky_frame();
    cv::Mat curr = make_sky_frame();
    draw_textured_pillar(prev, cv::Rect(22, 16, 36, 40), 5);
    draw_textured_pillar(curr, cv::Rect(14, 16, 40, 40), 5);

    const auto res = pursuit_guidance::compute_noe_avoidance(prev, curr, 0.0, 0.05, 61.4, 1.1);
    EXPECT_GT(res.steer_lat_cmd, 0.25);
}

TEST(NoeOpticalFlowTest, RightObstacleSteersLeft)
{
    cv::Mat prev = make_sky_frame();
    cv::Mat curr = make_sky_frame();
    draw_textured_pillar(prev, cv::Rect(102, 16, 36, 40), 5);
    draw_textured_pillar(curr, cv::Rect(106, 16, 40, 40), 5);

    const auto res = pursuit_guidance::compute_noe_avoidance(prev, curr, 0.0, 0.05, 61.4, 1.1);
    EXPECT_LT(res.steer_lat_cmd, -0.25);
}

TEST(NoeOpticalFlowTest, HeadOnObstacleTriggersAvoidance)
{
    cv::Mat prev = make_sky_frame();
    cv::Mat curr = make_sky_frame();
    draw_textured_pillar(prev, cv::Rect(62, 18, 36, 42), 5);
    draw_textured_pillar(curr, cv::Rect(52, 14, 56, 46), 5);

    const auto res = pursuit_guidance::compute_noe_avoidance(prev, curr, 0.0, 0.05, 61.4, 1.1);
    EXPECT_TRUE(res.avoid_active);
    EXPECT_GT(res.center_threat, 1.1);
}

TEST(NoeOpticalFlowTest, StabilizeHorizonLevelsRolledFrame)
{
    const cv::Mat level = make_sky_frame(160, 120);
    const double roll_rad = 20.0 * M_PI / 180.0;
    // Rotate level image by +roll_deg (simulating camera rolled by roll_rad)
    const cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(80.0f, 60.0f), 20.0, 1.0);
    cv::Mat rolled;
    cv::warpAffine(level, rolled, M, level.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    const cv::Mat stab = pursuit_guidance::stabilize_horizon(rolled, roll_rad, 0.0, 61.4);

    auto find_horizon_y = [&](int x) -> int {
        for (int y = 0; y < stab.rows; ++y) {
            const cv::Vec3b p = stab.at<cv::Vec3b>(y, x);
            if (!(p[0] >= 185 && (p[0] - p[2]) >= 18)) {
                return y;
            }
        }
        return stab.rows;
    };
    const int y_left = find_horizon_y(20);
    const int y_right = find_horizon_y(140);
    EXPECT_LE(std::abs(y_left - y_right), 2);
}

TEST(NoeOpticalFlowTest, DuskOvercastOpenCorridorZeroSteer)
{
    for (const auto &sky_bgr : {cv::Scalar(165, 165, 168), cv::Scalar(135, 128, 155), cv::Scalar(168, 178, 182)}) {
        cv::Mat frame(120, 160, CV_8UC3, cv::Scalar(65, 82, 62));
        cv::rectangle(frame, cv::Rect(0, 0, 160, 60), sky_bgr, -1);
        const auto res = pursuit_guidance::compute_noe_avoidance(frame, frame, 0.0, 0.05, 61.4, 0.65);
        EXPECT_LT(std::abs(res.steer_lat_cmd), 0.05);
        EXPECT_FALSE(res.avoid_active);
    }
}

TEST(NoeOpticalFlowTest, DuskOvercastObstacleTriggersAvoidance)
{
    cv::Mat prev(120, 160, CV_8UC3, cv::Scalar(65, 82, 62));
    cv::rectangle(prev, cv::Rect(0, 0, 160, 60), cv::Scalar(165, 165, 168), -1);
    cv::Mat curr = prev.clone();
    draw_textured_pillar(prev, cv::Rect(62, 18, 36, 42), 5);
    draw_textured_pillar(curr, cv::Rect(52, 14, 56, 46), 5);

    const auto res = pursuit_guidance::compute_noe_avoidance(prev, curr, 0.0, 0.05, 61.4, 0.65);
    EXPECT_TRUE(res.avoid_active);
    EXPECT_GT(res.center_threat, 0.65);
}

}  // namespace
