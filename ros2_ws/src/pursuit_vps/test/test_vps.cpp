#include <gtest/gtest.h>
#include "pursuit_vps/map_matcher.hpp"

#include <cmath>

using namespace pursuit_vps;

TEST(VpsMapMatcherTest, EnuMapPixelRoundTrip)
{
    MapGeoConfig geo;
    const cv::Point2d kehra_px = geo.enu_to_map_px(0.0, 0.0);
    EXPECT_NEAR(kehra_px.x, 2124.0, 1.0);
    EXPECT_NEAR(kehra_px.y, 2093.2, 1.0);

    const Eigen::Vector2d kehra_enu = geo.map_px_to_enu(kehra_px.x, kehra_px.y);
    EXPECT_NEAR(kehra_enu.x(), 0.0, 1e-6);
    EXPECT_NEAR(kehra_enu.y(), 0.0, 1e-6);

    const cv::Point2d paasiku_px = geo.enu_to_map_px(-1498.77, 1424.89);
    EXPECT_NEAR(paasiku_px.x, 875.0, 1.0);
    EXPECT_NEAR(paasiku_px.y, 905.8, 1.0);

    const Eigen::Vector2d paasiku_enu = geo.map_px_to_enu(paasiku_px.x, paasiku_px.y);
    EXPECT_NEAR(paasiku_enu.x(), -1498.77, 1e-4);
    EXPECT_NEAR(paasiku_enu.y(), 1424.89, 1e-4);
}

TEST(VpsMapMatcherTest, RectifyNadirPitchAndYawCompensated)
{
    cv::Mat dummy(480, 640, CV_8UC3, cv::Scalar(80, 120, 90));
    const double fx = 467.7;  // HFOV 1.2 rad at 640 px
    const double fy = 467.7;
    const double cx = 320.0;
    const double cy = 240.0;
    const double alt_m = 80.0;

    // FLU: yaw +45 deg CCW from East, pitch +15 deg nose DOWN (positive around +Y left)
    const Eigen::Matrix3d R_enu_flu =
        (Eigen::AngleAxisd(M_PI / 4.0, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(15.0 * M_PI / 180.0, Eigen::Vector3d::UnitY()))
            .toRotationMatrix();

    const RectifiedPatch rp = rectify_nadir_frame(dummy, fx, fy, cx, cy, R_enu_flu, alt_m, 1.2, 120);
    ASSERT_TRUE(rp.valid);
    EXPECT_GE(rp.patch_bgr.cols, 24);
    EXPECT_EQ(rp.patch_bgr.cols, rp.patch_bgr.rows);

    // Optical axis tilted 15 deg forward -> hits ground behind drone along -X_flu (NE -> SW)
    const double expected_mag = alt_m * std::tan(15.0 * M_PI / 180.0);
    EXPECT_NEAR(std::hypot(rp.offset_e, rp.offset_n), expected_mag, 0.5);
    EXPECT_LT(rp.offset_e, 0.0);
    EXPECT_LT(rp.offset_n, 0.0);
}

TEST(VpsMapMatcherTest, NccMatchesShiftedMapPatchWithin2Meters)
{
    const std::string ref_path = "/home/dev/Documents/antigravity/epic-salk/maps/kehra_paasiku_ref.jpg";
    const std::string gz_path = "/home/dev/Documents/antigravity/epic-salk/maps/kehra_paasiku_gz.jpg";
    const cv::Mat ref_gray = cv::imread(ref_path, cv::IMREAD_GRAYSCALE);
    const cv::Mat gz_gray = cv::imread(gz_path, cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(ref_gray.empty()) << "Missing " << ref_path;
    ASSERT_FALSE(gz_gray.empty()) << "Missing " << gz_path;

    MapGeoConfig geo;
    const double true_e = -750.0;
    const double true_n = 710.0;
    const cv::Point2d true_px = geo.enu_to_map_px(true_e, true_n);

    const int patch_sz = 101;
    const int x0 = static_cast<int>(std::round(true_px.x)) - patch_sz / 2;
    const int y0 = static_cast<int>(std::round(true_px.y)) - patch_sz / 2;
    const cv::Mat patch = gz_gray(cv::Rect(x0, y0, patch_sz, patch_sz));

    // Deliberately perturb prior by ~48 m (40 px)
    const MatchResult res = match_ncc(ref_gray, patch, true_px.x + 28.0, true_px.y - 25.0, 100);
    ASSERT_TRUE(res.ok) << "corr=" << res.corr << " psr=" << res.psr;

    const Eigen::Vector2d est_enu = geo.map_px_to_enu(res.patch_center_mx, res.patch_center_my);
    const double err_m = (est_enu - Eigen::Vector2d(true_e, true_n)).norm();
    EXPECT_LT(err_m, 2.0) << "Matched err=" << err_m << "m corr=" << res.corr << " psr=" << res.psr;
}
