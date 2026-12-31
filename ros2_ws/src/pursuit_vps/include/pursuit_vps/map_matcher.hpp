#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace pursuit_vps {

struct MapGeoConfig {
    double map_center_e = -749.39;
    double map_center_n = 712.44;
    double width_m = 3600.0;
    double height_m = 3600.0;
    int width_px = 3000;
    int height_px = 3000;
    double m_per_px = 1.2;

    cv::Point2d enu_to_map_px(double e, double n) const
    {
        const double mx = (width_px - 1) * 0.5 + (e - map_center_e) / m_per_px;
        const double my = (height_px - 1) * 0.5 - (n - map_center_n) / m_per_px;
        return cv::Point2d(mx, my);
    }

    Eigen::Vector2d map_px_to_enu(double mx, double my) const
    {
        const double e = map_center_e + (mx - (width_px - 1) * 0.5) * m_per_px;
        const double n = map_center_n - (my - (height_px - 1) * 0.5) * m_per_px;
        return Eigen::Vector2d(e, n);
    }
};

inline Eigen::Matrix3d R_enu_ned()
{
    Eigen::Matrix3d R;
    R << 0.0, 1.0,  0.0,
         1.0, 0.0,  0.0,
         0.0, 0.0, -1.0;
    return R;
}

inline Eigen::Matrix3d R_frd_flu()
{
    return Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
}

inline Eigen::Matrix3d R_cam_opt()
{
    Eigen::Matrix3d R;
    R <<  0.0,  0.0, 1.0,
         -1.0,  0.0, 0.0,
          0.0, -1.0, 0.0;
    return R;
}

inline Eigen::Matrix3d px4_ned_to_enu_rot(const Eigen::Quaterniond &q_ned_frd)
{
    return R_enu_ned() * q_ned_frd.normalized().toRotationMatrix() * R_frd_flu();
}

struct RectifiedPatch {
    bool valid = false;
    cv::Mat patch_bgr;
    double offset_e = 0.0;  // ground offset from drone ENU to patch center (East, m)
    double offset_n = 0.0;  // ground offset from drone ENU to patch center (North, m)
    std::vector<Eigen::Vector2d> footprint_enu;  // 4 ground corners relative to drone
};

inline RectifiedPatch rectify_nadir_frame(
    const cv::Mat &bgr,
    double fx,
    double fy,
    double cx,
    double cy,
    const Eigen::Matrix3d &R_enu_flu,
    double alt_m,
    double m_per_px,
    int max_patch_px = 160)
{
    RectifiedPatch out;
    if (bgr.empty() || fx <= 0.0 || fy <= 0.0 || alt_m < 10.0 || m_per_px <= 0.0) {
        return out;
    }

    const Eigen::Matrix3d R_flu_down =
        Eigen::AngleAxisd(M_PI * 0.5, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Matrix3d R_enu_opt = R_enu_flu * R_flu_down * R_cam_opt();

    const double w = static_cast<double>(bgr.cols);
    const double h = static_cast<double>(bgr.rows);
    const std::vector<cv::Point2f> src_corners = {
        {0.0f, 0.0f},
        {static_cast<float>(w - 1.0), 0.0f},
        {static_cast<float>(w - 1.0), static_cast<float>(h - 1.0)},
        {0.0f, static_cast<float>(h - 1.0)}
    };

    std::vector<cv::Point2f> ground_poly;
    ground_poly.reserve(4);
    Eigen::Vector2d sum(0.0, 0.0);
    for (const auto &pt : src_corners) {
        const Eigen::Vector3d ray_opt(
            (pt.x - cx) / fx,
            (pt.y - cy) / fy,
            1.0);
        const Eigen::Vector3d ray_enu = (R_enu_opt * ray_opt.normalized()).normalized();
        if (ray_enu.z() >= -0.15) {
            return out;
        }
        const double t = -alt_m / ray_enu.z();
        if (t <= 0.0 || t > 1000.0) {
            return out;
        }
        const Eigen::Vector2d g(t * ray_enu.x(), t * ray_enu.y());
        out.footprint_enu.push_back(g);
        ground_poly.emplace_back(static_cast<float>(g.x()), static_cast<float>(g.y()));
        sum += g;
    }

    // Center the rectified patch at the image optical center hit on the ground
    const Eigen::Vector3d center_ray_enu = (R_enu_opt * Eigen::Vector3d(0.0, 0.0, 1.0)).normalized();
    if (center_ray_enu.z() >= -0.15) {
        return out;
    }
    const double tc = -alt_m / center_ray_enu.z();
    const double ce = tc * center_ray_enu.x();
    const double cn = tc * center_ray_enu.y();

    // Find the largest axis-aligned square inside the projected ground quad (zero black borders)
    double half_m = 0.0;
    double step_m = std::max(1.0, m_per_px * 2.0);
    double max_half_m = 0.5 * max_patch_px * m_per_px;
    for (double r = step_m; r <= max_half_m + 1e-6; r += step_m) {
        bool inside = true;
        const cv::Point2f test_pts[4] = {
            {static_cast<float>(ce - r), static_cast<float>(cn - r)},
            {static_cast<float>(ce + r), static_cast<float>(cn - r)},
            {static_cast<float>(ce + r), static_cast<float>(cn + r)},
            {static_cast<float>(ce - r), static_cast<float>(cn + r)}
        };
        for (const auto &tp : test_pts) {
            if (cv::pointPolygonTest(ground_poly, tp, false) < 0.0) {
                inside = false;
                break;
            }
        }
        if (!inside) {
            break;
        }
        half_m = r;
    }

    int patch_px = static_cast<int>(std::floor((2.0 * half_m) / m_per_px));
    patch_px = std::min(patch_px, max_patch_px);
    if (patch_px < 24) {
        return out;
    }
    // Keep odd size so patch center aligns with an exact pixel
    if (patch_px % 2 == 0) {
        patch_px -= 1;
    }

    const double patch_half = (patch_px - 1) * 0.5;
    std::vector<cv::Point2f> dst_corners;
    dst_corners.reserve(4);
    for (const auto &g : out.footprint_enu) {
        const float px = static_cast<float>(patch_half + (g.x() - ce) / m_per_px);
        const float py = static_cast<float>(patch_half - (g.y() - cn) / m_per_px);
        dst_corners.emplace_back(px, py);
    }

    const cv::Mat H = cv::getPerspectiveTransform(src_corners, dst_corners);
    cv::warpPerspective(
        bgr, out.patch_bgr, H, cv::Size(patch_px, patch_px),
        cv::INTER_LINEAR, cv::BORDER_REPLICATE);

    out.offset_e = ce;
    out.offset_n = cn;
    out.valid = true;
    return out;
}

struct MatchResult {
    bool ok = false;
    double patch_center_mx = 0.0;
    double patch_center_my = 0.0;
    double corr = 0.0;
    double psr = 0.0;
    int inliers = 0;
    cv::Mat corr_heatmap;
};

inline MatchResult match_ncc(
    const cv::Mat &ref_gray,
    const cv::Mat &patch_gray,
    double prior_mx,
    double prior_my,
    int search_radius_px,
    double min_corr = 0.35,
    double min_psr = 2.8)
{
    MatchResult res;
    if (ref_gray.empty() || patch_gray.empty()) {
        return res;
    }
    const int pw = patch_gray.cols;
    const int ph = patch_gray.rows;
    if (pw < 16 || ph < 16 || pw >= ref_gray.cols || ph >= ref_gray.rows) {
        return res;
    }

    const int half_pw = pw / 2;
    const int half_ph = ph / 2;
    const int x0 = std::max(0, static_cast<int>(std::floor(prior_mx)) - search_radius_px - half_pw);
    const int y0 = std::max(0, static_cast<int>(std::floor(prior_my)) - search_radius_px - half_ph);
    const int x1 = std::min(ref_gray.cols, static_cast<int>(std::ceil(prior_mx)) + search_radius_px + half_pw + 1);
    const int y1 = std::min(ref_gray.rows, static_cast<int>(std::ceil(prior_my)) + search_radius_px + half_ph + 1);

    if (x1 - x0 <= pw + 4 || y1 - y0 <= ph + 4) {
        return res;
    }

    const cv::Mat roi = ref_gray(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    cv::Mat corr_map;
    cv::matchTemplate(roi, patch_gray, corr_map, cv::TM_CCOEFF_NORMED);

    double min_val = 0.0, max_val = 0.0;
    cv::Point min_loc, max_loc;
    cv::minMaxLoc(corr_map, &min_val, &max_val, &min_loc, &max_loc);

    // Sub-pixel parabolic peak refinement
    double dx = 0.0, dy = 0.0;
    if (max_loc.x > 0 && max_loc.x + 1 < corr_map.cols) {
        const double l = corr_map.at<float>(max_loc.y, max_loc.x - 1);
        const double c = corr_map.at<float>(max_loc.y, max_loc.x);
        const double r = corr_map.at<float>(max_loc.y, max_loc.x + 1);
        const double denom = l - 2.0 * c + r;
        if (std::abs(denom) > 1e-6) {
            dx = std::clamp(0.5 * (l - r) / denom, -0.5, 0.5);
        }
    }
    if (max_loc.y > 0 && max_loc.y + 1 < corr_map.rows) {
        const double u = corr_map.at<float>(max_loc.y - 1, max_loc.x);
        const double c = corr_map.at<float>(max_loc.y, max_loc.x);
        const double d = corr_map.at<float>(max_loc.y + 1, max_loc.x);
        const double denom = u - 2.0 * c + d;
        if (std::abs(denom) > 1e-6) {
            dy = std::clamp(0.5 * (u - d) / denom, -0.5, 0.5);
        }
    }

    // Peak-to-Sidelobe Ratio (mask 11x11 window around peak)
    cv::Mat mask = cv::Mat::ones(corr_map.size(), CV_8U);
    const int mx0 = std::max(0, max_loc.x - 5);
    const int my0 = std::max(0, max_loc.y - 5);
    const int mx1 = std::min(corr_map.cols, max_loc.x + 6);
    const int my1 = std::min(corr_map.rows, max_loc.y + 6);
    mask(cv::Rect(mx0, my0, mx1 - mx0, my1 - my0)).setTo(0);

    cv::Scalar mean_s, std_s;
    cv::meanStdDev(corr_map, mean_s, std_s, mask);
    const double psr = (max_val - mean_s[0]) / std::max(1e-4, std_s[0]);

    // Build compact glowing 120x120 NCC correlation heatmap with peak crosshair
    cv::Mat hm_u8;
    cv::normalize(corr_map, hm_u8, 0, 255, cv::NORM_MINMAX, CV_8U);
    cv::Mat hm_bgr;
    cv::applyColorMap(hm_u8, hm_bgr, cv::COLORMAP_INFERNO);
    cv::resize(hm_bgr, res.corr_heatmap, cv::Size(120, 120), 0, 0, cv::INTER_LINEAR);
    const int hx = std::clamp(
        static_cast<int>(std::round((max_loc.x + 0.5) * 120.0 / std::max(1, corr_map.cols))), 0, 119);
    const int hy = std::clamp(
        static_cast<int>(std::round((max_loc.y + 0.5) * 120.0 / std::max(1, corr_map.rows))), 0, 119);
    const cv::Scalar mark_col = (max_val >= min_corr && psr >= min_psr)
        ? cv::Scalar(100, 255, 120)
        : cv::Scalar(255, 255, 255);
    cv::line(res.corr_heatmap, cv::Point(std::max(0, hx - 8), hy), cv::Point(std::min(119, hx + 8), hy), mark_col, 1, cv::LINE_AA);
    cv::line(res.corr_heatmap, cv::Point(hx, std::max(0, hy - 8)), cv::Point(hx, std::min(119, hy + 8)), mark_col, 1, cv::LINE_AA);
    cv::circle(res.corr_heatmap, cv::Point(hx, hy), 3, mark_col, 1, cv::LINE_AA);

    res.patch_center_mx = x0 + (max_loc.x + dx) + (pw - 1) * 0.5;
    res.patch_center_my = y0 + (max_loc.y + dy) + (ph - 1) * 0.5;
    res.corr = max_val;
    res.psr = psr;
    res.ok = (max_val >= min_corr && psr >= min_psr);
    return res;
}

inline MatchResult match_orb(
    const cv::Mat &ref_gray,
    const cv::Mat &patch_gray,
    double prior_mx,
    double prior_my,
    int search_radius_px,
    int min_inliers = 12)
{
    MatchResult res;
    if (ref_gray.empty() || patch_gray.empty()) {
        return res;
    }
    const int pw = patch_gray.cols;
    const int ph = patch_gray.rows;
    const int half_pw = pw / 2;
    const int half_ph = ph / 2;
    const int x0 = std::max(0, static_cast<int>(std::floor(prior_mx)) - search_radius_px - half_pw);
    const int y0 = std::max(0, static_cast<int>(std::floor(prior_my)) - search_radius_px - half_ph);
    const int x1 = std::min(ref_gray.cols, static_cast<int>(std::ceil(prior_mx)) + search_radius_px + half_pw + 1);
    const int y1 = std::min(ref_gray.rows, static_cast<int>(std::ceil(prior_my)) + search_radius_px + half_ph + 1);

    if (x1 - x0 <= pw + 4 || y1 - y0 <= ph + 4) {
        return res;
    }

    const cv::Mat roi = ref_gray(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    auto orb = cv::ORB::create(600);
    std::vector<cv::KeyPoint> kp_p, kp_r;
    cv::Mat desc_p, desc_r;
    orb->detectAndCompute(patch_gray, cv::noArray(), kp_p, desc_p);
    orb->detectAndCompute(roi, cv::noArray(), kp_r, desc_r);
    if (desc_p.rows < min_inliers || desc_r.rows < min_inliers) {
        return res;
    }

    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(desc_p, desc_r, knn, 2);

    std::vector<double> dxs, dys;
    for (const auto &m : knn) {
        if (m.size() == 2 && m[0].distance < 0.75f * m[1].distance) {
            const auto &pp = kp_p[m[0].queryIdx].pt;
            const auto &rp = kp_r[m[0].trainIdx].pt;
            dxs.push_back(rp.x - pp.x);
            dys.push_back(rp.y - pp.y);
        }
    }
    if (static_cast<int>(dxs.size()) < min_inliers) {
        return res;
    }

    std::vector<double> sx = dxs, sy = dys;
    std::nth_element(sx.begin(), sx.begin() + sx.size() / 2, sx.end());
    std::nth_element(sy.begin(), sy.begin() + sy.size() / 2, sy.end());
    const double med_dx = sx[sx.size() / 2];
    const double med_dy = sy[sy.size() / 2];

    double sum_dx = 0.0, sum_dy = 0.0;
    int inliers = 0;
    for (std::size_t i = 0; i < dxs.size(); ++i) {
        if (std::hypot(dxs[i] - med_dx, dys[i] - med_dy) < 6.0) {
            sum_dx += dxs[i];
            sum_dy += dys[i];
            ++inliers;
        }
    }
    if (inliers < min_inliers) {
        return res;
    }

    const double off_x = sum_dx / inliers;
    const double off_y = sum_dy / inliers;
    res.patch_center_mx = x0 + off_x + (pw - 1) * 0.5;
    res.patch_center_my = y0 + off_y + (ph - 1) * 0.5;
    res.inliers = inliers;
    res.corr = std::min(1.0, static_cast<double>(inliers) / 40.0);
    res.psr = static_cast<double>(inliers);
    res.ok = true;
    return res;
}

}  // namespace pursuit_vps
