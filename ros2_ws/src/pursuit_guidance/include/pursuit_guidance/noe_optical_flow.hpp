#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace pursuit_guidance {

struct NoeFlowResult {
    std::array<double, 5> sector_flow = {0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 5> sector_occ = {0.0, 0.0, 0.0, 0.0, 0.0};
    double center_threat = 0.0;
    double center_expansion = 0.0;
    double steer_lat_cmd = 0.0;  // +1 = steer right, -1 = steer left
    bool avoid_active = false;
    bool emergency_brake = false;
    int safest_sector = 2;
    cv::Mat flow_small;
    cv::Mat stab_bgr;
};

inline double percentile_85(std::vector<float> &vals)
{
    if (vals.empty()) {
        return 0.0;
    }
    const std::size_t idx = static_cast<std::size_t>(std::min<double>(vals.size() - 1, 0.85 * vals.size()));
    std::nth_element(vals.begin(), vals.begin() + static_cast<long>(idx), vals.end());
    return static_cast<double>(vals[idx]);
}

// IMU virtual-horizon stabilization: cancels roll & pitch so the true horizon stays flat at H/2.
inline cv::Mat stabilize_horizon(
    const cv::Mat &bgr_small,
    double roll_rad,
    double pitch_rad,
    double fy_small = 61.4)
{
    if (bgr_small.empty()) {
        return bgr_small;
    }
    const cv::Point2f center(bgr_small.cols * 0.5f, bgr_small.rows * 0.5f);
    // In camera frame, positive roll tilts horizon counter-clockwise -> rotate by +roll_deg? No:
    // getRotationMatrix2D uses positive = CCW in image coords; canceling a CW horizon tilt (+roll)
    // requires rotating CCW (+roll_deg) or CW (-roll_deg) depending on convention.
    // Verified directly by StabilizeHorizonLevelsRolledFrame unit test.
    const double angle_deg = -roll_rad * (180.0 / M_PI);
    cv::Mat M = cv::getRotationMatrix2D(center, angle_deg, 1.0);
    const double pitch_clamped = std::clamp(pitch_rad, -0.45, 0.45);
    M.at<double>(1, 2) += -fy_small * pitch_clamped;

    cv::Mat out;
    cv::warpAffine(bgr_small, out, M, bgr_small.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return out;
}

inline NoeFlowResult compute_noe_avoidance(
    const cv::Mat &prev_stab_bgr,
    const cv::Mat &curr_stab_bgr,
    double yaw_rate_rad_s,
    double dt_s,
    double fx_small = 61.4,
    double danger_thresh = 0.65)
{
    NoeFlowResult res;
    res.stab_bgr = curr_stab_bgr;
    if (prev_stab_bgr.empty() || curr_stab_bgr.empty() ||
        prev_stab_bgr.size() != curr_stab_bgr.size()) {
        return res;
    }

    cv::Mat prev_gray, curr_gray;
    if (prev_stab_bgr.channels() == 3) {
        cv::cvtColor(prev_stab_bgr, prev_gray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(curr_stab_bgr, curr_gray, cv::COLOR_BGR2GRAY);
    } else {
        prev_gray = prev_stab_bgr;
        curr_gray = curr_stab_bgr;
    }

    cv::calcOpticalFlowFarneback(
        prev_gray, curr_gray, res.flow_small,
        0.5, 2, 9, 2, 5, 1.1, 0);

    const int W = curr_stab_bgr.cols;
    const int H = curr_stab_bgr.rows;
    // Strictly above the stabilized horizon (y = 60 on 120 px height) with early ~28m lookahead
    const int y0 = static_cast<int>(H * 0.14);     // ~17 px
    const int y1_occ = static_cast<int>(H * 0.46); // ~55 px (11m obstacles at ~28m rise above y=55)
    const int y1 = static_cast<int>(H * 0.47);     // ~56 px (4 px clear of y=60 horizon)
    const int sec_w = std::max(1, W / 5);

    const double u_rot = fx_small * yaw_rate_rad_s * std::clamp(dt_s, 0.01, 0.15);
    const bool is_bgr = (curr_stab_bgr.channels() == 3);

    // Illumination-adaptive sky model: sample top sky strip medians so dusk, overcast,
    // and foggy skies are recognized cleanly without hardcoding daylight blue.
    int sky_b = 230, sky_g = 205, sky_r = 180;
    bool has_adaptive_sky = false;
    if (is_bgr) {
        const int strip_h = std::max(6, H / 10);
        std::vector<uchar> bs, gs, rs;
        bs.reserve(static_cast<std::size_t>(strip_h * W / 2));
        gs.reserve(bs.capacity());
        rs.reserve(bs.capacity());
        for (int y = 0; y < strip_h; ++y) {
            const cv::Vec3b *brow = curr_stab_bgr.ptr<cv::Vec3b>(y);
            for (int x = 0; x < W; x += 2) {
                bs.push_back(brow[x][0]);
                gs.push_back(brow[x][1]);
                rs.push_back(brow[x][2]);
            }
        }
        if (!bs.empty()) {
            const std::size_t p75 = static_cast<std::size_t>(0.75 * (bs.size() - 1));
            std::nth_element(bs.begin(), bs.begin() + static_cast<long>(p75), bs.end());
            std::nth_element(gs.begin(), gs.begin() + static_cast<long>(p75), gs.end());
            std::nth_element(rs.begin(), rs.begin() + static_cast<long>(p75), rs.end());
            sky_b = bs[p75];
            sky_g = gs[p75];
            sky_r = rs[p75];
            has_adaptive_sky = ((sky_b + sky_g + sky_r) >= 210);
        }
    }
    const int sky_lum = (sky_b + sky_g + sky_r) / 3;

    double sum_fx_left = 0.0, sum_fx_right = 0.0;
    int cnt_left = 0, cnt_right = 0;

    for (int s = 0; s < 5; ++s) {
        const int x0 = s * sec_w;
        const int x1 = (s == 4) ? W : (x0 + sec_w);
        std::vector<float> mags;
        mags.reserve(static_cast<std::size_t>((y1 - y0) * (x1 - x0)));

        int occ_px = 0;
        int tot_occ_px = 0;

        for (int y = y0; y < y1; ++y) {
            const cv::Vec2f *frow = res.flow_small.ptr<cv::Vec2f>(y);
            const cv::Vec3b *brow = is_bgr ? curr_stab_bgr.ptr<cv::Vec3b>(y) : nullptr;
            for (int x = x0; x < x1; ++x) {
                bool is_obstacle = true;
                if (brow != nullptr) {
                    const int B = brow[x][0];
                    const int G = brow[x][1];
                    const int R = brow[x][2];
                    const bool is_daylight_sky = (B >= 185 && (B - R) >= 18);
                    const int lum = (B + G + R) / 3;
                    const int color_dist = std::abs(B - sky_b) + std::abs(G - sky_g) + std::abs(R - sky_r);
                    const bool is_adaptive_sky =
                        has_adaptive_sky && (color_dist <= 45) && (std::abs(lum - sky_lum) <= 22);
                    is_obstacle = !(is_daylight_sky || is_adaptive_sky);
                }
                if (y < y1_occ) {
                    tot_occ_px++;
                    if (is_obstacle) {
                        occ_px++;
                    }
                }
                if (is_obstacle) {
                    const float fx_trans = static_cast<float>(frow[x][0] - u_rot);
                    const float fy_trans = frow[x][1];
                    const float m = std::min(10.0f, std::sqrt(fx_trans * fx_trans + fy_trans * fy_trans));
                    mags.push_back(m);

                    if (s >= 1 && s <= 3) {
                        if (x < W / 2) {
                            sum_fx_left += fx_trans;
                            cnt_left++;
                        } else {
                            sum_fx_right += fx_trans;
                            cnt_right++;
                        }
                    }
                }
            }
        }

        const double flow_s = percentile_85(mags);
        const double occ_s = (tot_occ_px > 0) ? (static_cast<double>(occ_px) / tot_occ_px) : 0.0;
        res.sector_occ[s] = occ_s;
        res.sector_flow[s] = 0.35 * flow_s + 3.8 * occ_s;
    }

    const double mean_l = (cnt_left > 0) ? (sum_fx_left / cnt_left) : 0.0;
    const double mean_r = (cnt_right > 0) ? (sum_fx_right / cnt_right) : 0.0;
    res.center_expansion = std::max(0.0, mean_r - mean_l);

    int best_s = 0;
    for (int s = 1; s < 5; ++s) {
        if (res.sector_flow[s] < res.sector_flow[best_s]) {
            best_s = s;
        }
    }
    res.safest_sector = best_s;

    const double L = 0.35 * res.sector_flow[0] + 0.65 * res.sector_flow[1];
    const double R = 0.65 * res.sector_flow[3] + 0.35 * res.sector_flow[4];
    const double C = std::max(res.sector_flow[2], 0.65 * std::max(res.sector_flow[1], res.sector_flow[3]));
    res.center_threat = C;

    double steer = 0.0;
    if (C > danger_thresh || res.center_expansion > danger_thresh) {
        res.avoid_active = true;
        const double dir = (L <= R) ? -1.0 : 1.0;
        const double mag = std::clamp(C / (danger_thresh * 1.4), 0.35, 1.0);
        steer = dir * mag;
    } else if (std::max(L, R) > 0.6) {
        steer = std::clamp(0.45 * (L - R) / (L + R + 0.8), -0.65, 0.65);
    }

    if (C > danger_thresh * 2.5 && std::min(L, R) > danger_thresh * 1.5) {
        res.emergency_brake = true;
    }

    res.steer_lat_cmd = steer;
    return res;
}

}  // namespace pursuit_guidance
