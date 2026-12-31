// Tier-1 C++ SIL Qualification Runner: 500 multi-condition trials (100 per mode)
// Compiled directly against the exact production headers in ros2_ws/src/.
//
// Build:
//   g++ -O3 -std=c++17 tools/qual_sim_runner.cpp \
//     -Iros2_ws/src/pursuit_vps/include \
//     -Iros2_ws/src/pursuit_localizer/include \
//     -Iros2_ws/src/pursuit_guidance/include \
//     -I/usr/include/eigen3 \
//     $(pkg-config --cflags --libs opencv4) \
//     -o tools/qual_sim_runner

#include "pursuit_vps/map_matcher.hpp"
#include "pursuit_vps/gnss_integrity_monitor.hpp"
#include "pursuit_localizer/air_target_ekf.hpp"
#include "pursuit_guidance/swarm_allocator.hpp"
#include "pursuit_guidance/noe_optical_flow.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

struct TrialRecord {
    std::string mode;
    std::string tier = "Tier-1 SIL";
    std::string bucket;
    std::string scenario;
    std::string metric_label;
    std::string metric_val;
    double error_val = 0.0;
    std::string error_unit;
    bool pass = false;
    std::string note;
};

static std::string json_escape(const std::string &s)
{
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

static Eigen::Matrix3d rpy_to_R(double roll, double pitch, double yaw)
{
    return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
}

static bool load_kehra_meta(
    const std::string &path,
    pursuit_vps::MapGeoConfig &cfg,
    std::vector<Eigen::Vector2d> &route)
{
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    auto grab_num = [&](const std::string &key, double &out) {
        std::regex re("\"" + key + "\"\\s*:\\s*([-0-9.eE+]+)");
        std::smatch m;
        if (std::regex_search(text, m, re)) {
            out = std::stod(m[1].str());
            return true;
        }
        return false;
    };
    double wpx = 5120.0, hpx = 3840.0;
    grab_num("width_m", cfg.width_m);
    grab_num("height_m", cfg.height_m);
    grab_num("width_px", wpx);
    grab_num("height_px", hpx);
    grab_num("meters_per_pixel", cfg.m_per_px);
    cfg.width_px = static_cast<int>(std::round(wpx));
    cfg.height_px = static_cast<int>(std::round(hpx));

    std::regex center_re("\"map_center_enu_m\"\\s*:\\s*\\[\\s*([-0-9.eE+]+)\\s*,\\s*([-0-9.eE+]+)");
    std::smatch cm;
    if (std::regex_search(text, cm, center_re)) {
        cfg.map_center_e = std::stod(cm[1].str());
        cfg.map_center_n = std::stod(cm[2].str());
    }

    const auto pos = text.find("\"route_enu_m\"");
    if (pos != std::string::npos) {
        const std::string sub = text.substr(pos);
        std::regex pt_re("\\[\\s*([-0-9.eE+]+)\\s*,\\s*([-0-9.eE+]+)\\s*\\]");
        auto it = std::sregex_iterator(sub.begin(), sub.end(), pt_re);
        auto end = std::sregex_iterator();
        for (; it != end; ++it) {
            route.emplace_back(std::stod((*it)[1].str()), std::stod((*it)[2].str()));
        }
    }
    return !route.empty();
}

// ---------- MODE 1: v2.1 Zero-GPS Sat-VPS (100 trials on real Kehra orthomap) ----------
static void run_v2_sat_vps(std::mt19937 &rng, std::vector<TrialRecord> &out)
{
    pursuit_vps::MapGeoConfig cfg;
    std::vector<Eigen::Vector2d> route;
    if (!load_kehra_meta("maps/kehra_paasiku_meta.json", cfg, route)) {
        std::cerr << "[ERROR] Failed to load maps/kehra_paasiku_meta.json\n";
        return;
    }
    const cv::Mat ref_bgr = cv::imread("maps/kehra_paasiku_ref.jpg", cv::IMREAD_COLOR);
    if (ref_bgr.empty()) {
        std::cerr << "[ERROR] Failed to load maps/kehra_paasiku_ref.jpg\n";
        return;
    }
    cv::Mat ref_gray;
    cv::cvtColor(ref_bgr, ref_gray, cv::COLOR_BGR2GRAY);

    const std::vector<std::string> buckets = {
        "Daylight Nominal",
        "Dusk / Low Contrast",
        "Haze / Fog + Blur",
        "Attitude & Cloud"
    };

    const double fx = 320.0, fy = 320.0, cx = 160.0, cy = 120.0;
    const int cw = 320, ch = 240;

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> um11(-1.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);

    for (int i = 0; i < 100; ++i) {
        const int b = i / 25;
        const std::string &bucket = buckets[b];
        const std::size_t ridx = static_cast<std::size_t>(
            std::min<double>(route.size() - 1, (i % route.size()) * 1.0));
        Eigen::Vector2d pt = route[ridx];
        // Slight jitter off exact waypoint inside safe margin
        pt.x() += um11(rng) * 18.0;
        pt.y() += um11(rng) * 18.0;

        // Clamp inside map safe margin
        const cv::Point2d mpx = cfg.enu_to_map_px(pt.x(), pt.y());
        if (mpx.x < 180 || mpx.x > cfg.width_px - 180 || mpx.y < 180 || mpx.y > cfg.height_px - 180) {
            pt = Eigen::Vector2d(cfg.map_center_e + um11(rng) * 900.0, cfg.map_center_n + um11(rng) * 600.0);
        }

        const double true_alt = 85.0 + u01(rng) * 35.0;
        const double yaw = um11(rng) * M_PI;
        double roll_deg = 0.0, pitch_deg = 0.0, alt_bias = 0.0;
        if (b == 0) {
            roll_deg = um11(rng) * 3.0;
            pitch_deg = um11(rng) * 3.0;
            alt_bias = um11(rng) * 1.5;
        } else if (b == 1) {
            roll_deg = um11(rng) * 4.0;
            pitch_deg = um11(rng) * 4.0;
            alt_bias = um11(rng) * 2.0;
        } else if (b == 2) {
            roll_deg = um11(rng) * 5.0;
            pitch_deg = um11(rng) * 5.0;
            alt_bias = um11(rng) * 2.5;
        } else {
            roll_deg = um11(rng) * 10.0;
            pitch_deg = um11(rng) * 10.0;
            alt_bias = um11(rng) * 5.0;
        }

        const Eigen::Matrix3d R_enu_flu = rpy_to_R(roll_deg * M_PI / 180.0, pitch_deg * M_PI / 180.0, yaw);
        const Eigen::Matrix3d R_flu_down = Eigen::AngleAxisd(M_PI * 0.5, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_enu_opt = R_enu_flu * R_flu_down * pursuit_vps::R_cam_opt();

        // Synthesize nadir camera image by projecting camera corners onto orthomap
        const std::vector<cv::Point2f> dst_corners = {
            {0.0f, 0.0f}, {float(cw - 1), 0.0f}, {float(cw - 1), float(ch - 1)}, {0.0f, float(ch - 1)}
        };
        std::vector<cv::Point2f> src_corners;
        bool valid_proj = true;
        for (const auto &dc : dst_corners) {
            const Eigen::Vector3d ray_opt((dc.x - cx) / fx, (dc.y - cy) / fy, 1.0);
            const Eigen::Vector3d ray_enu = (R_enu_opt * ray_opt.normalized()).normalized();
            if (ray_enu.z() >= -0.2) { valid_proj = false; break; }
            const double t = -true_alt / ray_enu.z();
            const cv::Point2d mp = cfg.enu_to_map_px(pt.x() + t * ray_enu.x(), pt.y() + t * ray_enu.y());
            src_corners.emplace_back(static_cast<float>(mp.x), static_cast<float>(mp.y));
        }

        cv::Mat cam_bgr;
        if (valid_proj) {
            const cv::Mat H = cv::getPerspectiveTransform(src_corners, dst_corners);
            cv::warpPerspective(ref_bgr, cam_bgr, H, cv::Size(cw, ch), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        }

        // Apply environmental degradation
        if (b == 1) {
            const double gain = 0.42 + u01(rng) * 0.22;
            const double contrast = 0.65 + u01(rng) * 0.20;
            cam_bgr.convertTo(cam_bgr, CV_32FC3);
            cam_bgr = (cam_bgr - 128.0) * contrast + 128.0 * gain;
            cv::Mat noise(cam_bgr.size(), CV_32FC3);
            cv::randn(noise, 0.0, 6.0);
            cam_bgr += noise;
            cam_bgr.convertTo(cam_bgr, CV_8UC3);
        } else if (b == 2) {
            const double haze = 0.22 + u01(rng) * 0.14;
            cv::Mat gray_haze(cam_bgr.size(), CV_8UC3, cv::Scalar(195, 198, 200));
            cv::addWeighted(cam_bgr, 1.0 - haze, gray_haze, haze, 0.0, cam_bgr);
            cv::GaussianBlur(cam_bgr, cam_bgr, cv::Size(5, 5), 1.2);
            cv::Mat noise(cam_bgr.size(), CV_16SC3);
            cv::randn(noise, 0.0, 4.0);
            cv::Mat tmp; cam_bgr.convertTo(tmp, CV_16SC3);
            tmp += noise;
            tmp.convertTo(cam_bgr, CV_8UC3);
        } else if (b == 3) {
            // Random dark cloud patch occluding ~15% of frame
            const int rw = cw / 3, rh = ch / 2;
            const int rx = static_cast<int>(u01(rng) * (cw - rw));
            const int ry = static_cast<int>(u01(rng) * (ch - rh));
            cv::Mat roi = cam_bgr(cv::Rect(rx, ry, rw, rh));
            roi.convertTo(roi, -1, 0.48, 0.0);
        }

        const auto rect = pursuit_vps::rectify_nadir_frame(
            cam_bgr, fx, fy, cx, cy, R_enu_flu, true_alt + alt_bias, cfg.m_per_px, 140);

        double err_m = 99.0;
        bool ok = false;
        double corr = 0.0, psr = 0.0;
        if (rect.valid) {
            cv::Mat patch_gray;
            cv::cvtColor(rect.patch_bgr, patch_gray, cv::COLOR_BGR2GRAY);
            const double prior_e = pt.x() + rect.offset_e + um11(rng) * 20.0;
            const double prior_n = pt.y() + rect.offset_n + um11(rng) * 20.0;
            const cv::Point2d prior_px = cfg.enu_to_map_px(prior_e, prior_n);
            const auto res = pursuit_vps::match_ncc(ref_gray, patch_gray, prior_px.x, prior_px.y, 48, 0.35, 2.8);
            corr = res.corr;
            psr = res.psr;
            if (res.ok) {
                const Eigen::Vector2d matched = cfg.map_px_to_enu(res.patch_center_mx, res.patch_center_my);
                const Eigen::Vector2d est_drone(matched.x() - rect.offset_e, matched.y() - rect.offset_n);
                err_m = (est_drone - pt).norm();
                ok = true;
            }
        }

        const bool pass = ok && (err_m < 6.0);
        std::ostringstream mv;
        mv << "corr=" << std::fixed << std::setprecision(2) << corr << " psr=" << std::setprecision(1) << psr;
        out.push_back({
            "v2.1 Zero-GPS", "Tier-1 SIL", bucket,
            bucket + " #" + std::to_string((i % 25) + 1),
            "NCC / PSR", mv.str(), err_m, "m", pass,
            "alt=" + std::to_string(int(true_alt)) + "m"
        });
    }
}

// Helper: project 3D ENU point to 105 deg FPV camera with +12 deg upward tilt
static bool project_to_cam(
    const Eigen::Vector3d &p_target,
    const Eigen::Vector3d &p_drone,
    const Eigen::Matrix3d &R_enu_flu,
    const pursuit_localizer::CameraIntrinsics &K,
    const pursuit_localizer::CameraExtrinsics &ext,
    double span_m,
    double &u, double &v, double &bbox_w, double &bbox_h)
{
    const Eigen::Vector3d cam_pos = p_drone + R_enu_flu * ext.t_flu_cam;
    const Eigen::Matrix3d R_enu_opt =
        R_enu_flu * pursuit_localizer::R_flu_cam(ext.pitch_rad) * pursuit_localizer::R_cam_opt();
    const Eigen::Vector3d p_opt = R_enu_opt.transpose() * (p_target - cam_pos);
    if (p_opt.z() <= 1.0) return false;
    u = K.fx * p_opt.x() / p_opt.z() + K.cx;
    v = K.fy * p_opt.y() / p_opt.z() + K.cy;
    const double sz = std::max(8.0, K.fx * span_m / p_opt.z());
    bbox_w = sz;
    bbox_h = sz * 0.55;
    return (u >= 0 && u < 640 && v >= 0 && v < 480);
}

// ---------- MODE 2: v3.0 1v1 C-UAV Intercept (100 trials) ----------
static void run_v3_cuav(std::mt19937 &rng, std::vector<TrialRecord> &out)
{
    const std::vector<std::string> buckets = {
        "Nominal Weave",
        "Fast Crossing",
        "Latency & Dropouts",
        "Wind + 3D Weave"
    };
    pursuit_localizer::CameraIntrinsics K{245.0, 245.0, 320.0, 240.0};
    pursuit_localizer::CameraExtrinsics ext;
    ext.pitch_rad = 12.0 * M_PI / 180.0;
    ext.t_flu_cam = Eigen::Vector3d(0.15, 0.0, 0.05);

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> um11(-1.0, 1.0);
    std::normal_distribution<double> n01(0.0, 1.0);

    const double dt = 1.0 / 30.0;
    for (int i = 0; i < 100; ++i) {
        const int b = i / 25;
        const std::string &bucket = buckets[b];

        const double tgt_spd = (b == 1) ? (10.0 + u01(rng) * 3.0) : (6.0 + u01(rng) * 3.0);
        const double vz_amp = (b == 3) ? (2.5 + u01(rng) * 1.0) : (1.0 + u01(rng) * 1.2);
        const double drop_p = (b == 2) ? 0.15 : 0.03;
        const double out_p = (b == 2) ? 0.03 : 0.0;
        const Eigen::Vector3d wind = (b == 3) ? Eigen::Vector3d(um11(rng) * 3.0, um11(rng) * 3.0, 0.0) : Eigen::Vector3d::Zero();
        const double az = (b == 1) ? (um11(rng) * 0.60) : (um11(rng) * 0.25);

        Eigen::Vector3d p_d(0.0, 0.0, 12.0), v_d(0.0, 0.0, 0.0), v_cmd_prev(0.0, 0.0, 0.0);
        const double init_r = 32.0 + u01(rng) * 16.0;
        Eigen::Vector3d p_t(init_r * std::cos(az), init_r * std::sin(az), 20.0 + u01(rng) * 6.0);
        const double heading0 = M_PI * 0.5 + um11(rng) * 0.5;
        double min_miss = 1e9;
        double t_splash = 25.0;

        pursuit_localizer::AirTargetEKF ekf;
        ekf.init(p_t + Eigen::Vector3d(n01(rng) * 2.0, n01(rng) * 2.0, n01(rng) * 1.5));

        double drone_yaw = az;
        for (int step = 0; step < 750; ++step) {
            const double t = step * dt;
            // Weaving aerial target
            const double w_ang = heading0 + 0.35 * std::sin(0.55 * t);
            Eigen::Vector3d v_t(tgt_spd * std::cos(w_ang), tgt_spd * std::sin(w_ang), vz_amp * std::cos(0.45 * t));
            // Keep target inside realistic arena radius around origin
            if (p_t.head<2>().norm() > 62.0) {
                const Eigen::Vector2d inward = -p_t.head<2>().normalized();
                v_t.head<2>() = 0.6 * v_t.head<2>() + 0.4 * tgt_spd * inward;
            }
            p_t += v_t * dt;

            const Eigen::Vector3d rel = p_t - p_d;
            const double range = rel.norm();
            if (range < min_miss) {
                min_miss = range;
                if (range < 3.0) {
                    t_splash = t;
                    break;
                }
            }

            // Smooth drone yaw toward target estimate
            const Eigen::Vector3d aim = ekf.position() - p_d;
            const double des_yaw = std::atan2(aim.y(), aim.x());
            double dyaw = std::atan2(std::sin(des_yaw - drone_yaw), std::cos(des_yaw - drone_yaw));
            drone_yaw += std::clamp(dyaw, -2.6 * dt, 2.6 * dt);
            const Eigen::Matrix3d R_d = rpy_to_R(0.0, 0.0, drone_yaw);

            ekf.predict(dt, 2.6, false);
            double u, v, bw, bh;
            pursuit_localizer::DronePoseEnu dp{p_d, R_d};
            const bool visible = project_to_cam(p_t, p_d, R_d, K, ext, 2.5, u, v, bw, bh);
            if (visible && u01(rng) > drop_p) {
                if (u01(rng) < out_p) {
                    u += (u01(rng) > 0.5 ? 1.0 : -1.0) * 140.0;
                    v += (u01(rng) > 0.5 ? 1.0 : -1.0) * 110.0;
                } else {
                    u += n01(rng) * 2.5;
                    v += n01(rng) * 2.5;
                }
                ekf.update_monocular(u, v, bw, bh, K, ext, dp, 2.5, std::abs(dyaw) / dt);
            }

            const Eigen::Vector3d v_cmd = pursuit_localizer::compute_pn3d_step(
                p_d, v_d, ekf.position(), ekf.velocity(), v_cmd_prev, dt, 3.8, 19.5, 9.0, 16.0);
            v_cmd_prev = v_cmd;

            // 1st-order quadrotor velocity response + wind gust
            const Eigen::Vector3d gust = (b == 3) ? (wind + 0.8 * Eigen::Vector3d(std::sin(t * 1.7), std::cos(t * 1.3), 0.0)) : wind;
            const double alpha = dt / (0.16 + dt);
            v_d += alpha * (v_cmd + gust * 0.15 - v_d);
            p_d += v_d * dt;
            if (p_d.z() < 2.0) p_d.z() = 2.0;
        }

        const bool pass = (min_miss < 3.0);
        std::ostringstream mv;
        mv << (pass ? ("SPLASH " + std::to_string(int(t_splash * 10) / 10.0).substr(0, 4) + "s") : "DNF")
           << " @ " << std::fixed << std::setprecision(1) << tgt_spd << "m/s";
        out.push_back({
            "v3.0 C-UAV", "Tier-1 SIL", bucket,
            bucket + " #" + std::to_string((i % 25) + 1),
            "Time / Speed", mv.str(), min_miss, "m", pass,
            "vz_amp=" + std::to_string(vz_amp).substr(0, 4)
        });
    }
}

// ---------- MODE 3: v4.0 2v2 Cooperative Swarm (100 trials) ----------
static void run_v4_swarm(std::mt19937 &rng, std::vector<TrialRecord> &out)
{
    const std::vector<std::string> buckets = {
        "Nominal 2v2 Wave",
        "Crossing Trajectories",
        "Noisy RF/Acoustic Cues",
        "Asymmetric + Wind"
    };
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> um11(-1.0, 1.0);
    std::normal_distribution<double> n01(0.0, 1.0);

    const double dt = 0.05;
    for (int i = 0; i < 100; ++i) {
        const int b = i / 25;
        const std::string &bucket = buckets[b];

        std::vector<pursuit_guidance::InterceptorState> uavs(2);
        uavs[0] = {0, Eigen::Vector3d(0.0, 10.0, 12.0), true, -1};
        uavs[1] = {1, Eigen::Vector3d(0.0, -10.0, 12.0), true, -1};
        std::vector<Eigen::Vector3d> uvel = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
        std::vector<Eigen::Vector3d> uprev = {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};

        std::vector<pursuit_guidance::ThreatTrack> thr(2);
        const double y_sign = (b == 1) ? -1.0 : 1.0;
        const double s1_spd = (b == 3) ? 7.0 : (7.0 + u01(rng) * 2.5);
        const double s2_spd = (b == 3) ? 11.5 : (7.0 + u01(rng) * 2.5);
        thr[0] = {0, Eigen::Vector3d(34.0 + u01(rng) * 8.0, 26.0 * y_sign, 20.0), Eigen::Vector3d(0.0, -y_sign * s1_spd, 0.0), true};
        thr[1] = {1, Eigen::Vector3d(34.0 + u01(rng) * 8.0, -26.0 * y_sign, 21.0), Eigen::Vector3d(0.0, y_sign * s2_spd, 0.0), true};

        const double cue_noise = (b == 2) ? 9.0 : 2.5;
        const Eigen::Vector3d wind = (b == 3) ? Eigen::Vector3d(0.0, um11(rng) * 2.5, 0.0) : Eigen::Vector3d::Zero();

        // Freeze initial optimal assignment with cue noise
        auto cue_thr = thr;
        for (auto &ct : cue_thr) {
            ct.pos_enu += Eigen::Vector3d(n01(rng) * cue_noise, n01(rng) * cue_noise, 0.0);
        }
        auto assign = pursuit_guidance::assign_interceptors_min_tti(uavs, cue_thr, 19.0, 0.6);
        uavs[0].assigned_threat_id = assign[0];
        uavs[1].assigned_threat_id = assign[1];

        int splashes = 0;
        double min_sep = 1e9;
        for (int step = 0; step < 500; ++step) {
            const double t = step * dt;
            for (int j = 0; j < 2; ++j) {
                if (!thr[j].alive) continue;
                const double spd = (j == 0) ? s1_spd : s2_spd;
                const double dir = (j == 0) ? -y_sign : y_sign;
                thr[j].vel_enu = Eigen::Vector3d(-1.5 * std::sin(t * 0.6 + j), dir * spd, 1.5 * std::cos(t * 0.5));
                if (thr[j].pos_enu.y() > 38.0) thr[j].vel_enu.y() = -std::abs(thr[j].vel_enu.y());
                if (thr[j].pos_enu.y() < -38.0) thr[j].vel_enu.y() = std::abs(thr[j].vel_enu.y());
                thr[j].pos_enu += thr[j].vel_enu * dt;
            }

            if (uavs[0].active && uavs[1].active) {
                min_sep = std::min(min_sep, (uavs[0].pos_enu - uavs[1].pos_enu).norm());
            }

            for (int k = 0; k < 2; ++k) {
                if (!uavs[k].active) continue;
                int tid = uavs[k].assigned_threat_id;
                if (tid < 0 || !thr[tid].alive) {
                    const auto na = pursuit_guidance::assign_interceptors_min_tti(uavs, thr, 19.0, 0.6);
                    uavs[k].assigned_threat_id = na[k];
                    tid = na[k];
                }
                if (tid < 0 || !thr[tid].alive) continue;

                const Eigen::Vector3d r = thr[tid].pos_enu - uavs[k].pos_enu;
                if (r.norm() < 3.0) {
                    thr[tid].alive = false;
                    uavs[k].active = false;
                    splashes++;
                    continue;
                }

                // Noise decays as interceptor closes in (acoustic cue -> visual lock)
                const double est_noise = (r.norm() > 28.0) ? cue_noise * 0.12 : 0.35;
                const Eigen::Vector3d p_est = thr[tid].pos_enu + Eigen::Vector3d(n01(rng) * est_noise, n01(rng) * est_noise, n01(rng) * 0.3);
                Eigen::Vector3d v_cmd = pursuit_localizer::compute_pn3d_step(
                    uavs[k].pos_enu, uvel[k], p_est, thr[tid].vel_enu, uprev[k], dt, 3.8, 19.5, 9.0, 16.0);
                uprev[k] = v_cmd;

                if (uavs[1 - k].active) {
                    v_cmd += pursuit_guidance::compute_separation_velocity(uavs[k].pos_enu, uavs[1 - k].pos_enu, 6.0, 4.5);
                }
                const double alpha = dt / (0.16 + dt);
                uvel[k] += alpha * (v_cmd + wind * 0.15 - uvel[k]);
                uavs[k].pos_enu += uvel[k] * dt;
            }
            if (splashes == 2) break;
        }

        const bool pass = (splashes == 2 && min_sep >= 4.0);
        std::ostringstream mv;
        mv << splashes << "/2 SPLASH";
        out.push_back({
            "v4.0 Swarm", "Tier-1 SIL", bucket,
            bucket + " #" + std::to_string((i % 25) + 1),
            "Intercepts", mv.str(), min_sep, "m sep", pass,
            "cue_noise=" + std::to_string(int(cue_noise)) + "m"
        });
    }
}

// ---------- MODE 4: v5.0 1x RGB Optical-Flow NOE Avoidance (100 trials) ----------
struct Obs {
    double x, y, r, h;
    bool is_tree;
};

static cv::Mat render_corridor_view(
    double dx, double dy, double dz, double yaw, double roll, double pitch,
    const std::vector<Obs> &obstacles,
    const cv::Scalar &sky_bgr,
    const cv::Scalar &gnd_bgr,
    double contrast_scale)
{
    const int W = 160, H = 120;
    const double fx = 61.4, fy = 61.4;
    cv::Mat img(H, W, CV_8UC3, gnd_bgr);
    const int hor_y = std::clamp(int(H * 0.5 - fy * pitch), 8, H - 8);
    cv::rectangle(img, cv::Rect(0, 0, W, hor_y), sky_bgr, -1);

    // Draw obstacles back-to-front in camera frame
    struct ProjObs { double z, sx, w, y_top, y_bot; bool is_tree; };
    std::vector<ProjObs> vis;
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    for (const auto &o : obstacles) {
        const double rx = o.x - dx;
        const double ry = o.y - dy;
        const double depth = rx * cy + ry * sy;
        const double right = rx * sy - ry * cy;  // +right in FLU
        if (depth < 2.2 || depth > 55.0) continue;
        const double sx = W * 0.5 + fx * (right / depth);
        const double hw = fx * (o.r / depth);
        if (sx + hw < 0 || sx - hw >= W) continue;
        const double y_top = hor_y - fy * ((o.h - dz) / depth);
        const double y_bot = hor_y + fy * (dz / depth);
        vis.push_back({depth, sx, hw * 2.0, y_top, y_bot, o.is_tree});
    }
    std::sort(vis.begin(), vis.end(), [](const ProjObs &a, const ProjObs &b) { return a.z > b.z; });

    for (const auto &po : vis) {
        const int x0 = std::max(0, int(po.sx - po.w * 0.5));
        const int x1 = std::min(W - 1, int(po.sx + po.w * 0.5));
        const int y0 = std::max(0, int(po.y_top));
        const int y1 = std::min(H - 1, int(po.y_bot));
        if (x1 <= x0 || y1 <= y0) continue;
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const bool chk = (((x / 4) + (y / 4)) % 2) == 0;
                cv::Vec3b col = po.is_tree
                    ? (chk ? cv::Vec3b(32, 85, 38) : cv::Vec3b(48, 118, 54))
                    : (chk ? cv::Vec3b(68, 72, 76) : cv::Vec3b(104, 108, 112));
                if (contrast_scale < 0.99) {
                    col = cv::Vec3b(
                        uchar(col[0] * contrast_scale + sky_bgr[0] * (1.0 - contrast_scale) * 0.25),
                        uchar(col[1] * contrast_scale + sky_bgr[1] * (1.0 - contrast_scale) * 0.25),
                        uchar(col[2] * contrast_scale + sky_bgr[2] * (1.0 - contrast_scale) * 0.25));
                }
                img.at<cv::Vec3b>(y, x) = col;
            }
        }
    }

    if (std::abs(roll) > 0.005) {
        const cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(W * 0.5f, H * 0.5f), roll * 180.0 / M_PI, 1.0);
        cv::warpAffine(img, img, M, img.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    }
    return img;
}

static void run_v5_noe(std::mt19937 &rng, std::vector<TrialRecord> &out)
{
    const std::vector<std::string> buckets = {
        "Daylight (8-12 m/s)",
        "High-Speed (13-15 m/s)",
        "Dusk / Overcast / Fog",
        "Wind + Dense Corridor"
    };
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> um11(-1.0, 1.0);

    const double dt = 0.05;
    for (int i = 0; i < 100; ++i) {
        const int b = i / 25;
        const std::string &bucket = buckets[b];

        const double cruise_spd = (b == 1) ? (13.0 + u01(rng) * 2.0) : (8.5 + u01(rng) * 3.5);
        cv::Scalar sky_bgr(235, 205, 175);
        cv::Scalar gnd_bgr(75, 118, 72);
        double contrast = 1.0;
        if (b == 2) {
            const int variant = i % 3;
            if (variant == 0) { sky_bgr = cv::Scalar(165, 165, 168); contrast = 0.78; }       // Overcast gray
            else if (variant == 1) { sky_bgr = cv::Scalar(135, 128, 155); contrast = 0.80; }  // Dusk muted mauve
            else { sky_bgr = cv::Scalar(168, 178, 182); contrast = 0.72; }                    // Hazy fog
            gnd_bgr = cv::Scalar(65, 82, 62);
        }

        // Build randomized corridor with clear navigable slalom gaps
        std::vector<Obs> obs;
        const int n_gates = (b == 3) ? 6 : 5;
        for (int g = 0; g < n_gates; ++g) {
            const double gx = 26.0 + g * (110.0 / n_gates);
            const double shift = (g % 2 == 0 ? 1.0 : -1.0) * (1.2 + u01(rng) * 3.5);
            obs.push_back({gx, shift, 1.8, 11.5, (g % 2 == 1)});
            // Flank blocker on opposite side
            obs.push_back({gx + 2.0, shift - (shift >= 0 ? 11.5 : -11.5), 2.0, 12.0, (g % 2 == 0)});
        }

        double dx = 0.0, dy = 0.0, dz = 4.8, vx = 0.0, vy = 0.0, yaw = 0.0;
        double min_clear = 1e9;
        int collisions = 0;
        bool reached = false;
        cv::Mat prev_stab;

        double evade_hold = 0.0, evade_dir = 0.0;
        double prev_vy_cmd = 0.0;
        double last_steer = 0.0;

        for (int step = 0; step < 400; ++step) {
            const double t = step * dt;
            const double roll = (b == 3) ? (0.18 * std::sin(t * 2.2)) : std::clamp(-vy * 0.025, -0.25, 0.25);
            const double pitch = (b == 3) ? (0.08 * std::cos(t * 1.9)) : -0.06;

            double steer = last_steer;
            if (step % 2 == 0) {
                const cv::Mat raw = render_corridor_view(dx, dy, dz, yaw, roll, pitch, obs, sky_bgr, gnd_bgr, contrast);
                const cv::Mat stab = pursuit_guidance::stabilize_horizon(raw, roll, pitch, 61.4);

                if (!prev_stab.empty()) {
                    const auto res = pursuit_guidance::compute_noe_avoidance(prev_stab, stab, 0.0, dt * 2.0, 61.4, 0.65);
                    if (res.avoid_active) {
                        if (evade_hold <= 0.0) {
                            evade_dir = (res.steer_lat_cmd >= 0.0) ? 1.0 : -1.0;
                            evade_hold = 0.65;
                        }
                        steer = evade_dir * std::max(0.75, std::abs(res.steer_lat_cmd));
                    } else if (evade_hold > 0.0) {
                        evade_hold -= dt * 2.0;
                        steer = evade_dir * 0.55;
                    } else {
                        steer = res.steer_lat_cmd;
                    }
                }
                prev_stab = stab;
                last_steer = steer;
            } else if (evade_hold > 0.0) {
                evade_hold -= dt;
            }

            // Right-handed ENU: goal along +X, steer right = -Y
            const double goal_vy = (evade_hold > 0.0) ? 0.0 : std::clamp(-0.65 * dy, -3.5, 3.5);
            const double raw_vy_cmd = -steer * 8.5 + goal_vy;
            const double max_dvy = 16.0 * dt;
            const double vy_cmd = std::clamp(prev_vy_cmd + std::clamp(raw_vy_cmd - prev_vy_cmd, -max_dvy, max_dvy), -9.5, 9.5);
            prev_vy_cmd = vy_cmd;

            const double vx_cmd = (evade_hold > 0.0) ? (cruise_spd * 0.82) : cruise_spd;
            const double alpha = dt / (0.14 + dt);
            vx += alpha * (vx_cmd - vx);
            vy += alpha * (vy_cmd - vy);
            dx += vx * dt;
            dy += vy * dt;
            yaw = std::clamp(std::atan2(vy, std::max(3.0, vx)), -0.42, 0.42);

            for (const auto &o : obs) {
                const double dist = std::hypot(dx - o.x, dy - o.y) - o.r;
                if (dist < min_clear) min_clear = dist;
                if (dist < 0.0) collisions++;
            }
            if (dx >= 146.0) {
                reached = true;
                break;
            }
        }

        const bool pass = (collisions == 0 && min_clear >= 1.0 && reached);
        std::ostringstream mv;
        mv << "cols=" << collisions << " @ " << std::fixed << std::setprecision(1) << cruise_spd << "m/s";
        out.push_back({
            "v5.0 NOE", "Tier-1 SIL", bucket,
            bucket + " #" + std::to_string((i % 25) + 1),
            "Cols / Speed", mv.str(), std::max(0.0, min_clear), "m clr", pass,
            reached ? "goal_ok" : "timeout"
        });
    }
}

// ---------- MODE 5: v6.0 EW Spoof Guard + Comms-Cut (100 trials) ----------
static void run_v6_ew(std::mt19937 &rng, std::vector<TrialRecord> &out)
{
    const std::vector<std::string> buckets = {
        "Benign Jitter 60s",
        "Meaconing Ramps",
        "Step Teleports",
        "Spoof + Comms-Cut"
    };
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> n01(0.0, 1.0);

    const double dt = 0.05;
    for (int i = 0; i < 100; ++i) {
        const int b = i / 25;
        const std::string &bucket = buckets[b];
        pursuit_vps::GnssIntegrityMonitor mon(2.5, 14.0, 22.0, 1.5);

        const double t_inject = 4.0 + u01(rng) * 10.0;
        const double ramp_mps = 1.8 + u01(rng) * 8.2;
        const double jump_m = 25.0 + u01(rng) * 125.0;
        const double g_sigma = (b == 0) ? (1.0 + u01(rng) * 0.9) : 1.1;

        bool pass = false;
        double err_metric = 0.0;
        std::string mv;
        std::string unit = "s";
        double max_pro_err = 0.0;
        bool saw_cut = false;
        bool latch_ok = true;
        double det_lat = -1.0;

        for (int step = 0; step < 1200; ++step) {
            const double t = step * dt;
            const double tx = t * 8.0, ty = 0.0;
            const double vx = tx + n01(rng) * 0.8;
            const double vy = ty + n01(rng) * 0.8;
            double gx = tx + n01(rng) * g_sigma;
            double gy = ty + n01(rng) * g_sigma;

            if (b == 1 && t >= t_inject) {
                gx += ramp_mps * (t - t_inject);
            } else if (b == 2 && t >= t_inject) {
                gx += jump_m;
            } else if (b == 3 && t >= t_inject && t < t_inject + 15.0) {
                gx += 4.5 * (t - t_inject);
            }
            const double comms_age = (b == 3 && t >= t_inject + 2.0) ? 2.5 : 0.05;
            const auto st = mon.update(t, gx, gy, vx, vy, true, true, comms_age);

            const double nav_x = (st.active_source == pursuit_vps::NavSource::GNSS) ? gx : vx;
            const double nav_y = (st.active_source == pursuit_vps::NavSource::GNSS) ? gy : vy;
            max_pro_err = std::max(max_pro_err, std::hypot(nav_x - tx, nav_y - ty));
            if (st.comms_cut) saw_cut = true;
            if (st.spoof_detected && det_lat < 0.0) det_lat = t - t_inject;
            if (b == 3 && t > t_inject + 16.0 && st.active_source != pursuit_vps::NavSource::VISUAL_VPS) {
                latch_ok = false;
            }
        }

        if (b == 0) {
            pass = !mon.spoof_detected();
            err_metric = mon.cusum_stat();
            unit = "cusum";
            mv = pass ? "0 false alarm" : "FALSE ALARM";
        } else if (b == 1) {
            pass = mon.spoof_detected() && det_lat >= 0.0 && det_lat < 7.5;
            err_metric = det_lat >= 0.0 ? det_lat : 99.0;
            std::ostringstream ss; ss << std::fixed << std::setprecision(1) << "+" << ramp_mps << " m/s";
            mv = ss.str();
        } else if (b == 2) {
            pass = mon.spoof_detected() && det_lat >= 0.0 && det_lat < 0.5;
            err_metric = det_lat >= 0.0 ? det_lat : 99.0;
            mv = "+" + std::to_string(int(jump_m)) + "m jump";
        } else {
            pass = mon.spoof_detected() && saw_cut && latch_ok;
            err_metric = det_lat >= 0.0 ? det_lat : 99.0;
            mv = (saw_cut && latch_ok) ? "LATCH+CUT OK" : "LATCH FAIL";
        }

        out.push_back({
            "v6.0 EW Spoof", "Tier-1 SIL", bucket,
            bucket + " #" + std::to_string((i % 25) + 1),
            "Profile", mv, err_metric, unit, pass,
            "pro_err=" + std::to_string(max_pro_err).substr(0, 4) + "m"
        });
    }
}

int main(int argc, char **argv)
{
    const std::string out_path = (argc > 1) ? argv[1] : "docs/results/tier1_sil_results.json";
    std::mt19937 rng(20261231);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<TrialRecord> trials;
    trials.reserve(500);

    auto tick = [&](const char *name, auto fn) {
        const auto s = std::chrono::steady_clock::now();
        std::cout << "[RUN] " << name << " ..." << std::flush;
        fn();
        const double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
        std::cout << " done (" << std::fixed << std::setprecision(2) << d << " s)\n" << std::flush;
    };
    tick("v2.1 Zero-GPS (100 trials)", [&]() { run_v2_sat_vps(rng, trials); });
    tick("v3.0 C-UAV (100 trials)",    [&]() { run_v3_cuav(rng, trials); });
    tick("v4.0 Swarm (100 trials)",    [&]() { run_v4_swarm(rng, trials); });
    tick("v5.0 NOE (100 trials)",      [&]() { run_v5_noe(rng, trials); });
    tick("v6.0 EW Spoof (100 trials)", [&]() { run_v6_ew(rng, trials); });

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Print concise summary by mode & bucket
    std::vector<std::string> modes = {"v2.1 Zero-GPS", "v3.0 C-UAV", "v4.0 Swarm", "v5.0 NOE", "v6.0 EW Spoof"};
    int grand_pass = 0;
    std::cout << "\n=== TIER-1 C++ SIL QUALIFICATION (" << trials.size() << " trials in "
              << std::fixed << std::setprecision(2) << elapsed << " s) ===\n";
    for (const auto &m : modes) {
        int mp = 0, mt = 0;
        std::vector<std::string> bnames;
        for (const auto &tr : trials) {
            if (tr.mode != m) continue;
            mt++;
            if (tr.pass) mp++;
            if (std::find(bnames.begin(), bnames.end(), tr.bucket) == bnames.end()) {
                bnames.push_back(tr.bucket);
            }
        }
        grand_pass += mp;
        std::cout << "  " << std::left << std::setw(15) << m << ": "
                  << mp << "/" << mt << " (" << std::setprecision(1) << (mt ? 100.0 * mp / mt : 0.0) << "%)\n";
        for (const auto &bn : bnames) {
            int bp = 0, bt = 0;
            for (const auto &tr : trials) {
                if (tr.mode == m && tr.bucket == bn) { bt++; if (tr.pass) bp++; }
            }
            std::cout << "      - " << std::left << std::setw(24) << bn << ": " << bp << "/" << bt << "\n";
        }
    }
    std::cout << "  OVERALL        : " << grand_pass << "/" << trials.size()
              << " (" << std::setprecision(1) << (100.0 * grand_pass / std::max<std::size_t>(1, trials.size())) << "%)\n";

    // Write JSON
    std::ofstream ofs(out_path);
    ofs << "{\n";
    ofs << "  \"elapsed_s\": " << std::fixed << std::setprecision(2) << elapsed << ",\n";
    ofs << "  \"total_trials\": " << trials.size() << ",\n";
    ofs << "  \"passed_trials\": " << grand_pass << ",\n";
    ofs << "  \"trials\": [\n";
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto &tr = trials[i];
        ofs << "    {\"mode\": \"" << json_escape(tr.mode)
            << "\", \"tier\": \"" << json_escape(tr.tier)
            << "\", \"bucket\": \"" << json_escape(tr.bucket)
            << "\", \"scenario\": \"" << json_escape(tr.scenario)
            << "\", \"metric_label\": \"" << json_escape(tr.metric_label)
            << "\", \"metric_val\": \"" << json_escape(tr.metric_val)
            << "\", \"error_val\": " << std::fixed << std::setprecision(3) << tr.error_val
            << ", \"error_unit\": \"" << json_escape(tr.error_unit)
            << "\", \"status\": \"" << (tr.pass ? "PASS" : "FAIL")
            << "\", \"details\": {\"bucket\": \"" << json_escape(tr.bucket)
            << "\", \"note\": \"" << json_escape(tr.note) << "\"}}"
            << (i + 1 < trials.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return 0;
}
