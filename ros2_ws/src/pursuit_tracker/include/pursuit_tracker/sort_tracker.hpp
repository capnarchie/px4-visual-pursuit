#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <string>
#include <tuple>
#include <vector>

namespace pursuit_tracker {

struct Box2f {
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;

    float area() const
    {
        return std::max(0.0f, width) * std::max(0.0f, height);
    }
};

struct DetBox {
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float score = 0.0f;
    std::string class_id = "car";

    Box2f to_rect() const
    {
        return Box2f{cx - w * 0.5f, cy - h * 0.5f, w, h};
    }
};

struct TrackerConfig {
    float iou_threshold = 0.30f;
    float max_center_dist_ratio = 1.5f;
    int min_hits = 3;
    int max_age = 20;
    float process_noise = 1.0f;
    float measurement_noise = 10.0f;
    float min_motion_px_s = 15.0f;
    float min_lock_area = 1500.0f;
    bool require_motion_to_lock = false;
    float static_lock_min_area = 3500.0f;
    std::string target_class = "car";  // empty string matches any class
};

inline float compute_iou(const Box2f &a, const Box2f &b)
{
    const float ix1 = std::max(a.x, b.x);
    const float iy1 = std::max(a.y, b.y);
    const float ix2 = std::min(a.x + a.width, b.x + b.width);
    const float iy2 = std::min(a.y + a.height, b.y + b.height);
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    const float uni = a.area() + b.area() - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

class KalmanBoxTracker
{
public:
    using StateVec = Eigen::Matrix<float, 8, 1>;
    using MeasVec = Eigen::Matrix<float, 4, 1>;
    using StateMat = Eigen::Matrix<float, 8, 8>;
    using MeasMat = Eigen::Matrix<float, 4, 4>;
    using ObsMat = Eigen::Matrix<float, 4, 8>;

    int id;
    int hits = 1;
    int age = 1;
    int time_since_update = 0;
    bool confirmed = false;
    float last_score = 0.0f;
    float init_x = 0.0f;
    float init_y = 0.0f;
    std::string class_id;

    StateVec x;
    StateMat P;
    ObsMat H;

    KalmanBoxTracker(int track_id, const DetBox &det)
    : id(track_id), last_score(det.score), init_x(det.cx), init_y(det.cy), class_id(det.class_id)
    {
        x.setZero();
        x(0) = det.cx;
        x(1) = det.cy;
        x(2) = det.w;
        x(3) = det.h;

        P.setIdentity();
        P.block<4, 4>(0, 0) *= 10.0f;
        P.block<4, 4>(4, 4) *= 1000.0f;  // high initial velocity uncertainty

        H.setZero();
        H.block<4, 4>(0, 0).setIdentity();
    }

    void predict(float dt, float process_noise)
    {
        StateMat F = StateMat::Identity();
        F(0, 4) = dt;
        F(1, 5) = dt;
        F(2, 6) = dt;
        F(3, 7) = dt;

        StateMat Q = StateMat::Identity();
        Q.block<4, 4>(0, 0) *= process_noise * 0.5f;
        Q.block<4, 4>(4, 4) *= process_noise * 2.0f;

        // Damp velocity while coasting so predicted boxes don't drift off-screen
        if (time_since_update > 0) {
            x(4) *= 0.90f;
            x(5) *= 0.90f;
            x(6) *= 0.85f;
            x(7) *= 0.85f;
        }
        x = F * x;
        // Prevent negative box dimensions during coasting
        x(2) = std::max(4.0f, x(2));
        x(3) = std::max(4.0f, x(3));

        P = F * P * F.transpose() + Q;
        age++;
        time_since_update++;
    }

    void update(const DetBox &det, float meas_noise, int min_hits)
    {
        MeasVec z;
        z << det.cx, det.cy, det.w, det.h;

        MeasMat R = MeasMat::Identity() * meas_noise;
        const MeasVec y = z - H * x;
        const MeasMat S = H * P * H.transpose() + R;
        const Eigen::Matrix<float, 8, 4> K = P * H.transpose() * S.inverse();

        x = x + K * y;
        const StateMat I = StateMat::Identity();
        P = (I - K * H) * P;

        x(2) = std::max(4.0f, x(2));
        x(3) = std::max(4.0f, x(3));

        hits++;
        time_since_update = 0;
        last_score = det.score;
        class_id = det.class_id;
        if (hits >= min_hits) {
            confirmed = true;
        }
    }

    // Feed a lower-trust visual patch-tracker observation without resetting YOLO miss tracking
    void update_patch(const DetBox &det, float meas_noise)
    {
        MeasVec z;
        z << det.cx, det.cy, det.w, det.h;

        MeasMat R = MeasMat::Identity() * meas_noise;
        const MeasVec y = z - H * x;
        const MeasMat S = H * P * H.transpose() + R;
        const Eigen::Matrix<float, 8, 4> K = P * H.transpose() * S.inverse();

        x = x + K * y;
        const StateMat I = StateMat::Identity();
        P = (I - K * H) * P;

        x(2) = std::max(4.0f, x(2));
        x(3) = std::max(4.0f, x(3));
    }

    void apply_camera_motion(float a00, float a01, float tx, float a10, float a11, float ty)
    {
        const float raw_scale = std::hypot(a00, a10);
        const float scale = std::clamp(raw_scale, 0.85f, 1.15f);

        const float cx = x(0);
        const float cy = x(1);
        x(0) = a00 * cx + a01 * cy + tx;
        x(1) = a10 * cx + a11 * cy + ty;

        x(2) = std::max(4.0f, x(2) * scale);
        x(3) = std::max(4.0f, x(3) * scale);

        if (raw_scale > 1e-3f) {
            const float r00 = a00 / raw_scale;
            const float r01 = a01 / raw_scale;
            const float r10 = a10 / raw_scale;
            const float r11 = a11 / raw_scale;
            const float vx = x(4);
            const float vy = x(5);
            x(4) = r00 * vx + r01 * vy;
            x(5) = r10 * vx + r11 * vy;
        }
    }

    Box2f bbox() const
    {
        return Box2f{x(0) - x(2) * 0.5f, x(1) - x(3) * 0.5f, x(2), x(3)};
    }

    float speed_px_s() const
    {
        return std::hypot(x(4), x(5));
    }

    float displacement_px() const
    {
        return std::hypot(x(0) - init_x, x(1) - init_y);
    }
};

class SortTracker
{
public:
    const KalmanBoxTracker *step(
        const std::vector<DetBox> &dets,
        float dt,
        const TrackerConfig &cfg)
    {
        // 1. Predict all existing tracks forward
        for (auto &trk : tracks_) {
            trk.predict(dt, cfg.process_noise);
        }

        // 2. Greedy IoU + normalized center-distance association
        std::vector<std::tuple<float, size_t, size_t>> pairs;
        for (size_t t = 0; t < tracks_.size(); ++t) {
            const Box2f pred_box = tracks_[t].bbox();
            const float pred_cx = tracks_[t].x(0);
            const float pred_cy = tracks_[t].x(1);
            const float scale = std::max(1.0f, std::max(tracks_[t].x(2), tracks_[t].x(3)));
            for (size_t d = 0; d < dets.size(); ++d) {
                const float iou = compute_iou(pred_box, dets[d].to_rect());
                const float dist_ratio =
                    std::hypot(dets[d].cx - pred_cx, dets[d].cy - pred_cy) / scale;
                if (iou >= cfg.iou_threshold || dist_ratio <= cfg.max_center_dist_ratio) {
                    const float score = iou + (1.0f / (1.0f + dist_ratio));
                    pairs.emplace_back(score, t, d);
                }
            }
        }
        std::sort(pairs.begin(), pairs.end(),
                  [](const auto &a, const auto &b) {
                      return std::get<0>(a) > std::get<0>(b);
                  });

        std::vector<bool> trk_matched(tracks_.size(), false);
        std::vector<bool> det_matched(dets.size(), false);
        for (const auto &[score, t, d] : pairs) {
            (void)score;
            if (trk_matched[t] || det_matched[d]) {
                continue;
            }
            tracks_[t].update(dets[d], cfg.measurement_noise, cfg.min_hits);
            trk_matched[t] = true;
            det_matched[d] = true;
        }

        // 3. Spawn new tentative tracks for unmatched detections
        for (size_t d = 0; d < dets.size(); ++d) {
            if (!det_matched[d]) {
                tracks_.emplace_back(next_id_++, dets[d]);
            }
        }

        // 4. Prune dead tracks
        tracks_.erase(
            std::remove_if(tracks_.begin(), tracks_.end(),
                           [&cfg](const KalmanBoxTracker &trk) {
                               return trk.time_since_update > cfg.max_age;
                           }),
            tracks_.end());

        // 5. Primary target lock: only lock onto target_class; favor closer/moving tracks
        auto matches_target_class = [&cfg](const KalmanBoxTracker &trk) {
            return cfg.target_class.empty() || trk.class_id == cfg.target_class;
        };

        const KalmanBoxTracker *locked = find_track(locked_id_);
        if (locked != nullptr && !matches_target_class(*locked)) {
            locked_id_ = -1;
            locked = nullptr;
        }
        if (locked != nullptr) {
            const float locked_area = locked->x(2) * locked->x(3);
            const bool locked_weak =
                (locked->speed_px_s() < cfg.min_motion_px_s * 0.5f) ||
                (locked_area < cfg.min_lock_area);
            if (locked_weak) {
                float best_handoff = -1.0f;
                int handoff_id = -1;
                for (const auto &trk : tracks_) {
                    if (!trk.confirmed || trk.id == locked->id || !matches_target_class(trk)) {
                        continue;
                    }
                    const float spd = trk.speed_px_s();
                    const float area = trk.x(2) * trk.x(3);
                    const bool moving_handoff =
                        (spd >= cfg.min_motion_px_s * 1.5f) &&
                        (trk.hits >= cfg.min_hits + 2) &&
                        (area >= cfg.min_lock_area || locked_area < cfg.min_lock_area);
                    const bool larger_handoff =
                        (area >= cfg.min_lock_area) && (area > 2.5f * locked_area);
                    if (moving_handoff || larger_handoff) {
                        const float score = spd * std::sqrt(area) + (larger_handoff ? 0.1f * area : 0.0f);
                        if (score > best_handoff) {
                            best_handoff = score;
                            handoff_id = trk.id;
                        }
                    }
                }
                if (handoff_id >= 0) {
                    locked_id_ = handoff_id;
                    locked = find_track(locked_id_);
                }
            }
        }
        if (locked == nullptr) {
            locked_id_ = -1;
            auto pick_best = [&](bool require_min_area) {
                float best_metric = -1.0f;
                for (const auto &trk : tracks_) {
                    if (!trk.confirmed || !matches_target_class(trk)) {
                        continue;
                    }
                    const float area = trk.x(2) * trk.x(3);
                    if (require_min_area && area < cfg.min_lock_area) {
                        continue;
                    }
                    const float spd = trk.speed_px_s();
                    if (spd >= cfg.min_motion_px_s) {
                        const float metric = spd * std::sqrt(area);
                        if (metric > best_metric) {
                            best_metric = metric;
                            locked_id_ = trk.id;
                        }
                    }
                }
                if (locked_id_ < 0) {
                    float best_area = -1.0f;
                    for (const auto &trk : tracks_) {
                        if (!trk.confirmed || !matches_target_class(trk)) {
                            continue;
                        }
                        const float area = trk.x(2) * trk.x(3);
                        if (require_min_area && area < cfg.min_lock_area) {
                            continue;
                        }
                        if (cfg.require_motion_to_lock && area < cfg.static_lock_min_area) {
                            continue;
                        }
                        if (area > best_area) {
                            best_area = area;
                            locked_id_ = trk.id;
                        }
                    }
                }
            };
            pick_best(true);
            if (locked_id_ < 0 && cfg.min_lock_area <= 0.0f) {
                pick_best(false);
            }
            locked = find_track(locked_id_);
        }
        return locked;
    }

    const std::vector<KalmanBoxTracker> &tracks() const { return tracks_; }
    int locked_id() const { return locked_id_; }

    void apply_camera_motion(float a00, float a01, float tx, float a10, float a11, float ty)
    {
        for (auto &trk : tracks_) {
            trk.apply_camera_motion(a00, a01, tx, a10, a11, ty);
        }
    }

    bool update_track_by_id(int id, const DetBox &det, float meas_noise)
    {
        for (auto &trk : tracks_) {
            if (trk.id == id) {
                trk.update_patch(det, meas_noise);
                return true;
            }
        }
        return false;
    }

    const KalmanBoxTracker *find_track(int id) const
    {
        if (id < 0) {
            return nullptr;
        }
        for (const auto &trk : tracks_) {
            if (trk.id == id) {
                return &trk;
            }
        }
        return nullptr;
    }

private:
    int next_id_ = 1;
    int locked_id_ = -1;
    std::vector<KalmanBoxTracker> tracks_;
};

}  // namespace pursuit_tracker
