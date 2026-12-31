#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace pursuit_guidance {

struct ThreatTrack {
    int id = -1;
    Eigen::Vector3d pos_enu = Eigen::Vector3d::Zero();
    Eigen::Vector3d vel_enu = Eigen::Vector3d::Zero();
    bool alive = true;
};

struct InterceptorState {
    int id = -1;
    Eigen::Vector3d pos_enu = Eigen::Vector3d::Zero();
    bool active = true;
    int assigned_threat_id = -1;
};

inline double estimate_tti_s(
    const InterceptorState &uav,
    const ThreatTrack &threat,
    double intercept_speed = 18.0,
    double switch_hysteresis_s = 0.6)
{
    const double speed = std::max(1.0, intercept_speed);
    const double dist = (threat.pos_enu - uav.pos_enu).norm();
    double tti = dist / speed;
    if (uav.assigned_threat_id == threat.id) {
        tti -= switch_hysteresis_s;
    }
    return tti;
}

// Exact minimum-total-TTI 1-to-1 assignment (optimal Hungarian solution for small N <= 6).
inline std::vector<int> assign_interceptors_min_tti(
    const std::vector<InterceptorState> &uavs,
    const std::vector<ThreatTrack> &threats,
    double intercept_speed = 18.0,
    double switch_hysteresis_s = 0.6)
{
    const std::size_t n_uav = uavs.size();
    std::vector<int> result(n_uav, -1);

    std::vector<std::size_t> active_uavs;
    for (std::size_t i = 0; i < n_uav; ++i) {
        if (uavs[i].active) {
            active_uavs.push_back(i);
        }
    }
    std::vector<std::size_t> alive_threats;
    for (std::size_t j = 0; j < threats.size(); ++j) {
        if (threats[j].alive) {
            alive_threats.push_back(j);
        }
    }
    if (active_uavs.empty() || alive_threats.empty()) {
        return result;
    }

    const std::size_t k = std::min(active_uavs.size(), alive_threats.size());
    std::vector<std::size_t> best_assign;
    double best_cost = std::numeric_limits<double>::infinity();

    // Enumerate permutations of alive_threats assigned to active_uavs
    std::vector<std::size_t> perm(alive_threats.size());
    std::iota(perm.begin(), perm.end(), 0);

    if (active_uavs.size() <= alive_threats.size()) {
        do {
            double cost = 0.0;
            for (std::size_t i = 0; i < k; ++i) {
                const auto &uav = uavs[active_uavs[i]];
                const auto &thr = threats[alive_threats[perm[i]]];
                cost += estimate_tti_s(uav, thr, intercept_speed, switch_hysteresis_s);
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_assign.assign(perm.begin(), perm.begin() + static_cast<long>(k));
            }
        } while (std::next_permutation(perm.begin(), perm.end()));

        for (std::size_t i = 0; i < k; ++i) {
            result[active_uavs[i]] = threats[alive_threats[best_assign[i]]].id;
        }
    } else {
        // More active UAVs than alive threats: assign distinct threats first,
        // then let remaining active UAVs pick their lowest-TTI alive threat.
        std::vector<std::size_t> uav_perm(active_uavs.size());
        std::iota(uav_perm.begin(), uav_perm.end(), 0);
        do {
            double cost = 0.0;
            for (std::size_t j = 0; j < k; ++j) {
                const auto &uav = uavs[active_uavs[uav_perm[j]]];
                const auto &thr = threats[alive_threats[j]];
                cost += estimate_tti_s(uav, thr, intercept_speed, switch_hysteresis_s);
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_assign.assign(uav_perm.begin(), uav_perm.begin() + static_cast<long>(k));
            }
        } while (std::next_permutation(uav_perm.begin(), uav_perm.end()));

        for (std::size_t j = 0; j < k; ++j) {
            result[active_uavs[best_assign[j]]] = threats[alive_threats[j]].id;
        }
        for (std::size_t idx : active_uavs) {
            if (result[idx] == -1) {
                double min_t = std::numeric_limits<double>::infinity();
                for (std::size_t ti : alive_threats) {
                    const double t = estimate_tti_s(uavs[idx], threats[ti], intercept_speed, switch_hysteresis_s);
                    if (t < min_t) {
                        min_t = t;
                        result[idx] = threats[ti].id;
                    }
                }
            }
        }
    }

    return result;
}

inline Eigen::Vector3d compute_separation_velocity(
    const Eigen::Vector3d &p_self,
    const Eigen::Vector3d &p_peer,
    double min_sep_m = 5.0,
    double max_repel_vel = 4.0)
{
    const Eigen::Vector3d diff = p_self - p_peer;
    const double dist = diff.norm();
    if (dist >= min_sep_m || min_sep_m <= 1e-6) {
        return Eigen::Vector3d::Zero();
    }
    const Eigen::Vector3d dir = (dist < 1e-3) ? Eigen::Vector3d(0.0, 0.0, 1.0) : (diff / dist);
    const double mag = ((min_sep_m - dist) / min_sep_m) * max_repel_vel;
    return dir * mag;
}

}  // namespace pursuit_guidance
