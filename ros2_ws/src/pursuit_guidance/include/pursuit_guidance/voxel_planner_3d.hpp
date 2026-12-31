#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <vector>

namespace pursuit_guidance {

// Analytical terrain elevation fallback (used when no real DEM file is loaded)
inline double valley_ground_z(double x, double y)
{
    const double d0 = std::hypot(x, y);
    const double takeoff_blend = std::clamp((d0 - 10.0) / 14.0, 0.0, 1.0);
    double roll = 0.0;
    if (x > 10.0 && x < 245.0) {
        const double w = std::sin(M_PI * (x - 10.0) / 235.0);
        roll = w * (1.05 + 0.65 * std::sin(x * 0.055) * std::cos(y * 0.08) + 0.35 * std::sin((x + y) * 0.04));
    }
    const double plat_w = std::clamp((x - 232.0) / 18.0, 0.0, 1.0);
    const double plat_fade = std::clamp((332.0 - x) / 20.0, 0.0, 1.0);
    const double plateau = 1.0 * plat_w * plat_fade;
    const double wy = std::max(0.0, std::abs(y) - 28.0);
    const double wall = std::min(9.5, 0.0085 * wy * wy);
    return takeoff_blend * (std::max(roll, plateau) + wall);
}

// Binary real-world DEM elevation grid (AWS Terrarium exported by tools/build_carpathian_world.py)
class DemGrid
{
public:
    bool load_binary(const std::string &path)
    {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) return false;
        int32_t nx = 0, ny = 0;
        double bounds[4] = {0.0, 0.0, 0.0, 0.0};
        ifs.read(reinterpret_cast<char *>(&nx), sizeof(int32_t));
        ifs.read(reinterpret_cast<char *>(&ny), sizeof(int32_t));
        ifs.read(reinterpret_cast<char *>(bounds), 4 * sizeof(double));
        if (nx < 2 || ny < 2 || !ifs) return false;
        std::vector<float> data(static_cast<std::size_t>(nx * ny));
        ifs.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
        if (!ifs) return false;
        nx_ = nx; ny_ = ny;
        x_min_ = bounds[0]; x_max_ = bounds[1];
        y_min_ = bounds[2]; y_max_ = bounds[3];
        data_.swap(data);
        loaded_ = true;
        return true;
    }

    void set_grid(int nx, int ny, double x_min, double x_max, double y_min, double y_max, std::vector<float> data)
    {
        nx_ = nx; ny_ = ny;
        x_min_ = x_min; x_max_ = x_max;
        y_min_ = y_min; y_max_ = y_max;
        data_.swap(data);
        loaded_ = (nx_ >= 2 && ny_ >= 2 && data_.size() == static_cast<std::size_t>(nx_ * ny_));
    }

    bool loaded() const { return loaded_; }

    double sample(double x, double y) const
    {
        if (!loaded_) return valley_ground_z(x, y);
        double fx = (x - x_min_) / (x_max_ - x_min_) * (nx_ - 1);
        double fy = (y - y_min_) / (y_max_ - y_min_) * (ny_ - 1);
        fx = std::clamp(fx, 0.0, static_cast<double>(nx_ - 1));
        fy = std::clamp(fy, 0.0, static_cast<double>(ny_ - 1));
        const int ix = std::min(nx_ - 2, static_cast<int>(fx));
        const int iy = std::min(ny_ - 2, static_cast<int>(fy));
        const double tx = fx - ix;
        const double ty = fy - iy;
        const double v00 = data_[iy * nx_ + ix];
        const double v10 = data_[iy * nx_ + ix + 1];
        const double v01 = data_[(iy + 1) * nx_ + ix];
        const double v11 = data_[(iy + 1) * nx_ + ix + 1];
        return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty;
    }

private:
    bool loaded_ = false;
    int nx_ = 0, ny_ = 0;
    double x_min_ = 0.0, x_max_ = 1.0, y_min_ = 0.0, y_max_ = 1.0;
    std::vector<float> data_;
};

inline Eigen::Matrix3d valley_R_cam_opt()
{
    Eigen::Matrix3d R;
    R <<  0.0,  0.0, 1.0,
         -1.0,  0.0, 0.0,
          0.0, -1.0, 0.0;
    return R;
}

class LocalVoxelMap3D
{
public:
    static constexpr int NX = 79;
    static constexpr int NY = 79;
    static constexpr int NZ = 32;
    static constexpr double RES = 0.9;  // 71.1m x 71.1m x 28.8m (+-35.5m radius)

    LocalVoxelMap3D() : grid_(NX * NY * NZ, 0.0f), tmp_(NX * NY * NZ, 0.0f) {}

    void reset(const Eigen::Vector3d &center_enu)
    {
        origin_x_ = center_enu.x() - (NX * 0.5) * RES;
        origin_y_ = center_enu.y() - (NY * 0.5) * RES;
        origin_z_ = dem_.sample(center_enu.x(), center_enu.y()) - 1.0;
        std::fill(grid_.begin(), grid_.end(), 0.0f);
        initialized_ = true;
    }

    // Lazily shift the rolling window when drone moves >= 1 voxel away from center
    void recenter(const Eigen::Vector3d &drone_enu)
    {
        if (!initialized_) {
            reset(drone_enu);
            return;
        }
        const double target_ox = drone_enu.x() - (NX * 0.5) * RES;
        const double target_oy = drone_enu.y() - (NY * 0.5) * RES;
        const double target_oz = dem_.sample(drone_enu.x(), drone_enu.y()) - 1.0;

        const int sx = static_cast<int>(std::round((target_ox - origin_x_) / RES));
        const int sy = static_cast<int>(std::round((target_oy - origin_y_) / RES));
        const int sz = static_cast<int>(std::round((target_oz - origin_z_) / RES));
        if (sx == 0 && sy == 0 && sz == 0) {
            return;
        }

        std::fill(tmp_.begin(), tmp_.end(), 0.0f);
        for (int z = 0; z < NZ; ++z) {
            const int nz = z - sz;
            if (nz < 0 || nz >= NZ) continue;
            for (int y = 0; y < NY; ++y) {
                const int ny = y - sy;
                if (ny < 0 || ny >= NY) continue;
                for (int x = 0; x < NX; ++x) {
                    const int nx = x - sx;
                    if (nx < 0 || nx >= NX) continue;
                    tmp_[idx(nx, ny, nz)] = grid_[idx(x, y, z)];
                }
            }
        }
        grid_.swap(tmp_);
        origin_x_ += sx * RES;
        origin_y_ += sy * RES;
        origin_z_ += sz * RES;
    }

    void decay(float factor = 0.94f)
    {
        for (float &v : grid_) {
            v *= factor;
            if (v < 0.05f) v = 0.0f;
        }
    }

    bool in_bounds(int ix, int iy, int iz) const
    {
        return ix >= 0 && ix < NX && iy >= 0 && iy < NY && iz >= 0 && iz < NZ;
    }

    bool world_to_idx(const Eigen::Vector3d &p, int &ix, int &iy, int &iz) const
    {
        ix = static_cast<int>(std::floor((p.x() - origin_x_) / RES));
        iy = static_cast<int>(std::floor((p.y() - origin_y_) / RES));
        iz = static_cast<int>(std::floor((p.z() - origin_z_) / RES));
        return in_bounds(ix, iy, iz);
    }

    Eigen::Vector3d idx_to_world(int ix, int iy, int iz) const
    {
        return Eigen::Vector3d(
            origin_x_ + (ix + 0.5) * RES,
            origin_y_ + (iy + 0.5) * RES,
            origin_z_ + (iz + 0.5) * RES);
    }

    void mark_occupied_world(const Eigen::Vector3d &p, float weight = 1.0f)
    {
        int ix, iy, iz;
        if (world_to_idx(p, ix, iy, iz)) {
            float &cell = grid_[idx(ix, iy, iz)];
            cell = std::min(3.0f, cell + weight);
        }
    }

    float get_voxel(int ix, int iy, int iz) const
    {
        if (!in_bounds(ix, iy, iz)) return 0.0f;
        return grid_[idx(ix, iy, iz)];
    }

    Eigen::Vector3d origin() const
    {
        return Eigen::Vector3d(origin_x_, origin_y_, origin_z_);
    }

    bool is_occupied(int ix, int iy, int iz, float thresh = 0.85f) const
    {
        if (!in_bounds(ix, iy, iz)) return false;
        return grid_[idx(ix, iy, iz)] >= thresh;
    }

    bool is_occupied_inflated(int ix, int iy, int iz, int inflate_xy = 2, int inflate_z = 1, float thresh = 0.85f) const
    {
        for (int dz = -inflate_z; dz <= inflate_z; ++dz) {
            for (int dy = -inflate_xy; dy <= inflate_xy; ++dy) {
                for (int dx = -inflate_xy; dx <= inflate_xy; ++dx) {
                    if (is_occupied(ix + dx, iy + dy, iz + dz, thresh)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    float max_col_occupancy(int ix, int iy) const
    {
        float m = 0.0f;
        for (int iz = 0; iz < NZ; ++iz) {
            if (grid_[idx(ix, iy, iz)] > m) m = grid_[idx(ix, iy, iz)];
        }
        return m;
    }

    int count_occupied(float thresh = 0.85f) const
    {
        int c = 0;
        for (float v : grid_) {
            if (v >= thresh) ++c;
        }
        return c;
    }

    // Fast O(NX*NY*NZ) separable 2D-XY Chebyshev distance transform folded over +-inflate_z.
    // Result: eff_dist[id] <= r  <==>  is_occupied_inflated(x, y, z, r, inflate_z) is true!
    // Enables O(1) hard & soft clearance checks inside 3D A* (60x faster than nested loops).
    void compute_effective_dist_grid(std::vector<uint8_t> &eff_dist, int inflate_z = 2, float thresh = 0.85f) const
    {
        constexpr int TOTAL = NX * NY * NZ;
        std::vector<uint8_t> xy_dist(TOTAL, 16);
        // Pass 0: seed occupied voxels
        for (int i = 0; i < TOTAL; ++i) {
            if (grid_[i] >= thresh) xy_dist[i] = 0;
        }
        // Pass 1: separable X forward/backward
        for (int z = 0; z < NZ; ++z) {
            const int zoff = z * NY * NX;
            for (int y = 0; y < NY; ++y) {
                const int row = zoff + y * NX;
                for (int x = 1; x < NX; ++x) {
                    const uint8_t c = static_cast<uint8_t>(xy_dist[row + x - 1] + 1);
                    if (c < xy_dist[row + x]) xy_dist[row + x] = c;
                }
                for (int x = NX - 2; x >= 0; --x) {
                    const uint8_t c = static_cast<uint8_t>(xy_dist[row + x + 1] + 1);
                    if (c < xy_dist[row + x]) xy_dist[row + x] = c;
                }
            }
        }
        // Pass 2: separable Y forward/backward (Chebyshev L-inf distance in XY)
        for (int z = 0; z < NZ; ++z) {
            const int zoff = z * NY * NX;
            for (int y = 1; y < NY; ++y) {
                const int cur_r = zoff + y * NX;
                const int prv_r = cur_r - NX;
                for (int x = 0; x < NX; ++x) {
                    const uint8_t c = static_cast<uint8_t>(xy_dist[prv_r + x] + 1);
                    if (c < xy_dist[cur_r + x]) xy_dist[cur_r + x] = c;
                }
            }
            for (int y = NY - 2; y >= 0; --y) {
                const int cur_r = zoff + y * NX;
                const int nxt_r = cur_r + NX;
                for (int x = 0; x < NX; ++x) {
                    const uint8_t c = static_cast<uint8_t>(xy_dist[nxt_r + x] + 1);
                    if (c < xy_dist[cur_r + x]) xy_dist[cur_r + x] = c;
                }
            }
        }
        // Pass 3: fold min across [z - inflate_z .. z + inflate_z]
        eff_dist.assign(TOTAL, 16);
        for (int z = 0; z < NZ; ++z) {
            const int z0 = std::max(0, z - inflate_z);
            const int z1 = std::min(NZ - 1, z + inflate_z);
            const int dst = z * NY * NX;
            for (int zz = z0; zz <= z1; ++zz) {
                const int src = zz * NY * NX;
                for (int i = 0; i < NX * NY; ++i) {
                    if (xy_dist[src + i] < eff_dist[dst + i]) {
                        eff_dist[dst + i] = xy_dist[src + i];
                    }
                }
            }
        }
    }

    // Reactive 3D safety-bubble repulsion vector pushing drone away from nearby occupied voxels
    Eigen::Vector3d compute_3d_repulsion(
        const Eigen::Vector3d &p,
        double radius_m = 3.2,
        double max_push = 3.5,
        float thresh = 0.85f) const
    {
        const int r_vox = static_cast<int>(std::ceil(radius_m / RES));
        int cx, cy, cz;
        if (!world_to_idx(p, cx, cy, cz)) {
            return Eigen::Vector3d::Zero();
        }
        Eigen::Vector3d push = Eigen::Vector3d::Zero();
        for (int dz = -r_vox; dz <= r_vox; ++dz) {
            for (int dy = -r_vox; dy <= r_vox; ++dy) {
                for (int dx = -r_vox; dx <= r_vox; ++dx) {
                    const int ix = cx + dx, iy = cy + dy, iz = cz + dz;
                    if (!is_occupied(ix, iy, iz, thresh)) continue;
                    const Eigen::Vector3d vpos = idx_to_world(ix, iy, iz);
                    const Eigen::Vector3d diff = p - vpos;
                    const double d = diff.norm();
                    if (d < 1e-3 || d >= radius_m) continue;
                    const double mag = (radius_m - d) / (radius_m * std::max(0.35, d));
                    push += diff.normalized() * mag;
                }
            }
        }
        const double pn = push.norm();
        if (pn > max_push) {
            push *= (max_push / pn);
        }
        return push;
    }

    // Subsample depth (32FC1 meters), unproject into ENU, mark occupied voxels above terrain.
    // Optionally returns above-ground 3D LiDAR points and the nearest forward-corridor pixel (u, v).
    double insert_depth_image(
        const cv::Mat &depth_32f,
        double fx,
        double fy,
        double cx,
        double cy,
        const Eigen::Vector3d &drone_pos_enu,
        const Eigen::Matrix3d &R_enu_flu,
        double max_range_m = 38.0,
        double min_range_m = 0.9,
        int stride = 4,
        bool ignore_ground = true,
        double ground_margin_m = 0.75,
        std::vector<Eigen::Vector3d> *out_pts = nullptr,
        int *out_min_u = nullptr,
        int *out_min_v = nullptr,
        double cam_pitch_rad = 0.0)
    {
        recenter(drone_pos_enu);
        decay(0.985f);  // persistent rolling window (~8-10s memory for peripheral trees)
        if (out_min_u) *out_min_u = -1;
        if (out_min_v) *out_min_v = -1;
        if (depth_32f.empty() || depth_32f.type() != CV_32FC1) {
            return max_range_m;
        }

        const Eigen::Matrix3d R_flu_cam = Eigen::AngleAxisd(cam_pitch_rad, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d cam_pos = drone_pos_enu + R_enu_flu * Eigen::Vector3d(0.14, 0.0, 0.20);
        const Eigen::Matrix3d R_enu_opt = R_enu_flu * R_flu_cam * valley_R_cam_opt();

        double min_d = max_range_m;
        int pt_step = 0;
        for (int v = 0; v < depth_32f.rows; v += stride) {
            const float *row = depth_32f.ptr<float>(v);
            for (int u = 0; u < depth_32f.cols; u += stride) {
                const float d = row[u];
                if (!std::isfinite(d) || d < min_range_m || d > max_range_m) {
                    continue;
                }

                const Eigen::Vector3d p_opt(
                    (u - cx) * d / fx,
                    (v - cy) * d / fy,
                    d);
                const Eigen::Vector3d p_enu = cam_pos + R_enu_opt * p_opt;

                if (ignore_ground) {
                    const double zg = dem_.sample(p_enu.x(), p_enu.y());
                    if (p_enu.z() < zg + ground_margin_m) {
                        continue;
                    }
                }
                const bool in_fwd_cone =
                    (std::abs(u - cx) <= depth_32f.cols * 0.34) &&
                    (p_enu.z() >= drone_pos_enu.z() - 2.2) &&
                    (p_enu.z() <= drone_pos_enu.z() + 2.8);
                if (in_fwd_cone && d < min_d) {
                    min_d = d;  // nearest obstacle in forward flight corridor
                    if (out_min_u) *out_min_u = u;
                    if (out_min_v) *out_min_v = v;
                }
                mark_occupied_world(p_enu, 0.90f);
                if (out_pts != nullptr && ((pt_step++ % 3) == 0)) {
                    out_pts->push_back(p_enu);
                }
            }
        }
        return min_d;
    }

    double ground_z(double x, double y) const { return dem_.sample(x, y); }
    DemGrid &dem() { return dem_; }
    const DemGrid &dem() const { return dem_; }

    double origin_x() const { return origin_x_; }
    double origin_y() const { return origin_y_; }
    double origin_z() const { return origin_z_; }

private:
    static inline int idx(int x, int y, int z) { return (z * NY + y) * NX + x; }
    bool initialized_ = false;
    double origin_x_ = 0.0, origin_y_ = 0.0, origin_z_ = 0.0;
    std::vector<float> grid_;
    std::vector<float> tmp_;
    DemGrid dem_;
};

// Calibrate MiDaS relative inverse depth (higher = closer) to metric depth (m)
// using expected flat-ground depth on lower image rows + robust median scale EMA.
inline cv::Mat align_mono_depth_to_metric(
    const cv::Mat &inv_depth_32f,
    double drone_alt_m,
    double pitch_rad,
    double fy,
    double cy,
    double &ema_scale,
    double min_depth_m = 0.8,
    double max_depth_m = 30.0)
{
    cv::Mat out(inv_depth_32f.size(), CV_32FC1, cv::Scalar(static_cast<float>(max_depth_m)));
    if (inv_depth_32f.empty() || drone_alt_m < 0.8 || fy <= 1.0) {
        return out;
    }

    std::vector<double> ratios;
    const int y0 = static_cast<int>(inv_depth_32f.rows * 0.68);
    const int y1 = static_cast<int>(inv_depth_32f.rows * 0.90);
    ratios.reserve(1200);

    for (int y = y0; y < y1; y += 2) {
        const double ray_angle_down = std::atan2(static_cast<double>(y) - cy, fy) - pitch_rad;
        if (ray_angle_down < 0.10) continue;
        const double z_expected = drone_alt_m / std::sin(ray_angle_down);
        if (z_expected < 1.5 || z_expected > 28.0) continue;

        const float *row = inv_depth_32f.ptr<float>(y);
        for (int x = 0; x < inv_depth_32f.cols; x += 4) {
            const float r = row[x];
            if (std::isfinite(r) && r > 1e-3f) {
                ratios.push_back(static_cast<double>(r) * z_expected);
            }
        }
    }

    if (ratios.size() >= 16) {
        std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
        const double med_scale = std::clamp(ratios[ratios.size() / 2], 0.5, 5000.0);
        if (ema_scale <= 0.0) {
            ema_scale = med_scale;
        } else {
            ema_scale = 0.80 * ema_scale + 0.20 * med_scale;
        }
    }
    const double scale = (ema_scale > 0.0) ? ema_scale : 120.0;

    for (int y = 0; y < inv_depth_32f.rows; ++y) {
        const float *in_r = inv_depth_32f.ptr<float>(y);
        float *out_r = out.ptr<float>(y);
        for (int x = 0; x < inv_depth_32f.cols; ++x) {
            const float val = in_r[x];
            if (!std::isfinite(val) || val <= 1e-3f) {
                out_r[x] = static_cast<float>(max_depth_m);
            } else {
                const double z = scale / static_cast<double>(val);
                out_r[x] = static_cast<float>(std::clamp(z, min_depth_m, max_depth_m));
            }
        }
    }
    return out;
}

inline std::vector<Eigen::Vector3d> smooth_path_3d(const std::vector<Eigen::Vector3d> &raw)
{
    if (raw.size() <= 2) return raw;
    std::vector<Eigen::Vector3d> out = raw;
    for (int iter = 0; iter < 2; ++iter) {
        std::vector<Eigen::Vector3d> tmp = out;
        for (std::size_t i = 1; i + 1 < out.size(); ++i) {
            tmp[i] = 0.25 * out[i - 1] + 0.50 * out[i] + 0.25 * out[i + 1];
        }
        out.swap(tmp);
    }
    return out;
}

// Collision-checked 3D smoothing using precomputed O(1) distance field (point + half-edge checks).
inline std::vector<Eigen::Vector3d> smooth_path_3d_safe(
    const std::vector<Eigen::Vector3d> &raw,
    const LocalVoxelMap3D &map,
    const std::vector<uint8_t> &eff_dist,
    int inflate_xy,
    double min_alt_agl = 2.6)
{
    if (raw.size() <= 2) return raw;
    constexpr int NX = LocalVoxelMap3D::NX;
    constexpr int NY = LocalVoxelMap3D::NY;
    auto is_pt_safe = [&](const Eigen::Vector3d &pt) {
        int ix, iy, iz;
        return map.world_to_idx(pt, ix, iy, iz) &&
               eff_dist[(iz * NY + iy) * NX + ix] > inflate_xy &&
               (pt.z() - map.ground_z(pt.x(), pt.y())) >= min_alt_agl;
    };
    std::vector<Eigen::Vector3d> out = raw;
    for (int iter = 0; iter < 4; ++iter) {
        std::vector<Eigen::Vector3d> tmp = out;
        for (std::size_t i = 1; i + 1 < out.size(); ++i) {
            const Eigen::Vector3d cand = 0.25 * out[i - 1] + 0.50 * out[i] + 0.25 * out[i + 1];
            const Eigen::Vector3d mid_prev = 0.5 * (out[i - 1] + cand);
            const Eigen::Vector3d mid_next = 0.5 * (cand + out[i + 1]);
            if (is_pt_safe(cand) && is_pt_safe(mid_prev) && is_pt_safe(mid_next)) {
                tmp[i] = cand;
            }
        }
        out.swap(tmp);
    }
    return out;
}

// Collision-safe centripetal Catmull-Rom 3D spline resampling (alpha = 0.5)
// Produces smooth, uniformly spaced C1 trajectories without corner overshoot.
inline std::vector<Eigen::Vector3d> resample_catmull_rom_3d_safe(
    const std::vector<Eigen::Vector3d> &raw,
    const LocalVoxelMap3D &map,
    const std::vector<uint8_t> &eff_dist,
    int inflate_xy,
    double min_alt_agl = 2.6,
    double step_m = 1.2)
{
    if (raw.size() <= 2) return raw;
    constexpr int NX = LocalVoxelMap3D::NX;
    constexpr int NY = LocalVoxelMap3D::NY;
    auto is_pt_safe = [&](const Eigen::Vector3d &pt) {
        int ix, iy, iz;
        return map.world_to_idx(pt, ix, iy, iz) &&
               eff_dist[(iz * NY + iy) * NX + ix] > inflate_xy &&
               (pt.z() - map.ground_z(pt.x(), pt.y())) >= min_alt_agl;
    };

    // Downsample dense voxel vertices to control points spaced >= 2.2m apart
    std::vector<Eigen::Vector3d> ctrl;
    ctrl.reserve(raw.size());
    ctrl.push_back(raw.front());
    for (std::size_t i = 1; i + 1 < raw.size(); ++i) {
        if ((raw[i] - ctrl.back()).norm() >= 2.2) {
            ctrl.push_back(raw[i]);
        }
    }
    ctrl.push_back(raw.back());
    if (ctrl.size() <= 2) return raw;

    std::vector<Eigen::Vector3d> out;
    out.reserve(ctrl.size() * 3);
    auto tj = [](double ti, const Eigen::Vector3d &pi, const Eigen::Vector3d &pj) {
        const double d = (pj - pi).norm();
        return ti + std::pow(std::max(1e-4, d), 0.5);
    };

    for (std::size_t i = 0; i + 1 < ctrl.size(); ++i) {
        const Eigen::Vector3d p1 = ctrl[i];
        const Eigen::Vector3d p2 = ctrl[i + 1];
        const Eigen::Vector3d p0 = (i == 0) ? (2.0 * p1 - p2) : ctrl[i - 1];
        const Eigen::Vector3d p3 = (i + 2 >= ctrl.size()) ? (2.0 * p2 - p1) : ctrl[i + 2];

        const double t0 = 0.0;
        const double t1 = tj(t0, p0, p1);
        const double t2 = tj(t1, p1, p2);
        const double t3 = tj(t2, p2, p3);
        const double seg_len = (p2 - p1).norm();
        const int n_steps = std::max(1, static_cast<int>(std::ceil(seg_len / std::max(0.4, step_m))));

        for (int s = 0; s < n_steps; ++s) {
            const double u = static_cast<double>(s) / static_cast<double>(n_steps);
            const double t = t1 + u * (t2 - t1);
            const Eigen::Vector3d A1 = ((t1 - t) / (t1 - t0)) * p0 + ((t - t0) / (t1 - t0)) * p1;
            const Eigen::Vector3d A2 = ((t2 - t) / (t2 - t1)) * p1 + ((t - t1) / (t2 - t1)) * p2;
            const Eigen::Vector3d A3 = ((t3 - t) / (t3 - t2)) * p2 + ((t - t2) / (t3 - t2)) * p3;
            const Eigen::Vector3d B1 = ((t2 - t) / (t2 - t0)) * A1 + ((t - t0) / (t2 - t0)) * A2;
            const Eigen::Vector3d B2 = ((t3 - t) / (t3 - t1)) * A2 + ((t - t1) / (t3 - t1)) * A3;
            const Eigen::Vector3d C  = ((t2 - t) / (t2 - t1)) * B1 + ((t - t1) / (t2 - t1)) * B2;
            if (is_pt_safe(C)) {
                out.push_back(C);
            } else {
                out.push_back((1.0 - u) * p1 + u * p2);
            }
        }
    }
    out.push_back(ctrl.back());
    return out;
}
// Implements Battlefield NOE + Canopy Pop-Over doctrine.
inline std::vector<Eigen::Vector3d> plan_3d_astar(
    const LocalVoxelMap3D &map,
    const Eigen::Vector3d &start_enu,
    const Eigen::Vector3d &goal_enu,
    double min_alt_agl = 2.6,
    double max_alt_agl = 28.0,
    int inflate_xy = 2,
    int inflate_z = 1,
    double noe_alt_agl = 5.8)
{
    constexpr int NX = LocalVoxelMap3D::NX;
    constexpr int NY = LocalVoxelMap3D::NY;
    constexpr int NZ = LocalVoxelMap3D::NZ;
    constexpr int TOTAL = NX * NY * NZ;
    auto flat = [](int x, int y, int z) { return (z * NY + y) * NX + x; };

    // Precompute separable O(NX*NY*NZ) distance field (< 0.5 ms) for O(1) checks
    std::vector<uint8_t> eff_dist;
    map.compute_effective_dist_grid(eff_dist, inflate_z, 0.85f);

    // Clamp subgoal horizontally to <= 28m and pull Z cleanly toward NOE so canopies descend smoothly back down
    Eigen::Vector2d dxy(goal_enu.x() - start_enu.x(), goal_enu.y() - start_enu.y());
    const double dxy_n = dxy.norm();
    Eigen::Vector3d local_goal = goal_enu;
    if (dxy_n > 28.0) {
        const Eigen::Vector2d lxy = start_enu.head<2>() + dxy * (28.0 / dxy_n);
        const double g_noe = map.ground_z(lxy.x(), lxy.y()) + noe_alt_agl;
        const double lz = std::clamp(g_noe, start_enu.z() - 10.0, start_enu.z() + 10.0);
        local_goal = Eigen::Vector3d(lxy.x(), lxy.y(), lz);
    }

    int sx, sy, sz, gx, gy, gz;
    map.world_to_idx(start_enu, sx, sy, sz);
    map.world_to_idx(local_goal, gx, gy, gz);
    sx = std::clamp(sx, 1, NX - 2);
    sy = std::clamp(sy, 1, NY - 2);
    sz = std::clamp(sz, 1, NZ - 2);
    gx = std::clamp(gx, 1, NX - 2);
    gy = std::clamp(gy, 1, NY - 2);
    gz = std::clamp(gz, 1, NZ - 2);

    // True 3D goal nudging using O(1) eff_dist lookups
    if (eff_dist[flat(gx, gy, gz)] <= inflate_xy) {
        bool found = false;
        for (int r = 1; r <= 12 && !found; ++r) {
            const int uz = std::min(NZ - 2, gz + r);
            const Eigen::Vector3d uw = map.idx_to_world(gx, gy, uz);
            const double uagl = uw.z() - map.ground_z(uw.x(), uw.y());
            if (uagl <= max_alt_agl && eff_dist[flat(gx, gy, uz)] > inflate_xy) {
                gz = uz; found = true; break;
            }
            for (int dz = 0; dz >= -1 && !found; --dz) {
                const int nz = std::clamp(gz + dz * r, 1, NZ - 2);
                for (int dy = -r; dy <= r && !found; ++dy) {
                    for (int dx = -r; dx <= r && !found; ++dx) {
                        const int nx = std::clamp(gx + dx, 1, NX - 2);
                        const int ny = std::clamp(gy + dy, 1, NY - 2);
                        const Eigen::Vector3d nw = map.idx_to_world(nx, ny, nz);
                        const double nagl = nw.z() - map.ground_z(nw.x(), nw.y());
                        if (nagl >= min_alt_agl && nagl <= max_alt_agl &&
                            eff_dist[flat(nx, ny, nz)] > inflate_xy) {
                            gx = nx; gy = ny; gz = nz; found = true;
                        }
                    }
                }
            }
        }
    }

    auto heur = [gx, gy, gz](int x, int y, int z) {
        return std::sqrt(static_cast<double>((x - gx) * (x - gx) + (y - gy) * (y - gy) + (z - gz) * (z - gz)));
    };

    const int s_id = flat(sx, sy, sz);
    const int g_id = flat(gx, gy, gz);
    if (s_id == g_id) {
        return {start_enu, local_goal};
    }

    std::vector<double> g_score(TOTAL, std::numeric_limits<double>::infinity());
    std::vector<int> parent(TOTAL, -1);
    std::vector<uint8_t> closed(TOTAL, 0);

    using PQNode = std::pair<double, int>;
    std::priority_queue<PQNode, std::vector<PQNode>, std::greater<PQNode>> pq;
    g_score[s_id] = 0.0;
    pq.emplace(1.25 * heur(sx, sy, sz), s_id);

    int best_id = s_id;
    double best_h = heur(sx, sy, sz);
    int expansions = 0;
    constexpr int MAX_EXPANSIONS = 14000;

    while (!pq.empty() && expansions < MAX_EXPANSIONS) {
        const auto [f, cur] = pq.top();
        pq.pop();
        if (closed[cur]) continue;
        closed[cur] = 1;
        expansions++;

        const int cz = cur / (NX * NY);
        const int rem = cur % (NX * NY);
        const int cy = rem / NX;
        const int cx = rem % NX;

        const double ch = heur(cx, cy, cz);
        if (ch < best_h) {
            best_h = ch;
            best_id = cur;
        }
        if (cur == g_id) {
            best_id = g_id;
            break;
        }

        for (int dz = -1; dz <= 1; ++dz) {
            const int nz = cz + dz;
            if (nz < 0 || nz >= NZ) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = cy + dy;
                if (ny < 0 || ny >= NY) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    const int nx = cx + dx;
                    if (nx < 0 || nx >= NX) continue;

                    const int n_id = flat(nx, ny, nz);
                    if (closed[n_id]) continue;

                    const Eigen::Vector3d nw = map.idx_to_world(nx, ny, nz);
                    const double zg = map.ground_z(nw.x(), nw.y());
                    const double agl = nw.z() - zg;
                    // Never deadlock at floor/ceiling boundaries: allow stepping back inside
                    if (agl < min_alt_agl && dz <= 0) continue;
                    if (agl > max_alt_agl && dz >= 0) continue;

                    const uint8_t d_obs = eff_dist[n_id];
                    const int d_start = std::max({std::abs(nx - sx), std::abs(ny - sy), std::abs(nz - sz)});
                    double clr_pen = 0.0;
                    if (d_start <= inflate_xy) {
                        if (map.is_occupied(nx, ny, nz)) continue;
                        if (d_obs <= inflate_xy) clr_pen = 1.5;
                    } else if (d_obs <= inflate_xy) {
                        continue;
                    }

                    // Layered O(1) soft clearance buffer
                    if (d_obs == inflate_xy + 1) clr_pen += 2.2;
                    else if (d_obs == inflate_xy + 2) clr_pen += 0.8;

                    const double step_cost = std::sqrt(static_cast<double>(dx * dx + dy * dy + dz * dz));
                    // Penalize ONLY pure vertical elevator steps so A* prefers smooth diagonal ramps
                    const double climb_pen = (dz != 0 && dx == 0 && dy == 0) ? 0.35 : 0.0;
                    // Gentle NOE altitude attraction so drone returns smoothly to NOE after canopies
                    const double alt_pen = 0.018 * std::abs(agl - noe_alt_agl);

                    const double ng = g_score[cur] + step_cost + climb_pen + alt_pen + clr_pen;
                    if (ng < g_score[n_id]) {
                        g_score[n_id] = ng;
                        parent[n_id] = cur;
                        pq.emplace(ng + 1.25 * heur(nx, ny, nz), n_id);
                    }
                }
            }
        }
    }

    std::vector<Eigen::Vector3d> path;
    int cur = best_id;
    while (cur != -1) {
        const int cz = cur / (NX * NY);
        const int rem = cur % (NX * NY);
        const int cy = rem / NX;
        const int cx = rem % NX;
        path.push_back(map.idx_to_world(cx, cy, cz));
        cur = parent[cur];
    }
    std::reverse(path.begin(), path.end());
    if (path.size() < 2) {
        const double s_agl = start_enu.z() - map.ground_z(start_enu.x(), start_enu.y());
        if (s_agl > max_alt_agl - 2.0) {
            return {start_enu, start_enu + Eigen::Vector3d(0.0, 0.0, -3.5)};
        }
        return {start_enu, start_enu + Eigen::Vector3d(0.0, 0.0, 6.0)};
    }
    const auto smoothed = smooth_path_3d_safe(path, map, eff_dist, inflate_xy, min_alt_agl);
    return resample_catmull_rom_3d_safe(smoothed, map, eff_dist, inflate_xy, min_alt_agl, 1.2);
}

}  // namespace pursuit_guidance
