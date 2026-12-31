#pragma once

#include <algorithm>
#include <cmath>

namespace pursuit_vps {

enum class NavSource {
    GNSS,
    VISUAL_VPS
};

inline const char *nav_source_name(NavSource s)
{
    switch (s) {
        case NavSource::GNSS:       return "GNSS";
        case NavSource::VISUAL_VPS: return "VISUAL_VPS";
    }
    return "UNKNOWN";
}

struct IntegrityStatus {
    double innovation_m = 0.0;
    double cusum_stat = 0.0;
    bool spoof_detected = false;
    bool comms_cut = false;
    bool jump_detected = false;
    NavSource active_source = NavSource::GNSS;
    double time_to_detect_s = -1.0;
};

class GnssIntegrityMonitor
{
public:
    GnssIntegrityMonitor(
        double drift_k = 2.5,
        double cusum_thresh = 14.0,
        double jump_thresh_m = 22.0,
        double comms_timeout_s = 1.5)
        : drift_k_(drift_k),
          cusum_thresh_(cusum_thresh),
          jump_thresh_m_(jump_thresh_m),
          comms_timeout_s_(comms_timeout_s)
    {
    }

    void reset()
    {
        cusum_ = 0.0;
        spoof_detected_ = false;
        time_to_detect_s_ = -1.0;
        last_t_ = -1.0;
    }

    void set_params(double drift_k, double cusum_thresh, double jump_thresh_m, double comms_timeout_s)
    {
        drift_k_ = drift_k;
        cusum_thresh_ = cusum_thresh;
        jump_thresh_m_ = jump_thresh_m;
        comms_timeout_s_ = comms_timeout_s;
    }

    IntegrityStatus update(
        double t_s,
        double gnss_x,
        double gnss_y,
        double vis_x,
        double vis_y,
        bool gnss_valid,
        bool vis_valid,
        double last_comms_age_s)
    {
        IntegrityStatus st;
        st.comms_cut = (last_comms_age_s >= comms_timeout_s_);

        double dt = 0.05;
        if (last_t_ >= 0.0) {
            dt = std::clamp(t_s - last_t_, 0.0, 0.5);
        }
        last_t_ = t_s;

        if (gnss_valid && vis_valid) {
            st.innovation_m = std::hypot(gnss_x - vis_x, gnss_y - vis_y);
            st.jump_detected = (st.innovation_m > jump_thresh_m_);

            cusum_ = std::max(0.0, cusum_ + (st.innovation_m - drift_k_) * dt);
            if (!spoof_detected_ && (st.jump_detected || cusum_ >= cusum_thresh_)) {
                spoof_detected_ = true;
                time_to_detect_s_ = t_s;
            }
        }

        st.cusum_stat = cusum_;
        st.spoof_detected = spoof_detected_;
        st.time_to_detect_s = time_to_detect_s_;

        // Failover latch: once spoofed or GNSS lost, stay autonomously on VISUAL_VPS
        if ((spoof_detected_ || !gnss_valid) && vis_valid) {
            st.active_source = NavSource::VISUAL_VPS;
        } else if (gnss_valid && !spoof_detected_) {
            st.active_source = NavSource::GNSS;
        } else {
            st.active_source = NavSource::VISUAL_VPS;
        }
        return st;
    }

    bool spoof_detected() const { return spoof_detected_; }
    double cusum_stat() const { return cusum_; }

private:
    double drift_k_;
    double cusum_thresh_;
    double jump_thresh_m_;
    double comms_timeout_s_;
    double cusum_ = 0.0;
    bool spoof_detected_ = false;
    double time_to_detect_s_ = -1.0;
    double last_t_ = -1.0;
};

}  // namespace pursuit_vps
