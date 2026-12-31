(() => {
  "use strict";

  const state = {
    feed: "auto",
    hud: true,
    follow: true,
    zoom: 4.0,       // pixels per meter
    panX: 0,
    panY: 0,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
    telemetry: null,
    qualData: null,
  };

  const $ = (id) => document.getElementById(id);

  // --- Tabs ---
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      $("tab-" + target).classList.add("active");
      if (target === "qual") fetchQualification();
      if (target === "live") resizeRadar();
    });
  });

  // --- Feed & HUD toggles ---
  function updateVideoSrc() {
    const hudVal = state.hud ? "1" : "0";
    $("live-video").src = `/video/${state.feed}?hud=${hudVal}&t=${Date.now()}`;
  }

  document.querySelectorAll(".feed-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".feed-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.feed = btn.dataset.feed;
      updateVideoSrc();
    });
  });

  $("btn-hud").addEventListener("click", () => {
    state.hud = !state.hud;
    $("btn-hud").textContent = `CLEAN HUD: ${state.hud ? "ON" : "OFF"}`;
    $("btn-hud").classList.toggle("btn-active", state.hud);
    updateVideoSrc();
  });

  // --- Mission launcher ---
  $("btn-launch").addEventListener("click", async () => {
    const mode = $("mission-select").value;
    await fetch("/api/mission/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    });
  });

  $("btn-stop").addEventListener("click", async () => {
    await fetch("/api/mission/stop", { method: "POST" });
  });

  // --- Interactive Tactical Radar ---
  const radar = $("radar-canvas");
  const rctx = radar.getContext("2d");

  function resizeRadar() {
    const rect = radar.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    if (rect.width > 0 && rect.height > 0) {
      radar.width = Math.round(rect.width * dpr);
      radar.height = Math.round(rect.height * dpr);
      rctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }
  window.addEventListener("resize", () => {
    resizeRadar();
    if (state.qualData) drawQualChart(state.qualData);
  });
  resizeRadar();

  $("btn-follow").addEventListener("click", () => {
    state.follow = !state.follow;
    $("btn-follow").classList.toggle("btn-active", state.follow);
  });
  $("btn-reset-view").addEventListener("click", () => {
    state.follow = true;
    state.zoom = 4.0;
    state.panX = 0;
    state.panY = 0;
    $("btn-follow").classList.add("btn-active");
  });

  radar.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    state.zoom = Math.max(0.8, Math.min(25.0, state.zoom * factor));
  }, { passive: false });

  radar.addEventListener("mousedown", (e) => {
    state.dragging = true;
    state.follow = false;
    $("btn-follow").classList.remove("btn-active");
    state.dragStartX = e.clientX - state.panX;
    state.dragStartY = e.clientY - state.panY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!state.dragging) return;
    state.panX = e.clientX - state.dragStartX;
    state.panY = e.clientY - state.dragStartY;
  });
  window.addEventListener("mouseup", () => { state.dragging = false; });

  function drawTrail(pts, toScreen, color, width = 1.5, dash = []) {
    if (!pts || pts.length < 2) return;
    rctx.save();
    rctx.strokeStyle = color;
    rctx.lineWidth = width;
    rctx.setLineDash(dash);
    rctx.beginPath();
    pts.forEach((p, i) => {
      const [sx, sy] = toScreen(p[0], p[1]);
      if (i === 0) rctx.moveTo(sx, sy);
      else rctx.lineTo(sx, sy);
    });
    rctx.stroke();
    rctx.restore();
  }

  function drawRadar(tel) {
    const rect = radar.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height;
    if (w <= 0 || h <= 0) return;

    rctx.clearRect(0, 0, w, h);
    rctx.fillStyle = "#070b11";
    rctx.fillRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h / 2;
    let refX = 0, refY = 0;
    if (state.follow && tel && tel.own && tel.own.pos) {
      refX = tel.own.pos[0];
      refY = tel.own.pos[1];
    }
    const z = state.zoom;
    const toScreen = (x, y) => [
      cx + (x - refX) * z + (state.follow ? 0 : state.panX),
      cy - (y - refY) * z + (state.follow ? 0 : state.panY),
    ];

    // Grid & range rings
    const ringMeters = [10, 25, 50, 100];
    rctx.strokeStyle = "rgba(30, 44, 66, 0.7)";
    rctx.lineWidth = 1;
    rctx.font = "10px monospace";
    rctx.fillStyle = "#4b5e78";
    const [ox, oy] = toScreen(refX, refY);
    ringMeters.forEach((m) => {
      const r = m * z;
      if (r < 18 || r > Math.max(w, h) * 1.4) return;
      rctx.beginPath();
      rctx.arc(ox, oy, r, 0, Math.PI * 2);
      rctx.stroke();
      rctx.fillText(`${m}m`, ox + r + 4, oy - 3);
    });
    rctx.beginPath();
    rctx.moveTo(0, oy); rctx.lineTo(w, oy);
    rctx.moveTo(ox, 0); rctx.lineTo(ox, h);
    rctx.strokeStyle = "rgba(56, 189, 248, 0.14)";
    rctx.stroke();

    if (!tel) return;
    const trails = tel.trails || {};
    drawTrail(trails.gnss, toScreen, "rgba(239, 68, 68, 0.65)", 1.5, [4, 4]);
    drawTrail(trails.target, toScreen, "rgba(245, 158, 11, 0.65)", 1.5);
    drawTrail(trails.peer, toScreen, "rgba(167, 139, 250, 0.55)", 1.5);
    drawTrail(trails.own, toScreen, "rgba(56, 189, 248, 0.85)", 2.0);

    // EKF uncertainty ring + point
    if (tel.ekf_pos) {
      const [ex, ey] = toScreen(tel.ekf_pos[0], tel.ekf_pos[1]);
      const er = Math.max(6, (tel.ekf_std_m || 2.0) * z);
      rctx.beginPath();
      rctx.arc(ex, ey, er, 0, Math.PI * 2);
      rctx.fillStyle = "rgba(16, 185, 129, 0.12)";
      rctx.strokeStyle = "rgba(16, 185, 129, 0.7)";
      rctx.lineWidth = 1.2;
      rctx.fill();
      rctx.stroke();
    }

    // GNSS spoofed ghost marker
    if (tel.gnss_pos) {
      const [gx, gy] = toScreen(tel.gnss_pos[0], tel.gnss_pos[1]);
      rctx.beginPath();
      rctx.arc(gx, gy, 5, 0, Math.PI * 2);
      rctx.strokeStyle = "#ef4444";
      rctx.lineWidth = 2;
      rctx.stroke();
    }

    // Target GT marker
    if (tel.target_pos) {
      const [tx, ty] = toScreen(tel.target_pos[0], tel.target_pos[1]);
      rctx.fillStyle = "#f59e0b";
      rctx.fillRect(tx - 5, ty - 5, 10, 10);
    }

    // Peer UAV-2
    if (tel.peer_pos) {
      const [px, py] = toScreen(tel.peer_pos[0], tel.peer_pos[1]);
      rctx.beginPath();
      rctx.arc(px, py, 5, 0, Math.PI * 2);
      rctx.fillStyle = "#a78bfa";
      rctx.fill();
    }

    // Ownship directional chevron
    if (tel.own && tel.own.pos) {
      const [ux, uy] = toScreen(tel.own.pos[0], tel.own.pos[1]);
      const yawRad = -(tel.own.yaw_deg || 0) * Math.PI / 180;
      rctx.save();
      rctx.translate(ux, uy);
      rctx.rotate(yawRad);
      rctx.beginPath();
      rctx.moveTo(10, 0);
      rctx.lineTo(-7, -6);
      rctx.lineTo(-4, 0);
      rctx.lineTo(-7, 6);
      rctx.closePath();
      rctx.fillStyle = "#38bdf8";
      rctx.fill();
      rctx.restore();
    }

    // Scale label
    rctx.fillStyle = "#8294ad";
    rctx.font = "10px monospace";
    rctx.fillText(`SCALE ${z.toFixed(1)} px/m  ${state.follow ? "[FOLLOW]" : "[FREE]"}`, 10, h - 10);
  }

  // --- Telemetry UI updater ---
  function applyTelemetry(tel) {
    state.telemetry = tel;
    const conn = $("conn-pill");
    if (tel.ros_connected) {
      conn.textContent = "ROS LIVE";
      conn.className = "pill pill-emerald";
    } else if (tel.demo_enabled) {
      conn.textContent = "DEMO";
      conn.className = "pill pill-amber";
    } else {
      conn.textContent = "OFFLINE";
      conn.className = "pill pill-dim";
    }

    $("mode-pill").textContent = tel.mode || "STANDBY";
    $("state-val").textContent = tel.state || "STANDBY";
    $("nav-val").textContent = tel.nav_source || "GNSS";

    const ewEl = $("ew-val");
    ewEl.textContent = tel.spoof_detected ? "SPOOF LATCHED" : (tel.comms_cut ? "COMMS CUT" : (tel.ew_status || "NOMINAL"));
    ewEl.className = tel.spoof_detected ? "accent-crimson" : (tel.comms_cut ? "accent-amber" : "accent-emerald");

    $("runner-val").textContent = (tel.mission_runner && tel.mission_runner.status) || "IDLE";

    const alertStrip = $("alert-strip");
    if (tel.spoof_detected) {
      alertStrip.textContent = "GNSS SPOOF DETECTED — FAILOVER TO VISUAL-VPS LATCHED";
      alertStrip.classList.remove("hidden");
    } else if (tel.comms_cut) {
      alertStrip.textContent = "DATALINK LOST — AUTONOMOUS TERMINAL MODE ACTIVE";
      alertStrip.classList.remove("hidden");
    } else {
      alertStrip.classList.add("hidden");
    }

    const own = tel.own || {};
    $("kpi-spd").textContent = (own.speed_mps || 0).toFixed(1);
    $("kpi-alt").textContent = (own.alt_m || 0).toFixed(1);
    $("kpi-rng").textContent = tel.range_m != null ? tel.range_m.toFixed(1) : "--.-";
    $("kpi-yaw").textContent = String(Math.round(own.yaw_deg || 0) % 360).padStart(3, "0");

    // Feed FPS
    const fKey = state.feed === "auto" ? Object.keys(tel.feeds || {}).find((k) => tel.feeds[k].active) : state.feed;
    const fInfo = fKey && tel.feeds ? tel.feeds[fKey] : null;
    $("feed-fps").textContent = fInfo && fInfo.active ? `${fInfo.fps.toFixed(1)} FPS` : "-- FPS";

    // Artificial horizon gimbal
    const pitchPx = Math.max(-42, Math.min(42, (own.pitch_deg || 0) * 2.1));
    const roll = Math.max(-45, Math.min(45, own.roll_deg || 0));
    $("adi-gimbal").setAttribute("transform", `translate(80,80) rotate(${-roll}) translate(0,${pitchPx})`);
    $("adi-hdg").textContent = `${String(Math.round(own.yaw_deg || 0) % 360).padStart(3, "0")}°`;

    // Event log
    const evUl = $("event-log");
    const evs = tel.events || [];
    evUl.innerHTML = evs.slice(0, 18).map((e) =>
      `<li class="ev-${e.level}"><span class="ev-time">${e.time}</span><strong>[${e.level}]</strong> ${escapeHtml(e.msg)}</li>`
    ).join("");

    // Qualification job progress bar
    if (tel.qual_job) {
      const pw = $("qual-progress-wrap");
      if (tel.qual_job.running) {
        pw.classList.remove("hidden");
        $("qual-progress-fill").style.width = `${tel.qual_job.progress || 10}%`;
        $("qual-progress-msg").textContent = tel.qual_job.message || "Running...";
      } else if (tel.qual_job.last_run) {
        pw.classList.add("hidden");
      }
    }

    drawRadar(tel);
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));
  }

  // --- SSE stream with fallback polling ---
  function startStream() {
    const es = new EventSource("/api/stream");
    es.onmessage = (ev) => {
      try {
        applyTelemetry(JSON.parse(ev.data));
      } catch (_err) { /* ignore malformed frame */ }
    };
    es.onerror = () => {
      es.close();
      setTimeout(startStream, 2000);
    };
  }
  startStream();

  // --- Qualification tab ---
  async function fetchQualification() {
    try {
      const res = await fetch("/api/qualification");
      const data = await res.json();
      state.qualData = data;
      renderQualification(data);
    } catch (_err) { /* ignore */ }
  }

  function renderQualification(data) {
    const sum = data.summary || {};
    $("q-total").textContent = sum.total_trials || 0;
    if ($("q-tiers")) {
      $("q-tiers").textContent = `Tier-1: ${sum.tier1_trials || 0} · Tier-2: ${sum.tier2_trials || 0}`;
    }
    const rateEl = $("q-rate");
    rateEl.textContent = `${sum.pass_rate || 0}%`;
    rateEl.className = (sum.pass_rate || 0) >= 85 ? "accent-emerald" : ((sum.pass_rate || 0) >= 60 ? "accent-amber" : "accent-crimson");
    $("q-modes").textContent = `${sum.modes_qualified || 0} / ${sum.modes_total || 5}`;
    $("q-last").textContent = data.generated_at || "--:--:--";

    // Mode cards
    $("mode-cards").innerHTML = (data.mode_cards || []).map((c) => {
      const badgeCls = c.status === "QUALIFIED" ? "pill-emerald" : (c.status === "BASELINE" ? "pill-cyan" : "pill-dim");
      const badgeTxt = c.status === "AWAITING_SWEEP" ? "SWEEP NEXT" : c.status;
      return `
        <div class="mode-card">
          <div class="mode-card-top">
            <span class="mode-card-name">${escapeHtml(c.name)}</span>
            <span class="pill ${badgeCls}">${badgeTxt}</span>
          </div>
          <div class="mode-card-desc">${escapeHtml(c.desc)}</div>
          <div class="mode-card-stat">${c.trials > 0 ? `${c.passed}/${c.trials} (${c.pass_rate}%)` : "0 trials yet"}</div>
        </div>
      `;
    }).join("");

    // Filter dropdown options
    const modes = [...new Set((data.trials || []).map((t) => t.mode))];
    const sel = $("qual-filter-mode");
    const prev = sel.value;
    sel.innerHTML = `<option value="">All Modes</option>` + modes.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
    if (modes.includes(prev)) sel.value = prev;

    renderTrialTable(data);
    drawQualChart(data);
  }

  function renderTrialTable(data) {
    const fm = $("qual-filter-mode").value;
    const fs = $("qual-filter-status").value;
    const ft = $("qual-filter-tier") ? $("qual-filter-tier").value : "";
    const q = $("qual-search") ? $("qual-search").value.trim().toLowerCase() : "";
    const rows = (data.trials || []).filter((t) =>
      (!fm || t.mode === fm) &&
      (!fs || t.status === fs) &&
      (!ft || (t.tier || "Archive") === ft) &&
      (!q || `${t.mode} ${t.scenario} ${t.metric_val}`.toLowerCase().includes(q))
    );
    $("qual-tbody").innerHTML = rows.slice(0, 520).map((t, idx) => `
      <tr data-idx="${idx}">
        <td><span class="pill ${t.tier === "Tier-2 PX4+GZ" ? "pill-cyan" : "pill-dim"}">${escapeHtml(t.tier || "CSV")}</span></td>
        <td><strong>${escapeHtml(t.mode)}</strong></td>
        <td>${escapeHtml(t.scenario)}</td>
        <td class="mono">${escapeHtml(t.metric_val || "")}</td>
        <td class="mono">${Number(t.error_val || 0).toFixed(2)} ${escapeHtml(t.error_unit || "")}</td>
        <td><span class="pill ${t.status === "PASS" ? "pill-emerald" : "pill-crimson"}">${escapeHtml(t.status)}</span></td>
      </tr>
    `).join("");

    $("qual-tbody").querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        const item = rows[Number(tr.dataset.idx)];
        const d = $("trial-detail");
        d.textContent = JSON.stringify(item, null, 2);
        d.classList.remove("hidden");
      });
    });
  }

  function drawQualChart(data) {
    const canvas = $("qual-chart");
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, rect.width || 420);
    const h = 210;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const cards = data.mode_cards || [];
    if (!cards.length) return;
    const padL = 36, padR = 16, padT = 18, padB = 38;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Grid lines
    ctx.strokeStyle = "rgba(30, 44, 66, 0.8)";
    ctx.fillStyle = "#8294ad";
    ctx.font = "10px monospace";
    [0, 50, 100].forEach((pct) => {
      const y = padT + plotH * (1 - pct / 100);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(`${pct}%`, 4, y + 3);
    });

    const slot = plotW / cards.length;
    cards.forEach((c, i) => {
      const bw = Math.min(44, slot * 0.56);
      const x = padL + i * slot + (slot - bw) / 2;
      const pct = c.pass_rate != null ? c.pass_rate : 0;
      const bh = (pct / 100) * plotH;
      const y = padT + plotH - bh;
      ctx.fillStyle = c.trials === 0 ? "#1e2c42" : (pct >= 85 ? "#10b981" : (pct >= 50 ? "#f59e0b" : "#ef4444"));
      ctx.fillRect(x, y, bw, Math.max(4, bh));
      ctx.fillStyle = "#cbd5e1";
      ctx.textAlign = "center";
      ctx.fillText(c.trials > 0 ? `${pct}%` : "N/A", x + bw / 2, Math.max(12, y - 5));
      ctx.fillStyle = "#8294ad";
      ctx.fillText(c.name.split(" ")[0], x + bw / 2, h - 14);
    });
    ctx.textAlign = "left";
  }

  $("qual-filter-mode").addEventListener("change", () => state.qualData && renderTrialTable(state.qualData));
  $("qual-filter-status").addEventListener("change", () => state.qualData && renderTrialTable(state.qualData));
  if ($("qual-filter-tier")) $("qual-filter-tier").addEventListener("change", () => state.qualData && renderTrialTable(state.qualData));
  if ($("qual-search")) $("qual-search").addEventListener("input", () => state.qualData && renderTrialTable(state.qualData));
  $("btn-refresh-qual").addEventListener("click", fetchQualification);
  $("btn-run-qual").addEventListener("click", async () => {
    await fetch("/api/qualification/run", { method: "POST" });
    setTimeout(fetchQualification, 2000);
  });

  // Initial load
  fetchQualification();
})();
