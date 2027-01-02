/* QUICK-EIT Locked v6 Frontend Controller
 * Pure vanilla JS talking strictly to localhost Python stdlib API (`127.0.0.1`).
 * Drives all 8 runtime states inside `#chassis` and §5 telemetry outside in `#workbench`.
 */

(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const RING_CX = 102;
  const RING_CY = 122;
  const RING_R_IN = 34.5;
  const RING_R_OUT = 72;
  const RING_HALF_GAP = 1.25;
  const RING_PILL_R = 53;

  const DEFAULT_FOOTPRINT =
    "1.68 KiB (1,716 B) ESTIMATED_INT8_BYTES · 14,944 MACs · W3a +0 B / +0 MACs";
  const DEFAULT_RATIO_NOTE =
    "1/th_val spans 47.4x (1.93x cranial_ring opp_unique_d8 vs 91.54x thigh_ring skip5_d6); " +
    "F1 ΔL logit margin avoids ratio-ceiling bias, and uncalibrated sigmoid outputs / small null sets (n_va_null = 64) preclude % confidence claims on-device.";

  const appState = {
    sources: [],
    activeSourceId: null,
    splitFilter: "test",
    frameIndex: 0,
    frameCount: 0,
    scanning: false,
    demoOverride: null,
    lastResult: null,
    autoTimer: null,
    busy: false,
    cacheReadyCount: 0,
    cacheTotal: 10,
  };

  const els = {
    chassis: document.getElementById("chassis"),
    bezelDot: document.getElementById("bezel-dot"),
    bezelLabel: document.getElementById("bezel-label"),
    bannerIconReady: document.getElementById("icon-ready"),
    bannerIconOk: document.getElementById("icon-ok"),
    bannerIconPossible: document.getElementById("icon-possible"),
    bannerIconAlert: document.getElementById("icon-alert"),
    bannerTitle: document.getElementById("banner-title"),
    ringSectors: document.getElementById("ring-sectors"),
    ringInnerVoid: document.getElementById("ring-inner-void"),
    ringSectorPill: document.getElementById("ring-sector-pill"),
    ringFaultPill: document.getElementById("ring-fault-pill"),
    ringNoCalPill: document.getElementById("ring-nocal-pill"),
    orientationNote: document.getElementById("orientation-note"),
    typeValue: document.getElementById("type-value"),
    typeSwatchConductive: document.getElementById("type-swatch-conductive"),
    typeSwatchResistive: document.getElementById("type-swatch-resistive"),
    typeSub: document.getElementById("type-sub"),
    locationValue: document.getElementById("location-value"),
    scoreLabel: document.getElementById("score-label"),
    scoreHero: document.getElementById("score-hero"),
    scoreZones: document.getElementById("score-zones"),
    zoneBelow: document.getElementById("zone-below"),
    zoneNear: document.getElementById("zone-near"),
    zoneAbove: document.getElementById("zone-above"),
    scoreZoneMsg: document.getElementById("score-zone-msg"),
    scoreNearBg: document.getElementById("score-near-bg"),
    scoreBarFill: document.getElementById("score-bar-fill"),
    scoreNearInnerTick: document.getElementById("score-near-inner-tick"),
    scoreTrackBorder: document.getElementById("score-track-border"),
    scoreLimitGroup: document.getElementById("score-limit-group"),
    scoreOverflowChevron: document.getElementById("score-overflow-chevron"),
    scoreTickLimit: document.getElementById("score-tick-limit"),
    scoreTickMax: document.getElementById("score-tick-max"),
    scanAreaValue: document.getElementById("scan-area-value"),
    keycapSkirt: document.getElementById("keycap-skirt"),
    keycapTopEdge: document.getElementById("keycap-top-edge"),
    keycapLed: document.getElementById("keycap-led"),
    startStopBtn: document.getElementById("startstop-btn"),
    footerText: document.getElementById("footer-text"),

    // Workbench
    healthBadge: document.getElementById("wb-health-badge"),
    activeId: document.getElementById("wb-active-id"),
    sourceSelect: document.getElementById("wb-source-select"),
    splitSelect: document.getElementById("wb-split-select"),
    prevBtn: document.getElementById("wb-prev-btn"),
    nextBtn: document.getElementById("wb-next-btn"),
    frameSlider: document.getElementById("wb-frame-slider"),
    frameCounter: document.getElementById("wb-frame-counter"),
    autoPlayBtn: document.getElementById("wb-autoplay-btn"),
    intervalSelect: document.getElementById("wb-interval-select"),
    cacheHint: document.getElementById("wb-cache-hint"),
    uploadForm: document.getElementById("wb-upload-form"),
    uploadFile: document.getElementById("wb-upload-file"),
    uploadAnatomy: document.getElementById("wb-upload-anatomy"),
    uploadProtocol: document.getElementById("wb-upload-protocol"),
    uploadRelOrder: document.getElementById("wb-upload-rel-order"),
    uploadFault: document.getElementById("wb-upload-fault"),
    errorBox: document.getElementById("wb-error-box"),
    demoFaultBtn: document.getElementById("wb-demo-fault-btn"),
    demoCalBtn: document.getElementById("wb-demo-cal-btn"),
    demoClearBtn: document.getElementById("wb-demo-clear-btn"),
    overrideNote: document.getElementById("wb-override-note"),
    mockupBadge: document.getElementById("wb-mockup-badge"),
    scopeBadges: document.getElementById("wb-scope-badges"),
    footprint: document.getElementById("wb-footprint"),
    kvGrid: document.getElementById("wb-kv-grid"),
    ratioNote: document.getElementById("wb-ratio-note"),
  };

  /** @type {SVGPathElement[]} */
  const sectorPaths = [];

  function polarToSvg(cx, cy, r, deg) {
    const rad = (deg * Math.PI) / 180;
    return [cx + r * Math.cos(rad), cy - r * Math.sin(rad)];
  }

  function buildSectorPath(sectorNum) {
    // 1-indexed S1..S8, CCW from 0° (E1) with constant parallel radial gap.
    const a0 = (sectorNum - 1) * 45;
    const a1 = sectorNum * 45;
    const dIn = (Math.asin(RING_HALF_GAP / RING_R_IN) * 180) / Math.PI;
    const dOut = (Math.asin(RING_HALF_GAP / RING_R_OUT) * 180) / Math.PI;

    const [x0o, y0o] = polarToSvg(RING_CX, RING_CY, RING_R_OUT, a0 + dOut);
    const [x1o, y1o] = polarToSvg(RING_CX, RING_CY, RING_R_OUT, a1 - dOut);
    const [x1i, y1i] = polarToSvg(RING_CX, RING_CY, RING_R_IN, a1 - dIn);
    const [x0i, y0i] = polarToSvg(RING_CX, RING_CY, RING_R_IN, a0 + dIn);

    return [
      `M ${x0o.toFixed(2)} ${y0o.toFixed(2)}`,
      `A ${RING_R_OUT} ${RING_R_OUT} 0 0 0 ${x1o.toFixed(2)} ${y1o.toFixed(2)}`,
      `L ${x1i.toFixed(2)} ${y1i.toFixed(2)}`,
      `A ${RING_R_IN} ${RING_R_IN} 0 0 1 ${x0i.toFixed(2)} ${y0i.toFixed(2)}`,
      "Z",
    ].join(" ");
  }

  function initRing() {
    els.ringSectors.textContent = "";
    sectorPaths.length = 0;
    for (let s = 1; s <= 8; s += 1) {
      const path = document.createElementNS(SVG_NS, "path");
      path.setAttribute("d", buildSectorPath(s));
      path.setAttribute("fill", "#262626");
      path.setAttribute("stroke", "#525252");
      path.setAttribute("stroke-width", "1");
      path.dataset.sector = String(s);
      els.ringSectors.appendChild(path);
      sectorPaths.push(path);
    }
  }

  function positionSectorPill(sectorNum) {
    const midDeg = (sectorNum - 0.5) * 45;
    const [px, py] = polarToSvg(RING_CX, RING_CY, RING_PILL_R, midDeg);
    // Pill is 24x16 inside ring-card (SVG shifted by -1,-1 inside 1px border).
    els.ringSectorPill.style.left = `${Math.round(px - 12 - 1)}px`;
    els.ringSectorPill.style.top = `${Math.round(py - 8 - 1)}px`;
    els.ringSectorPill.textContent = `S${sectorNum}`;
  }

  function showError(msg) {
    if (!msg) {
      els.errorBox.textContent = "";
      els.errorBox.classList.add("is-hidden");
      return;
    }
    els.errorBox.textContent = String(msg);
    els.errorBox.classList.remove("is-hidden");
  }

  async function apiJson(url, options) {
    const res = await fetch(url, options);
    const contentType = res.headers.get("content-type") || "";
    const data = contentType.includes("application/json") ? await res.json() : null;
    if (!res.ok) {
      const code = data && data.error && data.error.code ? data.error.code : `HTTP_${res.status}`;
      const message =
        data && data.error && data.error.message ? data.error.message : `Request failed (${res.status})`;
      const err = new Error(`${code}: ${message}`);
      err.code = code;
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function stopAutoPlay() {
    if (appState.autoTimer !== null) {
      clearInterval(appState.autoTimer);
      appState.autoTimer = null;
    }
    els.autoPlayBtn.textContent = "Auto-Play: Off";
    els.autoPlayBtn.classList.remove("wb-btn--active");
  }

  function startAutoPlay() {
    stopAutoPlay();
    if (!appState.scanning || appState.frameCount <= 1) {
      return;
    }
    const intervalMs = Number(els.intervalSelect.value) || 600;
    els.autoPlayBtn.textContent = "Auto-Play: On";
    els.autoPlayBtn.classList.add("wb-btn--active");
    appState.autoTimer = setInterval(function () {
      if (!appState.scanning || appState.busy || appState.frameCount <= 1) {
        return;
      }
      if (appState.frameIndex + 1 < appState.frameCount) {
        appState.frameIndex += 1;
      } else {
        appState.frameIndex = 0;
      }
      syncReplayControls();
      runInfer();
    }, intervalMs);
  }

  function setHidden(el, hide) {
    el.classList.toggle("is-hidden", Boolean(hide));
  }

  function renderDisplay(result) {
    const d = result.display;
    const state = d.state;
    const isErrorState = state === "SensorFault" || state === "InvalidCal";
    const isConductive = d.type_value === "Conductive";

    els.chassis.dataset.state = state;

    // 1. BezelStatus
    els.bezelDot.className = "bezel-status-dot";
    els.bezelLabel.className = "bezel-status-label pix-sm";
    if (d.header_dot === "solid_green") {
      els.bezelDot.classList.add("bezel-status-dot--solid-green");
    } else if (d.header_dot === "solid_amber") {
      els.bezelDot.classList.add("bezel-status-dot--solid-amber");
    } else if (d.header_dot === "hollow_amber") {
      els.bezelDot.classList.add("bezel-status-dot--hollow-amber");
    } else {
      els.bezelDot.classList.add("bezel-status-dot--hollow-muted");
      els.bezelLabel.classList.add("bezel-status-label--muted");
    }
    els.bezelLabel.textContent = d.header_status;

    // 2. StatusBanner
    setHidden(els.bannerIconReady, state !== "Standby");
    setHidden(els.bannerIconOk, state !== "NoAnomaly");
    setHidden(els.bannerIconPossible, state !== "Borderline");
    setHidden(els.bannerIconAlert, !(
      state === "AnomalyResistive" ||
      state === "AnomalyConductive" ||
      state === "OverflowCap" ||
      state === "SensorFault" ||
      state === "InvalidCal"
    ));
    els.bannerTitle.textContent = d.banner_title;
    els.bannerTitle.classList.toggle(
      "banner-title--peak",
      state === "Borderline" || state === "AnomalyResistive" || state === "AnomalyConductive" || state === "OverflowCap"
    );

    // 3. Single Grid 8-sector ring (S1-S8)
    const activeSector = d.active_sector;
    for (let i = 0; i < sectorPaths.length; i += 1) {
      const sNum = i + 1;
      const path = sectorPaths[i];
      if (activeSector === sNum && d.sector_tone !== "none") {
        if (isConductive) {
          path.setAttribute("fill", "#38BDF8");
          path.setAttribute("stroke", "#38BDF8");
        } else {
          path.setAttribute("fill", "url(#hatch-resistive-ring)");
          path.setAttribute("stroke", "#F97316");
        }
      } else {
        path.setAttribute("fill", "#262626");
        path.setAttribute("stroke", "#525252");
      }
    }

    if (activeSector !== null && activeSector >= 1 && activeSector <= 8) {
      positionSectorPill(activeSector);
      els.ringSectorPill.className = "ring-sector-pill pix-sm";
      if (state === "Borderline") {
        els.ringSectorPill.classList.add("ring-sector-pill--borderline");
      } else if (isConductive) {
        els.ringSectorPill.classList.add("ring-sector-pill--conductive");
      } else {
        els.ringSectorPill.classList.add("ring-sector-pill--resistive");
      }
    } else {
      setHidden(els.ringSectorPill, true);
    }

    if (isErrorState) {
      els.ringInnerVoid.setAttribute("stroke", "#F0B100");
      els.ringInnerVoid.setAttribute("stroke-dasharray", "4 3");
    } else {
      els.ringInnerVoid.setAttribute("stroke", "#525252");
      els.ringInnerVoid.removeAttribute("stroke-dasharray");
    }
    setHidden(els.ringFaultPill, state !== "SensorFault");
    setHidden(els.ringNoCalPill, state !== "InvalidCal");
    els.orientationNote.textContent = d.orientation_note;

    // 4. Card/Type
    els.typeValue.textContent = d.type_value;
    els.typeValue.className = "type-value pix-lg";
    if (state === "Standby") {
      els.typeValue.classList.add("type-value--muted");
    } else if (isErrorState) {
      els.typeValue.classList.add("type-value--warning");
    } else if (
      state === "Borderline" ||
      state === "AnomalyResistive" ||
      state === "AnomalyConductive" ||
      state === "OverflowCap"
    ) {
      els.typeValue.classList.add("type-value--peak");
    }
    setHidden(els.typeSwatchConductive, d.type_swatch !== "conductive_solid");
    setHidden(els.typeSwatchResistive, d.type_swatch !== "resistive_hatch");
    els.typeSub.textContent = d.type_sub;
    els.typeSub.className = "type-sub pix-sm";
    if (state !== "Standby" && state !== "NoAnomaly") {
      els.typeSub.classList.add("type-sub--secondary");
    }

    // 5. Card/Location
    els.locationValue.textContent = d.location_text;
    els.locationValue.className = "location-value pix-lg";
    if (activeSector !== null && d.sector_tone !== "none") {
      els.locationValue.classList.add(
        isConductive ? "location-value--conductive" : "location-value--resistive"
      );
    }

    // 6. Card_Score ("SIGNAL") F1 ΔL margin bar
    els.scoreLabel.textContent = d.signal_label || "SIGNAL";
    els.scoreHero.textContent = d.signal_hero;
    els.scoreHero.className = "score-hero pix-lg";
    if (state === "Standby") {
      els.scoreHero.classList.add("score-hero--muted");
    } else if (state === "Borderline") {
      els.scoreHero.classList.add("score-hero--warning");
    }

    if (isErrorState) {
      setHidden(els.scoreZones, true);
      setHidden(els.scoreZoneMsg, false);
      els.scoreZoneMsg.textContent =
        state === "SensorFault" ? "CHECK ELECTRODES" : "LIMIT INVALID";
      setHidden(els.scoreNearBg, true);
      setHidden(els.scoreNearInnerTick, true);
      setHidden(els.scoreLimitGroup, true);
      setHidden(els.scoreTickLimit, true);
      setHidden(els.scoreTickMax, true);
      els.scoreTrackBorder.setAttribute("stroke-dasharray", "4 3");
      els.scoreBarFill.setAttribute("width", "0");
    } else {
      setHidden(els.scoreZones, false);
      setHidden(els.scoreZoneMsg, true);
      setHidden(els.scoreNearBg, false);
      setHidden(els.scoreNearInnerTick, false);
      setHidden(els.scoreLimitGroup, false);
      setHidden(els.scoreTickLimit, false);
      setHidden(els.scoreTickMax, false);
      els.scoreTrackBorder.removeAttribute("stroke-dasharray");

      els.zoneBelow.className = "score-zone-below pix-sm";
      els.zoneNear.className = "score-zone-near pix-sm";
      els.zoneAbove.className = "score-zone-above pix-sm";
      if (state === "NoAnomaly") {
        els.zoneBelow.classList.add("score-zone--active");
      } else if (state === "Borderline") {
        els.zoneNear.classList.add("score-zone--warning");
      } else if (
        state === "AnomalyResistive" ||
        state === "AnomalyConductive" ||
        state === "OverflowCap"
      ) {
        els.zoneAbove.classList.add("score-zone--active");
      }

      const barPx = Math.max(0, Math.min(200, Number(d.bar_px) || 0));
      els.scoreBarFill.setAttribute("width", String(barPx));
      if (barPx <= 0 || state === "Standby") {
        els.scoreBarFill.setAttribute("fill", "#737373");
      } else if (state === "NoAnomaly") {
        els.scoreBarFill.setAttribute("fill", "#737373");
      } else if (isConductive) {
        els.scoreBarFill.setAttribute("fill", "#38BDF8");
      } else {
        els.scoreBarFill.setAttribute("fill", "url(#hatch-resistive-bar)");
      }
    }

    setHidden(els.scoreOverflowChevron, !d.overflow);

    // 7. Card/ScanArea (uppercase TA2 label)
    els.scanAreaValue.textContent = d.scan_area;

    // 8. Icon-only Button/StartStop (4 variants: Start / Stop / Fault / Locked)
    const variant = d.button_variant || "Start";
    els.startStopBtn.dataset.variant = variant;
    els.startStopBtn.className = "startstop-btn";
    els.keycapSkirt.className = "keycap-skirt";
    els.keycapTopEdge.className = "keycap-top-edge";
    els.keycapLed.className = "keycap-led";

    if (variant === "Stop") {
      els.startStopBtn.classList.add("startstop-btn--stop");
      els.keycapSkirt.classList.add("keycap-skirt--active");
      els.keycapTopEdge.classList.add("keycap-top-edge--active");
      els.keycapLed.classList.add("keycap-led--stop");
      els.startStopBtn.disabled = false;
      els.startStopBtn.setAttribute("aria-disabled", "false");
      els.startStopBtn.setAttribute("aria-label", "Stop scan");
    } else if (variant === "Fault") {
      els.startStopBtn.classList.add("startstop-btn--fault");
      els.keycapSkirt.classList.add("keycap-skirt--active");
      els.keycapTopEdge.classList.add("keycap-top-edge--active");
      els.keycapLed.classList.add("keycap-led--fault");
      els.startStopBtn.disabled = false;
      els.startStopBtn.setAttribute("aria-disabled", "false");
      els.startStopBtn.setAttribute("aria-label", "Re-check frame");
    } else if (variant === "Locked") {
      els.startStopBtn.classList.add("startstop-btn--locked");
      els.keycapLed.classList.add("keycap-led--locked");
      els.startStopBtn.disabled = true;
      els.startStopBtn.setAttribute("aria-disabled", "true");
      els.startStopBtn.setAttribute("aria-label", "Calibration error locked");
    } else {
      els.keycapLed.classList.add("keycap-led--start");
      els.startStopBtn.disabled = false;
      els.startStopBtn.setAttribute("aria-disabled", "false");
      els.startStopBtn.setAttribute("aria-label", "Start scan");
    }

    els.footerText.textContent = d.footer_text || "PROTOTYPE · NON-CLINICAL";
  }

  function fmtNum(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return "—";
    }
    return Number(val).toFixed(digits);
  }

  function renderTelemetry(result) {
    const t = result.telemetry || {};
    const d = result.display || {};
    const src = result.source || {};
    const isMockup = Boolean(t.mockup_illustrative || t.demo_override);

    els.mockupBadge.hidden = !isMockup;
    if (t.demo_override) {
      els.overrideNote.textContent =
        `DEMO_OVERRIDE active (${t.demo_override_kind || "manual"}) — preview only, click Clear Override to resume live inference.`;
    } else {
      els.overrideNote.textContent = "Live backend inference active (no DEMO_OVERRIDE).";
    }

    const tags = Array.isArray(t.scope_tags) ? t.scope_tags.slice() : [];
    if (isMockup && !tags.includes("MOCKUP_ILLUSTRATIVE")) {
      tags.push("MOCKUP_ILLUSTRATIVE");
    }
    els.scopeBadges.textContent = "";
    for (let i = 0; i < tags.length; i += 1) {
      const span = document.createElement("span");
      span.className = "wb-badge";
      if (tags[i] === "MOCKUP_ILLUSTRATIVE") {
        span.classList.add("wb-badge--warning");
      }
      span.textContent = tags[i];
      els.scopeBadges.appendChild(span);
    }

    els.footprint.textContent = t.footprint || DEFAULT_FOOTPRINT;
    els.ratioNote.textContent = t.ratio_ceiling_note || DEFAULT_RATIO_NOTE;

    const gtText = src.ground_truth
      ? JSON.stringify(src.ground_truth)
      : t.ground_truth
        ? JSON.stringify(t.ground_truth)
        : "—";
    const p2clsNote =
      result.state === "NoAnomaly" && t.p_2cls !== null && t.p_2cls !== undefined
        ? `${fmtNum(t.p_2cls, 4)} (POS-only head)`
        : fmtNum(t.p_2cls, 4);
    const belowFloor =
      t.below_energy_floor === null || t.below_energy_floor === undefined
        ? "—"
        : t.below_energy_floor
          ? "true (info only)"
          : "false";

    const rows = [
      ["state", result.state || "—"],
      ["source / split", `${src.source_id || appState.activeSourceId || "—"} (${src.split || "—"}, sid=${src.subject_id ?? "—"})`],
      ["ΔL (logit margin)", fmtNum(t.delta_l, 4)],
      ["bar_px / 200", `${d.bar_px ?? 0} px`],
      ["p_bin", fmtNum(t.p_bin, 6)],
      ["th_val", fmtNum(t.th_val, 6)],
      ["th_binding_source", t.th_binding_source || "—"],
      ["p_2cls", p2clsNote],
      ["sec8 → display_sector", t.sec8 !== null && t.sec8 !== undefined ? `${t.sec8} → S${t.display_sector}` : "—"],
      ["below_energy_floor", belowFloor],
      ["energy_norm / floor", `${fmtNum(t.energy_norm, 6)} / ${fmtNum(t.energy_floor, 6)}`],
      ["desktop_cpu_infer_ms", t.desktop_cpu_infer_ms !== undefined ? `${t.desktop_cpu_infer_ms} ms` : "—"],
      ["error_code", t.error_code || "none"],
      ["ground_truth", gtText],
    ];

    els.kvGrid.textContent = "";
    for (let i = 0; i < rows.length; i += 1) {
      const box = document.createElement("div");
      box.className = "wb-kv";
      const k = document.createElement("span");
      k.className = "wb-k";
      k.textContent = rows[i][0];
      const v = document.createElement("span");
      v.className = "wb-v";
      v.textContent = rows[i][1];
      box.appendChild(k);
      box.appendChild(v);
      els.kvGrid.appendChild(box);
    }

    if (t.error_code === "CACHE_MISSING" || t.error_code === "CACHE_INVALID") {
      els.cacheHint.textContent =
        "Model bundle missing/invalid. Build locally via: ./.venv_eit/bin/python -m App.backend.prepare_models";
      els.cacheHint.classList.remove("is-hidden");
    } else if (appState.cacheReadyCount < appState.cacheTotal) {
      els.cacheHint.textContent =
        `Cache readiness: ${appState.cacheReadyCount}/${appState.cacheTotal}. Build missing bundles via: ./.venv_eit/bin/python -m App.backend.prepare_models`;
      els.cacheHint.classList.remove("is-hidden");
    } else {
      els.cacheHint.textContent = "";
      els.cacheHint.classList.add("is-hidden");
    }
  }

  function syncReplayControls() {
    const maxIdx = Math.max(0, appState.frameCount - 1);
    els.frameSlider.max = String(maxIdx);
    appState.frameIndex = Math.max(0, Math.min(appState.frameIndex, maxIdx));
    els.frameSlider.value = String(appState.frameIndex);
    els.frameCounter.textContent =
      appState.frameCount > 0 ? `${appState.frameIndex + 1} / ${appState.frameCount}` : "0 / 0";
    els.prevBtn.disabled = appState.frameCount <= 1 || appState.frameIndex <= 0;
    els.nextBtn.disabled = appState.frameCount <= 1 || appState.frameIndex >= maxIdx;
    els.autoPlayBtn.disabled = appState.frameCount <= 1;
    els.activeId.textContent = appState.activeSourceId || "—";
  }

  function populateSourceSelect(listing) {
    appState.sources = Array.isArray(listing.sources) ? listing.sources : [];
    appState.activeSourceId = listing.active_source_id || null;
    appState.splitFilter = listing.active_split_filter || "test";
    els.splitSelect.value = appState.splitFilter;

    els.sourceSelect.textContent = "";
    for (let i = 0; i < appState.sources.length; i += 1) {
      const s = appState.sources[i];
      const opt = document.createElement("option");
      opt.value = s.id;
      const cacheTag = s.cache_status === "ready" ? "ready" : s.cache_status || "missing";
      const kindTag = s.kind === "upload" ? "[UPLOAD] " : "";
      opt.textContent = `${kindTag}${s.id} · ${s.ta2_label} [${cacheTag}]`;
      if (s.id === appState.activeSourceId) {
        opt.selected = true;
      }
      els.sourceSelect.appendChild(opt);
    }

    const active = appState.sources.find((s) => s.id === appState.activeSourceId);
    if (active) {
      appState.frameCount = Number(active.frame_count) || 0;
      if (appState.frameIndex >= appState.frameCount) {
        appState.frameIndex = 0;
      }
    }
    syncReplayControls();
  }

  async function refreshSources() {
    const listing = await apiJson("/api/sources");
    populateSourceSelect(listing);
  }

  async function runInfer(overrides) {
    if (appState.busy) {
      return null;
    }
    const opts = overrides || {};
    const scanning = opts.scanning !== undefined ? opts.scanning : appState.scanning;
    const demoOverride =
      opts.demoOverride !== undefined ? opts.demoOverride : appState.demoOverride;

    appState.busy = true;
    try {
      const payload = {
        source_id: appState.activeSourceId,
        frame_index: appState.frameIndex,
        split_filter: appState.splitFilter,
        scanning: Boolean(scanning),
        demo_override: demoOverride,
      };
      const result = await apiJson("/api/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      appState.lastResult = result;
      if (result.source && typeof result.source.frame_count === "number") {
        appState.frameCount = result.source.frame_count;
      }
      if (result.state === "InvalidCal" || result.state === "SensorFault") {
        stopAutoPlay();
      }
      syncReplayControls();
      renderDisplay(result);
      renderTelemetry(result);
      return result;
    } catch (err) {
      stopAutoPlay();
      showError(err.message || "Inference request failed.");
      return null;
    } finally {
      appState.busy = false;
    }
  }

  async function handleStartStopClick() {
    const variant = els.startStopBtn.dataset.variant;
    if (variant === "Locked") {
      return;
    }
    showError("");
    if (variant === "Start") {
      appState.scanning = true;
      await runInfer({ scanning: true });
    } else if (variant === "Stop") {
      stopAutoPlay();
      appState.scanning = false;
      appState.demoOverride = null;
      await runInfer({ scanning: false, demoOverride: null });
    } else if (variant === "Fault") {
      // Single-frame re-check clearing any active demo fault override.
      stopAutoPlay();
      appState.demoOverride = null;
      appState.scanning = true;
      await runInfer({ scanning: true, demoOverride: null });
    }
  }

  async function handleSourceChange() {
    showError("");
    stopAutoPlay();
    const sourceId = els.sourceSelect.value;
    const splitFilter = els.splitSelect.value;
    if (!sourceId) {
      return;
    }
    try {
      const res = await apiJson("/api/source/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source_id: sourceId, split_filter: splitFilter }),
      });
      const s = res.source;
      appState.activeSourceId = s.id;
      appState.splitFilter = s.split_filter || splitFilter;
      appState.frameCount = Number(s.frame_count) || 0;
      appState.frameIndex = 0;
      appState.demoOverride = null;
      syncReplayControls();
      await runInfer({ scanning: appState.scanning, demoOverride: null });
    } catch (err) {
      showError(err.message || "Failed to switch source.");
    }
  }

  async function handleUploadSubmit(evt) {
    evt.preventDefault();
    showError("");
    const file = els.uploadFile.files && els.uploadFile.files[0];
    if (!file) {
      showError("Select a .npz, .csv, or .json file before uploading.");
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      showError("File exceeds the 25 MB upload limit.");
      return;
    }
    const fd = new FormData();
    fd.append("file", file, file.name);
    if (els.uploadAnatomy.value) {
      fd.append("anatomy", els.uploadAnatomy.value);
    }
    if (els.uploadProtocol.value) {
      fd.append("protocol", els.uploadProtocol.value);
    }
    if (els.uploadRelOrder.checked) {
      fd.append("input_rel_order", "true");
    }
    if (els.uploadFault.checked) {
      fd.append("contact_fault", "true");
    }

    stopAutoPlay();
    try {
      const res = await apiJson("/api/source/upload", {
        method: "POST",
        body: fd,
      });
      appState.activeSourceId = res.active_source_id;
      appState.splitFilter = res.active_split_filter || "all";
      appState.frameIndex = 0;
      appState.demoOverride = null;
      await refreshSources();
      els.sourceSelect.value = appState.activeSourceId;
      els.uploadFile.value = "";
      appState.scanning = true;
      await runInfer({ scanning: true, demoOverride: null });
    } catch (err) {
      showError(err.message || "Upload validation failed.");
    }
  }

  async function bootstrap() {
    initRing();
    els.footprint.textContent = DEFAULT_FOOTPRINT;
    els.ratioNote.textContent = DEFAULT_RATIO_NOTE;

    try {
      const health = await apiJson("/api/health");
      appState.cacheReadyCount = Number(health.cache_ready_count) || 0;
      appState.cacheTotal = Number(health.cache_total) || 10;
      els.healthBadge.textContent = `cache ${appState.cacheReadyCount}/${appState.cacheTotal}`;
      if (appState.cacheReadyCount === appState.cacheTotal) {
        els.healthBadge.classList.add("wb-badge--ok");
      } else {
        els.healthBadge.classList.add("wb-badge--warning");
      }
      await refreshSources();
      await runInfer({ scanning: false, demoOverride: null });
    } catch (err) {
      els.healthBadge.textContent = "offline";
      els.healthBadge.classList.add("wb-badge--warning");
      showError(err.message || "Unable to reach localhost backend API.");
    }
  }

  // Event wiring
  els.startStopBtn.addEventListener("click", handleStartStopClick);
  els.sourceSelect.addEventListener("change", handleSourceChange);
  els.splitSelect.addEventListener("change", handleSourceChange);

  els.prevBtn.addEventListener("click", function () {
    if (appState.frameIndex > 0) {
      appState.frameIndex -= 1;
      syncReplayControls();
      runInfer();
    }
  });

  els.nextBtn.addEventListener("click", function () {
    if (appState.frameIndex + 1 < appState.frameCount) {
      appState.frameIndex += 1;
      syncReplayControls();
      runInfer();
    }
  });

  els.frameSlider.addEventListener("input", function () {
    appState.frameIndex = Number(els.frameSlider.value) || 0;
    syncReplayControls();
  });

  els.frameSlider.addEventListener("change", function () {
    appState.frameIndex = Number(els.frameSlider.value) || 0;
    syncReplayControls();
    runInfer();
  });

  els.autoPlayBtn.addEventListener("click", async function () {
    if (appState.autoTimer !== null) {
      stopAutoPlay();
      return;
    }
    if (!appState.scanning) {
      appState.scanning = true;
      await runInfer({ scanning: true });
    }
    startAutoPlay();
  });

  els.intervalSelect.addEventListener("change", function () {
    if (appState.autoTimer !== null) {
      startAutoPlay();
    }
  });

  els.uploadForm.addEventListener("submit", handleUploadSubmit);

  els.demoFaultBtn.addEventListener("click", async function () {
    stopAutoPlay();
    appState.demoOverride = "fault";
    appState.scanning = true;
    await runInfer({ scanning: true, demoOverride: "fault" });
  });

  els.demoCalBtn.addEventListener("click", async function () {
    stopAutoPlay();
    appState.demoOverride = "invalid_cal";
    appState.scanning = true;
    await runInfer({ scanning: true, demoOverride: "invalid_cal" });
  });

  els.demoClearBtn.addEventListener("click", async function () {
    showError("");
    appState.demoOverride = null;
    await runInfer({ scanning: appState.scanning, demoOverride: null });
  });

  bootstrap();
})();
