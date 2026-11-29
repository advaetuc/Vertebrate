# VERTEBRATE — Fall Engine v2 Final Architectural Blueprint

**Status:** Final implementation blueprint (reconciled with codebase inspection + architectural peer review). Ready for phased execution by Codex / Claude Code.  
**Supersedes:** `docs/FALL_ENGINE_BLUEPRINT_V2.md` (draft).  
**Target codebase:** `app.py` + `app_modules/` (Python 3.12, pure NumPy + OpenCV + Ultralytics YOLO11n-pose + PySide6 Case Desk UI).  
**Non-negotiable contracts:** Local CPU-only, offline weights, `CameraThread.frame_ready(QImage, bool, int, int, int, list, object)` unchanged, `FallLog` 26-column CSV schema unchanged, `posture_state()` / `fallen_geometry()` / `too_close()` rules untouched (`CONTEXT.md §5`), all 48 existing tests stay green.

---

## 1. Confirmed Findings vs. Hypotheses to Measure First

### 1.1 Code-Verified Bug (Confirmed in `app_modules/tracking.py`)
Inspecting live MacBook Air logs (`runtime/logs/falls/Advaets-MacBook-Air.csv`, rows 4–5) against `tracking.py:132` confirmed a **stale `PostFallWatch` state leak across separate fall events**:
- In `PersonTracker._update_watches()` (`tracking.py:132`):
  ```python
  if track.confirmed and (track.watch is None or track.watch.recovered_at is not None):
      track.watch = PostFallWatch(t, track.history)
  ```
- `PostFallWatch.expired(t)` only returns `True` when `self.recovered_at is not None and t - self.recovered_at > WATCH_KEEP_S`.
- If a person's fall ends via `"Posture cleared"` (unconfirmed for `END_GRACE_S = 2.0 s` **without** meeting `RECOVER_S` + `RECOVER_RISE`), `track.watch.recovered_at` stays `None` and `track.watch` **never expires**.
- When that same track ID triggers a new fall seconds later, `_update_watches()` reuses the old `PostFallWatch` — directly causing row 5 (`0.4 s` duration) to inherit row 4's `longest_still_seconds = 8` and `people_nearby = 3`.
- **Fix (Phase 0):** Track `unconfirmed_since` on `Track` (or `PostFallWatch`) and expire a non-recovered `track.watch` once the track has been unconfirmed for `WATCH_UNCONFIRMED_EXPIRE_S = 2.0 s` (matching `FallLog`'s `END_GRACE_S = 2.0 s`), so every new `FallLog` event gets a clean `PostFallWatch`.

### 1.2 Confirmed Algorithmic Defects in `app_modules/fallanalysis.py` & `common.py`
1. **Unconditional `"hands"` tie-breaker:** `fall_pattern()` (`fallanalysis.py:632–640`) uses `TIE_S = 0.1 s` (~1.5 frames at 15 fps) and `if "hands" in first_parts: result["first_contact"] = "hands"`. Combined with an 85%-of-drop "landed" metric (which sits on the flat, noisy plateau of a saturating curve and favours parts that start lower), `trip` steals slips on 8/8 synthetic noise seeds (`CONTEXT.md`).
2. **Front-on foreshortening bias:** `atan2`-based or X-displacement rules treat missing horizontal spread in a front-on (0° azimuth) view as `False` instead of `Unknown`, causing front-on trips to misclassify as `collapse` (Critical).
3. **Hard-zero stillness reset & unadapted torso noise:** `PostFallWatch.update()` resets `self.still_s = 0.0` on just 2 frames above `MOVE_THRESHOLD = 0.15` torso lengths across all 17 joints equally (including noisy peripheral keypoints). For a distant person (40–50 px torso), 5 px jitter equals `0.10–0.13` torso lengths, causing false `Moved` resets.
4. **Keypoint confidence discarded:** `annotate()` (`common.py:163`) reads only `result.keypoints.xy`, ignoring `result.keypoints.conf` and `result.boxes.conf` (YOLO default `conf=0.25`).
5. **Brittle single-threshold descent & narrow `Check` path:** `descent_analysis()` uses only a 10%→90% hip-Y crossing from `"standing"`, and `priority_of()` can only reach `check` via `pattern == "controlled" and not borderline`.

### 1.3 Hypotheses Requiring Phase 0 Replay Measurement (Do Not Assume Before Measuring)
- Whether rows 1–3 (`trip`) in the 29 Nov CSV were genuine hands-out mat falls or `TIE_S` misclassifications.
- Whether `people_nearby = 4;6;7;8;9;10` was caused by YOLO's default `conf=0.25` background false positives or tracker ID fragmentation.
- Real keypoint confidence distributions on staged clips (30 s lying motionless + one staged fall per pattern at side-on and front-on views).

---

## 2. Hard Design & Safety Invariants

1. **Monotonic Safety Property (Mandatory Property Test):** Replacing any known field in a `PostFallWatch` report with `None` / `"unclear"` / `Unknown` **must never lower** `priority_of(report)`. Uncertainty never downgrades safety.
2. **15 fps Physical Resolution Budget:** At 15 fps, a 0.4–1.0 s fall spans only 6–15 frames. Therefore:
   - **Forbidden features:** impact jerk, deceleration spikes, 1-frame `0.08 s` inter-part deltas, elbow-extension angle (adds two noisy joints), and undefined composite intensity scores (`I`).
   - **Required conditioning:** compute velocities via **windowed least-squares slopes over $\ge 0.3\text{ s}$** (~5 frames at 15 fps); time part landings at **50% of drop** (steepest slope); apply a **centered 3-point median filter** at analysis time (equal lag on all joints; preserves inter-part ordering — do **not** use speed-adaptive One-Euro filtering on pattern timing).
3. **Observability Gating (Front-On Safety):** Compute view quality from standing-frame `shoulder_width / L0`. When view quality is front-on/poor, all X-axis features (`Δx_head`, `Δx_ankle`, `direction`, `sway`, horizontal `arms_out`) evaluate to **`None` (`Unknown`)**, never `False`.
4. **Ternary Logic with Honest Abstention:** Every pattern feature is ternary (`True` / `False` / `None` = `Unknown`). A pattern fires only when all required features are `True` and no disqualifier is `True`. Conflicts or `Unknown` cleanly abstain to `unclear`, and **"Why this reading?"** displays the exact rule conditions.
5. **Protected Core Rules (`CONTEXT.md §5`):** Do not modify `posture_state()`, `fallen_geometry()`, `too_close()`, or the 5-frame same-person confirmation rule. Apply confidence masking strictly inside `PoseHistory` and analysis helpers.
6. **Honest Elapsed Stillness:** `still_s` must remain honest elapsed seconds since the last verified purposeful movement (no leaky integrator that distorts the displayed `"NO MOVEMENT 16 s"` timer).
7. **Zero New Heavy Dependencies:** Pure NumPy + existing OpenCV/Ultralytics/PySide6. Do not add SciPy or Hungarian solvers.

---

## 3. Target System Architecture (4 Clean Subsystems + Measurement Rig)

```text
[Offline Rig: Phase 0]
  tools/extract_poses.py (YOLO once -> .npz cache) -> tools/replay.py (15 fps resample -> deterministic CSV)

[Live Worker Pipeline: CameraThread]
  YOLO11n-pose (conf=DET_CONF_MIN) -> boxes, box_confs, keypoints_xy, keypoints_conf
     │
     ▼
  [1] PersonTracker (tracking.py)
      • Multi-anchor gate: min(center, floor-point, hip-center) + union(last, floor-clamped predicted)
      • Fall-state-aware widened gate (1-to-1, unambiguous, ±35% lying length check)
      • MIN_TRACK_HITS = 3 gates bystanders ONLY (never delays fall streaks)
      • Expires non-recovered PostFallWatch after WATCH_UNCONFIRMED_EXPIRE_S = 2.0 s
     │
     ▼
  [2] PoseHistory & Kinematics (fallanalysis.py + kinematics.py)
      • Per-joint confidence masking (core >= 0.40, limb >= 0.35); confs optional (default None)
      • Centered 3-point median on buffered window at analysis time
      • Windowed LSQ vertical velocity (>= 0.3 s) for hips & head
      • View-independent tilt: arccos(clip(Δy / L0, -1, 1)), masked when torso < 0.35 * L0
      • 50%-crossing arrival times per part + standing-frame view-quality ratio
     │
     ▼
  [3] Core-Weighted Stillness & Ternary Pattern Classifier (fallanalysis.py)
      • Stillness: core-weighted score vs max(0.15 torso, k * measured_jitter), 0.35 s debounce,
        reset only on sustained purposeful movement (>= 1.2 s or core shift >= 0.35 torso)
      • Descent: partition-complete (sudden / gradual / unclear) using duration + peak hip velocity
      • Patterns: ternary rules (collapse / trip / slip / chest / unsteady / controlled / unclear)
     │
     ▼
  [4] Pure Monotonic Triage + Stateful Dwell (fallanalysis.py)
      • priority_of(report): pure function, monotonic under Unknown
      • PostFallWatch: immediate upgrade, 1.5 s downgrade dwell (no second dwell in FallLog)
```

---

## 4. Detailed Subsystem Specifications

### 4.1 Phase 0 — Stale-Watch Bug Fix & Decoupled Replay Rig
- **Stale-watch fix (`app_modules/tracking.py`):**
  - Track `unconfirmed_since: float | None` on `Track`.
  - When `track.confirmed` is `True`, set `track.unconfirmed_since = None`.
  - When `track.confirmed` is `False` and `track.watch is not None` and `track.watch.recovered_at is None`: start `unconfirmed_since = t` if `None`; once `t - unconfirmed_since >= WATCH_UNCONFIRMED_EXPIRE_S` (`2.0 s`), set `track.watch = None` and `track.unconfirmed_since = None`.
  - Guarantee: a new fall event after `"Posture cleared"` always creates a fresh `PostFallWatch` with `longest_still_s = 0.0` and empty `ever_nearby`.
- **Two-stage offline harness (`tools/extract_poses.py` & `tools/replay.py`):**
  - `tools/extract_poses.py`: runs `YOLO(local_weights(), task="pose")` once per video clip (offline flags set before import), saves `timestamps`, `frame_size`, `boxes`, `box_confs`, `keypoints_xy`, `keypoints_conf` into a `.npz` cache under `runtime/cache/poses/` (Git-ignored).
  - `tools/replay.py`: loads `.npz` cache, resamples to target FPS (default `15.0 fps`) using the clip's own timestamps, runs the exact `posture_state()` + `PersonTracker.update()` seam (no app changes), and writes a deterministic CSV with: `clip`, `expected_label`, `expected_people`, `confirmed`, `fall_type`, `descent_s`, `v_hip_peak`, `view_quality`, `pattern`, `initial_priority`, `max_priority`, `longest_still_s`, `id_switches`, `phantom_bystanders`, `kp_conf_p10`, `kp_conf_p50`.
  - Note: For URFD clips, evaluate **`cam0` only** (skip ceiling-mounted `cam1`, which is an out-of-scope overhead view).

### 4.2 Phase 1 — Confidence Gating & Multi-Anchor Tracker (`common.py`, `camerathread.py`, `tracking.py`)
- **Detection confidence gate (`camerathread.py`):**
  - Named constant `DET_CONF_MIN = 0.45` in `common.py` (passed to `model.predict(frame, device="cpu", conf=DET_CONF_MIN, verbose=False)`).
  - Never drop detections based on minimum keypoint count (preserves partial-body entries at frame edges).
- **Optional keypoint confidence flow (`common.py`, `tracking.py`, `fallanalysis.py`):**
  - Extract `kp_confs = result.keypoints.conf.cpu().numpy()` when available in `annotate()`.
  - Extend `PersonTracker.update(boxes, fallen, keypoints=None, states=None, timestamp=None, confs=None)` with `confs=None` default (100% backward-compatible with all existing tests).
  - Inside `PoseHistory.append()`, mask joints with `conf < CORE_KP_CONF` (`0.40` for nose `0`, shoulders `5,6`, hips `11,12`) or `conf < LIMB_KP_CONF` (`0.35` for limbs `7–10, 13–16`) to `NaN` when `confs` is provided. `posture_state()` remains untouched.
- **Bystander confirmation gate (`tracking.py`):**
  - Increment `track.hits` on every matched detection (`MIN_TRACK_HITS = 3`).
  - Tentative tracks (`hits < 3`) **still accumulate fall streaks immediately** (zero confirmation latency added).
  - Only tracks with `track.hits >= MIN_TRACK_HITS` are passed into `PostFallWatch.update_bystanders()` (`others_all`), preventing 1–2 frame transient detections from polluting `ever_nearby` / `people_nearby`.
- **Multi-anchor, fall-state-aware matching gate (`tracking.py`):**
  - Maintain EMA center/hip velocity `(vx, vy)` per track (`alpha = 0.35`), **clamping predicted Y to `<= track.floor_y`** (highest observed bottom-edge Y) so prediction never overshoots below the floor on impact.
  - Anchor shift = `min(center_shift, floor_point_shift, hip_center_shift)` normalized by larger box diagonal (the bottom-center floor point barely moves during a fall).
  - Evaluate gate against the **union** of last-observed box/anchors and floor-clamped predicted box/anchors.
  - For tracks actively transitioning (`streak > 0` or `watch is not None`), widen the unambiguous fallback gate (`FALL_CENTER_SHIFT = 0.55`) **only if**:
    1. One-to-one match with a single unambiguous candidate (if >1 candidate qualifies, do not force-match).
    2. Lying box long-side is within `±35%` of the track's prior standing box height (when standing height is known).
    3. Never copy `PostFallWatch` across distinct track IDs.

### 4.3 Phase 2 — Core-Weighted Stillness & Adaptive Noise Floor (`fallanalysis.py`)
- **Core vs. limb movement score (`movement_score()`):**
  - Core joints: `CORE_JOINTS = (0, 5, 6, 11, 12)` (weight `1.0`).
  - Limb joints: `LIMB_JOINTS = (7, 8, 9, 10, 13, 14, 15, 16)` (weight `0.5`, included only when `conf is None or conf >= 0.45`).
  - Compare 0.5 s mean poses separated by `MOVE_SPAN_S = 1.0 s` (existing window). Compute `core_shift` (second-largest core displacement, or largest if only 2 core joints visible) and `limb_shift` (second-largest high-conf limb displacement).
- **Adaptive jitter floor:**
  - Estimate `jitter_torso` from the median frame-to-frame core-joint jitter over the recent 1.5 s window (normalized by `body_scale()`), clamped to `[0.0, 0.20]`.
  - Adaptive threshold: `core_thresh = max(MOVE_THRESHOLD, JITTER_MULT * jitter_torso)` (`MOVE_THRESHOLD = 0.15`, `JITTER_MULT = 2.5`; limb threshold `max(0.22, JITTER_MULT * jitter_torso)`).
  - Verified movement frame = `core_shift >= core_thresh` OR (`>= 2` high-conf limbs `>= limb_thresh`).
- **Time-based debounce & honest `still_s` (`PostFallWatch.update()`):**
  - Track `move_run_s` (elapsed seconds of consecutive verified-movement frames, instead of raw frame count `above >= 2` which depends on FPS).
  - `MOVE_SUSTAIN_S = 0.35 s`: once `move_run_s >= 0.35 s`, person is `moving` (`moved = True`, `last_move_t = t`).
  - **Honest stillness reset:** brief twitches (`< 0.35 s`) never reset `still_s`. `still_s` resets to `0.0` only on **sustained purposeful movement**: `move_run_s >= PURPOSEFUL_MOVE_S` (`1.2 s`) OR `core_shift >= 0.35` torso lengths.
  - Otherwise, while seen and not in sustained movement, `still_s += dt` (honest elapsed seconds, gaps capped at `MOVE_MAX_GAP_S = 0.5 s`).
- **Named per-pattern stillness thresholds:**
  - `STILL_CRITICAL_BY_PATTERN = {"default": 15.0}` (uniform `15.0 s` baseline; tunable per pattern after Phase 0 replay without changing logic).
  - `COLLAPSE_STILL_S = 4.0` (post-landing stillness required for a `collapse` pattern to escalate to `critical`, avoiding false Critical on a normal 1.5 s landing pause).

### 4.4 Phase 3 — Pure Kinematics Module & Ternary Pattern Classifier (`app_modules/kinematics.py`, `fallanalysis.py`)

Create `app_modules/kinematics.py` (pure NumPy, zero Qt imports):

1. **`median_filter_3(arr)`:** Centered 3-point NaN-aware median across time on buffered `PoseHistory` arrays (`n × 17 × 2`) at analysis time. Preserves identical phase lag across all joints and removes 1-frame spikes.
2. **`windowed_slope(times, values, min_window_s=0.30)`:** Computes causal/centered ordinary least-squares slope over windows spanning at least `0.30 s` (~5 frames at 15 fps), cutting velocity noise by ~4× vs. adjacent finite differences.
3. **`torso_tilt_deg(joints, l0)`:** View-independent tilt from vertical:
   $$\theta = \arccos\!\left(\text{clip}\!\left(\frac{y_{\text{hip}} - y_{\text{shoulder}}}{L_0},\; -1,\; 1\right)\right) \cdot \frac{180}{\pi}$$
   where $L_0$ is standing torso length (`body_scale()`). Masked to `NaN` when projected image torso length $< 0.35\,L_0$ (extreme foreshortening).
4. **`view_quality(samples, l0)`:** Computes median standing-frame `shoulder_width / L0`:
   - `<= VIEW_SIDE_MAX` (`0.42`): `"side_on"` (X-axis features fully observable).
   - `>= VIEW_FRONT_MIN` (`0.60`): `"front_on"` (X-axis features **unobservable → `None` / `Unknown`**).
   - Between: `"oblique"` (X-axis features observable only with stronger margin).
   - No standing shoulders visible: `"unknown"` (X-axis features `Unknown`).
5. **`crossing_time_50(times, ys, y_start, y_end, min_drop)`:** Linearly interpolated time when a body part crosses **50%** of its own drop (where slope is steepest and timing error is minimized), returning `None` if drop `< min_drop` (`0.4` torso).

#### Partition-Complete Descent Classification (`descent_analysis()` — Zero Coverage Gaps)
- Keep `TYPE_SETTLE_S = 1.5 s` and final-3-frame floor median (preserves Discord first-alert latency).
- Detect `start_posture`: `"standing"` (upright standing frames present), `"sitting"` (upright torso $\theta < 35^\circ$ with low hip height above ankles), or `"unknown"`.
- Compute `descent_s` (10%→90% crossing on 3-point median-filtered hip Y, divided by `DESCENT_SHARE = 0.65`) **and** `v_hip_peak` (peak downward windowed LSQ hip velocity over `>= 0.30 s`) **and** `omega_peak` (peak windowed LSQ torso tilt velocity).
- **Exhaustive partition (no gap):**
  - If no upright/seated pre-frames, or `drop < MIN_DROP_TORSOS` (`0.6`), or no complete crossing, or frame gap `> MAX_FRAME_GAP_S` (`0.75 s`) → **`unclear`** (with `type_note`).
  - Else if `v_hip_peak < GRADUAL_MAX_V` (`1.25 torso/s`) AND (`omega_peak is None or omega_peak < GRADUAL_MAX_OMEGA` (`65 deg/s`)) → **`gradual`** (catches slow sit-then-roll descents even if the final roll took `0.9 s`!).
  - Else if `descent_s < SUDDEN_MAX_S` (`1.5 s`) → **`sudden`**.
  - Else → **`gradual`**.
  - Set `borderline = (1.0 <= descent_s <= 2.0)`.

#### Ternary Pattern Rules (`fall_pattern()` & `gradual_pattern()`)
Every feature is explicitly `True`, `False`, or `None` (`Unknown`). Remove the unconditional `"hands"` tie-break completely.

- **Sudden patterns (`trip`, `slip`, `collapse`, `unclear`):**
  - Compute 50%-crossing times for `hips`, `knees`, `hands`, `upper` on 3-point median-filtered tracks.
  - A part strictly leads another only if it crosses 50% earlier by at least `LEAD_MIN_S = 0.08 s` (on observable drops).
  - On `front_on` / `unknown` views: set `direction = None`, `arms = None`, `ankle_slide = None` (`Unknown`).
  - **Rules (conflict or missing required feature → `unclear`):**
    1. **`collapse`:** Positive vertical-crumple evidence required — (`knees` or `upper` leads `hips` OR simultaneous vertical drop within `0.08 s`) AND (on observable view: `arms is False` AND `|Δx_hip| < 0.45 torso`; on `front_on` view: **only** if `knees` clearly leads `upper`/`hips` in Y and compact vertical drop — **never** solely from `arms is Unknown`!).
    2. **`trip`:** Observable view (`side_on` or `oblique`) AND `direction == "forward"` AND (`hands` leads `hips` OR `arms is True`) AND `ankle_slide is not True`.
    3. **`slip`:** Observable view (`side_on` or `oblique`) AND (`direction == "backward"` OR (`hips` leads `upper` AND `ankle_slide is True`)) AND not conflicting with `trip`.
    4. Else **`unclear`** (`(sudden, pattern unclear)`), with explicit signs in `pattern_detail()` (including `"camera angle front-on"` when X-features were gated).
- **Gradual patterns (`chest`, `unsteady`, `controlled`, `unclear`):**
  1. **`chest`:** Wrist within `0.40 torso` of chest for `>= 1.2 s` **AND** simultaneous forward torso slump ($\theta \ge 15^\circ$) or progressive deceleration into the descent (suppresses upright phone/cup false positives).
  2. **`unsteady`:** Observable view AND (`sway is True` on 3-point median-filtered hip X OR `reaching is True` for `>= 0.6 s`).
  3. **`controlled`:** `start_posture == "standing"` AND `v_hip_peak <= 1.25 torso/s` AND (`omega_peak is None or omega_peak <= 60 deg/s`) (or verified seated plateau `>= 0.6 s`).
  4. Else **`unclear`**.

### 4.5 Phase 4 — Pure Monotonic `priority_of()` & Hysteresis Dwell (`fallanalysis.py`)
- **`priority_of(report)` stays 100% pure (zero hidden state):**
  1. **`recovered`:** `report["status"] == "recovered"`.
  2. **`critical`:**
     - `report["status"] == "still"` (i.e. `still_s >= STILL_CRITICAL_BY_PATTERN.get(pattern, 15.0)`), OR
     - `report["critical"] and report["status"] != "moving"`, OR
     - `report["pattern"] == "collapse" and report["still_s"] >= COLLAPSE_STILL_S and report["status"] != "moving"` (`4.0 s`), OR
     - `report["pattern"] == "chest" and (report["still_s"] >= 8.0 or report["fall_type"] == "sudden")`.
  3. **`check` (positive benign evidence ONLY — never on uncertainty):**
     - `report["fall_type"] == "gradual"` AND `report["pattern"] == "controlled"` AND `not report["borderline"]` AND `report.get("start_posture") == "standing"` AND `not report.get("no_response")`.
  4. **`urgent`:** Everything else (`trip`, `slip`, `unsteady`, standalone `chest` while moving, `sudden/unclear`, `gradual/unclear`, `fall_type == "unclear"`, `borderline` controlled, or `no_response`).
- **Monotonicity check:** Notice that replacing ANY known field (`fall_type`, `pattern`, `start_posture`, `borderline`, `status`) with `None` / `"unclear"` can ONLY move a case from `check` → `urgent` or keep it at `urgent`/`critical` — it can **never** move `critical` → `urgent` or `urgent` → `check`!
- **Stateful Downgrade Dwell (`PostFallWatch`):**
  - Store `self._priority_held` and `self._downgrade_since` on `PostFallWatch`.
  - Upgrades (`check` → `urgent` → `critical`, or any → `recovered`) apply **immediately**.
  - Downgrades (e.g. `critical` → `urgent` when movement resumes) require `PRIORITY_DWELL_S = 1.5 s` of continuous lower raw priority before committing, eliminating UI/banner flicker. `FallLog.priority_now()` adds no second dwell.

---

## 5. Phased Implementation Plan for Codex / Claude Code

Execute strictly one phase at a time. Every phase must leave `git diff --check`, `compileall`, and all existing + new `unittest` tests green, with `frame_ready` (`object`) and the 26-column CSV schema untouched.

| Phase | Scope & Files | Required Verification | One-Line Commit Summary |
|---|---|---|---|
| **Phase 0** | Fix stale `PostFallWatch` leak in `tracking.py` (failing test first); add `tools/extract_poses.py` + `tools/replay.py` (`.npz` pose cache + 15 fps resampling + deterministic CSV) + synthetic harness test in `tests/test_replay_harness.py`. | Failing-first stale-watch test passes; two replays of the same `.npz` cache yield byte-identical CSVs; all existing 48 tests pass. | `fix(tracking): expire stale PostFallWatch on posture clear and add offline pose replay harness` |
| **Phase 1** | Add `DET_CONF_MIN` in `common.py`/`camerathread.py`, optional `confs=None` in `PersonTracker.update()`, `PoseHistory` confidence masking, `MIN_TRACK_HITS = 3` for bystanders only, and multi-anchor fall-state-aware gate with floor-clamped prediction in `tracking.py`. | New `tests/test_tracking_v2.py`: transient 1–2 frame detections never enter `ever_nearby`; single ID survives standing-to-fall at 15 & 30 fps with 2-frame dropout; no ID swap with two people 1.5 torsos apart. | `feat(tracking): add confidence gating, bystander hit confirmation, and multi-anchor fall tracking` |
| **Phase 2** | Upgrade `movement_score()` and `PostFallWatch.update()` in `fallanalysis.py`: core-weighted movement, adaptive jitter floor (`max(0.15, 2.5 * jitter)`), `0.35 s` time-based debounce, honest `still_s` reset only on sustained purposeful movement (`1.2 s` or `0.35` torso core shift), and `STILL_CRITICAL_BY_PATTERN`. | New `tests/test_stillness_v2.py`: still+jitter at 40/80/160 px torsos reaches 15 s; 0.2 s twitch does not reset `still_s`; 1.2 s purposeful movement resets `still_s`; `report()` keys preserved. | `feat(analysis): add core-weighted adaptive stillness detection with time-based debounce` |
| **Phase 3** | Add pure-NumPy `app_modules/kinematics.py` (3-pt median, `>= 0.3 s` LSQ slope, `arccos` tilt with `0.35 * L0` mask, 50% crossing, view-quality ratio); upgrade `descent_analysis()`, `fall_pattern()`, and `gradual_pattern()` in `fallanalysis.py` to partition-complete descent + ternary rules with front-on abstention. | New `tests/test_kinematics_v2.py`: unit tests for lag/noise/front-on tilt/NaNs + synthetic matrix `{collapse, slip, trip, sit-down, controlled} × {0°, 45°, 90°} × {15, 30 fps} × 8 seeds` with **0 confident mislabels** (8/8 synthetic slips pass as `slip`, not `trip`). | `feat(analysis): add kinematics module, 50% crossings, view-quality gating, and ternary pattern rules` |
| **Phase 4** | Upgrade `priority_of()` (pure, monotonic, positive-evidence `Check`, `COLLAPSE_STILL_S = 4.0 s`) + `1.5 s` downgrade dwell in `PostFallWatch`; add exhaustive monotonic safety property test; record tuned constants & evidence in `CONTEXT.md`, `HANDOFF.md`, `README.md`. | New `tests/test_triage_v2.py`: purity test, 1.5 s downgrade dwell test, exhaustive monotonic safety property test; full `unittest` + `compileall` + `git diff --check` green. | `feat(triage): add monotonic priority rules, downgrade dwell hysteresis, and safety property tests` |

---

## 6. Post-Implementation Hardware Calibration Checklist (User-Run)

After Phase 0 is merged (and again after Phase 4):
1. Record a minimal local calibration set on your MacBook Air (kept out of Git under `data/videos/staged/`):
   - 1× 30 s motionless lying clip (verifies `Critical` stillness at 15 s).
   - 1× slow controlled sit-then-lie clip (verifies `Check` priority).
   - 1× staged trip, 1× staged slip, 1× staged collapse at **side-on (90°)** and **front-on (0°)** views.
2. Run `tools/extract_poses.py` once to build `.npz` caches, then run `tools/replay.py` before and after Phases 1–4 to verify zero confident mislabels, reduced `id_switches`, zero `phantom_bystanders`, and clean `Check` / `Urgent` / `Critical` separation.
