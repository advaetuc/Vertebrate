# VERTEBRATE — System Context and Agent Maintenance Guide

**Role:** Repository-specific source of truth for engineers and coding agents.  
**Active application:** `app.py` (launcher) + the `app_modules/` package.  
**Reconciled:** 2026-11-29 through Case Desk Phase 6 and Fall Engine v2 Phases 0-3; demo identities added 2026-12-21.\
**Handoff state:** see `HANDOFF.md` (status, open items, next steps).

This document describes the inspected workspace. It distinguishes active code
from archived code and planned work. If this document and the implementation
disagree, inspect the implementation and update this file in the same change.
Historical prompts, reports, and claims are not proof of current behavior.

---

## 1. EXECUTIVE PROJECT SUMMARY

### Core project idea

VERTEBRATE is a local desktop fall monitor for **Windows and macOS**. It uses
Ultralytics YOLO11n pose estimation on a live webcam, confirms a fall per
person, then analyses it: how the person fell (sudden or gradual, and the
pattern), whether they move afterwards, and who is around them. The result is a
priority (Critical / Urgent / Check / Recovered) shown in the window, written
to a per-device fall log, and optionally sent to caregivers on Discord. A local
siren can ring after a user-set delay.

Everything runs offline on the CPU. Webcam frames stay on the device, except
that with **Record and send fall video** on (the default) the camera is recorded
in rolling segments under `runtime/cache/recordings/`, segments without a fall
are deleted, and a fall's recording is compressed and sent to the caregivers'
Discord channel. The only optional network use is the Discord alerts (text,
plus that video). The intended
audience is developers and demonstrators evaluating a vision prototype; it is
**not a medical device** and its patterns are not diagnoses.

`app.py` only applies the theme and opens `MainWindow`; all code lives in
`app_modules/`. The former tracker-based state machine, schemas, storage,
evaluation pipeline and GUI were removed. A legacy ZIP is available in some
local workspaces under `.archive/`.

### Business logic and domain rules

**Fallen posture.** For each detected person in each processed frame,
`posture_state()` (`common.py`) returns `too_close`, `fallen` or `standing`:

1. **Too close** (checked first, never counts as a fall): the box covers more
   than `TOO_CLOSE_AREA` = 0.45 of the frame, or spans the full frame height
   (top and bottom within `EDGE_PX` = 4 px of the edges).
2. **Fallen** if either predicate holds (`fallen_geometry()`):
   - box width / height > `1.2` (positive height) **and** the lower body is
     visible (any hip and any knee or ankle), so a head-and-shoulders close-up
     is not "wide";
   - mean image Y of shoulders 5, 6 > mean image Y of hips 11, 12 + `20` px.
3. Otherwise **standing**.

Image Y increases downwards. A missing, non-finite or zero joint disables the
spine predicate for that person. Posture uses no keypoint-confidence cutoff
(YOLO reports undetected joints as 0, 0); the model only returns person boxes
with confidence ≥ `DET_CONF_MIN` = 0.45 (`common.py`, passed to
`model.predict(conf=…)`).

**Per-person confirmation** (`tracking.py`). `PersonTracker` (pure NumPy)
links each detection to a person ID across frames: greedy matching by box IoU ≥
`0.2`, or an anchor shift ≤ `0.35` of the larger box diagonal (best IoU first,
then nearest anchor). The anchor shift is the smallest move of the box centre,
the floor point (bottom centre, which barely moves in a fall) or the hip
centre, and each track is compared at its last box and at a predicted box:
the EMA of its centre velocity (`VELOCITY_ALPHA` = 0.35, at most
`PREDICT_MAX_S` = 0.5 s ahead), with the box bottom never below the lowest
bottom seen (`floor_y`). A track that is falling (`streak > 0`) or watched
after a fall and found no match gets a widened gate (`FALL_CENTER_SHIFT` =
0.55) only for a one-to-one candidate (exactly one detection qualifies and it
qualifies for no other such track) whose long side is within ±35 % of the
person's standing box height (`stand_h`, when known). A new ID never inherits
a watch. Each person has their own streak: a fallen frame adds one
(capped at five), a detected non-fallen frame resets it, a missed frame leaves
it.

**Partly visible people.** After a fall the legs (or the head) may be hidden,
and the pose model then switches between a box around the whole body and a box
around only the visible joints, or returns both in one frame. Three rules keep
that one person and one fall (`tracking.py`):
- *Same-person duplicates:* in one frame, a box ≥ `DUP_CONTAIN` = 0.8 inside
  another whose shared joints (≥ 3) are within `DUP_KP_TORSOS` = 0.25 torso is
  the same person (`same_person_duplicates()`): the detection with more
  visible joints is used, the other gets the same `Track` and changes nothing;
  `annotate()` draws and counts it once. Boxes without joints are never merged;
  two people one behind the other have joints apart and are not merged.
- *Joint matching:* each track remembers where each joint was last seen
  (`Track.joints`, within `JOINT_MEMORY_S` = 1 s). A detection whose ≥
  `POSE_MIN_JOINTS` = 4 shared joints have a median distance ≤
  `POSE_MATCH_TORSOS` = 0.5 torso from them (or from them moved by the
  prediction) matches whatever its box shape, and such matches are taken
  first.
- *Unjudged posture:* a `standing` result with no hip-and-leg pair visible
  and a torso that is not upright (`posture_unjudged()`, e.g. lying with the
  legs hidden: the wide-box rule needs the legs) is no evidence either way:
  the streak is kept, as for a missed frame, and the history stores the
  sample as `"partial"` (never a standing or sitting frame for the analysis,
  `posture_now` or recovery; label `Partly visible`). An upright torso with
  hidden legs (standing behind furniture) still resets the streak.
  `posture_state()` itself is unchanged. After `TRACK_MAX_MISSES` = 15 missed frames the ID is dropped. A person is
**confirmed** at five consecutive fallen frames and stays confirmed through up
to `ALERT_HOLD_MISSES` = 3 missed frames. The alert is on while at least one
person is confirmed; fallen frames from different people never add up. IDs
restart with each camera session and identify a track, not who the person is.
`Track.hits` counts matched frames; a track with fewer than `MIN_TRACK_HITS` =
3 is tentative: its fall streak grows at once, but it is never passed to
anyone's bystander analysis, so 1-2 frame false detections never count as
people nearby.

**Helper exemption.** A person who came near a fallen person while standing
(a bystander) and now kneels or crouches beside them does not grow a fall
streak while their torso stays upright (`Track.helping`, label "Helping"). A
helper who ends up lying down is counted as a fall as usual.

**Fall analysis** (`fallanalysis.py`, details in section 2): movement after the
fall, people around, sudden vs gradual, the fall pattern, and the priority.

This detects and describes posture, not its cause. Lying down on purpose,
rotated or overhead cameras, occlusion, proportions and pose errors affect it.
Every pattern is camera analysis of a 2D image; the alerts say "not a medical
diagnosis". The thresholds were checked on synthetic stick-figure falls only.

---

## 2. SYSTEM ARCHITECTURE & DATA FLOW

### High-level architecture

A local desktop monolith with three threads and Qt signal boundaries (plus the
fall-video writer and compressor threads, see *Fall video*):

- **Camera thread** (`CameraThread`, a `QThread`): owns the OpenCV camera, the
  YOLO model, inference, posture, annotation, per-person tracking and the whole
  fall analysis.
- **GUI thread**: owns `MainWindow` and every widget, the fall log, the alarm,
  the location feed and the first-alert timing.
- **Discord sender thread** (`DiscordNotifier`, a daemon thread with a queue):
  posts alerts so a slow network never blocks the window.

The camera thread emits `frame_ready(QImage, bool, int, int, int, list, object)`:
the detached annotated frame, the alert state, the leading person's streak and
ID, the number of people, the confirmed person IDs, and `tracker.aftermath()`
— `{person ID: report}` for everyone watched after a fall. **The last argument
must stay `object`** (see "Hand-off of the analysis to the window"). Queued
delivery runs `MainWindow.show_frame()` on the GUI thread. `stats_ready(float,
float, int)` sends the frame rate once a second; `error(str)` reports failures.
There is no database, authentication, microservice or cloud tier.

| Responsibility | Code | State |
|---|---|---|
| Posture rules | `common.py`: `posture_state()`, `fallen_geometry()`, `too_close()` | None; frame-local |
| Annotation (video labels) | `common.py`: `annotate()`, `watch_label()`, `bystander_label()` | Current frame only |
| Per-person tracking | `tracking.py`: `PersonTracker`, `Track` | IDs, streaks, pose history, post-fall watch; worker-owned |
| Fall analysis | `fallanalysis.py`: `PoseHistory`, `PostFallWatch`, `descent_analysis()`, `fall_pattern()`, `gradual_pattern()`, `priority_of()` | Per track, worker-owned |
| Camera/inference | `camerathread.py`: `CameraThread.run()` | Capture, model, tracker, frame-rate meter |
| Fall video | `recorder.py`: `FallRecorder`, `compress_clip()`, `ClipMatcher`, `clear_cache()` | Segments, clips, cache |
| Fall log | `falllog.py`: `FallLog`; `falllogdialog.py`: `FallLogDialog` | Ongoing event; CSV per device |
| Alarm | `alarmsound.py`: `AlarmSound`; `MainWindow.check_alarm()` | Ringing flag |
| Location | `locationfeed.py`: `LocationFeed` | Latest fix per source |
| Caregiver alerts | `caregivers.py`: `DiscordNotifier`, `CaregiverDialog` | Queue, settings |
| Desktop UI | `mainwindow.py`: `MainWindow`; `videoview.py`, `urgencymeter.py`, `stattile.py`, `logomark.py` | UI state, timers, worker lifecycle |

The model and camera are constructed in `CameraThread.run()` and the camera is
released in its `finally` block. Stop uses `requestInterruption()`, observed
between blocking reads/inference; after five seconds the UI shows a wait
message and never forcibly terminates the thread.

### Core technology stack

`requirements.txt` pins direct Windows x64 CPU dependencies;
`requirements_macOS.txt` the same for macOS (PyTorch unpinned there).
`requirements-win-cpu.lock` is the 48-distribution hash lock retained from the
former full project environment and includes packages no longer required.

| Technology | Version | Role |
|---|---|---|
| Python | 3.12 | Language/runtime |
| Ultralytics | 8.3.203 | Local model loading and pose inference |
| YOLO11n pose weights | v8.3.0 asset | Person boxes and 17 COCO keypoints |
| PyTorch / torchvision | 2.8.0+cpu / 0.23.0+cpu (Windows) | CPU inference |
| NumPy | 2.2.6 | Geometry, tracking, analysis |
| opencv-python | 4.12.0.88 | Camera, drawing, color conversion |
| PySide6 / Qt | 6.9.2 | Window, QThread, signals, timers, positioning, serial, multimedia |

Inference explicitly uses the CPU. Install `opencv-python` only, never headless
or contrib variants alongside it. Measured on a MacBook Air (25 Nov 2026):
15 fps median, about 47 ms per frame, 1280×720.

### Fall analysis

All of it runs in the camera thread, per tracked person, from that person's
pose history. Distances are in **torso lengths** (shoulder centre to hip
centre) so near and far people compare. Every threshold is a named constant at
the top of its section in `fallanalysis.py`.

**Pose history (phase 0).** `PersonTracker.update(boxes, fallen, keypoints,
states, timestamp)` appends each matched person's keypoints (NaN = not
visible), box and posture state to `Track.history` (`PoseHistory`), a ring
buffer of the last `HISTORY_SECONDS` = 8 s (capped at 480 samples). A missed
frame adds nothing; it only trims. `body_scale()` = median torso length,
preferring standing frames; `scale_source()` says whether it came from
`standing`, `lying` or a box-height guess. `annotate(..., timestamp)` passes the
camera thread's `time.monotonic()` frame time. `FrameRateMeter` measures the
rate the detector processes (can exceed the displayed rate); each session
appends a row to `runtime/logs/performance/<device>.csv`, and the terminal
prints `[performance] …` every 10 s.

**Keypoint confidence (Fall Engine v2 Phase 1).** `annotate()` passes each
person's 17 keypoint confidences to `PersonTracker.update(..., confs=)`
(optional; `None` = as before). `visible_joints()` / `PoseHistory.append()`
then store as NaN core joints (nose, shoulders, hips) below `CORE_KP_CONF` =
0.40 and limb joints (elbows, wrists, knees, ankles) below `LIMB_KP_CONF` =
0.35; eyes and ears and NaN confidences are not gated. `PoseSample.confs`
keeps the raw confidences. This affects the analysis and the hip anchor only;
`posture_state()` still sees every joint.

**Post-fall watch (phase 1).** `PostFallWatch` starts on a track when its fall
is confirmed (again, if the person had got up). `movement_assessment()` (Fall
Engine v2 Phase 2) compares the average pose of the last 0.5 s with the average
1 s earlier, in torso lengths. Core joints (nose, shoulders, hips): the
second-largest move (the larger of two when only two are visible) must reach
`max(MOVE_THRESHOLD 0.15, JITTER_MULT 2.5 × jitter)`; or two limb joints must
each reach `max(LIMB_MOVE_THRESHOLD 0.22, 2.5 × jitter)`. Limb joints with a
known confidence below `LIMB_MOVE_CONF` = 0.45 are ignored. Jitter = median
frame-to-frame core-joint move over the last `JITTER_WINDOW_S` = 1.5 s, capped
at 0.20. Movement frames must run for `MOVE_SUSTAIN_S` = 0.35 s (time, not
frames) to count as moving (`moved`, `last_move_t`, `moved_after_critical`).
`still_s` is honest elapsed time since the last purposeful movement: it resets
only when a run lasts `PURPOSEFUL_MOVE_S` = 1.2 s, or reaches 0.35 s with a
core move ≥ `PURPOSEFUL_CORE_SHIFT` = 0.35; otherwise it keeps counting,
through twitches too. Movement in the first `LANDING_S` = 1.5 s after
confirmation is the landing and is ignored. Still time grows only on frames
where the person is seen and can be judged (gaps capped at 0.5 s); still ≥
`STILL_CRITICAL_BY_PATTERN` (15 s for every pattern for now) = critical.
`movement_score()` (the old single score) remains for other callers. Got up =
posture standing for ≥ 1 s with the hips ≥ 0.8 torso lengths above their height
at confirmation. The watch is kept 10 s after recovery, then removed. A watch
whose person stops being confirmed without getting up ("Posture cleared") is
removed once they have been unconfirmed for `WATCH_UNCONFIRMED_EXPIRE_S` = 2 s
(`tracking.py`, equal to `END_GRACE_S`), so their next fall starts a fresh watch
instead of inheriting the old stillness, bystanders and confirmation time.
`Track.unconfirmed_since` holds when that started; a re-confirmation within
2 s keeps the same watch.

**People around (phase 2).** `update_bystanders()` runs every frame for each
watched person with everyone else seen in that frame. Distance = floor point to
floor point (bottom centre of each box) in torso lengths. If the fallen person's
scale came from standing frames (`scale_reliable`), the unit is their torso and
people whose torso differs more than `DEPTH_RATIO` = 2× are skipped (different
distance from the camera); otherwise (already lying when first seen) the unit
is the other person's own torso and the depth check is skipped, because a torso
lying towards the camera looks short. A new bystander must be standing when
first seen. Nearby ≤ 6; with them ≤ 2.5 for ≥ 2 s (`helpers`, `helped_at`);
coming over = distance dropped ≥ 1 within 2 s; `no_response` = someone nearby
≥ 20 s and nobody with them or coming over. A kneeling helper given a new tracker
ID takes over the vanished bystander's entry (≤ 1.5 s, ≤ 1.5 torso lengths).
`PersonTracker.helper_ids()` feeds the helper exemption (section 1).

**Kinematics (Fall Engine v2 Phase 3).** `kinematics.py` is pure NumPy (no Qt,
no other app module): `median_filter_3()` (centred 3-point NaN-aware median;
a missing value stays missing; the same one-frame lag for every joint),
`windowed_slope()` (least-squares slope over a centred window of ≥ 0.3 s,
counting one frame interval per sample: 5 frames at 15 fps, 9 at 30 fps),
`torso_tilt_deg()` (`arccos(clip(Δy / max(l0, on-screen length), -1, 1))`;
None below 0.35 l0 on screen), `view_quality()` (median standing shoulder width
/ l0: ≤ 0.42 `side_on`, ≥ 0.60 `front_on`, between `oblique`, else `unknown`)
and `crossing_time_50()`. The analysis runs on median-filtered joints.

**Sudden vs gradual (phase 3).** `descent_analysis()` times the hip centre's
drop: start level = median of the highest hip positions in `standing` frames
(or, without any, upright `sitting` frames: torso < 35° from vertical with the
hips < 1 torso above the ankles; `start_posture`), floor level = median of the
last 3 frames. The last complete 10 % → 90 % crossing is timed with
interpolation and divided by `DESCENT_SHARE` = 0.65. Also `v_hip_peak` (peak
downward least-squares hip speed, torso/s) and `omega_peak` (peak tilt speed,
deg/s, from frames tilted ≥ `TILT_RATE_MIN_DEG` = 20°: near upright arccos is
ill-conditioned) from 10 % − 0.3 s to 90 % + 0.3 s, and `view_quality`.
Partition (every case gets one type): not seen upright, drop < 0.6 torso, no
complete crossing or a frame gap > 0.75 s → `unclear` with a reason
(`type_note`); else `v_hip_peak` < `GRADUAL_MAX_V` = 1.25 and (`omega_peak`
unknown or < 65) → `gradual`; else < 1.5 s → `sudden`; else `gradual`.
Borderline 1–2 s. Measured at confirmation and again for `TYPE_SETTLE_S` =
1.5 s, then fixed (`type_final`). The report adds `start_posture`,
`v_hip_peak`, `omega_peak` and `view_quality`.

**Sudden-fall patterns (phase 5A, ternary since Fall Engine v2 Phase 3).**
`fall_pattern()` looks from the hips' 10 % time − 0.4 s to the 90 % time +
0.6 s. Each part (`PARTS`: hips, knees, hands = wrists, upper = nose +
shoulders) is timed when it passes 50 % of its own drop (it must drop ≥ 0.4
torso); a part leads another only when ≥ `LEAD_MIN_S` = 0.08 s earlier
(`first_contact` = the part that leads all others; no tie-break). Every
observation is True / False / None. Sideways observations (`direction`,
`arms`, `ankle_slide`) are None on a `front_on` or `unknown` view and need
`OBLIQUE_MARGIN` = 1.25 more evidence on an oblique one. Arms out = a wrist
≥ 0.8 torso from the shoulder–hip segment on ≥ 2 frames; direction from the
nose's facing side and where the head ends up; feet slid = ankles moved ≥ 0.5
torso (≤ 0.25 = stayed). Rules (more than one match → `unclear`): `collapse` =
knees or upper before the hips (or all together), arms not out, hips moved
< 0.45 torso; on a front-on/unknown view only when the knees clearly lead both
the hips and the upper body (never from unknown arms). `trip` = observable,
forwards, hands before the hips or arms out, feet did not slide. `slip` =
observable, backwards, or hips before the upper body with the feet sliding.
Else `unclear`; `pattern_detail()` then says when the camera angle hid
sideways movement.

**Gradual-fall patterns (phase 5B, revised in Fall Engine v2 Phase 3).**
`gradual_pattern()` looks from 3 s before the descent to 0.5 s after it, in
order: `chest` = a wrist within 0.40 torso of the chest spot (35 % of the way
from shoulders to hips) held ≥ 1.2 s, with the torso leaning ≥ 15° while the
hand is there before the descent, or (observable views) sideways walking
slowing to half its speed into the descent; `unsteady` = observable view and
the median-filtered hips zigzag sideways (≥ 2 reversals of 0.2 torso) or an
arm out ≥ 0.6 s before half-way down; `controlled` = started standing,
`v_hip_peak` ≤ 1.25 and tilt speed unknown or ≤ 60°/s, or hips resting ≥ 0.6 s
part-way down; else `unclear`. `chest_s`, `sway`, `reaching`, `sat_first` and
`smooth` are still reported.

**Priority (Fall Engine v2 Phase 4).** `priority_of(report)` is pure (reads
the dict only, no state, never changes it). First match wins:

| Priority | When |
|---|---|
| `recovered` | `status == "recovered"` (got up) |
| `critical` | `status == "still"` (still ≥ 15 s), or `critical` earlier and not `moving` now; a `collapse` still ≥ `COLLAPSE_STILL_S` (4.0 s) and not moving; a `chest` still ≥ `CHEST_STILL_S` (8.0 s) and not moving |
| `check` | Positive benign evidence only: `fall_type == "gradual"`, `pattern == "controlled"`, `borderline` known False, `start_posture == "standing"`, `no_response` known False and the `critical` flag known |
| `urgent` | Everything else: trip, slip, unsteady, chest or collapse while moving or not yet still long enough, any unclear type or pattern, borderline, nobody responded, any unknown field |

Blueprint §7.3 resolved: the unreachable `fall_type == "sudden"` clause of the
chest rule is dropped (`chest` comes only from `gradual_pattern()`), and a
chest fall is no longer Critical while the person moves. Unknown (`None`) for
`borderline`, `no_response` or the `critical` flag never opens `check` (a
plain `not` would read `None` as benign). `critical_basis(report)` (pure):
`"stillness"` (status still, or the earlier critical flag while not moving),
`"kinetics"` (critical only through the collapse / chest rules), else `None`.

**Monotonic safety (tested exhaustively in `tests/test_triage_v2.py`).**
Over every combination of fall type, pattern, start posture, borderline,
status, still time, critical flag and nobody-responded, replacing one known
field with `None` / `"unclear"` never turns `urgent` or `critical` into `check`
or `recovered`, never lowers a stillness-based `critical` (when the field is
not the stillness evidence itself), and lowers a pattern-driven `critical` only
to `urgent`. States the watch cannot produce (`status == "still"` without the
critical flag) are skipped.

**Downgrade dwell.** `PostFallWatch.report()` applies `held_priority()`:
upgrades and `recovered` apply at once; a lower raw priority must hold for
`PRIORITY_DWELL_S` (1.5 s) without going back up before the reported
`priority` drops (re-escalation restarts the wait). Reporting twice at the same
time gives the same answer. `FallLog.priority_now()` adds no second dwell.
`moved_after_critical` is now set only by the purposeful movement that also
resets `still_s`, so a brief stir does not contradict a still-Critical person.

`PRIORITY_STYLE` maps each to an emoji, word, Discord colour and window colour.

**Report.** `PostFallWatch.report()` (sent each frame through
`tracker.aftermath()`): `status` (watching / moving / still / recovered),
`still_s`, `longest_still_s`, `since_fall_s`, `moved`, `critical`,
`moved_after_critical`, `down_s`, `fall_type`, `descent_s`, `borderline`,
`type_note`, `type_final`, `pattern`, `first_contact`, `direction`, `arms`,
`chest_s`, `sway`, `reaching`, `sat_first`, `smooth`, `nearby`, `with_them`,
`approaching`, `helpers`, `help_after_s`, `ever_nearby`, `no_response`,
`priority` (dwell-held), plus `start_posture`, `v_hip_peak`, `omega_peak`,
`view_quality` (Phase 3) and `critical_basis`, `posture_now` (Phase 4).
`posture_now`: `standing` iff got up (`recovered_at` set); `unknown` if not
seen for `POSTURE_SEEN_S` (1.0 s); `sitting` if seen not fallen for the last
`SIT_HOLD_S` (1.0 s) without getting up; else `lying`. Built fresh every call.

**Labels and console.** Video labels (ASCII only — OpenCV's Hershey font):
`#2 FALL CONFIRMED (slip) - moving`, `(sudden, pattern unclear)`,
`(type unclear: not seen standing first)` (`SHORT_REASON`), `- NO MOVEMENT 16 s`,
`#3 Standing - near #2` / `- going to #2` / `- with #2`, `#3 Helping - with #2`,
`#2 Got up`. Once per fall, when its type settles, `watch_summary()` prints one
`[analysis] #2: …` line to stderr: type, pattern and signs, priority, body scale
and its source, and why every other person is near or not.

### Hand-off of the analysis to the window

`frame_ready`'s last argument is declared `object` (and
`@Slot(QImage, bool, int, int, int, list, object)` on `MainWindow.show_frame`).
It was `dict` until 25 Nov 2026: PySide6 converts a `dict` signal argument to a
QVariantMap, whose keys must be text, so the int-keyed reports arrived as `{}`
(confirmed on PySide6 6.9.2). The analysis ran, but the window, fall log and
Discord never received it. Passing the object between threads is safe because
`aftermath()` builds a fresh dict every frame; never send internal mutable state
through a signal. `tests/test_frame_signal.py` guards this with a real queued
signal.

### GUI side of the analysis

In `show_frame()`, `MainWindow` stores the reports (`_aftermath`), feeds the
alert state to `FallLog.update()`, then `FallLog.note_aftermath()`, which
records types, priority, movement and helpers for the people in the ongoing
event and returns one-shot changes: `critical`, `moving_again`, `helper`,
`no_response` (used only to refresh the log; they no longer send messages).
`check_alarm()` (every frame and every 250 ms) then steps one
`notifypolicy.NotifyPlanner` per person in the event (`_planners`) with a
`NotifySnapshot` built from that person's report (`priority`,
`critical_basis`, `posture_now`, `down_s`), the alarm delay and whether the
siren rang; the fall's end (`show_frame()`) and `camera_finished()`
(`stop_reason`) give each planner a last step. `MainWindow` holds no policy:
it sends whatever `Notification` a planner returns. `FallLog.priority_now()` drives the banner colour and title, and the
Cases priority ladder. A fall ends "Got up" when someone in it recovered and nobody is
lying still.

### Data architecture and state

There is no database or user record schema. Video is saved only by the fall
video (see *Fall video*).

| Data | Lifetime/location | Notes |
|---|---|---|
| Webcam frame | Worker memory | BGR NumPy array, annotated in place |
| Recording segments | `runtime/cache/recordings/segments/` | MJPEG, 640 px, 10 fps; deleted unless a fall happened; Git-ignored |
| Demo identity profiles | `runtime/identity/profiles.json` | Aliases and face descriptors only (no photos); Git-ignored; deleted from the profile manager |
| Identity switch | `QSettings` `identity/enabled` | Default off |
| Fall clips | `runtime/cache/recordings/clips/` | Compressed MP4 ≤ 8 MB, kept after sending until **Clear video cache**; Git-ignored |
| Model result | One inference iteration | Boxes (conf ≥ 0.45), `keypoints.xy` and `keypoints.conf` |
| Person tracks | Worker session | ID, box, streak (cap 5), misses, helping flag; dropped after 15 misses |
| Pose history | Worker session, per track | Last 8 s of keypoints, box, posture state |
| Post-fall watch | Worker session, per track | `Track.watch`: movement, bystanders, fall type, pattern |
| Display image | One pending signal | RGB QImage detached with `copy()`; at most one pending |
| Fall log | `runtime/logs/falls/<device>.csv` | One row per finished fall; Git-ignored |
| Cleared logs | `runtime/logs/falls/cleared/` | Backups made by Clear log |
| Performance log | `runtime/logs/performance/<device>.csv` | One row per camera session |
| Alarm delay, Discord settings | `QSettings` ("Vertebrate") | Per user, outside the repository |
| Fixed Discord webhook | `runtime/config/discord_webhook.txt` | Secret; Git-ignored |
| Alarm sound | `runtime/sounds/alarm.wav` | Generated siren |
| Ultralytics settings | `runtime/logs/standalone-yolo/` | Offline settings |
| Model weights | `yolo11n-pose.pt` at root or `models/` | Root checked first; Git-ignored |
| URFD footage | `data/videos/urfd/` | 100 optional local clips for evaluation; Git-ignored |
| Pose caches | `runtime/cache/poses/<clip>.npz` | Raw model output per clip from `tools/extract_poses.py`; Git-ignored |
| Replay results | `runtime/reports/replay.csv` | One row per clip from `tools/replay.py` (default path); Git-ignored |

### Fall log

`FallLog` (GUI thread) turns the confirmed alert into events. An event starts
when the alert turns on and ends when it has been off for `END_GRACE_S` = 2 s
(the end time is when it first went off), or when the camera stops, an error
occurs or the app closes. Each finished event appends one CSV row (UTF-8 with
BOM for Excel) with these 26 fields:

`device, fall_detected_at, ended_at, utc_offset, duration, duration_seconds,
latitude, longitude, accuracy_m, location_source, ended_by,
alarm_after_seconds, alarm_rang_at, alarm_silenced_at, person_ids, after_fall,
longest_still_seconds, no_movement_alert_at, people_nearby, helped_by,
help_after_seconds, fall_type, descent_seconds, priority, fall_pattern,
pattern_signs`

Logs written by an older version are rewritten once with the new columns (old
cells empty). `ended_by` is Got up, Posture cleared, Camera stopped, an error or
App closed. `priority` is the highest the fall reached (recovered excluded).
Location is the fix at the start (or the first during the event). The device
name is the host name; each device writes its own file.

The **Fall log** button opens a non-modal `FallLogDialog` with priority
filters, a seven-column table, and details for the selected event. The live
event stays above filtered history and its one-second updates preserve the
selection. The Recovered filter includes events ending with Got up and the
table displays their recorded priority. The detail card shows timestamps,
person IDs, alarm and stillness information, help, location, and pattern signs.
Read errors appear inline with **Retry**. **Open log file location** opens the
CSV folder.
Clear log asks first (warning dialog, Cancel default and Escape), then
`FallLog.clear()` moves the file to
`runtime/logs/falls/cleared/<device>-cleared-<YYYYmmdd-HHMMSS>.csv` (a rename,
not a delete) and keeps an ongoing fall, which is written to a fresh file when it
ends. The dialog's `cleared` signal refreshes the main window's counts.
Read/write failures are shown in the dialog and printed; they never stop
monitoring. A fall in progress when the app crashes is not logged.

### User interface

Fusion style with a dark palette (`apply_dark_theme()`) so Windows and macOS
look the same. Colours are constants above `STYLESHEET`: a teal accent for
actions; priority colours amber (check), orange (urgent), red (critical) and
green (recovered / all clear). Numbers use the fixed-width system font.

The Case Desk stylesheet uses flat surfaces and a light-blue keyboard focus
ring. The banner and reticle use GUI-only priority glyphs from `common.py`
and one-shot transitions from `MotionController`. The controller stores
`ui/reduced_motion` in the per-user Vertebrate settings.

- **Header:** logo mark, product name, device chip, live clock, state pill,
  Diagnostics, and Focus mode. `DiagnosticsPopover` uses `stats_ready` for model timing,
  history frame count and a 30-second FPS sparkline. The one-second clock
  checks for stale readings. The Motion toggle saves the existing preference.
- **Main column:** a fixed-height status banner, the live view and Start
  monitoring / Stop / Fall log buttons. `VideoView` draws corner brackets
  during monitoring, lengthens them with the detected streak, and draws a
  full priority or alarm frame with a badge during an alert. The banner
  shows the priority, time down and alarm countdown during a fall. A steady
  red **Local alarm** banner and **Silence alarm** button accompany the siren.
  Camera errors show **Retry** in that same position. It becomes enabled
  once the previous camera worker has finished.
- **Sidebar (scrolls on small windows):** Status and **Cases**, followed by
  Local alarm and collapsible Caregiver alerts and Stats & Location cards.
  `AlarmRing` displays the current alarm state beside the delay controls.
  Caregiver alerts shows a timestamped sending, delivered, or failed receipt.
  `CasePanel` displays the leading person's streak, then the event priority
  ladder and per-person reports sorted by priority and ID. Rows preserve
  their disclosure state as reports change. The last-event link opens the
  Fall log while idle or monitoring between events.
- **Focus mode:** `FocusRail` replaces the 360 px sidebar with a 56 px rail
  for Start/Stop, case priority and count, alarm and Fall log. The header,
  fixed-height banner and local-demo footer stay visible. The standard minimum
  is 960×600. On narrower displays the window can fit the available width
  and uses the rail below 920 px, restoring the manual choice when wider.

Use **Ctrl+Return** for Start/Stop, **Ctrl+M** to silence a ringing alarm,
**Ctrl+L** to open the Fall log, **F** to toggle Focus mode outside text,
spin and combo inputs, and **Esc** to dismiss Diagnostics.

`MainWindow.set_state()` drives the window from one state: idle, starting,
monitoring, fall, alarm, stopping, error. The one-second clock refreshes
elapsed and countdown text. The banner fades once when its state or priority
changes, and the reticle animates only when its bracket target changes.

### Local alarm

**Ring if fallen for** (0–600 s, 0 = Off, default 30 s) is saved with
`QSettings`. `check_alarm()` runs every 250 ms while the camera is on and on
each displayed frame: when the ongoing fall has lasted the delay, `AlarmSound`
loops a two-tone siren, the window comes to the front, and **Silence alarm**
appears. It rings at most once per fall and stops when the fall ends, Silence
is pressed, the delay is set to Off, or the camera stops. Ring and silence times
go to the fall log. The siren WAV is generated with NumPy on first use; without
Qt Multimedia, system beeps are used. Priority does **not** change the siren.

### Critical runtime flow

1. The user clicks **Start monitoring**; the GUI creates and starts
   `CameraThread`, the location feed and the alarm timer.
2. The worker calls `local_weights()` (missing weights → local error before
   `YOLO` is constructed; never downloaded), sets offline Ultralytics settings,
   builds the pose model and opens camera 0 with `open_camera()`.
3. Per frame: YOLO on the CPU (`conf=DET_CONF_MIN`) → `annotate()`: `posture_state()` per person →
   `PersonTracker.update()` (IDs, streaks, helper exemption, pose history,
   post-fall watch and bystanders) → labels drawn → `FrameRateMeter.tick()`.
4. If no display frame is pending, the frame becomes a detached RGB QImage and
   `frame_ready` is emitted with the confirmed IDs and `tracker.aftermath()`.
   Inference continues when display frames are skipped.
5. `show_frame()` paints the location watermark, updates the view, the fall log,
   the analysis bookkeeping, alerts, the alarm and the state, then clears the
   pending flag.
6. Stop/close requests interruption; the worker exits, releases the camera and
   writes its performance row; the GUI ends any ongoing fall ("Camera stopped")
   and restores controls.

### Network and privacy behavior

Before importing Ultralytics, `common.py` sets `YOLO_OFFLINE=true`,
`ULTRALYTICS_OFFLINE=1`, `YOLO_AUTOINSTALL=false` and a local
`YOLO_CONFIG_DIR`; `sync` and `hub` are disabled in memory. Weights must be
local. There is no remote inference; frames are only written to disk and sent by
the fall video (below), which can be switched off. Package installation and the one-time weights download are separate
setup steps.

The one outbound connection is the **caregiver alert** to Discord: text
(device name, times, durations, priority, fall type and pattern, people around,
location and a Google Maps link) and, when enabled, the compressed video of the
fall. Failures never affect detection, logging or the local alarm.

### Fall video

`recorder.py` (no Qt). With **Record and send fall video** ticked (Fall video
card; `QSettings` `video/enabled`, default on; `video/interval_s`, default
`RECORD_INTERVAL_S` = 30, 10–300 s), `MainWindow.start_camera()` creates a
`FallRecorder` and `CameraThread` feeds it every annotated frame (BGR, after
`annotate()`; the location watermark is not in it). `feed()` never blocks: it
scales frames to `RECORD_WIDTH` = 640 px, keeps `RECORD_FPS` = 10 slots per
second (a slow camera's frame fills up to 3 slots so time stays real), and
queues them (`WRITE_QUEUE` = 64, more are dropped) for a writer thread that
writes MJPEG segments to `runtime/cache/recordings/segments/`.

- A segment with no confirmed person is deleted when the interval ends (kept
  `PREROLL_S` = 5 s longer, so a fall early in the next segment starts 5 s
  before it).
- A segment with a fall does not end at the interval: it ends once the fall
  has ended (nobody confirmed for `FALL_END_GRACE_S` = 2 s, = `END_GRACE_S`)
  and the interval has passed, or after `RECORD_MAX_S` = 600 s. Stopping the
  camera keeps a recording with a fall and deletes one without.
- Only the window from `CLIP_BEFORE_S` = 5 s before the fall (its first
  confirmation in the recording) to `CLIP_AFTER_S` = 10 s after it is used:
  `_end()` stores it as `window` (seconds into the segment, plus the seconds
  needed from the previous segment), and the rest of the recording is deleted.
  The clip is shorter when the recording started less than 5 s before the fall
  (camera just started) or stopped less than 10 s after it.
- That window is compressed on a compressor thread by `compress_clip()`
  into `runtime/cache/recordings/clips/fall-<time>.mp4`: OpenCV's writer with
  the system's H.264 encoder (AVFoundation `avc1` on macOS, Media Foundation
  `H264` on Windows; FFmpeg `mp4v` as a last resort, which Discord may only
  offer as a download). It tries 640 px/10 fps, 480/8, 360/6, 320/5 and then
  cuts the end until the file is ≤ `VIDEO_TARGET_BYTES` = 8 MB (Discord allows
  10 MB without Nitro). The raw segments are then deleted.
- The clip reaches the GUI through `MainWindow.clip_ready`. Urgent and
  Critical messages (they ping) never wait: the video follows as its own
  "🎥 Fall video" message (`video_embed()`). A Check / Recovered message, sent
  when the fall ends, waits up to the interval + 90 s for the video
  (`ClipMatcher`) and carries it; without a video in time it goes out without.
  `DiscordNotifier.send(..., file_path=)` uploads `multipart/form-data`
  (`multipart_body()`); a file over the limit is not attached, and a 413 from
  Discord resends the text alone.
- The cache (clips stay after sending) is shown on the card; **Clear video
  cache** asks first and deletes everything except the recording in progress
  and clips being compressed or sent (`clear_cache()`). OS Wi-Fi positioning may contact the OS
vendor's location service.

### Demo identities (experimental)

`identity.py` (no widgets) and `identitydialog.py`; design, data lifecycle,
consent text and validation plan in `docs/PERSON_IDENTITY_DEMO.md`. Off by
default (`QSettings` `identity/enabled`). Up to `MAX_PROFILES` = 3 consenting
participants are enrolled from photos; a live person is named only on strong,
repeated, unambiguous face evidence, otherwise `Unknown`.

- **Models:** OpenCV `FaceDetectorYN` (YuNet `face_detection_yunet_2023mar.onnx`,
  MIT) and `FaceRecognizerSF` (SFace `face_recognition_sface_2021dec.onnx`,
  Apache-2.0; 128-d descriptors, cosine similarity), both inside the pinned
  `opencv-python`. Files placed by hand in `models/` (`*.onnx` is Git-ignored);
  never downloaded. Missing files: the card and Diagnostics say so, nothing else
  changes. `FaceModels` is created once per thread (GUI for enrolment, camera
  thread for matching).
- **Storage:** `ProfileStore` (GUI thread) keeps `runtime/identity/profiles.json`
  (atomic write): random `profile_id`, `display_label` (printable ASCII ≤ 24,
  because the video font is Hershey), `created_at`, `consent_at`, `model_id`,
  `enabled`, ≤ 5 unit descriptors. No photos are copied or kept. Deleting the
  last profile or **Delete all identity data…** removes the folder. Descriptors
  with another `model_id` are not used.
- **Hand-off:** `IdentityControl` (lock) carries the switch and an immutable
  profile snapshot from the GUI to the camera thread. `CameraThread(identity=)`
  creates an `IdentityEngine` per session.
- **Camera thread, per frame, after `annotate()`, the tracker and
  `recorder.feed(frame)`:** `IdentityEngine.process(frame, tracker.tracks, t)`
  runs at most every `IDENTITY_INTERVAL_S` = 0.5 s: YuNet on a ≤ 960 px copy;
  faces with score ≥ 0.85 and width ≥ 40 px; `assign_faces()` links a face to a
  track only if its centre is in the box and the track's nose or eye (from
  `Track.joints`) is inside it; SFace descriptors feed `IdentityMatcher`. A vote
  needs similarity ≥ `MATCH_MIN` = 0.45 and a `MATCH_MARGIN` = 0.08 lead; a name
  needs `VOTES_NEEDED` = 3 of the last 6 votes (≤ 6 s) with no other profile;
  4 non-supporting sightings drop it; one profile per person at a time. Names are
  drawn by `draw_identity_labels()` on a **copy** used only for the display
  QImage, so the fall video never contains them. It never writes tracker state.
  Any exception sets state `error` (or `missing`) and identity stops for the
  session; the fall pipeline goes on.
- **Signal:** `identity_ready = Signal(object)` with a fresh `IdentityResult`
  (`labels` {track ID: name or "Unknown"}, `status` {enabled, state, backend,
  ms, profiles, detail, conflicts}) when something changed or every 1 s.
  `frame_ready` is unchanged.
- **GUI:** `MainWindow.show_identity()` stores the labels for
  `CasePanel.update_cases(names=)` (a `· name` beside the person number; never
  "Unknown"), updates the **Demo identities** card and
  `DiagnosticsPopover.record_identity()`. The header **ID on** chip shows while
  the switch is on. Names never reach `FallLog`, `NotifyPlanner`, caregiver
  embeds, the recorder or the performance log.

### Caregiver alerts (Discord)

`caregivers.py`. `DiscordNotifier` (a `QObject` owning one daemon thread and a
queue) posts JSON with `urllib` and certifi's CA bundle when present. Two
modes: a **webhook URL**, or a **bot token + channel ID**. Every request sends
a `User-Agent`. Up to three attempts; HTTP 429 waits for `retry_after` (max
10 s); 401/403/404 fail at once with a readable reason. Outcomes return through
the `result` signal to the sidebar card, and every alert prints a
`[caregivers] …` line to stderr. On close the app waits at most 3 s for queued
alerts.

Messages (Fall Engine v2 Phase 5): exactly **one** per person per fall
(`(FallLog event, person ID)`), decided by the pure, clock-injected
`notifypolicy.NotifyPlanner` and built by `caregivers.notification_embed()`.
Nothing is sent at confirmation, and nothing after the one message (latch).
Evaluation order: already sent; monitoring stopped; fall ended; critical;
siren time; wait. The planner stores the last snapshot every step, so the end
uses the stored `posture_now` after the watch expires (`END_GRACE_S`).

| Priority when evaluated | When the one message is sent | Label | Ping |
|---|---|---|---|
| `critical`, basis `stillness` | At once (the 15 s of stillness was the wait) | Critical | Yes |
| `critical`, basis `kinetics` | After `NOTIFY_CRITICAL_KINETIC_HOLD_S` (10 s) of staying critical; cancelled if it drops, restarted if it comes back | Critical | Yes |
| `urgent` | When the siren rings, or after `NOTIFY_DOWN_CAP_S` (30 s) down with the siren Off | Urgent | Yes |
| `check` | When the fall ends; promoted to Urgent if still down at siren time | Check | No |
| Fall ends first | Standing (`posture_now == "standing"`) | Recovered | No |
| Fall ends first | Sitting, lying or unknown (never Recovered) | Check | No |
| Camera stop / error / app close first | At once, outcome "Monitoring stopped, outcome unknown" | Urgent (Critical if critical) | Yes |

The embed: title `<emoji> <LABEL> — <pattern or fall type> — Person #N`
(priority colour); fields Outcome (e.g. "Got up after 25 s", "Not moving for
16 s", "Still down when the siren rang"), Peak priority, How they fell, People
around, Help, Nobody responded, Time down, Siren rang, Location with a Google
Maps link; the description adds what a pattern may mean and the "not a
diagnosis" note. The notifier `kind` is the priority (`critical`, `urgent`,
`check`, `recovered`), which the sidebar receipt shows. The dialog's per-event
checkboxes are hidden (their saved keys are kept). A failed send is not
resent (three attempts, then the receipt shows Failed).

`allowed_mentions` only allows the ping the user configured. Settings are
stored with `QSettings` group `caregivers`. If
`runtime/config/discord_webhook.txt` holds a valid webhook URL,
`load_caregiver_config()` returns a **fixed** config: always enabled, no ping; the sidebar button then sends a test message.

### Location watermark

`LocationFeed` (GUI thread) runs up to two Qt Positioning sources: a **GPS
receiver** (`"nmea"`, only when `find_gps_port()` finds a likely GPS serial
port; `VERTEBRATE_GPS_PORT` overrides or `off` disables; `VERTEBRATE_GPS_BAUD`
defaults to 9600) and the **system location** (`"winrt"` / `"corelocation"`).
A receiver fix newer than 10 s wins. `paint_watermark()` draws coordinates,
accuracy, local date/time and the source on a dark plate on each displayed
frame. Amber text and a clock glyph identify stale fixes. Fixes are held in
memory only.

### Platform support

Windows 10/11 x64 and macOS, Python 3.12, CPU inference. `open_camera()` tries
DirectShow then Media Foundation on Windows and AVFoundation on macOS. The UI
uses the platform system font and scales for high-DPI displays.

---

## 3. PROJECT SCAFFOLDING & CODEBASE STRUCTURE

### Current workspace tree

Repository files and optional local-only directories. A fresh clone may omit
the local footage and archives.

~~~text
Vertebrate/
├── app.py                         # Launcher: theme + MainWindow
├── AGENTS.md                      # Entry point for coding agents
├── app_modules/
│   ├── common.py                  # Imports, constants, posture rules, annotate(), theme
│   ├── camerathread.py            # CameraThread: capture, model, frame_ready
│   ├── tracking.py                # PersonTracker, Track, helper exemption
│   ├── fallanalysis.py            # Pose history, post-fall watch, bystanders, type, patterns, priority
│   ├── kinematics.py              # Pure NumPy: median filter, LSQ slope, tilt, view quality, 50 % crossing
│   ├── mainwindow.py              # MainWindow: UI, fall/alert/alarm flow
│   ├── motion.py                  # Saved motion preference and one-shot transitions
│   ├── falllog.py                 # FallLog: events, CSV, clear()
│   ├── falllogdialog.py           # Fall log window, Clear log
│   ├── caregivers.py              # Discord notifier, one-message embed and setup dialog
│   ├── recorder.py                # Fall video: rolling segments, compression, cache
│   ├── notifypolicy.py            # NotifyPlanner: one caregiver message per person-fall (no Qt)
│   ├── identity.py                # Experimental demo identities: profiles, face matching (no widgets)
│   ├── identitydialog.py          # Demo identity profile manager and enrolment dialog
│   ├── diagnostics.py             # Worker timing sparkline and motion toggle
│   ├── focusrail.py               # Compact camera, case, alarm and log controls
│   ├── locationfeed.py            # GPS receiver / OS location
│   ├── alarmsound.py              # Siren
│   ├── alarmring.py                # Local alarm countdown and ringing indicator
│   ├── casepanel.py               # Case reports, stillness gauge and last-event link
│   ├── urgencymeter.py            # Five-vertebra spine and three-rung priority ladder
│   └── videoview.py, stattile.py, logomark.py   # Widgets
├── tools/
│   ├── extract_poses.py           # Offline: YOLO once per video -> .npz pose cache
│   └── replay.py                  # Offline: cache -> posture + tracker -> one CSV row per clip
├── tests/                         # unittest: frame signal, fall analysis, fall log, replay, UI
├── README.md                      # Setup and features for users
├── CONTEXT.md                     # This architecture and agent guide
├── HANDOFF.md                     # Current state, open items, next steps
├── requirements.txt               # Pinned Windows CPU dependencies
├── requirements_macOS.txt         # macOS dependencies
├── requirements-win-cpu.lock      # Former environment lock, 48 distributions
├── LICENSE, THIRD_PARTY_NOTICES.md
├── .gitignore, .gitattributes
├── cleanup-legacy.ps1             # Migration utility; -Apply is destructive
├── docs/
│   ├── PROJECT_GUIDE.md           # Project walkthrough
│   ├── FALL_ENGINE_BLUEPRINT_FINAL_V2.md  # Fall Engine v2 plan (Phases 0-5); only Phase 0 is built
│   ├── PERSON_IDENTITY_DEMO.md    # Demo identities: design as built, consent, validation plan
│   └── acknowledgements/          # Clinic acknowledgement letter (PDF)
├── output/
│   └── pdf/
│       └── Vertebrate-Project-Guide.pdf
├── models/                        # manifest.json (+ local weights, ignored)
├── data/videos/urfd/              # Optional local-only URFD clips; Git-ignored
├── runtime/                       # Generated local state; ignored
└── .archive/                      # Optional local-only legacy backups; Git-ignored
~~~

The URFD clips (40 ADL, 30 falls × 2 cameras) are for offline evaluation. The
legacy ZIP, when present, contains the old `src/vertebrate` package and its
tests. Inspect `cleanup-legacy.ps1` targets before any use; it preserves
`tests/`, `docs/` and `tools/`.

### Component and code conventions

`CameraThread` owns blocking I/O, inference, tracking and analysis;
`MainWindow` owns visible state; `FallLog` owns events and the CSV;
`DiscordNotifier` owns the network. Preserve those boundaries and a simple
`python app.py` launch. Modules use `from .common import *` for shared imports
and constants; `fallanalysis.py` imports `common.py`, so `common.py` reaches it
only through small lazy wrappers (`watch_label`, `bystander_label`).

`snake_case` for functions/variables/modules, `PascalCase` for classes,
`UPPER_SNAKE_CASE` for constants (tunable thresholds sit at the top of their
section with a comment). Four spaces, type hints on new public interfaces,
concise docstrings, comments for thread/lifecycle invariants. There is no
`pyproject.toml`, linter or formatter; do not add one as a side effect.

---

## 4. DEVELOPMENT & DEPLOYMENT STANDARD OPERATING PROCEDURES (SOPS)

### Setup and launch

~~~powershell
# Windows
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
~~~

~~~bash
# macOS
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements_macOS.txt
.venv/bin/python app.py
~~~

Put `yolo11n-pose.pt` at the root or in `models/`; missing weights fail
locally. The app opens camera index 0; file input and camera selection are not
implemented. Install only one OpenCV variant.

### Coding and threading standards

Camera reads, inference, annotation, tracking and analysis stay off the GUI
thread. Create and release `VideoCapture` in its owner thread. Pass detached
values across threads: `QImage.copy()`, and a freshly built dict for the
analysis. Use queued signals. Keep at most one display frame pending.

**Signal argument types:** a Python `dict` declared as `dict` is converted to a
QVariantMap (text keys only) and arrives empty if its keys are numbers. Declare
anything that is not a plain number, string or list as `object`, and change the
signal and the receiving `@Slot` together.

~~~python
class CameraThread(QThread):
    # frame, alert, leading streak, leading ID, people, confirmed IDs, analysis
    frame_ready = Signal(QImage, bool, int, int, int, list, object)

    image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
    self.frame_ready.emit(image, is_fallen, evidence, leader_id, people, confirmed,
                          tracker.aftermath())

worker.frame_ready.connect(window.show_frame, Qt.ConnectionType.QueuedConnection)
~~~

Display backpressure must not skip inference or change tracking. Create a new
`PersonTracker` per camera session. Video labels drawn with OpenCV must be
ASCII. Emit readable errors and release owned resources in `finally`.

### Error handling and logging

The worker catches runtime exceptions and emits type/message; the GUI shows the
error and restores controls. There is no global exception framework or rotating
app log. Diagnostic lines go to stderr: `[analysis]` (one per fall),
`[performance]` (every 10 s and per session), `[caregivers]` (every alert).
Do not suppress failures that could leave the camera open or the UI stuck.

### State and security

The only secrets are the Discord webhook URL / bot token: in
`runtime/config/discord_webhook.txt` (Git-ignored) or the user's `QSettings`.
Never commit them, print them or paste them into issues or chats. Do not add
cloud inference, telemetry, analytics or dispatch without an explicit scope
change. Keep offline flags set before importing Ultralytics. Never pass missing
weights to YOLO (it may try to download). Startup does not verify the model
hash in `models/manifest.json`; never claim it does.

### Licensing and release

`LICENSE` grants MIT rights over Advaet Chintakunta's original code.
Ultralytics software and YOLO weights have separate AGPL-3.0 terms; the MIT file
does not relicense them. Review Ultralytics and Qt terms before any release.
This is a technical guide, not legal advice. Do not force-add weights, videos,
`runtime/` or `.venv`.

### Offline replay (Fall Engine v2 Phase 0)

Two command-line scripts measure the analysis on recorded video without the
window or a camera. `tools/extract_poses.py` runs the model once per video
(offline flags set before Ultralytics is imported, weights from
`local_weights()`, never downloaded; called as the camera thread calls it) and
saves timestamps, frame size, boxes, box confidences, keypoints and keypoint
confidences to `runtime/cache/poses/<clip>.npz`; `--skip-cam1` leaves out the
URFD overhead clips. `tools/replay.py` keeps the first frame in each 1/fps
slot of the clip's own timestamps (default 15 fps), feeds each frame through
`posture_state()` and `PersonTracker.update()` exactly as `annotate()` does,
and writes one CSV row per clip, sorted by clip name, with fixed number
formats, so the same caches always give a byte-identical file. Columns:
`clip, expected_label, expected_people, confirmed, fall_type, descent_s,
v_hip_peak, view_quality, pattern, initial_priority, max_priority,
longest_still_s, id_switches, phantom_bystanders, kp_conf_p10, kp_conf_p50`.
The person-fall columns describe the first fall confirmed in the clip;
`initial_priority` is the priority when its type settled; `id_switches` =
track IDs seen on >= 3 frames beyond `expected_people` (blank without it);
`phantom_bystanders` = IDs counted near a fallen person that were seen on
fewer than 3 frames. `v_hip_peak` and `view_quality` come from the report
(Phase 3).
Labels come from `--labels` (CSV or JSON), `--expected-label`,
`--expected-people` or `--label-from-name`. `--det-conf` (default
`DET_CONF_MIN`, 0 = keep all) applies the app's box gate at replay time, and the
cached keypoint confidences go to the tracker as live. Caches are extracted at
Ultralytics' default 0.25 so one cache can be replayed at any gate. The live
app does not use `tools/`.

### Testing protocol

Automated tests use `unittest` and need no camera:

~~~bash
.venv/bin/python -m unittest discover -s tests -v        # macOS
.\.venv\Scripts\python.exe -m unittest discover -s tests -v   # Windows
~~~

| File | Tests | Covers |
|---|---|---|
| `tests/test_frame_signal.py` | 2 | Analysis dict survives a real queued `frame_ready`; slot type matches |
| `tests/test_fall_analysis.py` | 5 | Bystanders near someone already lying or lying toward the camera, sudden-fall timing, and gradual falls with missing wrists or sparse hips |
| `tests/test_fall_log.py` | 3 | Clear log keeps a byte-identical backup; a fall in progress survives; nothing to clear |
| `tests/test_ui_foundation.py` | 6 | GUI metadata coverage, motion settings, instant updates and keyed interruption |
| `tests/test_ui_phase2.py` | 7 | Offscreen banner, frame updates, reticle transitions and watermark |
| `tests/test_ui_phase3.py` | 6 | Offscreen spine and ladder, stillness, case updates and Fall log link |
| `tests/test_ui_phase4.py` | 6 | Alarm ring, collapsible cards, caregiver receipts and diagnostics |
| `tests/test_ui_phase5.py` | 6 | Fall log filters, details, live updates, retry and clear actions |
| `tests/test_ui_phase6.py` | 7 | Focus rail, responsive layout, shortcuts, accessibility and Retry |
| `tests/test_replay_harness.py` | 12 | Stale-watch fix (new fall after Posture cleared, brief clear keeps the watch), 15 fps resampling, byte-identical replay CSV, `id_switches`, `phantom_bystanders` (and the metric itself), the `--det-conf` gate, keypoint-confidence percentiles, extract-to-replay cache round trip |
| `tests/test_stillness_v2.py` | 9 | Jittery still person (5 px at 40/80/160 px torsos) reaches critical; clean timing unchanged at 15/30 fps; jitter floor; 0.2 s twitch keeps counting; 1.2 s movement and a 0.35 core shift reset; moved after critical; low-confidence limb wobble ignored; report keys |
| `tests/test_kinematics_v2.py` | 16 | `kinematics.py` units; 240-run synthetic matrix (collapse, slip, trip, sit-down, controlled × 0/45/90° × 15/30 fps × 8 seeds) with no confident wrong label; side-on slip 16/16; front-on trip never collapse; phone at chest is not `chest`, slumping is. Helper: `tests/synthetic_falls.py`. Takes about 1-2 minutes |
| `tests/test_tracking_v2.py` | 12 | Transient detections never bystanders, 3-frame bystanders counted, tentative streaks; one ID through a 0.3 s fall with a 2-frame dropout at 15/30 fps; no swap 1.0-1.5 torso lengths apart; widened gate (one-to-one, size, standing excluded); keypoint confidence masking |
| `tests/test_fall_video.py` | 17 | Segments without a fall deleted; recording extended until the fall ends but the clip only 5 s before to 10 s after the fall (with pre-roll from the previous segment, late in a segment, and for a long fall); camera stop keeps a fall; real-time pace at 5 fps; cutting a window from a source; compression under the target by scaling then cutting; keep-last-seconds sources; cache size and clearing that keeps busy files; `ClipMatcher`; Discord multipart body; video embed; grace = `END_GRACE_S` |
| `tests/test_partial_view.py` | 9 | Partly visible fall (ankles, legs, legs+hips or head+shoulders hidden; whole-body / visible-joints / both boxes in irregular runs; 16 runs): one ID, one person-fall, one fall log event, alert never drops; same-person duplicates merged, two people behind each other not; joint matching when the box gates fail; unjudged posture keeps the streak, upright with hidden legs still resets, `posture_now` stays lying; `annotate()` counts one person |
| `tests/test_notify_policy.py` | 19 | Phase 5 planner (pure, injected clock): one send per person-fall in every scenario; end outcomes (standing Recovered, sitting / lying / unknown Check, stored posture after the watch expires); Urgent at the siren and at the 30 s cap; Urgent ending early; kinetic Critical after 10 s with cancel, restart and `critical_basis` None during the dwell; stillness Critical at once; Check promoted at the siren; camera stop; two people; never Recovered on unknown |
| `tests/test_notify_window.py` | 1 | Offscreen `MainWindow` with a stub notifier: fall confirmation sends nothing; stopping the camera sends one Urgent "outcome unknown" |
| `tests/test_triage_v2.py` | 19 | Phase 4 priority rules and constants; purity (deterministic, input unchanged); `critical_basis`; exhaustive monotonic safety property (over 50 000 field replacements); unknown flags never open Check; downgrade dwell (immediate upgrades and recovered, 1.5 s hold, reset on re-escalation, held in the live report); `posture_now` lying / sitting / unknown / standing; a 0.4 s stir after critical is not `moved_after_critical` |
| `tests/test_identity.py` | 30 | Demo identities with fake face models: one sighting never names; agreement names; below threshold and ambiguous stay Unknown; conflicting votes block; one profile per person; no rename on one sighting; drop after mismatches; deleted profile cleared; face-to-person linking; store lifecycle, limits, ASCII labels, file contents (no photos), other-model descriptors, damaged file; enrolment guidance; engine interval, off, missing models, errors, switch-off; labels on a copy; fall tracker identical with identity on/off; camera-thread ordering; no identity in log/alerts/video modules; `identity_ready` keeps int keys |
| `tests/test_identity_ui.py` | 5 | Offscreen: card, chip and saved switch; enrol with consent then delete all (folder removed, snapshot pushed); a photo too like another profile refused; labels reach the window only while on; Cases rows show a name but never Unknown |
| **Total** | **197** | |

The original 48 tests passed on macOS on 29 Nov 2026 using real PySide6. The 97
Fall Engine v2 and partial-view tests (`test_replay_harness.py`,
`test_tracking_v2.py`, `test_stillness_v2.py`, `test_kinematics_v2.py`,
`test_triage_v2.py`, `test_notify_policy.py`, `test_notify_window.py`,
`test_partial_view.py`, `test_fall_video.py`) have not yet been run with
the project's macOS environment; all but `test_notify_window.py` (needs real
PySide6) passed in a Linux sandbox with a stand-in for PySide6, together with
`test_fall_analysis.py` and `test_fall_log.py`. After Phase 5 the Qt test
modules (`test_ui_*`, `test_frame_signal.py`, `test_notify_window.py`) have not
been run at all.
The Case Desk checks run offscreen with simulated signals and isolated log
and settings files. Bytecode compilation also passed with
`.venv/bin/python -m compileall -q app.py app_modules tests`.

Live-camera verification of the completed Case Desk is pending. That pass
covers Start/Stop and Retry on hardware, video labels and the `[analysis]`
line, the Cases card and banner, the local siren, the Fall log, and the Discord
message. Add focused tests for changes to posture rules, tracking, analysis,
or the fall log.

---

## 5. AGENT DRILLS & GUARDRAILS (CRITICAL)

### Modification rules

1. Before architecture changes, read `app_modules/`, `requirements*.txt`,
   `models/manifest.json`, `.gitignore`, this file and `HANDOFF.md`.
2. Treat `app.py` + `app_modules/` as active. Do not revive archived imports,
   ByteTrack, schemas, storage or old Qt workers without an explicit request.
3. Preserve the posture rules and per-person confirmation: too-close first;
   ratio `> 1.2` with lower body visible; spine `shoulders_y > hips_y + 20`;
   five consecutive fallen frames of the SAME person; reset on that person's
   non-fallen frame (one whose posture could be judged: a partly visible,
   unjudged frame keeps the streak, 29 Nov, see *Partly visible people*);
   streak kept on a missed detection; the helper exemption
   only while the torso is upright. Document any requested change here.
4. Preserve thread ownership. Never update widgets from `CameraThread`, share a
   NumPy-backed live QImage, or destroy an active QThread. Keep `frame_ready`'s
   analysis argument `object`, built fresh per frame.
5. Analysis thresholds live as named constants in `fallanalysis.py`. Change
   them only with a test that shows the effect, and record the evidence here.
6. Preserve offline behavior. The Discord alert is the one explicit exception:
   text plus the fall video (which the user can switch off), off unless
   configured (or the fixed webhook file), never in the detection path. Never
   send video without a confirmed fall, and keep deleting segments without one.
7. Keep local footage, weights, `runtime/` and secrets out of Git.
8. Never describe patterns as diagnoses, and never claim medical performance,
   fall causality, accuracy figures or hardware validation without evidence.
   The offline replay harness (`tools/`) reports labels per clip; it is not
   an accuracy evaluation until it has been run on labelled real footage.
9. Video labels stay ASCII. Discord and window text may use symbols.
10. Update README, this file and `HANDOFF.md` in the same change when behavior,
    files or setup change.
11. Demo identities stay an annotation: never let a name, profile or match
    feed fall confirmation, analysis, priority, the alarm, notification policy,
    caregiver messages, the fall log or the fall video, and never draw names on
    a frame the recorder receives. Keep it off by default, local, consent-gated,
    ≤ 3 profiles, descriptors only (no photos), deletable, and Unknown when
    unsure. Change matching thresholds only with validation evidence recorded in
    `docs/PERSON_IDENTITY_DEMO.md`.

### Definition of Done

- [ ] Change targets the active app and does not depend on archived modules.
- [ ] Posture, tracking, analysis and alert semantics match the request and
      have focused tests in `tests/`.
- [ ] Model/OpenCV/analysis work stays in the worker; GUI updates are queued;
      cross-thread data is detached, freshly built and declared `object` when
      it is a dict or custom object.
- [ ] Start, Stop, errors, missing weights, camera-open failure and close leave
      resources and controls in defined states.
- [ ] No model auto-download, telemetry, upload or recording added beyond the
      fall video's rules (see *Fall video*).
- [ ] `unittest discover -s tests` actually ran and outcomes are reported;
      state clearly when the real PySide6 or a camera was not available.
- [ ] Synthetic, mocked and physical-camera results are distinguished.
- [ ] README, CONTEXT and HANDOFF describe the resulting code.

---

## Current known limitations

- **Demo identities untested with real models, a camera or participants**
  (21 Dec 2026): thresholds are provisional; faces turned away, small, hidden or
  in poor light (often a person lying after a fall) stay Unknown; no liveness
  check; accuracy may vary across people and is unmeasured.

- **Analysis validated on synthetic falls only.** No real-footage evaluation
  yet; expect wrong or unclear labels until a replay of the URFD clips and
  staged falls has been checked (`tools/replay.py`; the clips are not in this
  workspace yet).
- **Ternary patterns abstain often:** on the synthetic matrix the front-on
  view gives `unclear` for every collapse, slip and trip, and the side-on and
  45° collapse is often `unclear` (the earlier "slip read as trip" and "phone
  at chest = chest" cases are fixed there; the Phase 2 rules mislabelled 124 of
  the 240 runs). Thresholds are tuned on synthetic stick figures only.
- **Hand to chest** now needs a lean or slowing walk with the hand held; a
  person who clutches their chest standing perfectly upright reads as another
  gradual pattern (Urgent or Check), not Critical. Since Phase 4 a chest or
  collapse fall is Urgent until the person has lain still for 8 s / 4 s.
- **2D only:** a front-on camera cannot tell forward from backward; depth is
  guessed from body size.
- **Tracker ID changes** when people overlap or during fast falls the widened
  gate cannot match one-to-one (box and anchor matching only, no appearance
  model) give "type unclear: not seen standing first"; a person hidden for more
  than 15 frames returns with a new ID. The Phase 1 gate and the partly-visible
  rules are tested on synthetic falls only.
- A person lying with the legs hidden stays a confirmed fall for as long as
  they stay hidden and the torso stays horizontal; getting up is seen only once
  the torso is upright. Someone lying towards the camera with hidden legs can
  look upright (as before) and reset the streak.
- `DET_CONF_MIN` = 0.45 may drop a real person who is partly hidden or far
  away; a dropped frame counts as a missed frame, not as standing.
- A helper touching the fallen person can mix keypoints, which may read as
  movement.
- Movement needs 0.35 s of movement frames and resetting stillness needs 1.2 s
  (or a large core shift), so a slow, small, purposeful movement under the
  jitter floor keeps counting as still; thresholds are synthetic-only until
  replayed on real footage.
- Below about 5 fps a fast fall cannot be timed ("frame rate too low").
- Priority does not change the siren; Critical still waits for the alarm delay.
- Ordinary lying down is a fall posture (it may be labelled "Slow, controlled
  descent"). The 20-pixel spine margin changes meaning with distance.
- Caregiver alerts need internet; an alert that fails after three attempts is
  not resent. Discord credentials are stored in plain text.
- A fall in progress when the app crashes is not logged.
- Root weights are preferred; the manifest hash is not checked at startup.
- No video-file input in the app or camera selector. Recorded video can only
  be analysed offline with `tools/`.
- Fall video: untested on a real camera and Discord. Whether macOS produces
  H.264 (inline playback) is unverified; without it Discord offers a download.
  The video can arrive a while after an urgent alert (end of the fall + the
  rest of the interval + compression). A clip still compressing when the app
  closes is not sent. Sending footage of a person to Discord is a privacy
  decision for whoever runs the app.
