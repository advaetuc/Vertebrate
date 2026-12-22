# VERTEBRATE — Handoff State

**As of:** 21 Dec 2026 (demo identities added; earlier rows as of 29 Nov–1 Dec) · **Branch:** `main`

All six Case Desk phases are implemented. The completed UI passed the
offscreen Qt regression suite on macOS. Live-camera verification of that UI
is pending. The fall analysis has been checked on synthetic stick-figure
falls. See [`CONTEXT.md`](CONTEXT.md) for architecture and agent rules and
[`README.md`](README.md) for setup and features.

## Status

| Area | State |
|---|---|
| Fall confirmation (5 frames, same person), close-range guard, tracking | Working on a real camera (7 falls logged on 25 Nov at 15 fps, MacBook Air) |
| Location watermark, fall log, emergency alarm, Discord alerts (fixed channel) | Working |
| Fall analysis: movement after a fall, people around, sudden vs gradual, patterns, priority | Built; reaches the window since 25 Nov; needs a camera retest |
| Clear log | Built 25 Nov; needs a look on a real screen |
| Case Desk Phase 6 | 56 px Focus rail, responsive layout, shortcuts, accessible controls and camera Retry verified offscreen |
| Case Desk Phase 5 | Fall log filters, event details, live updates, Retry and Clear log verified offscreen |
| Case Desk Phase 4 | Alarm ring, collapsible cards, delivery receipts and diagnostics verified offscreen |
| Case Desk Phase 3 | Spine, priority ladder, per-person case rows and Fall log link verified offscreen |
| Case Desk Phase 2 | State-reactive reticle, high-contrast watermark and fixed-height banner verified offscreen |
| Fall Engine v2 Phase 0 | Stale post-fall watch fixed; `tools/extract_poses.py` and `tools/replay.py` built. Not committed; not yet run on macOS |
| Fall Engine v2 Phase 1 | Box gate `DET_CONF_MIN` 0.45, keypoint confidence masking in the pose history, `MIN_TRACK_HITS` 3 for bystanders, multi-anchor fall-aware matching. Not committed; not yet run on macOS or a camera |
| Fall Engine v2 Phase 2 | Core-weighted movement with a jitter floor, 0.35 s time debounce, stillness reset only on 1.2 s or a 0.35 core shift. Not committed; not yet run on macOS or a camera |
| Fall Engine v2 Phase 3 | `kinematics.py`; partition-complete descent with `v_hip_peak` / `omega_peak` / `view_quality`; ternary patterns (no hands tie-break, front-on abstains); chest needs a lean or slowing walk. Not committed; not yet run on macOS or a camera |
| Fall Engine v2 Phase 4 | Pure monotonic `priority_of()` (Check only on positive evidence; collapse Critical after 4 s still, chest after 8 s), `critical_basis`, `posture_now`, 1.5 s downgrade dwell in `PostFallWatch`, exhaustive monotonic safety test. Not committed; not yet run on macOS or a camera |
| Fall Engine v2 Phase 5 | One caregiver message per person-fall: pure `notifypolicy.NotifyPlanner` (Critical at once or after 10 s for kinetics, Urgent at the siren or 30 s cap, Check / Recovered at the end, unknown on camera stop), `notification_embed()`, `MainWindow` wiring; old message kinds and `_start_pending` removed. Not committed; not yet run on macOS, a camera or Discord |
| Partly visible after a fall | Same-person duplicate boxes merged, joint-based matching, unjudged posture keeps the streak (one fall stays one person and one fall). Not committed; not yet run on macOS or a camera |
| Fall video | Rolling segments (deleted without a fall), recording extended until the fall ends, local H.264 compression under 8 MB, sent with the end-of-fall message or as a follow-up after urgent alerts, Fall video card with Clear video cache. Not committed; not yet run on macOS, a camera or Discord |
| Demo identities (experimental) | `identity.py`, `identitydialog.py`: up to 3 consenting participants enrolled from photos (face descriptors only, `runtime/identity/`), OpenCV YuNet + SFace, cautious voting (Unknown when unsure), names only in the live view and Cases list, switch off by default, header **ID on** chip, Diagnostics line. 35 new tests pass in a Linux sandbox with real PySide6 6.9.2 and fake face models. Not yet run with the real ONNX files, on macOS, a camera or participants |
| Automated checks | The original 48 tests and bytecode compilation passed on macOS. The new Fall Engine v2 tests passed only in a Linux sandbox with a stand-in for PySide6; after Phase 5 no Qt test module (`test_ui_*`, `test_frame_signal.py`, `test_notify_window.py`) has been run |

## Do these first

0. **Demo identities** (only if the demo needs them): download the two OpenCV
   Zoo face models into `models/` (README, *Demo identities*), record their
   SHA-256 in `models/manifest.json`, run the suite, then follow the
   validation plan in `docs/PERSON_IDENTITY_DEMO.md` with the three consenting
   participants and 2-3 non-enrolled people. Any wrong-person name means
   tightening `MATCH_MIN` / `MATCH_MARGIN` or falling back to manual
   association. Compare detector fps with identity on and off.

1. Run `.venv/bin/python -m unittest discover -s tests -v` (162 tests; the synthetic matrix takes 1-2 minutes),
   `.venv/bin/python -m compileall -q app.py app_modules tests tools` and
   `git diff --check` on macOS, then commit Phases 0-5.
2. Fall video on a real camera and a test Discord channel: fall (onto a mat),
   lie still past the 30 s interval, get up. Expect one MP4 of about 15 s
   (5 s before the fall to 10 s after it), playing inline (check the
   `[video] clip ...` line says `avc1`); a 30 s segment without a fall must be
   deleted from `runtime/cache/recordings/`; try **Clear video cache**.
3. Camera retest: person A stands fully in view, then falls (onto a mat); person
   B stands about two body lengths away. Check A's label
   (`FALL CONFIRMED (<pattern>)`), B's label (`- near #<A>`), the Cases card,
   the banner, the Fall log row (Priority, Type, After the fall, Help) and the
   Discord message. Keep the terminal's `[analysis] #…` line.
4. Check whether GitHub has the latest `main` commits and push if needed.

## Recent changes (newest first)

| When | Change |
|---|---|
| 21 Dec | Demo identities (experimental): new `app_modules/identity.py` (`ProfileStore`, `IdentityControl`, `FaceModels`, `IdentityMatcher`, `assign_faces()`, `IdentityEngine`, `draw_identity_labels()`) and `identitydialog.py`; `CameraThread(identity=)` + `identity_ready = Signal(object)` after the fall pipeline and the recorder, names drawn on a display copy only; Demo identities card, **ID on** chip, Cases names, Diagnostics line; `tests/test_identity.py` (30), `tests/test_identity_ui.py` (5); `docs/PERSON_IDENTITY_DEMO.md` replaces the identity blueprint. Suite: 197 tests, 1 failure that predates this change (`test_ui_phase5` live-duration label). |
| 30 Nov | Fall video clip trimmed to 5 s before to 10 s after the fall (`CLIP_BEFORE_S`, `CLIP_AFTER_S`); only that window is compressed and sent, the rest of the recording is deleted; `tests/test_fall_video.py` now 17. |
| 30 Nov | Fall video: new `app_modules/recorder.py` (`FallRecorder`, `compress_clip()`, `ClipMatcher`, `cache_size()`, `clear_cache()`); `CameraThread(recorder=)` feeds annotated frames; `DiscordNotifier.send(file_path=)` with `multipart_body()`, 413 fallback, `idle`; `video_embed()`; `MainWindow` Fall video card (toggle, interval, cache size, Clear video cache), `clip_ready` signal, end-of-fall messages wait for the video; `tests/test_fall_video.py` (15). |
| 29 Nov | Partly visible fall fix (`tracking.py`): when the legs or head are hidden after a fall, a whole-body box and a visible-joints box of the same person no longer become two IDs (`same_person_duplicates()`), tracks also match on remembered joint positions, and a lying frame with hidden legs no longer resets the streak (`posture_unjudged()`, history state `partial`); `annotate()` counts a person once; replay counts hits once per frame; `tests/test_partial_view.py` (9). Synthetic repro: 14 of 16 runs gave 2-4 IDs / falls before, 0 after. |
| 29 Nov | Fall Engine v2 Phase 5: one Discord message per person-fall. New pure `app_modules/notifypolicy.py` (`NotifyPlanner`, `NotifySnapshot`, `Notification`, `NOTIFY_CRITICAL_KINETIC_HOLD_S` 10 s, `NOTIFY_DOWN_CAP_S` 30 s); `caregivers.notification_embed()`; `MainWindow` steps one planner per person from `check_alarm()`, the fall end and `camera_finished()`; removed `_start_pending`, `_flush_start()` and the seven `notify_*` methods; dialog per-event boxes hidden; `tests/test_notify_policy.py` (19) and `tests/test_notify_window.py` (1). |
| 29 Nov | Fall Engine v2 Phase 4: pure `priority_of()` with positive-evidence Check (unknown flags never benign), `COLLAPSE_STILL_S` 4.0 / `CHEST_STILL_S` 8.0 (the unreachable sudden-chest clause dropped, blueprint §7.3); `critical_basis()`; `posture_now`; `PRIORITY_DWELL_S` 1.5 s downgrade dwell; `moved_after_critical` only on purposeful movement; `tests/test_triage_v2.py` (19 tests) and two Phase 4 keys added to the Phase 2 report-keys test. |
| 29 Nov | Fall Engine v2 Phase 3: pure-NumPy `app_modules/kinematics.py`; `descent_analysis()` on median-filtered joints with `start_posture`, `v_hip_peak`, `omega_peak`, `view_quality` and a no-gap partition; ternary `fall_pattern()` (50 % crossings, 0.08 s lead, front-on abstention) and `gradual_pattern()` (chest needs a lean or slowing walk); replay fills `v_hip_peak` / `view_quality`; `tests/test_kinematics_v2.py` (16 tests, `tests/synthetic_falls.py`). On the 240-run synthetic matrix: 0 wrong labels (Phase 2 rules: 124). |
| 29 Nov | Fall Engine v2 Phase 2: `movement_assessment()` (core joints, limbs need two, low-confidence limbs ignored, 2.5× jitter floor); 0.35 s time debounce; honest `still_s` reset only on 1.2 s or a 0.35 core shift; `STILL_CRITICAL_BY_PATTERN`; `tests/test_stillness_v2.py` (9 tests). A 5 px-jitter still person on a 40 px torso now reaches Critical (it never did before). |
| 29 Nov | Fall Engine v2 Phase 1: `conf=0.45` in the camera thread; keypoint confidences masked in the pose history (core 0.40, limbs 0.35); tentative tracks (< 3 hits) excluded from bystanders; anchor matching (centre, floor point, hips) with a floor-clamped prediction and a one-to-one widened gate for falling people; replay applies the same gate; `cleanup-legacy.ps1` no longer targets `tools`; `tests/test_tracking_v2.py` (12 tests). |
| 29 Nov | Fall Engine v2 Phase 0: a watch that loses confirmation without a recovery now expires after 2 s, so the next fall starts clean (the 29 Nov rows 4-5 leak); offline `tools/extract_poses.py` + `tools/replay.py`; `tests/test_replay_harness.py` (10 tests). |
| 29 Nov | Completed Case Desk with Focus mode, keyboard shortcuts, accessible control names and camera Retry. |
| 29 Nov | Added Fall log priority filters, a live row above history, event details and inline read-error recovery. |
| 29 Nov | Added the local alarm ring, collapsible secondary cards, caregiver receipts and diagnostics with a saved Motion toggle. |
| 29 Nov | Added the Cases sidebar with the spine and priority ladder, per-person disclosures, and the last-event link. |
| 29 Nov | Added the Case Desk reticle, watermark scrim and fixed-height banner. The status clock now refreshes the countdown. |
| 29 Nov | Added the Case Desk visual foundation and tests for GUI metadata and motion. |
| 29 Nov | Reconciled the workspace and testing docs and added root agent instructions. |
| 29 Nov | Protected active tests and docs in `cleanup-legacy.ps1` and restored the Windows CPU PyTorch and torchvision pins in `requirements.txt`. |
| 29 Nov | Fixed the `gradual_pattern()` KeyError and added regression tests for missing wrists and sparse hip visibility. |
| 25 Nov | Clear log with confirmation; old log moved to `runtime/logs/falls/cleared/` |
| 25 Nov | Urgency meter replaces the evidence meter |
| 25 Nov | **Fix:** `frame_ready`'s analysis argument `dict` → `object` — as a QVariantMap the int-keyed reports arrived empty, so fall type, priority and people nearby never reached the window, log or Discord |
| 25 Nov | Bystanders found near someone never seen standing; labels explain an unclear type; `[analysis]` console line; `tests/` added |
| 25 Nov | Phase 5B (`2c98c8f`): gradual patterns — hand to chest, unsteady, controlled |
| 25 Nov | Phase 5A (`498243e`): sudden patterns — collapse, slip, trip |
| 25 Nov | Phase 3 (`ba352d3`): sudden vs gradual, priority |
| 25 Nov | Phase 2 (`1ee7994`): people around a fallen person |
| 25 Nov | Phase 1 (`61b54be`): movement after a fall |
| 25 Nov | Phase 0 (`f69ddad`): pose history, real frame rate |

## Open issues

- **Pre-existing test failure** (seen before and after the identity work, Linux,
  PySide6 6.9.2): `test_ui_phase5.FallLogDeskTest.test_details_and_selection_survive_live_ticks_and_insertions`
  expects the live row's duration label to read `8 s` but finds `Nobody nearby`
  — the Fall log detail layout changed after Phase 5 and the test (or dialog)
  was not updated.
- **Demo identities unvalidated**: thresholds provisional; turned-away or
  face-down people stay Unknown; see `docs/PERSON_IDENTITY_DEMO.md`.

Full list with evidence: *Current known limitations* in `CONTEXT.md`.

- **Analysis untested on real footage.** Expect wrong or "unclear" labels.
- **Patterns abstain a lot**: front-on falls and many collapses read `unclear`
  (Urgent) on synthetic data; untested on real footage.
- **Hand to chest held perfectly upright** is no longer Critical (a phone or cup
  looked the same); it needs a lean or a slowing walk.
- **Collapse and hand-to-chest are Urgent at first** (Phase 4): Critical only
  after lying still 4 s / 8 s.
- **One message per fall** (Phase 5): no follow-up if an Urgent person later
  becomes Critical (only the siren escalates), and a failed send is not resent.
  A person still down whose track is lost before any send ends as Check (no
  ping). Blueprint §7.2.
- **Tracker ID changes** during fast falls make the type "unclear" (Phase 1
  reduces this in synthetic tests; untested on a camera).
- **Open decision:** should "no movement for 15 s" or a collapse ring the siren
  at once instead of waiting for the alarm delay?

## Next steps

1. Place the 100 URFD clips in `data/videos/urfd/` (local-only; absent here),
   then `.venv/bin/python tools/extract_poses.py data/videos/urfd --skip-cam1`
   and `.venv/bin/python tools/replay.py runtime/cache/poses --label-from-name
   --expected-people 1` (writes `runtime/reports/replay.csv`). Then start
   run the camera retest above with a real Discord channel to see the one
   message per fall.
2. Record a few safe staged falls of each kind and check the labels.
3. Before any demo, check `runtime/logs/performance/`: the slowest frame rate
   should stay above about 8 fps.

## Secrets and local files

- `runtime/config/discord_webhook.txt` holds the Discord webhook URL. `runtime/`
  is Git-ignored. Never commit, print or share it.
- Logs: `runtime/logs/falls/` (fall log + `cleared/` backups),
  `runtime/logs/performance/`.
- Weights `yolo11n-pose.pt` (root or `models/`) and the URFD clips are local
  only.

## People

Commits so far come from the student team (GitHub: `samarthdombe`,
`rohitmanglani807-ai`, `maithiliashtaputre-lgtm`, `shivansh-vijayvergiya`);
original code © Advaet Chintakunta (MIT). Repository:
<https://github.com/advaetuc/Vertebrate>.
