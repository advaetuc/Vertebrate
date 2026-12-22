# Demo identities — design as built (supersedes the person-identification blueprint)

**Status:** implemented 21 Dec 2026 on top of `38b849d`; experimental. Logic,
storage, UI and fall-pipeline independence are covered by automated tests
with stand-in face models. **Not yet run with the real face-model files, a
camera or real participants**, so no matching accuracy, speed or error rate
is known. The thresholds below are provisional.

## What it does

An operator enrols up to **three** consenting participants, each with a display
name or alias and 1–5 photos. While monitoring with **Name enrolled people**
switched on, a person whose face matches one profile strongly, consistently and
unambiguously gets an `ID: <name>` tag under their box in the live view and
`· <name>` beside their number in the Cases list. Everyone else, and anyone the
system is unsure about, shows `ID: Unknown`. The temporary track ID (`#2`)
stays the continuity key; the name is only an annotation on it.

It is a supervised demo aid. It is **not** an access-control system, proof of
identity, or an input to any care or safety decision.

## Decisions

| Question | Decision | Why |
|---|---|---|
| Method | **Face recognition**: OpenCV `FaceDetectorYN` (YuNet 2023mar) + `FaceRecognizerSF` (SFace 2021dec, 128-number descriptor, cosine similarity) | Ships inside the pinned `opencv-python` 4.12 (no new Python package, no PyTorch model, same on Windows and macOS, CPU only, offline). Works from ordinary photos. |
| Rejected: person re-identification (whole-body appearance) | Not built | Needs an extra PyTorch re-ID model (e.g. torchreid/OSNet), changes with clothing, posture and angle; a fallen person looks nothing like their standing photo. Weak for a "photos supplied in advance" demo. |
| Rejected: hybrid face + body | Not built | Twice the failure modes and no way to validate it here; can be revisited after the face-only validation. |
| Manual operator association | Not built now; the recommended fallback | If the live validation below shows wrong-person matches or too many Unknowns, a "assign this track to profile X" control is the honest alternative. |
| Model licences | YuNet: MIT; SFace: Apache-2.0 (OpenCV Zoo model directories); OpenCV: Apache-2.0 | Compatible with the project's MIT code; no new AGPL or non-commercial terms. Insightface/ArcFace packs were avoided (non-commercial). |
| Model files | `models/face_detection_yunet_2023mar.onnx`, `models/face_recognition_sface_2021dec.onnx`, placed by hand | Same rule as the YOLO weights: never downloaded by the app; `*.onnx` is Git-ignored. Missing files only switch identity off. |
| Fall pipeline | Untouched | Identity runs after `annotate()`, the tracker update and the recorder, reads tracks without changing them, and never feeds the fall log, notify planner, Discord, alarm or fall video. |

## Architecture

```text
Enrolment (GUI thread)                    Camera thread (per frame, after the fall pipeline)
 photos -> YuNet -> 1 face -> SFace        YOLO -> annotate() -> tracker -> recorder.feed(frame)
   -> descriptor (photo not kept)            |
   -> ProfileStore: runtime/identity/        IdentityEngine.process(frame, tracks, t)  [every 0.5 s]
      profiles.json                            YuNet on a <=960 px copy -> faces
   -> IdentityControl.set_profiles()  ---->    face <-> person: face centre in the box AND
 Toggle -> IdentityControl.set_enabled()        nose/eye keypoint inside the face
                                               SFace descriptor -> IdentityMatcher votes
                                               labels drawn on a DISPLAY COPY only
                                             frame_ready (unchanged)
                                             identity_ready(object) -> window: Cases names,
                                                                       Diagnostics, card
```

* `app_modules/identity.py` — `ProfileStore`, `IdentityControl` (thread-safe
  switch + profile snapshot), `FaceModels` (OpenCV wrapper, one per thread),
  `enrolment_descriptor()`, `IdentityMatcher` (pure logic), `assign_faces()`,
  `IdentityEngine` (camera thread), `draw_identity_labels()`.
* `app_modules/identitydialog.py` — profile manager and the add-person dialog.
* `CameraThread(identity=)` and the new `identity_ready = Signal(object)`;
  `frame_ready` is unchanged.

## Matching rules (provisional; tune with the validation below)

1. Live faces count only with detector confidence ≥ 0.85 and width ≥ 40 px.
2. A face belongs to a person only if its centre is inside their box and, when
   their nose or eyes are visible, one of those is inside the face (grown 30 %).
   A face fitting two people is skipped.
3. One observation votes for a profile only if its best cosine similarity is
   ≥ `MATCH_MIN` = 0.45 **and** ≥ `MATCH_MARGIN` = 0.08 above the next-best
   profile; otherwise it votes Unknown.
4. A name is shown after `VOTES_NEEDED` = 3 agreeing votes among the last 6
   (within 6 s) with **no** vote for another profile. One frame never names or
   renames anyone; a different name needs a clean window of its own votes.
5. A shown name goes back to Unknown after 4 recent observations of the face
   that do not support it.
6. One profile names at most one person at a time (the stronger evidence keeps
   it; the conflict count is reported).
7. Faces are looked for at most every 0.5 s; deleting, disabling or switching
   off takes effect on the next frame.

OpenCV's own SFace cut-off on LFW is 0.363; 0.45 is deliberately stricter.
None of these numbers is a measured accuracy for Vertebrate.

## Data lifecycle

| Data | Where | Kept | Deleted by |
|---|---|---|---|
| Reference photos | Read from where the operator picked them | **Not copied or kept** | — |
| Face descriptors (≤ 5 × 128 numbers per person), alias, random `profile_id`, created and consent times, model id, on/off flag | `runtime/identity/profiles.json` (Git-ignored), written atomically | Until deleted | **Delete** (one profile) or **Delete all identity data…** (removes the folder) |
| Live faces and descriptors | Camera-thread memory | One camera session (votes ≤ 6 s) | Stopping the camera |
| On/off switch | `QSettings` `identity/enabled` (default off) | Until changed | — |

Names are never written to the fall log, caregiver messages, the fall video
(labels are drawn after the recorder has the frame) or the performance log.
Descriptors from a different model id are not used ("needs new photos").

## Participant briefing (read before enrolling)

> This demo can show your chosen name next to you on this laptop's screen. We
> take 3–5 photos of your face, turn each into a list of numbers on this
> laptop, and do not keep the photos. The numbers stay in one file on this
> laptop until you ask us to delete them, which takes one click. Nothing is
> uploaded. The name is never sent in alerts or videos and does not change how
> a fall is detected. It can be wrong: it shows "Unknown" when unsure. You can
> say no, use an alias, or withdraw at any time.

Check any local rules on biometric data for the demo venue before collecting
photos. Do not use this feature for attendance, discipline, access or care
decisions.

## Setup

1. Download from the OpenCV Zoo (official model directories):
   `face_detection_yunet_2023mar.onnx` (models/face_detection_yunet, MIT) and
   `face_recognition_sface_2021dec.onnx` (models/face_recognition_sface,
   Apache-2.0). Put both in `models/`. Record their SHA-256 in
   `models/manifest.json`.
2. Start the app, open **Demo identities › Manage profiles…**, add each
   participant (alias, 3–5 photos, consent box), then tick **Name enrolled
   people**. The header shows **ID on**; Diagnostics shows the backend, the
   time per identity pass and any error.

## Validation plan (before any demo claim)

Use only the three consenting participants plus 2–3 people who are **not**
enrolled. Record short clips (or live sessions) under these conditions:
front, three-quarter and side views; facing away; 1, 2 and 4 m; walking;
partly hidden face (hand, mask, hair); dim and bright light; a fall onto a mat
(face down or turned away); two participants side by side.

Per participant and condition record: correct names; **wrong-person names**
(the critical metric — any one is a reason to tighten `MATCH_MIN` /
`MATCH_MARGIN`); Unknowns; seconds to a stable name; name switches; time per
identity pass (Diagnostics) and the detector frame rate with identity on vs
off (`runtime/logs/performance/`). Confirm that fall confirmation, priority,
the fall log, Discord messages and the fall video are identical with identity
on and off.

Report results as "in this demo, with these people and conditions"; never as
a general or demographic accuracy rate. If wrong-person names cannot be
eliminated, switch to manual association.

## Known limitations

* Faces turned away, small (far away), hidden, blurred or poorly lit stay
  Unknown — including, usually, a person lying face-down after a fall. A name
  shown before the fall stays on the track only while the tracker keeps the
  same ID.
* Lookalikes, twins and photos of a person can be confused; there is no
  liveness check.
* Thresholds are provisional; no measured accuracy, speed or error rate exists.
* Face recognition accuracy can differ across ages, skin tones and lighting;
  three participants cannot show whether it does.
* Real-model behaviour (OpenCV `FaceDetectorYN` / `FaceRecognizerSF` with the
  ONNX files) was not exercised by the automated tests, which use fakes.
