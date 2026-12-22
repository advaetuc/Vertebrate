# Vertebrate Resident ID — Blueprint v2

Draft for Gemini review · 22 December 2026

## 1. Verdict

Name the resident **while they are still upright, then carry that name through the fall**. Do not depend on recognising a face on the floor.

The 21 December patch (OpenCV YuNet + SFace, local profiles, cautious voting) is a sound base. Keep it. It does not yet meet the goal: it loses names during falls, and by design it keeps names out of the fall log and alerts.

**What “highest accuracy” means here, in order:**

1. No wrong names. A wrong name in a care setting is worse than none.
2. A name present when the fall is reported.
3. Fast naming of a resident who walks into view.

No design can name someone who never showed their face to the camera before falling face down. Three participants also cannot establish an accuracy figure.

## 2. Evidence

Base: `main` at `0dc7d11` with the patch applied (it applies cleanly). All test modules that finished pass except one test in `test_ui_phase5`, which also fails without the patch. `test_kinematics_v2` did not finish within the sandbox’s 5-minute limit; the patch does not touch that code.

| # | Finding | How it was checked |
| --- | --- | --- |
| F1 | One missed detection frame turns a named person into Unknown | Real engine, stand-in face model |
| F2 | About 3 s of poor face views removes the name | Real engine, stand-in face model |
| F3 | A new tracker ID starts as Unknown | Real engine, stand-in face model |
| F4 | A face tilted 60° or more matches nothing (similarity 0.08 or below), yet the detector still scores it 0.84 to 0.87 | Real models |
| F5 | Rotating a head crop upright restores similarity to 0.98; a 20° angle error gives 0.80, 30° gives 0.62 | Real models |
| F6 | A full-frame pass costs about 180 ms on one sandbox CPU (detect 114, describe 68) and blocks the camera thread twice a second; detection on a 320 px crop costs 18 ms | Real models |
| F7 | Face size alone is not the limit in clean images: 40 px gives 0.92, 30 px gives 0.87 | Real models |
| F8 | Enrolment does not check that the photos in one profile show the same person | Code reading |

F4 to F7 used **one** public-domain face with synthetic rotation and resizing: no blur, noise or real lying pose. They show failure mechanisms, not identity accuracy. Sandbox timings are not Mac timings.

F1, F2 and F4 combine badly: a fall causes missed frames and tilted faces, which is exactly when the name is needed.

## 3. Model choice

| Option | Decision | Reason |
| --- | --- | --- |
| YuNet (MIT) + SFace (Apache-2.0) | **Keep** | Runs inside the pinned `opencv-python`, offline, no new packages |
| [AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) (Apache-2.0, ResNet100, 512 numbers) | Challenger, only if calibration fails | Much heavier; speed and `cv2.dnn` loading untested |
| InsightFace pretrained packs | Reject | [Non-commercial research use only](https://github.com/deepinsight/insightface/blob/master/README.md) |
| Body re-identification as identity | Reject | Clothing and posture change the result |
| Operator assigns the name by hand | Fallback | Use if the wrong-name gate in section 7 cannot be met |

Switch to AuraFace only if, on the calibration clips, the scores of enrolled and non-enrolled people overlap so that no threshold separates them.

Verified checksums (match the OpenCV Zoo file pointers); record them in `models/manifest.json`:

- `face_detection_yunet_2023mar.onnx`, 232589 bytes, SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- `face_recognition_sface_2021dec.onnx`, 38696353 bytes, SHA-256 `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`

## 4. Architecture

```text
CAMERA THREAD (fall pipeline unchanged)
  YOLO pose -> posture -> tracker -> fall analysis
       |  latest job only: frame copy + per-track box and keypoints
       v
IDENTITY THREAD (new; drops jobs when busy, never blocks detection)
  head crop from keypoints -> rotate upright -> YuNet -> quality gate
       -> SFace -> observation: MATCH / STRANGER / ABSTAIN
       -> per-track identity state
       |  fresh snapshot {track ID: resident, state, evidence age}
       v
GUI THREAD
  live label + Cases row
  at fall confirmation: bind resident to the person-fall
       -> banner, fall log, Discord text (opt-in)
```

### 4.1 Pose-guided upright head crop

Build each crop from that track’s head and shoulder keypoints. Take the roll angle from the eye line when both eyes are confident, otherwise from the hip-to-shoulder axis. If no usable face is found, retry at +30° and -30°.

This addresses F4 and F6, and ties each face to a track. Skip a crop whose face also contains another person’s nose or eyes. It corrects in-plane tilt only, not a face turned down or away.

### 4.2 Three-way observations

| Observation | Condition | Effect |
| --- | --- | --- |
| MATCH | Passes quality, above the threshold and ahead of the next profile by the margin | Supports that resident |
| STRANGER | Passes quality, clearly below the threshold | Counts against the current name |
| ABSTAIN | No face, small, blurred, turned or tilted, or a score in between | Changes nothing |

Quality gate: detector score, face width of at least 40 px, sharpness, and a simple turn check (nose position between the eyes). This addresses F2.

For each track, also keep the last 8 good descriptors and compare their quality-weighted average with the profiles, still requiring 3 agreeing single observations. Compare this with the patch’s voting rule on recorded clips and ship the better one.

### 4.3 Identity state

| State | Meaning | Leaves when |
| --- | --- | --- |
| Unknown | Not enough evidence | 3 agreeing matches |
| Confirmed | Face matched within the last few seconds | No recent face: Carried |
| Carried | Same track, face not currently usable | Fresh match, or withdrawal |

- A name lasts as long as the tracker keeps the track, including missed frames (fixes F1).
- Withdraw it after 3 STRANGER observations or repeated matches to another resident.
- If two upright people overlap heavily, mark their names unverified until a face confirms them again. This guards against tracker ID swaps.
- One resident can name only one track at a time.

### 4.4 Binding the name to a fall

- Copy the name at fall confirmation. Helpers overlapping afterwards do not disturb it.
- Unknown may become a name if good evidence arrives before the message is sent. Conflicting good evidence withdraws it.
- Never delay an alert to wait for a name. Keep one message per person-fall.
- Write “Person #2 · likely Meera (camera match, face seen 12 s before fall). Confirm in person.” Keep the person number.

### 4.5 Surviving a tracker ID change

Build this **only if staged falls show ID changes** (F3). Carry a name to a new track only when all hold: exactly one named track was just lost and exactly one new track appeared; within 3 s and 1.5 torso lengths; the old track was falling or the new one is fallen; torso colour does not contradict. Test the two-person case where it must refuse.

## 5. Enrolment

- **Photos (required):** 3 to 5 clear photos, front and slight turns. Keep the existing checks.
- **New consistency check:** every photo must match the others in the same profile (F8). Check similarity to other profiles, including disabled ones.
- **Camera top-up (recommended):** with the resident alone in view, the operator collects about 8 good views from the demo camera while they turn their head. This matches the live lighting, lens and distance, and is likely the largest accuracy gain.
- Never add descriptors automatically during monitoring. One wrong match would poison the profile.
- Store descriptors only, never photos, under `runtime/identity/`. Delete removes both photo-derived and camera-derived descriptors.

## 6. Where names appear and consent

**Decided:** resident names may be sent in alerts. A second switch, **Include resident names in alerts and fall log**, controls this and is off by default.

| Surface | Name shown |
| --- | --- |
| Live view, Cases row, banner | When identity is on |
| Fall log (new `resident` column), Discord text | Only with the second switch |
| Fall video frames, performance log | Never |

The patch tells participants their name is never sent. **Rewrite that briefing** before enabling the second switch: a name, a fall and a location would now go to Discord.

Where a resident cannot consent, for example with dementia, get the lawful guardian’s consent. India’s main DPDP obligations, including notice and consent, are [scheduled from 13 May 2027](https://dpdprules.org/timeline); get legal advice before any real elder-home use. Plain JSON storage is acceptable for a demo, not for deployment.

## 7. Calibration and acceptance

Add `tools/identity_eval.py`: run recorded, consented clips and sweep the threshold and margin. Keep cached descriptors under `runtime/`.

- **People:** 3 enrolled and at least 3 not enrolled, including the most similar-looking ones available.
- **Conditions:** front, side, away; 1, 2 and 3 m; dim and bright; glasses; two people together; staged falls onto a mat.
- **Split:** tune on one set of clips, report on another. Never tune on the test set.
- **Threshold:** above the highest non-enrolled score seen plus a safety gap, never below OpenCV’s 0.363.

| Gate (proposed) | Target |
| --- | --- |
| Wrong names | 0 |
| Named in the fall report, when the resident faced the camera first | 9 of 10 staged falls or better |
| Name kept to the end of the fall, same track ID | 10 of 10 |
| Detector frame rate with identity on | No more than 10% lower |
| Fall confirmation, priority and alert timing | Identical on and off |

Zero wrong names in 30 trials still allows a true error rate of up to about 10% (95% confidence). Say “no wrong names in our demo runs”, never a percentage accuracy.

**Demo staging:** camera near chest to head height, light in front, residents walk towards it within about 3 m before falling. At an assumed 70° field of view and 1280 px width, a face is about 69 px wide at 2 m and 46 px at 3 m.

## 8. Build plan

Each phase writes its failing test first and stops at its check.

1. Apply the patch, add the models, run on the demo Mac → Check: suite result matches section 2; one resident is named live; record frame rate on and off.
2. Turn F1, F2 and F3 into tests; fix F1 and F2 (hold through misses, three-way observations) → Check: F1 and F2 tests pass.
3. Upright head crops and the identity thread → Check: tilted-face test passes; frame rate gate met.
4. Evaluation tool, consistency check, camera top-up → Check: zero wrong names on held-out clips; thresholds recorded with evidence.
5. Fall binding, fall log, Discord, second switch → Check: fall outputs identical on and off apart from name fields.
6. ID-change carry, only if needed → Check: two-person refusal test passes.
7. Rehearse the full demo, then freeze code and thresholds → Check: all section 7 gates.

**Files:** `identity.py`, `identitydialog.py`, `camerathread.py`, `mainwindow.py`, `casepanel.py`, `falllog.py`, `falllogdialog.py`, `caregivers.py`, new `tools/identity_eval.py`, tests, manifest and docs. Leave `tracking.py`, `fallanalysis.py` and `notifypolicy.py` unchanged. Add the two model files to the packaging plan’s bundle list.

## 9. Assumptions, limits and open decisions

**Assumptions:** one webcam on one laptop; 3 residents; consented demo participants; names typed in English letters, because the video font has no others.

**Limits:** no liveness check; lookalikes can be confused; a person unseen from the front stays Unknown; restarting the camera forgets all live names; accuracy may vary with age and skin tone and this demo cannot measure that.

| Decision for the team | Recommendation |
| --- | --- |
| Send names to Discord and the fall log? | Decided: yes, behind the second switch |
| Raise the limit above 3 residents? | No for this demo; more people needs recalibration |
| Allow camera top-up enrolment? | Yes |
| Build manual assignment now? | Only if the wrong-name gate fails |

## 10. Brief for Gemini

Review this blueprint against `CONTEXT.md` and the patch, then produce the implementation prompts.

**Challenge these:**

1. Can any path give a fallen person another resident’s name (tracker swap, ID carry, overlap)?
2. Is the separate identity thread justified if the demo Mac runs a pass in a few tens of milliseconds?
3. Is averaging descriptors worth its complexity over voting?
4. Are the gates in section 7 measurable with the people and time available?
5. What can be cut without weakening the no-wrong-name rule?

**Fixed rules:** identity never affects detection, triage, alarm or alert timing; everything runs locally; models are never downloaded by the app; `frame_ready` keeps its `object` analysis argument; fail to Unknown.

**Prompt structure:** one prompt per build phase, each with scope, files allowed to change, failing test first, verification command, stop condition, and a report that separates tested results from assumptions.
