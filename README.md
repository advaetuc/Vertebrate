<div align="center">

# VERTEBRATE
### Live pose. Clear signals. Local execution.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Pose](https://img.shields.io/badge/Pose-YOLO11n-685CFF?style=flat-square)
![Qt](https://img.shields.io/badge/Desktop-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white)
![Runtime](https://img.shields.io/badge/Runtime-Local_CPU-172B4D?style=flat-square)
[![License](https://img.shields.io/badge/Original_code-MIT-2EA043?style=flat-square)](LICENSE)

A local webcam fall monitor: it confirms a fall per person, describes how it happened, watches what happens next, and alerts the people around and caregivers — all on the CPU, offline.

</div>

---

> **Project status and handoff:** see [`HANDOFF.md`](HANDOFF.md) for the current
> state, open issues and next steps; [`CONTEXT.md`](CONTEXT.md) is the full
> architecture and maintenance guide.

## One entry point. Three threads. A live view.

`app.py` starts the application; all code is organised under `app_modules/`.
The Case Desk window shows green/red skeleton overlays with per-person labels
on a live view. Its sidebar shows cases, people in view, frame rate, posture
events today, location, alarm settings and caregiver alerts. It has a
live location/time watermark on a dark plate, a reticle that reacts to the
monitoring state, and a fixed-height banner that shows fall priority and a
steady **Local alarm** while the siren rings. It looks the same on Windows and
macOS. Inference runs
locally on the CPU. The application does not upload or record webcam footage;
the only optional network use is a text alert to caregivers on Discord.

### Code map

- `app.py` — executable entry point.
- `app_modules/mainwindow.py` — connects the interface, camera, location, fall log, and alarm.
- `app_modules/camerathread.py`, `locationfeed.py`, `falllog.py`, and `alarmsound.py` — background camera, location, logging, and alarm components.
- `app_modules/caregivers.py` — optional Discord caregiver alerts: sender, message format and setup window.
- `app_modules/tracking.py` — per-person tracking (`PersonTracker`): IDs and each person's 5-frame fall check.
- `app_modules/fallanalysis.py` — fall analysis: each person's last 8 s of keypoints (`PoseHistory`, measured in torso lengths so near and far people compare) and the detector's real frame rate (`FrameRateMeter`), movement after a fall, people around, sudden vs gradual and the priority of each fall.
- `app_modules/casepanel.py` and `urgencymeter.py` — the Cases sidebar, case rows, stillness gauge, and spine and priority meters.
- `app_modules/alarmring.py` and `diagnostics.py` — the local alarm countdown ring and the header diagnostics popover.
- `app_modules/focusrail.py` — the 56 px rail for camera, case, alarm and Fall log controls.
- `app_modules/falllogdialog.py`, `videoview.py`, `stattile.py`, and `logomark.py` — other UI widgets.
- `app_modules/common.py` — shared Qt imports, posture rules, video labels, and the Case Desk palette, focus styles, priority glyphs, and estimate labels.
- `app_modules/motion.py` — banner and reticle transition durations and the saved reduced-motion preference.
- `app_modules/identity.py` and `identitydialog.py` — experimental demo identities: local face profiles, cautious matching and the profile manager (see *Demo identities*).
- `tests/` — automated tests (no camera needed); see *Testing the fall analysis*.

```mermaid
flowchart LR
    A[Webcam 0] --> B[Camera thread]
    B --> C[YOLO11 pose + posture + per-person tracking]
    C --> F[Fall analysis: movement, people around, type, pattern, priority]
    F --> D[OpenCV labels]
    D -->|frame_ready: QImage, IDs, analysis as object| E[GUI thread: window, fall log, alarm]
    E -->|alerts| G[Discord sender thread]
    E -->|Start / cooperative Stop| B
```

The camera thread owns the camera, the model and the whole analysis; the GUI
thread owns every widget; Discord messages go through their own sender thread.
Only one frame signal may be pending, preventing an image backlog. The
analysis is sent to the window as a Python `object` — as a `dict` it arrived
empty (fixed 25 Nov 2026). Camera release happens in the camera thread.

## The heuristic

Each detected person matches when either condition holds:

```text
width / height > 1.2
              OR
(shoulder_5.y + shoulder_6.y) / 2 > (hip_11.y + hip_12.y) / 2 + 20 pixels
```

Image Y increases downward. Missing/zeroed spine landmarks disable the spine
check; the bounding-box check remains available. The wide-box check also needs
a hip and a knee or ankle in view, and a person **too close to the camera**
(box over 45 % of the frame, or spanning its full height) is labelled
`Too close to camera` and never counts as a fall. Red overlays indicate matching
posture; green indicates the rule did not match.

A fall is confirmed **per person**: a small built-in tracker gives each person
an ID (`#1`, `#2`, …) that follows them from frame to frame, and the alert needs
**five consecutive processed frames in which that same person** matches. A
normal frame for that person resets their count; fallen frames from different
people never add up. Each box on the video shows its ID and progress, e.g.
`#2 Fallen posture 3/5`, then `#2 FALL CONFIRMED`. The fall log and the Discord
alerts name the person (IDs restart when the camera restarts). Five frames are
not a fixed duration in seconds. The tracker uses NumPy only — no extra packages.
It matches people by box overlap or by how far the box centre, floor point or
hips moved (also against a short prediction), keeps one ID through a fast fall
with a briefly missed frame when the match is unambiguous, and ignores person
boxes the model is less than 45 % sure of. A person seen on fewer than three
frames is never counted as someone nearby.

When part of a fallen person is hidden (legs behind furniture or out of view),
the model may box the whole body on some frames and only the visible joints on
others, or both at once. Vertebrate treats two such boxes in one frame as one
person, also recognises a person by where their visible joints are, and does
not treat a lying person whose legs it cannot see as standing up — so the fall
stays one person and one fall, labelled `Partly visible` on the frames where
the posture cannot be judged.

## Quickstart · Windows 11 x64 or macOS

Use **Python 3.12** and a webcam. From the repository directory:

```powershell
# Windows
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

```bash
# macOS
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements_macOS.txt
.venv/bin/python -m pip check
```

Keep an existing working `.venv` if you already have one. Install only the listed
OpenCV distribution; do not add headless or contrib variants alongside it.

Place `yolo11n-pose.pt` beside `app.py` or inside `models/`. For a fresh setup,
download the [official weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt)
once and save them in either location. Missing weights are never downloaded
automatically. Prepare dependencies and weights before offline use.

```powershell
.\.venv\Scripts\python.exe app.py      # Windows
.venv/bin/python app.py                # macOS
```

Click **Start monitoring**. Click **Stop** to release it. If camera 0 cannot open,
close other camera applications and allow camera access (Windows: *Settings >
Privacy & security > Camera*; macOS: *System Settings > Privacy & Security >
Camera* for your terminal or editor), then click **Retry** in the banner. A
stalled driver is reported while the window remains responsive.

### Focus mode and keyboard shortcuts

Use **Focus mode** in the header to replace the sidebar with a 56 px rail and
expand the video. The rail keeps camera controls, case priority and count,
the local alarm, and the Fall log within reach. The header, banner and
local-demo footer stay visible. The window normally has a 960×600 minimum.
On narrow displays it can fit the available width and uses the rail below
920 px.

| Shortcut | Action |
|---|---|
| Ctrl+Return | Start or stop monitoring |
| Ctrl+M | Silence the local alarm while it rings |
| Ctrl+L | Open the Fall log |
| F | Toggle Focus mode outside text, spin and combo inputs |
| Esc | Close Diagnostics |

### Location watermark

The video shows coordinates, accuracy, date/time and the source. A connected
GPS receiver (USB, serial or Bluetooth, NMEA output) is used first; otherwise
the OS location service, which uses the device's GPS chip if it has one and
Wi-Fi positioning if not. Allow location access when asked. To pick a receiver
manually set `VERTEBRATE_GPS_PORT` (e.g. `COM4` or `/dev/cu.usbmodem1101`), or
set it to `off` to ignore receivers.

### Fall log

Every confirmed alert is logged with the date and time it was detected, when
it ended, how long it lasted, the location, and why it ended (posture cleared,
camera stopped, error, app closed). Click **Fall log** to see this device's
history; a fall happening now appears live at the top. Each computer keeps its
own file, `runtime/logs/falls/<device-name>.csv`, which opens in Excel or
Numbers. No images or video are saved.

Use the priority chips to filter history. **Recovered** includes events
ending with Got up and displays their recorded priority. Select a row to
inspect full timestamps, person IDs, stillness, alarm history, nearby help,
location, and pattern signs.

**Clearing the log:** the Fall log window's **Clear log…** button removes all
recorded falls from the list after you confirm (Cancel is the default). The old
file is not deleted: it is moved to `runtime/logs/falls/cleared/` with the date
and time in its name, so it can be restored by moving it back. A fall that is
being detected at that moment is not affected and is logged when it ends.

### Local alarm

In the sidebar's **Local alarm** card, set **Ring if fallen for** to the number
of seconds a person may stay fallen before a loud siren rings on this device.
Choose **Off** (0) to disable it. The setting is remembered. The ring and
banner show the countdown. When the alarm rings, the window comes to the
front and **Silence alarm** appears in both places. The alarm stops when the person
gets up, and ring/silence times are added to the fall log. Keep the device's
volume up: the app cannot override a muted speaker. The siren sounds only on
this device; to also reach people elsewhere, set up caregiver alerts.

### Fall video

While monitoring, Vertebrate records the camera in segments (30 s by default;
**Fall video** card in the sidebar). A segment in which nobody fell is deleted
as soon as it ends. If a fall is confirmed, the recording does not stop at the
end of the segment: it goes on until the fall is over. Only the part from
**5 seconds before the fall to 10 seconds after it** (about 15 s) is then cut
out, compressed on this computer into an MP4 (well under Discord's 10 MB limit
without Nitro) and sent to the caregivers' Discord channel; the rest of the
recording is deleted:

- Urgent and Critical alerts are never delayed for the video: they go out as
  before, and the video follows as its own "🎥 Fall video" message once the
  fall has ended.
- A Check or Recovered message (sent when the fall ends) waits for the video
  and carries it.

Clips stay in `runtime/cache/recordings/` (Git-ignored); the card shows how much
space they use, and **Clear video cache** deletes them (after asking; a
recording in progress and a video still being sent are kept). Untick **Record
and send fall video** to record nothing. This sends video of the person who fell
to Discord: make sure everyone being monitored agrees.

### Demo identities (experimental)

For a supervised demo, Vertebrate can show the chosen name of up to **three
enrolled, consenting participants** next to them in the live view (`ID: Alex`)
and in the Cases list. Everyone else — and anyone it is unsure about — is
`ID: Unknown`. It is off by default and never changes fall detection, priority,
the alarm, the fall log, caregiver messages or the fall video (names are drawn
only on the on-screen copy of the frame).

1. **One-time setup:** download `face_detection_yunet_2023mar.onnx` (MIT) and
   `face_recognition_sface_2021dec.onnx` (Apache-2.0) from the OpenCV Zoo
   (`models/face_detection_yunet` and `models/face_recognition_sface`) and put
   them in `models/`. Nothing is downloaded automatically; without them the
   feature simply stays unavailable. No extra Python packages are needed (they
   run in the pinned OpenCV).
2. Brief each participant and get their permission (wording in
   [`docs/PERSON_IDENTITY_DEMO.md`](docs/PERSON_IDENTITY_DEMO.md)).
3. Sidebar **Demo identities › Manage profiles… › Add person…**: an alias, 3–5
   clear photos of that person alone (each is checked: one face, large, sharp,
   and not too similar to another profile), and the consent box.
4. Tick **Name enrolled people (experimental)**. The header shows **ID on**;
   **Diagnostics** shows the backend, time per identity pass and any error.

Only face descriptors (128 numbers per photo) are kept, in
`runtime/identity/profiles.json`; the photos are not copied. **Delete** removes
one person, **Delete all identity data…** removes the folder. Untick a
profile to stop naming that person without deleting it. Faces turned away,
far away, hidden or in poor light stay Unknown, and a name needs several
agreeing sightings before it appears. Matching thresholds are provisional and
have not been validated on real participants yet; see the validation plan in
the design document. This is not proof of identity.

### Caregiver alerts (Discord)

The app posts **one** Discord message per person per fall, at the moment it is
accurate and useful (nothing is sent when the fall is first confirmed, and
nothing after the one message):

| Situation | When the message is sent | Label | Ping |
|---|---|---|---|
| Lying still 15 s | At once | 🔴 Critical | Yes |
| Collapse (still 4 s) or hand to chest (still 8 s) | After staying Critical for 10 s more | 🔴 Critical | Yes |
| Urgent fall, still down | When the siren rings (or after 30 s if the siren is Off) | 🟠 Urgent | Yes |
| Slow, controlled fall, still down at siren time | Then | 🟠 Urgent | Yes |
| The fall ends first | When it ends: got up = 🟢 Recovered; sitting, lying or out of view = 🟡 Check (never Recovered) | Recovered / Check | No |
| Camera stopped, error or app closed first | At once: "Monitoring stopped, outcome unknown" | 🟠 Urgent (🔴 if Critical) | Yes |

The message is titled like "🔴 CRITICAL — Collapse — Person #2" in the
priority colour, with *Outcome* (e.g. "Got up after 25 s", "Not moving for
16 s", "Still down when the siren rang"), *Peak priority*, *How they fell*,
*People around*, *Help*, *Nobody responded*, *Time down*, *Siren rang* and the
location with a Google Maps link. No images or video are ever sent. If the
send fails after three attempts it is not resent (the sidebar shows Failed).

Expand **Caregiver alerts** to see the latest timestamped send receipt.

1. In Discord, make a channel for the caregivers (or use an existing one).
2. Choose how to connect:
   - **Webhook (simplest):** channel ⚙ *Edit Channel › Integrations › Webhooks ›
     New Webhook › Copy Webhook URL*.
   - **Bot:** in the Discord Developer Portal create an application, add a bot,
     copy its token, and invite it with *Send Messages* and *Embed Links*. Turn
     on Developer Mode in Discord, right-click the channel › *Copy Channel ID*.
3. In Vertebrate, open **Set up Discord…** in the sidebar's **Caregiver alerts**
   card, tick **Send caregiver alerts**, paste the webhook URL (or token and
   channel ID), optionally add a ping such as `@here` or `<@&role-id>`, press
   **Send test message**, then **Save**.

**Fixed channel (current setup).** If `runtime/config/discord_webhook.txt`
holds a webhook URL, alerts are always on and go to that channel, with no ping; the sidebar button becomes **Send test message**. To
change the channel, replace the URL in that file and restart the app; delete
the file to go back to the in-app setup. `runtime/` is Git-ignored, so the URL
is never pushed. Each alert's result is also printed in the terminal, e.g.
`[caregivers] urgent alert delivered`.

The in-app settings are saved on this computer only, never in the project folder or
Git. Keep the webhook URL and bot token private: anyone with them can post to
the channel. Alerts need an internet connection; the local alarm and fall log
work without one. No extra packages are needed on Windows or macOS.

### After a fall: moving, still, or got up

Once a person's fall is confirmed, Vertebrate keeps watching that person:

- **Moving** — the head or body moves (0.15 torso lengths within a second), or
  two arm or leg joints move (0.22), for at least 0.35 s. The thresholds rise
  with the keypoint jitter of a small or distant person, and arm or leg joints
  the model is unsure of are ignored. The video label adds `- moving`.
- **No movement** — the person lies still for **15 seconds** (counted only
  while they are visible). Twitches do not restart the count; it restarts only
  after 1.2 s of movement or a clear shift of the body. The banner turns red ("No movement — person #2 lying
  still"), the label shows `- NO MOVEMENT 16 s`, and caregivers get their one
  🔴 **CRITICAL** message with a ping (if nothing was sent for them yet).
- **Got up** — they stand for a second with their hips clearly back up. The
  fall ends with "Got up"; if caregivers have not had a message yet, it is a
  🟢 **Recovered** one. Sitting, lying or out of view at the end is 🟡 **Check**.

The fall log has three new columns — *After the fall* (e.g. "Got up after
25 s", "No movement for 18 s"), *longest still seconds* and the time of the
no-movement alert — and the Fall log window shows *After the fall*. Older logs
are upgraded automatically. This is camera analysis, not a medical diagnosis;
the siren still follows the alarm delay you set.

### Sudden or gradual, and how urgent

When a fall is confirmed, Vertebrate times how long the hips took to go from
standing height to the floor (from the last 8 seconds of that person's poses):

- **Sudden** — down in under 1.5 s (a trip, slip or collapse).
- **Gradual** — slower (sinking down, sliding off a chair, sitting down first).
  Between 1 and 2 s the label adds *borderline*.
- **Unclear** — the person was not seen standing (or sitting upright) first,
  the hips hardly dropped, or the frame rate was too low to time it.

The speed is also measured directly (the hips' peak speed, and how fast the
torso tilted, on lightly smoothed joints): a fall whose hips never moved faster
than 1.25 torso lengths a second, with a slow tilt, is gradual even if it
lasted under 1.5 s.

Each fall then gets a **priority**, shown in the banner colour, the Discord
title and colour, and the fall log:

| Priority | When |
|---|---|
| 🔴 Critical | No movement for 15 s; a collapse with no movement for 4 s; a hand to the chest with no movement for 8 s |
| 🟠 Urgent | Everything else: sudden fall, unsteady, collapse or hand to chest while moving, pattern or type unclear, nobody responded |
| 🟡 Check | Only a clearly slow, controlled descent from standing (not borderline, someone nearby has not failed to respond) |
| 🟢 Recovered | Got up |

Anything uncertain counts as Urgent, never Check. When the priority goes
down (for example the person moves again), the lower one must last 1.5 s
before it is shown, so the banner does not flicker; going up is immediate.

The priority decides when the one caregiver message goes out (see *Caregiver
alerts*). The fall log adds *fall type*, *descent
seconds* and the *highest priority* the fall reached; the Fall log window shows
*Priority* and *Type*. Priority does not change the siren, which follows the
alarm delay you set.

### How a sudden fall happened: collapse, slip or trip

For a **sudden** fall, Vertebrate also looks at *how* the body went down:
which part went down first (hips, knees, hands, or head and shoulders, timed
half-way down; a part only counts as first when it is clearly earlier), whether
the arms reached out, whether the feet slid, and whether they fell forwards or
backwards. Each sign is yes, no or **unknown**: a camera that faces the person
cannot see forwards or backwards, so those signs are unknown there and the
pattern is usually *unclear* (the signs say "camera angle front-on"). A
pattern is only named when its signs agree; conflicting signs give *unclear*.

| Pattern | Typical signs | Priority | What it may mean |
|---|---|---|---|
| **Collapse** | Knees or head/shoulders first (or all together), straight down, no arm movement to break the fall | 🔴 Critical after 4 s without moving (🟠 Urgent before) | Possible loss of consciousness (fainting, seizure or a heart problem) |
| **Possible slip** | Fell backwards, or hips first with the feet sliding | 🟠 Urgent | Fell backwards or onto the hips |
| **Possible trip** | Fell forwards with the hands first or arms out, feet not sliding | 🟠 Urgent | Fell forwards and tried to break the fall |
| **Unclear** | Anything else | 🟠 Urgent | — |

A collapse is Urgent at first and becomes Critical once the person has not
moved for 4 s (it drops back to Urgent if they move). The Discord alert's title names the pattern ("🔴 CRITICAL — Collapse —
Person #2") and adds *What it may mean* and *Signs* fields; the video label
shows `(collapse)`, `(slip)` or `(trip)`; the fall log records the pattern
and the signs. These are patterns seen by a camera, **not a medical
diagnosis**.

### How a gradual fall happened: hand to chest, unsteady, or controlled

For a **gradual** fall, Vertebrate looks at the 3 seconds before the person
started going down and at the descent itself:

| Pattern | Typical signs | Priority | What it may mean |
|---|---|---|---|
| **Hand to chest** | A hand held at the chest for 1.2 s or more while leaning, or while a walk slows into the fall | 🔴 Critical after 8 s without moving (🟠 Urgent before) | Possible chest pain or breathing trouble |
| **Unsteady before falling** | Swaying side to side, or arms out as if reaching for support | 🟠 Urgent | Possible dizziness, weakness, or low blood pressure or sugar |
| **Slow, controlled descent** | Started standing, slow hips and a slow tilt, or sitting down first | 🟡 Check | May have sat or lain down on purpose, or felt faint |
| **Unclear** | Anything else | 🟠 Urgent | — |

A gradual fall that fits none of these is now Urgent (it used to be Check):
when unsure, Vertebrate errs on the side of caution. A phone or a cup held at
chest height while standing upright is no longer read as a hand to the chest;
someone clutching their chest without leaning is therefore not Critical by the
pattern alone. Turn to the person, not the label.

### People around a fallen person

While someone is down, Vertebrate also looks at everyone else in view:

- **Nearby** — within about two body lengths (measured on the floor, in the
  fallen person's own body size). Someone much nearer to or farther from the
  camera, who only *looks* close in the picture, is not counted.
- **Coming over** — getting at least one torso length closer within 2 seconds.
- **With them** — within arm's reach for 2 seconds.

The one caregiver message says who is around (*People around*), who reached
them (*Help*) and whether people stayed nearby for **20 seconds** without
anyone going over (*Nobody responded*; a fall where that happens is never
Check). These facts are read when the message is sent; they do not send
messages of their own. Bystanders **never cancel** an alert or the alarm. The video
labels show `- going to #2`, `- with #2` or `- near #2`.

A helper kneeling or crouching beside the person is labelled **Helping** and
is not reported as a second fall, as long as their upper body stays upright;
if they collapse and end up lying down, their fall is detected as usual. The
fall log's new *Help* column shows, for example, "#1 with them after 6 s" or
"#4 nearby, nobody came".

### Frame rate and pose history

Expand **Stats & Location** for detector FPS, people in view, posture events
today, and location. The header **Diagnostics** button opens a 30-second FPS
graph, median model time, history frame count, and the saved **Motion** toggle.
The terminal prints detector timing every 10 seconds as `[performance] …`, and each camera session
adds one row to `runtime/logs/performance/<device>.csv` (median and slowest
rate, model time, frame size, system). Numbers only; never images.

Each tracked person also keeps their last 8 seconds of keypoints. Positions are
measured in torso lengths (shoulders to hips), so a movement means the same
whether the person is near or far from the camera. The fall analysis above
(movement after a fall, people nearby, sudden vs gradual, patterns) is built on it.

### Cases sidebar

The **Cases** card shows the leading person's five-frame streak, then a
Check, Urgent, or Critical ladder once a fall is confirmed. Each case shows
the posture estimate, time down, stillness, and nearby help. Open **Why this
reading?** for the signs behind the estimate. After an event ends, the
**Last event** line opens the Fall log.

### Testing the fall analysis

- **How they fell needs the fall itself.** Sudden/gradual, slip, trip and the
  other patterns are measured while the person goes down, so they must be seen
  **standing first and then falling** while monitoring is on. Someone already
  lying when the camera starts gets `(type unclear: not seen standing first)`
  on the video and "Fall type unclear" in alerts; people nearby are still
  detected.
- **Video labels say what was decided**: `(slip)`, `(sudden, pattern unclear)`,
  `(type unclear: <reason>)`, and `- near #1` / `- going to #1` / `- with #1`
  on other people.
- **The terminal prints one line per fall** once its type is settled, e.g.
  `[analysis] #1: sudden (0.52 s), pattern slip [...]; priority urgent; body
  scale 91 px (standing frames); others: #2 3.1 torso lengths away (nearby)`.
  Send this line when reporting a wrong label.
- **Automated tests** (136 tests, including offscreen Qt GUI tests; the 88
  Fall Engine v2 replay, tracking, stillness, kinematics, triage and
  notification tests are new and not yet run on macOS), from the project
  folder:
  `.venv/bin/python -m unittest discover -s tests -v` on macOS, or
  `.venv\Scripts\python.exe -m unittest discover -s tests -v` on Windows.
  Live-camera verification of the completed Case Desk is pending.
- **Offline replay of recorded video** (no window, no camera, never downloads):
  first cache the model's output once per clip, then replay the cache through
  the same posture rules and tracker as the app, one CSV row per clip:
  `.venv/bin/python tools/extract_poses.py data/videos/urfd --skip-cam1`, then
  `.venv/bin/python tools/replay.py runtime/cache/poses --label-from-name --expected-people 1`.
  The result goes to `runtime/reports/replay.csv`; the same caches always give
  the same file. Replay applies the app's detection gate (`--det-conf`,
  default 0.45). See *Offline replay* in `CONTEXT.md` for the columns.

## Workspace after cleanup

```text
app.py                       Launcher
app_modules/                 All application code
tests/                       Automated tests (unittest, no camera)
tools/                       Offline pose extraction and replay (not used by the app)
AGENTS.md                    Entry point for coding agents
README.md                    This file
CONTEXT.md                   Architecture and maintenance guide
HANDOFF.md                   Current state, open issues, next steps
requirements.txt             Windows CPU dependencies
requirements_macOS.txt       macOS dependencies
requirements-win-cpu.lock    Preserved historical full environment lock
LICENSE                      MIT grant for original code
THIRD_PARTY_NOTICES.md       Dependency and model license scope
models/                      Local weights and provenance
docs/
  PROJECT_GUIDE.md           Project walkthrough
  FALL_ENGINE_BLUEPRINT_FINAL_V2.md  Fall Engine v2 plan; Phase 0 built
  acknowledgements/          Project acknowledgement letter
data/videos/                 Optional local-only footage (Git-ignored)
runtime/                     Logs, settings, webhook file; Git-ignored
.archive/                    Optional local-only backups (Git-ignored)
```

`requirements.txt` (Windows) and `requirements_macOS.txt` (macOS) are the
installation paths. The historical lock includes legacy/test packages and
remains available for reproducing the old environment.
Weights and videos stay on disk and are excluded from new Git commits.

## Interpretation

This detects and describes posture, not its cause. The fall types and patterns
(slip, trip, collapse, hand to chest, …) are what a single camera sees in a 2D
image — **not a medical diagnosis**. Deliberately lying down, camera rotation,
occlusion, and pose errors can affect alerts. The 20-pixel threshold depends on
image scale. The analysis thresholds were checked on synthetic stick-figure
falls only, not yet on real footage; development observations are not an
independently validated accuracy guarantee.

**Local demo — no external emergency dispatch.**

## Project acknowledgement

On 16 November 2026, Dr. Shilpi Vijay of Back in Action Physiotherapy Clinic
issued a letter acknowledging the VERTEBRATE concept and expressing interest
in its potential relevance to healthcare. The letter appreciates the student
team's initiative and encourages continued development. It explicitly states
that it is **not** clinical validation, approval of the current prototype, or
a commitment to implementation or financial sponsorship. It does not verify
the system's accuracy, safety, or suitability for care decisions.

The scanned letter is preserved at
[`docs/acknowledgements/vertebrate-clinic-acknowledgement-2026-11-16.pdf`](docs/acknowledgements/vertebrate-clinic-acknowledgement-2026-11-16.pdf).
The letter is separate from this software's license and does not endorse any
clinical use of the prototype.

## License

Original project code: **MIT**, copyright **Advaet Chintakunta**. See [LICENSE](LICENSE).

Ultralytics software and weights have separate **AGPL-3.0** terms. The MIT grant
does not relicense them or make the combined application MIT-only. Ultralytics
describes AGPL requirements for the combined project or a separate enterprise
license in its [licensing guidance](https://www.ultralytics.com/license).
Retain applicable upstream notices. See [third-party notices](THIRD_PARTY_NOTICES.md).
