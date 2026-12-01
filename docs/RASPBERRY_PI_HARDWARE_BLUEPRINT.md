# VERTEBRATE — Raspberry Pi Hardware Appliance Blueprint (v1)

**Status:** Architectural blueprint for the dedicated Raspberry Pi hardware fork of Project VERTEBRATE (ready for peer audit by Claude before implementation).  
**Upstream baseline:** VERTEBRATE Fall Engine v2 (Phases 0–5: `tracking.py`, `kinematics.py`, `fallanalysis.py`, `notifypolicy.py`, `falllog.py`, `caregivers.py`, Case Desk PySide6 UI).  
**Target hardware:** Raspberry Pi 5 (4 GB or 8 GB RAM), 64-bit Raspberry Pi OS (`aarch64`, Python 3.12).  
**Core goal:** Run VERTEBRATE reliably as a standalone, wall-mounted, privacy-preserving edge appliance (headless by default, optional local display) while staying cleanly aligned with upstream Fall Engine v2 contracts.

---

## 1. Hardware Bill of Materials (BOM)

### 1.1 Core Required Components
| Category | Component | Spec / Why Needed |
|---|---|---|
| **Compute** | [Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/) (4 GB or 8 GB) | Quad-core Cortex-A76 (`aarch64`). 4 GB is sufficient for headless; 8 GB recommended if running desktop PySide6 UI. |
| **Power Supply** | [Official Raspberry Pi 27W USB-C PD PSU](https://www.raspberrypi.com/products/27w-power-supply/) (`5.1V / 5A`) | Mandatory for sustained AI inference + USB/CSI peripherals without undervoltage throttling. |
| **Cooling** | [Official Raspberry Pi Active Cooler](https://www.raspberrypi.com/products/active-cooler/) | Aluminium heatsink + PWM blower fan; prevents thermal throttling during 24/7 pose inference. |
| **Storage** | 32 GB or 64 GB High-Endurance microSD (UHS-I A2 / V30) | Holds 64-bit Raspberry Pi OS, `.venv`, local NCNN/HEF weights, and lightweight CSV logs. |
| **Camera (pick one)** | **Option A (CSI):** [Raspberry Pi Camera Module 3 Wide](https://www.raspberrypi.com/products/camera-module-3/) (`120°` FoV, Sony IMX708, HDR, autofocus) **+ Pi 5 22-pin-to-15-pin FPC cable**<br>**Option B (USB):** 1080p UVC USB webcam (e.g., Logitech C270/C920, 78°–90° FoV) | Wide `120°` lens covers an entire room from a wall mount. **Critical:** Pi 5 uses 22-pin 0.5 mm CSI ports, so a 22-to-15-pin Pi 5 camera cable is required for CSI cameras. USB webcams work plug-and-play via V4L2. |

### 1.2 Local Alarm & Physical Control (Pick One Audio Path — Note: Pi 5 Has No 3.5 mm Jack)
| Component | Spec / Why Needed |
|---|---|
| **Option A (USB Audio — simplest):** Compact USB-powered speaker OR USB-A/C-to-3.5 mm audio dongle + powered speaker | Plays `runtime/sounds/alarm.wav` via ALSA (`aplay`) with zero soldering. |
| **Option B (Hardware Buzzer — loudest/most reliable):** 5 V active piezo buzzer (≥ 85 dB) + NPN transistor (`2N2222` or `BC547`) + `1 kΩ` base resistor + jumper wires | Driven via GPIO 18 through the transistor (never draw buzzer current directly from a 3.3 V GPIO pin). Works even if ALSA/PipeWire breaks. |
| **Physical Silence Button:** Momentary tactile push button (2-pin, wired to GPIO 23 + GND) | Allows anyone in the room to silence a ringing alarm without needing a monitor or mouse. |
| **Status LED (optional):** Common-cathode RGB LED + 3× `220 Ω`–`330 Ω` resistors (GPIO 17/27/22) | Visual heartbeat when running headless: Green = monitoring, Amber = Check, Orange = Urgent, Red = Critical/Alarm, Blinking Blue = starting/error. |

### 1.3 Optional Upgrades
| Component | Spec / When to Add |
|---|---|
| **AI Accelerator:** [Raspberry Pi AI HAT+](https://www.raspberrypi.com/products/ai-hat/) (Hailo-8L 13 TOPS or Hailo-8 26 TOPS) | Moves pose inference off CPU to NPU (~25–30+ fps at low CPU/heat per [Ultralytics Pi 5 Benchmarks](https://www.ultralytics.com/blog/raspberry-pi-object-detection)). Best for multi-person rooms or 24/7 silent operation. |
| **Local Display (optional):** 7" HDMI/DSI touchscreen (`800×480` or `1024×600`) | Only needed if you want the Case Desk PySide6 GUI directly on the Pi. |
| **External GPS (optional):** USB NMEA GPS receiver (e.g., u-blox VK-162) | Only needed for mobile/vehicle deployments; fixed rooms should use static room coordinates in config. |
| **Enclosure & Mount:** Ventilated Pi 5 case + adjustable wall/shelf mount | Mount at **1.0–1.5 m height** facing horizontally across the room. **Never mount overhead on a ceiling** (breaks 2D torso tilt and `posture_state()`). |

---

## 2. Architecture Changes Required for Raspberry Pi

### 2.1 Decouple Core Logic from PySide6 (`common_core.py` + `common_ui.py`)
**Current blocker:** `app_modules/common.py` imports `PySide6.QtCore`, `QtGui`, `QtWidgets`, `QtPositioning`, and `QtMultimedia` at module top level, and every other module runs `from .common import *`. On a headless Pi, that forces full Qt/Wayland/X11 dependencies (~150–250 MB RAM) even when no window exists.

**Target refactor:**
- **`app_modules/common_core.py` (pure Python + NumPy + OpenCV, ZERO Qt imports):**
  - Offline Ultralytics env vars (`YOLO_OFFLINE=true`, `ULTRALYTICS_OFFLINE=1`, `YOLO_AUTOINSTALL=false`, `YOLO_CONFIG_DIR`).
  - Domain constants (`CONSECUTIVE_FRAMES`, `DET_CONF_MIN`, `TOO_CLOSE_AREA`, `EDGE_PX`, `END_GRACE_S`, `LOG_FIELDS`, `ALARM_DEFAULT_S`, `ALARM_MAX_S`, `ALARM_SOUND`).
  - `joint_visible()`, `lower_body_visible()`, `too_close()`, `posture_state()`, `fallen_geometry()`, `annotate()`, `local_weights()`, `device_name()` (using `socket.gethostname()` instead of `QSysInfo`), `people_text()`, `format_duration()`, `ensure_alarm_sound()`.
- **`app_modules/common.py` (thin compatibility facade for desktop/GUI):**
  - Re-exports `from .common_core import *` plus all PySide6 imports, theme tokens, `STYLESHEET`, `PRIORITY_META`, `GUI_PATTERN_LABEL`, `paint_watermark()`, and `apply_dark_theme()`.
- **Core modules (`tracking.py`, `kinematics.py`, `fallanalysis.py`, `falllog.py`, `notifypolicy.py`)** import from `.common_core` instead of `.common`.
- **Discord sender split:** Extract pure-Python `DiscordClient` (urllib + certifi + daemon worker thread + queue + retry + embed builder, zero `QObject`/`QSettings`) into `app_modules/discord_client.py`; `caregivers.py` wraps it in `DiscordNotifier(QObject)` for the desktop UI.
- **Result:** All 136 existing desktop/UI tests keep working unchanged via `common.py`, while headless Pi runs with zero Qt installed.

### 2.2 Pluggable Offline Inference Backend (`app_modules/inference.py`)
Raw PyTorch `.pt` on a Pi 5 CPU is too slow for the 15 fps kinematics budget (even INT8 ExecuTorch YOLO11n-pose on Pi 5 CPU runs ~4.3 fps at 640×640 per [Arm AI Portal](https://developer.arm.com/ai/models/hugging-face/Arm/yolo11n-pose-int8-xnnpack-executorch-raspberrypi5/yolo11n-pose-int8-pte)). Ultralytics recommends **NCNN** for Pi 5 CPU ([Ultralytics Raspberry Pi Guide](https://docs.ultralytics.com/guides/raspberry-pi)).

**Target interface (`PoseResult` dataclass):**
```python
@dataclass(frozen=True)
class PoseResult:
    boxes_xyxy: np.ndarray      # (N, 4) float32
    box_confs: np.ndarray       # (N,) float32
    keypoints_xy: np.ndarray    # (N, 17, 2) float32
    keypoints_conf: np.ndarray  # (N, 17) float32
```

**Three backends behind `create_pose_engine(model_path, imgsz, conf)`:**
1. **`UltralyticsPoseEngine` (NCNN directory or `.pt` file):**
   - Update `local_weights()` to resolve directories (`models/yolo11n-pose_ncnn_model/` on Linux ARM64 first, then `models/yolo11n-pose.pt`), failing locally if missing (never auto-downloading).
   - Default `imgsz = 320` or `416` on Raspberry Pi (configurable via `VERTEBRATE_IMGSZ`, default `512` on desktop) to maintain **12–15+ fps** on Pi 5 CPU.
   - Include an offline export helper script `tools/export_ncnn.py` (`YOLO("models/yolo11n-pose.pt").export(format="ncnn", imgsz=416)`) to run once during Pi setup.
2. **`HailoPoseEngine` (optional AI HAT+ plugin, lazy-imported):**
   - Loads a local `.hef` pose model via HailoRT (`hailo_platform`) and outputs the exact same `PoseResult`, keeping `tracking.py`, `kinematics.py`, `fallanalysis.py`, `FallLog`, and `NotifyPlanner` 100% unchanged.
3. **`annotate()`** accepts either a `PoseResult` or an Ultralytics `Results` object.

### 2.3 Pluggable Camera Capture (`app_modules/camerasource.py`)
Abstract camera capture into a small `CameraSource` protocol (`open()`, `read() -> tuple[bool, np.ndarray | None]`, `release()`):
1. **`V4L2Camera` (USB webcam / Linux & desktop fallback):**
   - On Linux: try `cv2.CAP_V4L2` then `cv2.CAP_ANY`.
   - Request `640×480` at `15` or `30` fps (`CAP_PROP_FRAME_WIDTH=640`, `CAP_PROP_FRAME_HEIGHT=480`) and `CAP_PROP_BUFFERSIZE = 1` (prevents stale V4L2 buffer lag).
   - Clear Linux error help (`sudo usermod -aG video $USER`).
2. **`PiCamera2Source` (Raspberry Pi CSI Camera Module 3 / 3 Wide):**
   - Lazy-imports `picamera2.Picamera2`.
   - Configures `640×480` `RGB888` main stream (note: Picamera2's `RGB888` format is actually BGR byte order in memory for OpenCV — verify channel order with a red/blue color-bar test!).
   - Locks/configures autofocus (`AfMode=Continuous` or fixed focus distance for a fixed room) so focus hunting never blurs a fall.
3. **Selection:** `VERTEBRATE_CAMERA_SOURCE=auto|picamera2|v4l2` (default `auto`: tries `picamera2` if CSI camera present on Pi, else `v4l2` index `0`).

### 2.4 Hardware I/O & Config Layer (`app_modules/hardware_io.py`, `app_modules/pi_config.py`)
1. **Plain JSON/TOML Config (`runtime/config/device.json`, Git-ignored):**
   - Replaces `QSettings` in headless mode: `alarm_after_s` (default `30`, `0` = off), `imgsz` (`416`), `camera_source` (`"auto"`), `static_location` (`{"lat": ..., "lon": ..., "label": "Living room"}` or `None`), `gpio_enabled` (`true`/`false`), pin assignments (`buzzer_pin: 18`, `button_pin: 23`, `led_pins: [17, 27, 22]`), and Discord webhook/bot settings (still reading `runtime/config/discord_webhook.txt` first as fixed channel).
2. **Audio & GPIO Alarm (`HardwareAlarm`):**
   - Supports simultaneous or fallback alarm outputs:
     - **ALSA audio:** loops `runtime/sounds/alarm.wav` via `aplay -q` subprocess (terminated cleanly on silence/stop/exit).
     - **GPIO buzzer (`gpiozero.Buzzer` or `PWMOutputDevice`):** pulses a 2-tone or intermittent pattern on GPIO 18 (via transistor) when `gpio_enabled=true`.
   - Never crashes if audio hardware or `gpiozero` is absent; logs clear diagnostics to stderr.
3. **Physical Silence Button & Status LED (`HardwareIO`):**
   - GPIO 23 button (`pull_up=True`, `bounce_time=0.2`): sets a thread-safe `silence_requested` event that silences an active alarm immediately (mirrors `MainWindow.silence_alarm()`).
   - RGB LED on GPIO 17/27/22 reflecting current state (`monitoring` → green, `check` → amber, `urgent` → orange, `critical`/`alarm` → red, `error` → blinking blue).
   - Fully unit-testable on macOS/Windows/Linux via a clean `MockHardwareIO` backend.

### 2.5 Headless Appliance Runner & `systemd` Reliability (`headless.py`, `deploy/vertebrate.service`)
- **`headless.py` (single-process appliance entry point):**
  - Runs the exact pipeline: `CameraSource` → `PoseEngine` → `posture_state()` + `PersonTracker.update()` → `FallLog.update()` / `note_aftermath()` → `NotifyPlanner.step()` → `DiscordClient.send()` + `HardwareAlarm` + `StatusLED`.
  - Handles `SIGINT` / `SIGTERM` cleanly: closes any open `FallLog` event (`"Camera stopped"`), flushes `DiscordClient` (max 3 s), stops alarm/LED, writes performance CSV row, and releases the camera.
  - Emits `sd_notify("WATCHDOG=1")` periodically (if `NOTIFY_SOCKET` is set by `systemd`) so `systemd` automatically restarts the service if the camera driver hangs for > 30 s.
  - **No video recording, no frame upload, no open network ports by default.** (An optional, explicitly opt-in `--debug-stream 127.0.0.1:8080` flag can serve an annotated MJPEG stream over SSH tunnel for initial camera aiming only, disabled in production.)
- **`deploy/vertebrate.service`:**
  - `Restart=on-failure`, `RestartSec=5`, `WatchdogSec=30`, `SupplementaryGroups=video audio gpio`, `Environment=PYTHONUNBUFFERED=1`.

---

## 3. Operational, Thermal & Physical Constraints

1. **Mounting geometry:** Mount at **1.0–1.5 m** height facing across the room (side-on to main walkways where possible). Overhead/ceiling mounts violate `posture_state()` and `kinematics.py` assumptions.
2. **FPS floor:** Target **≥ 12–15 fps** sustained. If CPU temperature approaches `80 °C` or `FrameRateMeter.fps` drops below `8 fps`, drop `imgsz` (`416 → 320`) or add the AI HAT+.
3. **SD card longevity:** Already safe — `FallLog` writes only on finished events and `FrameRateMeter` writes once per session. Redirect `systemd` journal to volatile RAM (`Storage=volatile`) if running 24/7.
4. **Offline-first & licensing:** Keep `YOLO_OFFLINE=true`, `ULTRALYTICS_OFFLINE=1`, `YOLO_AUTOINSTALL=false`, and local weights only. Retain `LICENSE` (MIT for original code) and `THIRD_PARTY_NOTICES.md` (Ultralytics AGPL-3.0).

---

## 4. Phased Implementation Plan (Hardware Fork)

| Phase | Scope | Key Verification |
|---|---|---|
| **Pi-1: Core/UI Split** | Split `common.py` → `common_core.py` + `common.py`; extract pure-Python `discord_client.py`; remove top-level Qt imports from core modules. | All 136 existing tests pass; importing `tracking`, `kinematics`, `fallanalysis`, `falllog`, `notifypolicy`, `discord_client` succeeds in a Python 3.12 env with **no PySide6 installed**. |
| **Pi-2: Inference & Camera Adapters** | Add `inference.py` (`PoseResult`, NCNN directory support in `local_weights()`, `VERTEBRATE_IMGSZ`), `tools/export_ncnn.py`, and `camerasource.py` (`V4L2Camera` + `PiCamera2Source`). | Unit tests with fake camera/model verify `PoseResult` parity, NCNN directory resolution, and `CAP_PROP_BUFFERSIZE = 1`; desktop `CameraThread` unchanged in behavior. |
| **Pi-3: Hardware I/O & Config** | Add `pi_config.py` (`runtime/config/device.json`, static room location) and `hardware_io.py` (`aplay` alarm, GPIO buzzer/button/RGB LED + `MockHardwareIO`). | Unit tests verify alarm start/silence via mock GPIO button, LED state mapping, static location fallback, and graceful degradation when `gpiozero`/`aplay` are missing. |
| **Pi-4: Headless Appliance & `systemd`** | Add `headless.py` (wires full Fall Engine v2 + `NotifyPlanner` + `HardwareIO` + `SIGTERM` + `sd_notify`), `requirements_pi.txt`, and `deploy/vertebrate.service`. | End-to-end synthetic-camera test runs `headless.py` through a staged fall → alarm → mock button silence → single Discord notification → clean `SIGTERM` shutdown & CSV write. |
| **Pi-5: On-Device Calibration & Burn-In** | Flash 64-bit Pi OS, export NCNN model, run 1-hour thermal/FPS burn-in (`runtime/logs/performance/`), verify Picamera2 RGB/BGR channel order, and run the 3 live-camera sanity checks. | Sustained ≥ 12–15 fps, CPU temp < 75 °C, zero undervoltage throttles (`vcgencmd get_throttled == 0x0`), and confirmed single Discord alert + hardware buzzer + button silence. |

---

## 5. Open Questions for Claude's Audit

1. **NCNN vs. PyTorch pose parity:** Does exporting `yolo11n-pose.pt` to NCNN at `imgsz=320` or `416` degrade keypoint confidence distributions enough to break `DET_CONF_MIN = 0.45` or `CORE_KP_CONF = 0.40`? Should `tools/replay.py` compare `.pt` vs. NCNN caches on the same clips?
2. **Core/UI split & upstream sync:** Is splitting `common.py` → `common_core.py` + `common.py` the cleanest way to keep the hardware fork easy to rebase against upstream desktop changes, or is a thinner adapter better?
3. **Picamera2 color order & autofocus:** What concrete safeguards should `PiCamera2Source` enforce (fixed focus vs. continuous AF, exposure limits to avoid indoor motion blur at 15 fps, RGB/BGR channel verification)?
4. **Audio / GPIO failure modes:** On a Pi 5 without a 3.5 mm jack, is `aplay` subprocess management prone to zombie processes or ALSA device locks? Should buzzer + `aplay` run behind a dedicated watchdog or use `sounddevice`/PulseAudio instead?
5. **Headless recovery & watchdog:** If a USB webcam disconnects mid-run, should `headless.py` attempt bounded in-process camera re-open with backoff before letting `systemd` restart the service, and how should `NotifyPlanner` handle transient camera disconnects vs. deliberate stops?
6. **Optional Hailo-8L / AI HAT+ path:** Is the `PoseResult` abstraction sufficient to drop in HailoRT pose post-processing later without touching `annotate()` or `PersonTracker`, or are there Hailo-specific coordinate/letterbox gotchas to design for now?
