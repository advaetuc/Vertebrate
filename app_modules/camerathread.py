"""CameraThread class."""
from .common import *  # shared Qt imports, constants, and helpers
from .common import _annotate_with_aftermath
from .fallanalysis import FPS_LOG_EVERY_SECONDS, HISTORY_SECONDS, FrameRateMeter, write_performance_log
from .tracking import PersonTracker


class LatestFrameGrabber(threading.Thread):
    """Read ahead into one slot, transferring each taken frame to inference."""

    def __init__(self, capture):
        super().__init__(name="LatestFrameGrabber", daemon=True)
        self._capture = capture
        self._ready = threading.Condition()
        self._stopping = False
        self._latest = None
        self._error = None

    def run(self):
        try:
            while True:
                with self._ready:
                    if self._stopping:
                        return
                ok, frame = self._capture.read()
                if not ok or frame is None:
                    raise RuntimeError("The camera stopped delivering frames. Check its connection and restart.")
                sample = (time.monotonic(), frame)
                with self._ready:
                    if self._stopping:
                        return
                    self._latest = sample
                    self._ready.notify()
        except Exception as exc:
            with self._ready:
                self._error = exc
                self._ready.notify()

    def take(self, timeout: float = 0.05) -> tuple[float, np.ndarray] | None:
        """Take the newest unread frame, with a bounded wait when the slot is empty."""
        with self._ready:
            self._ready.wait_for(
                lambda: self._latest is not None or self._error is not None or self._stopping,
                timeout,
            )
            if self._stopping:
                return None
            if self._latest is None and self._error is not None:
                raise self._error
            sample, self._latest = self._latest, None
            return sample

    def stop(self) -> None:
        with self._ready:
            self._stopping = True
            self._ready.notify_all()


def _load_pose_model(yolo, source: Path):
    if source.suffix == ".pt":
        import torch

        threads = int(os.environ.get("VERTEBRATE_TORCH_THREADS", min(4, os.cpu_count() or 4)))
        torch.set_num_threads(threads)
        return yolo(str(source), task="pose"), "pytorch", "cpu"

    requested = os.environ.get("VERTEBRATE_DEVICE", "auto").strip().lower()
    if requested not in {"auto", "gpu", "intel:gpu", "cpu", "intel:cpu"}:
        raise ValueError("VERTEBRATE_DEVICE must be auto, intel:gpu, or cpu.")
    blank = np.zeros((CAPTURE_HEIGHT, CAPTURE_WIDTH, 3), dtype=np.uint8)
    predict_options = dict(imgsz=MODEL_IMGSZ, conf=DET_CONF_MIN, verbose=False)
    model = yolo(str(source), task="pose")
    active_device = "cpu"
    if requested in {"auto", "gpu", "intel:gpu"}:
        try:
            model.predict(blank, device="intel:gpu", **predict_options)
            compiled = model.predictor.model.ov_compiled_model
            devices = compiled.get_property("EXECUTION_DEVICES")
            if not devices or any(device.split(".")[0] != "GPU" for device in devices):
                raise RuntimeError(f"OpenVINO selected {devices!r} instead of the Intel GPU")
            active_device = "intel:gpu"
        except Exception as exc:
            print(f"[performance] OpenVINO intel:gpu warmup failed ({type(exc).__name__}: {exc}). "
                  "Falling back to OpenVINO CPU.", file=sys.stderr, flush=True)
            # YOLO caches the predictor, even if its setup or first inference failed.
            model = yolo(str(source), task="pose")
    if active_device == "cpu":
        # Ultralytics treats plain "cpu" as OpenVINO AUTO at compile time.
        # Pin the cached predictor to CPU before passing "cpu" for live frames.
        model.predict(blank, device="intel:cpu", **predict_options)
    backend = model.predictor.model
    if not backend.dynamic and list(getattr(backend, "imgsz", (MODEL_IMGSZ, MODEL_IMGSZ))) != [MODEL_IMGSZ] * 2:
        raise ValueError(f"OpenVINO export size {backend.imgsz} differs from VERTEBRATE_IMGSZ={MODEL_IMGSZ}. "
                         "Match the export size or re-export the model.")
    return model, "openvino", active_device


class CameraThread(QThread):
    # Annotated frame, alert (any person confirmed), leading person's streak (0..5),
    # leading person's ID (0 = none), people detected, IDs of confirmed people,
    # and {person ID: report} for everyone watched after a fall (fallanalysis.py).
    # The last one MUST be `object`, not `dict`: PySide6 turns a `dict` signal
    # argument into a QVariantMap, which only allows text keys, so a dict keyed
    # by person ID arrives EMPTY in the window (tests/test_frame_signal.py).
    # A fresh dict is built for every frame, so passing the object is thread-safe.
    frame_ready = Signal(QImage, bool, int, int, int, list, object)
    # Once a second: frames the detector processes per second, median model time
    # in ms, and how many frames a person's pose history holds at that rate.
    stats_ready = Signal(float, float, int)
    error = Signal(str)

    def __init__(self, parent=None, recorder=None):
        super().__init__(parent)
        self._frame_pending = threading.Event()
        # Optional recorder.FallRecorder: gets every annotated frame (worker thread);
        # it writes on its own thread and never makes detection wait.
        self.recorder = recorder

    def frame_consumed(self):
        self._frame_pending.clear()

    def run(self):
        capture = None
        grabber = None
        meter = FrameRateMeter()
        started = datetime.now()
        frame_size = ""
        try:
            source = resolve_model_source()  # Fail locally BEFORE constructing YOLO.
            Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
            from ultralytics import YOLO
            from ultralytics.utils import SETTINGS
            # Disable telemetry in this process without changing saved settings.
            dict.__setitem__(SETTINGS, "sync", False)
            dict.__setitem__(SETTINGS, "hub", False)
            model, backend, active_device = _load_pose_model(YOLO, source)
            print(f"[performance] backend={backend} device={active_device} imgsz={MODEL_IMGSZ}",
                  file=sys.stderr, flush=True)
            if self.isInterruptionRequested():
                return
            capture = open_camera(0)
            grabber = LatestFrameGrabber(capture)
            grabber.start()
            tracker = PersonTracker()  # fresh IDs and streaks for each camera session
            last_stats = last_log = time.monotonic()
            while not self.isInterruptionRequested():
                sample = grabber.take()
                if self.isInterruptionRequested():
                    break
                if sample is None:
                    continue
                frame_time, frame = sample
                inference_started = time.monotonic()
                result = model.predict(frame, device=active_device, imgsz=MODEL_IMGSZ,
                                       conf=DET_CONF_MIN, verbose=False)[0]
                inference = time.monotonic() - inference_started
                confirmed, evidence, leader_id, people, fallen_reports = _annotate_with_aftermath(
                    frame, result, tracker, frame_time)
                meter.tick(frame_time, inference)
                if not frame_size:
                    frame_size = f"{frame.shape[1]}x{frame.shape[0]}"
                if frame_time - last_stats >= 1.0:
                    last_stats = frame_time
                    self.stats_ready.emit(meter.fps, meter.inference_ms, meter.history_frames())
                if frame_time - last_log >= FPS_LOG_EVERY_SECONDS:
                    last_log = frame_time
                    print(f"[performance] {meter.fps:.1f} fps · model {meter.inference_ms:.0f} ms · "
                          f"{HISTORY_SECONDS:.0f} s history = {meter.history_frames()} frames", file=sys.stderr, flush=True)
                is_fallen = bool(confirmed)
                if self.recorder is not None:
                    try:
                        self.recorder.feed(frame, frame_time, is_fallen, datetime.now())
                    except Exception as exc:  # a recording problem must never stop detection
                        print(f"[video] recording stopped: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                        self.recorder = None
                # The evidence count is shown by the sidebar meter, not drawn on the frame.
                # At most ONE queued frame signal: a slow GUI cannot accumulate
                # large image buffers. Display backpressure never skips inference.
                if not self._frame_pending.is_set() and not self.isInterruptionRequested():
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    h, w = rgb.shape[:2]
                    image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
                    self._frame_pending.set()
                    self.frame_ready.emit(image, is_fallen, evidence, leader_id, people, confirmed,
                                          fallen_reports)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if grabber is not None and grabber.ident is not None:
                grabber.stop()
                grabber.join()  # Never release a capture while its read is in flight.
            if capture is not None:
                capture.release()  # Camera is released by its owning thread.
            if self.recorder is not None:
                try:
                    self.recorder.close()  # keep and compress a recording with a fall, delete the rest
                except Exception as exc:
                    print(f"[video] closing the recording failed: {type(exc).__name__}: {exc}",
                          file=sys.stderr, flush=True)
            summary = meter.session_summary(time.monotonic())
            if summary is not None:
                path = write_performance_log(device_name(), started, summary, frame_size)
                print(f"[performance] session: median {summary['median_fps']} fps, slowest "
                      f"{summary['slowest_fps']} fps, model {summary['inference_ms']} ms"
                      + (f" (saved to {path})" if path else ""), file=sys.stderr, flush=True)

