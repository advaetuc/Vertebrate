"""Local backend selection, capture handoff, and per-frame analysis regression tests."""

from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from app_modules import camerathread, common
from app_modules.tracking import PersonTracker


class ModelSourceTest(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary)
        self.weights = self.root / "yolo11n-pose.pt"
        self.weights.write_bytes(b"weights")
        self.export = self.root / "models" / common.OPENVINO_DIR_NAME
        self.export.mkdir(parents=True)
        (self.export / "pose.xml").touch()
        (self.export / "pose.bin").touch()
        self.enterContext(patch.object(common, "APP_DIR", self.root))
        self.enterContext(patch.object(common, "IS_WINDOWS", True))
        self.enterContext(patch.object(common.platform, "machine", return_value="AMD64"))
        self.enterContext(patch.dict(os.environ, {"VERTEBRATE_BACKEND": "auto"}))
        self.enterContext(patch.dict(sys.modules, {"openvino": SimpleNamespace()}))

    def test_prefers_openvino_and_preserves_local_weights(self):
        self.assertEqual(common.resolve_model_source(), self.export)
        self.assertEqual(common.local_weights(), self.weights)
        self.weights.unlink()
        self.assertEqual(common.resolve_model_source(), self.export)

    def test_falls_back_without_openvino(self):
        with patch.dict(sys.modules, {"openvino": None}):
            self.assertEqual(common.resolve_model_source(), self.weights)

    def test_respects_pytorch_override(self):
        with patch.dict(os.environ, {"VERTEBRATE_BACKEND": "pytorch"}):
            self.assertEqual(common.resolve_model_source(), self.weights)

    def test_ignores_incomplete_export_and_fails_locally_without_weights(self):
        (self.export / "pose.bin").rename(self.export / "other.bin")
        self.assertEqual(common.resolve_model_source(), self.weights)
        self.weights.unlink()
        with self.assertRaises(FileNotFoundError):
            common.resolve_model_source()


class OpenVinoStartupTest(unittest.TestCase):
    def test_gpu_failure_rebuilds_predictor_for_cpu(self):
        gpu, cpu = Mock(), Mock()
        gpu.predict.side_effect = RuntimeError("GPU compile failed")
        cpu.predictor.model = SimpleNamespace(dynamic=False, imgsz=[camerathread.MODEL_IMGSZ] * 2)
        yolo = Mock(side_effect=[gpu, cpu])
        stderr = io.StringIO()
        with patch.dict(os.environ, {"VERTEBRATE_DEVICE": "auto"}), redirect_stderr(stderr):
            model, backend, device = camerathread._load_pose_model(yolo, Path(common.OPENVINO_DIR_NAME))
        self.assertIs(model, cpu)
        self.assertEqual((backend, device), ("openvino", "cpu"))
        self.assertEqual(yolo.call_count, 2)
        gpu.predict.assert_called_once()
        cpu.predict.assert_called_once()
        blank = gpu.predict.call_args.args[0]
        self.assertEqual(blank.shape, (common.CAPTURE_HEIGHT, common.CAPTURE_WIDTH, 3))
        self.assertFalse(blank.any())
        self.assertEqual(gpu.predict.call_args.kwargs["device"], "intel:gpu")
        self.assertEqual(cpu.predict.call_args.kwargs["device"], "intel:cpu")
        self.assertIn("[performance] OpenVINO intel:gpu warmup failed", stderr.getvalue())
        self.assertIn("Falling back to OpenVINO CPU", stderr.getvalue())


class CaptureTest(unittest.TestCase):
    def test_open_camera_requests_size_and_buffer_even_if_driver_rejects_width(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.set.side_effect = [common.cv2.error("unsupported"), True, False]
        with (patch.object(common.cv2, "VideoCapture", return_value=capture),
              patch.multiple(common, CAPTURE_WIDTH=640, CAPTURE_HEIGHT=480)):
            self.assertIs(common.open_camera(), capture)
        self.assertEqual(capture.set.call_args_list, [
            call(common.cv2.CAP_PROP_FRAME_WIDTH, 640),
            call(common.cv2.CAP_PROP_FRAME_HEIGHT, 480),
            call(common.cv2.CAP_PROP_BUFFERSIZE, 1),
        ])
        capture.release.assert_not_called()

    def test_grabber_discards_old_frames_without_waiting_for_an_inflight_read(self):
        frames = [object() for _ in range(3)]
        reading = threading.Event()
        unblock = threading.Event()

        def read():
            if frames:
                return True, frames.pop(0)
            reading.set()
            unblock.wait(5)
            return True, object()

        newest = frames[-1]
        grabber = camerathread.LatestFrameGrabber(SimpleNamespace(read=read))
        grabber.start()
        try:
            self.assertTrue(reading.wait(5))
            self.assertIs(grabber.take(timeout=0)[1], newest)
            self.assertIsNone(grabber.take(timeout=0))
        finally:
            grabber.stop()
            unblock.set()
            grabber.join(5)
        self.assertFalse(grabber.is_alive())
        self.assertIsNone(grabber.take(timeout=0))


class CameraRunTest(unittest.TestCase):
    def test_emits_the_fresh_report_used_by_annotation_once_per_frame(self):
        worker = camerathread.CameraThread()
        first_emitted = threading.Event()
        second_emitted = threading.Event()
        errors, emitted, reader_threads = [], [], []

        def on_frame(*args):
            emitted.append(args)
            worker.frame_consumed()
            (first_emitted if len(emitted) == 1 else second_emitted).set()

        worker.frame_ready.connect(on_frame)
        worker.error.connect(errors.append)
        frame = np.zeros((96, 96, 3), dtype=np.uint8)
        reads = iter((None, first_emitted, second_emitted))

        def read():
            reader_threads.append(threading.current_thread())
            gate = next(reads)
            if gate is not None and not gate.wait(5):
                raise RuntimeError("Camera test did not receive the expected signal")
            return (False, None) if gate is second_emitted else (True, frame.copy())

        def release():
            self.assertTrue(reader_threads)
            self.assertFalse(reader_threads[0].is_alive())

        capture = Mock()
        capture.read.side_effect = read
        capture.release.side_effect = release
        boxes = Mock()
        boxes.xyxy.cpu().numpy.return_value = np.array([[5, 5, 30, 60]])
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=boxes, keypoints=None)]
        reports = [{"status": "still"}, {"status": "moving"}]
        watch = Mock(last_t=1.0)
        watch.report.side_effect = reports
        track = SimpleNamespace(id=7, streak=5, confirmed=True, watch=watch)
        tracker = Mock()
        tracker.tracks = [track]
        tracker.update.return_value = [track]
        tracker.leader.return_value = track
        tracker.confirmed_ids.return_value = [7]
        tracker.aftermath.side_effect = lambda: PersonTracker.aftermath(tracker)
        settings = {}
        ultralytics = SimpleNamespace(YOLO=Mock(return_value=model))
        torch = SimpleNamespace(set_num_threads=Mock())

        with (TemporaryDirectory() as config_dir,
              patch.dict(os.environ, {"YOLO_CONFIG_DIR": config_dir, "VERTEBRATE_TORCH_THREADS": "3"}),
              patch.dict(sys.modules, {"ultralytics": ultralytics,
                                      "ultralytics.utils": SimpleNamespace(SETTINGS=settings),
                                      "torch": torch}),
              patch.object(worker, "isInterruptionRequested", side_effect=second_emitted.is_set),
              patch.object(camerathread, "resolve_model_source", return_value=Path("yolo11n-pose.pt")),
              patch.object(camerathread, "open_camera", return_value=capture),
              patch.object(camerathread, "PersonTracker", return_value=tracker),
              patch.object(common, "watch_label", return_value="") as label,
              redirect_stderr(io.StringIO()) as stderr):
            worker.run()

        self.assertEqual(errors, [])
        self.assertEqual(len(emitted), 2)
        self.assertIsNot(emitted[0][6], emitted[1][6])
        for signal, report in zip(emitted, reports):
            self.assertFalse(signal[0].isNull())
            self.assertEqual(signal[5], [7])
            self.assertIs(signal[6][7], report)
        self.assertEqual(label.call_args_list, [call(report) for report in reports])
        self.assertEqual(tracker.aftermath.call_count, 2)
        self.assertEqual(watch.report.call_count, 2)
        capture.release.assert_called_once()
        torch.set_num_threads.assert_called_once_with(3)
        self.assertEqual(model.predict.call_args.kwargs, {
            "device": "cpu", "imgsz": camerathread.MODEL_IMGSZ,
            "conf": common.DET_CONF_MIN, "verbose": False,
        })
        self.assertEqual(stderr.getvalue().count("[performance] backend=pytorch"), 1)
