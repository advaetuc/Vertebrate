"""Fall video: rolling segments, recording extended until the fall ends, local
compression under Discord's limit, cache clearing, and the Discord upload body.
Synthetic frames only (no camera); runs in a temporary folder.

Run from the project folder:
    Windows  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
    macOS    .venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app_modules import recorder as rec  # noqa: E402

FPS = 15.0
T0 = 1000.0
WALL0 = datetime(2026, 11, 30, 19, 0, 0)


def frame(i, size=(320, 240)):
    img = np.full((size[1], size[0], 3), 30, np.uint8)
    cv2.putText(img, f"{i}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    cv2.circle(img, (int(20 + (i * 7) % (size[0] - 40)), 200), 15, (0, 0, 255), -1)
    return img


class Clips:
    def __init__(self):
        self.items, self.event = [], threading.Event()

    def __call__(self, info):
        self.items.append(info)
        self.event.set()


def run(recorder, seconds, fallen=lambda t: False, fps=FPS):
    """Feed `seconds` of frames; fallen(t) says whether someone is confirmed at t."""
    for i in range(int(seconds * fps)):
        t = i / fps
        recorder.feed(frame(i), T0 + t, fallen(t), WALL0 + timedelta(seconds=t))


def files(directory, pattern="*"):
    return sorted(p.relative_to(directory).as_posix() for p in Path(directory).rglob(pattern) if p.is_file())


class RecorderTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clips = Clips()

    def recorder(self, interval=10):
        return rec.FallRecorder(interval, self.clips, directory=self.dir)

    def test_segments_without_a_fall_are_deleted(self):
        recorder = self.recorder()
        run(recorder, 35)  # three full segments and part of a fourth
        recorder.close()
        self.assertEqual(files(self.dir), [])
        self.assertEqual(self.clips.items, [])

    def test_fall_extends_the_recording_until_it_ends(self):
        """Interval 10 s; a fall from 14 s to 26 s (4 s into the second segment).
        The recording goes on past 20 s until the fall ended (26 s + 2 s), but only
        5 s before the fall (1 s of it from the segment before) to 10 s after it is
        compressed into the MP4; nothing else is kept."""
        recorder = self.recorder()
        run(recorder, 40, fallen=lambda t: 14 <= t < 26)
        recorder.close()
        self.assertTrue(self.clips.event.wait(60))
        self.assertEqual(len(self.clips.items), 1)
        clip = self.clips.items[0]
        self.assertNotIn("error", clip)
        self.assertLessEqual(clip["bytes"], rec.VIDEO_TARGET_BYTES)
        self.assertLessEqual(clip["bytes"], rec.DISCORD_FILE_LIMIT)
        self.assertAlmostEqual(clip["seconds"], rec.CLIP_BEFORE_S + rec.CLIP_AFTER_S, delta=0.3)  # 9 s .. 24 s
        self.assertEqual(clip["fall_at"], WALL0 + timedelta(seconds=14))
        self.assertEqual(clip["started"], WALL0 + timedelta(seconds=9))
        self.assertEqual(clip["ended"], WALL0 + timedelta(seconds=24))
        self.assertTrue(Path(clip["path"]).is_file())
        self.assertEqual(files(self.dir), [f"clips/{Path(clip['path']).name}"])  # raw segments removed
        capture = cv2.VideoCapture(clip["path"])
        frames = 0
        while capture.read()[0]:
            frames += 1
        capture.release()
        self.assertEqual(frames, clip["frames"])

    def test_long_fall_is_one_short_clip(self):
        """A fall lasting several intervals is one recording, and the clip is
        still only 5 s before to 10 s after the fall (here 3 s: 3 s before it)."""
        recorder = self.recorder()
        run(recorder, 50, fallen=lambda t: 3 <= t < 42)
        recorder.close()
        self.assertTrue(self.clips.event.wait(60))
        self.assertEqual(len(self.clips.items), 1)
        self.assertAlmostEqual(self.clips.items[0]["seconds"], 3 + rec.CLIP_AFTER_S, delta=0.3)
        self.assertEqual(files(self.dir), [f"clips/{Path(self.clips.items[0]['path']).name}"])

    def test_fall_late_in_a_segment(self):
        """A fall 8 s into the first segment: 3 s .. 18 s of the recording."""
        recorder = self.recorder(interval=30)
        run(recorder, 40, fallen=lambda t: 8 <= t < 12)
        recorder.close()
        self.assertTrue(self.clips.event.wait(60))
        clip = self.clips.items[0]
        self.assertAlmostEqual(clip["seconds"], 15, delta=0.3)
        self.assertEqual(clip["started"], WALL0 + timedelta(seconds=3))

    def test_camera_stop_during_a_fall_keeps_it(self):
        recorder = self.recorder(interval=30)
        run(recorder, 12, fallen=lambda t: t >= 6)
        recorder.close()
        self.assertTrue(self.clips.event.wait(60))
        self.assertAlmostEqual(self.clips.items[0]["seconds"], 11, delta=0.3)  # 1 s .. 12 s: stopped early

    def test_slow_camera_keeps_real_time(self):
        """At 5 fps each frame fills two video frames, so 10 s stays about 10 s."""
        recorder = self.recorder(interval=30)
        run(recorder, 20, fallen=lambda t: t >= 6, fps=5.0)
        recorder.close()
        self.assertTrue(self.clips.event.wait(60))
        self.assertAlmostEqual(self.clips.items[0]["seconds"], 15, delta=0.5)

    def test_interval_is_clamped(self):
        self.assertEqual(rec.FallRecorder(1).interval, rec.RECORD_INTERVAL_RANGE[0])
        self.assertEqual(rec.FallRecorder(10_000).interval, rec.RECORD_INTERVAL_RANGE[1])


class CompressTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.dir / "source.avi"
        writer = cv2.VideoWriter(str(self.source), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter.fourcc(*"MJPG"),
                                 rec.RECORD_FPS, (640, 360))
        rng = np.random.default_rng(0)
        for i in range(200):  # 20 s of noisy (hard to compress) video
            writer.write(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8))
        writer.release()

    def test_fits_the_target_by_scaling_then_cutting(self):
        target = 400_000
        clip = rec.compress_clip([(self.source, None)], self.dir / "out.mp4", target)
        self.assertLessEqual(clip["bytes"], target)
        self.assertLessEqual(Path(clip["path"]).stat().st_size, target)
        self.assertIn(clip["codec"], ("avc1", "H264", "mp4v"))
        self.assertGreater(clip["seconds"], 0)

    def test_roomy_target_keeps_the_first_step(self):
        clip = rec.compress_clip([(self.source, None)], self.dir / "out.mp4", 10**9)
        self.assertEqual((clip["width"], clip["fps"], clip["trimmed"]), (640, 10.0, False))
        self.assertAlmostEqual(clip["seconds"], 20.0, delta=0.2)

    def test_keep_last_seconds_of_a_source(self):
        clip = rec.compress_clip([(self.source, 5.0), (self.source, None)], self.dir / "out.mp4", 10**9)
        self.assertAlmostEqual(clip["seconds"], 25.0, delta=0.2)

    def test_cut_a_window_from_a_source(self):
        clip = rec.compress_clip([(self.source, None, 4.0, 14.0)], self.dir / "out.mp4", 10**9)
        self.assertAlmostEqual(clip["seconds"], 10.0, delta=0.2)


class CacheTest(unittest.TestCase):
    def test_clear_cache_keeps_busy_files(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "clips").mkdir()
        (directory / "segments").mkdir()
        busy = directory / "segments" / "now.avi"
        busy.write_bytes(b"x" * 100)
        (directory / "clips" / "old.mp4").write_bytes(b"y" * 1000)
        (directory / "segments" / "old.avi").write_bytes(b"z" * 10)
        self.assertEqual(rec.cache_size(directory), 1110)
        self.assertEqual(rec.clear_cache(directory, keep={busy}), (2, 1010))
        self.assertEqual(files(directory), ["segments/now.avi"])
        self.assertEqual(rec.cache_size(directory / "missing"), 0)


class ClipMatcherTest(unittest.TestCase):
    def test_end_of_fall_message_waits_for_the_video(self):
        matcher = rec.ClipMatcher()
        matcher.hold("check #1", now=0.0, wait_s=60)
        matcher.hold("recovered #2", now=1.0, wait_s=60)
        self.assertEqual(matcher.expired(30.0), [])
        self.assertEqual(matcher.clip_arrived(), ("check #1", ["recovered #2"]))
        self.assertEqual(matcher.pending(), 0)
        self.assertEqual(matcher.clip_arrived(), (None, []))  # nothing waiting: the video goes alone

    def test_message_goes_without_video_after_the_wait(self):
        matcher = rec.ClipMatcher()
        matcher.hold("check #1", now=0.0, wait_s=60)
        self.assertEqual(matcher.expired(61.0), ["check #1"])
        self.assertEqual(matcher.pending(), 0)


class DiscordUploadTest(unittest.TestCase):
    def test_multipart_body_carries_the_message_and_the_video(self):
        from app_modules.caregivers import multipart_body
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        video = directory / "fall.mp4"
        video.write_bytes(b"\x00\x01mp4-bytes\r\n--not-a-boundary")
        data, content_type = multipart_body({"content": "", "embeds": [{"title": "t"}]}, video)
        message = BytesParser(policy=HTTP).parsebytes(
            f"Content-Type: {content_type}\r\n\r\n".encode() + data)
        parts = list(message.iter_parts())
        self.assertEqual([p.get_param("name", header="content-disposition") for p in parts],
                         ["payload_json", "files[0]"])
        payload = json.loads(parts[0].get_content())
        self.assertEqual(payload["attachments"], [{"id": 0, "filename": "fall.mp4"}])
        self.assertEqual(payload["embeds"], [{"title": "t"}])
        self.assertEqual(parts[1].get_content_type(), "video/mp4")
        self.assertEqual(parts[1].get_payload(decode=True), video.read_bytes())

    def test_video_embed(self):
        from app_modules.caregivers import video_embed
        embed = video_embed("Mac", {"fall_at": WALL0, "seconds": 23.4, "bytes": 1_650_000, "trimmed": True,
                                    "h264": False}, {2, 1})
        self.assertEqual(embed["title"], "🎥 Fall video — #1, #2")
        self.assertIn("5 s before the fall to 10 s after", embed["description"])
        self.assertIn("cut to fit", embed["description"])
        self.assertIn("Download the file", embed["description"])
        self.assertEqual([f["value"] for f in embed["fields"][:3]], ["19:00:00", "23 s", "1.6 MB"])

    def test_grace_matches_the_fall_log(self):
        from app_modules.common import END_GRACE_S
        self.assertEqual(rec.FALL_END_GRACE_S, END_GRACE_S)


if __name__ == "__main__":
    unittest.main()
