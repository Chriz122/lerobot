from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from openarm_src.grasp import video_recording


def test_recorder_writes_raw_and_annotated_streams_at_configured_rate(tmp_path, monkeypatch) -> None:
    import subprocess

    processes = []

    class FakeInput:
        def __init__(self):
            self.frames = []
            self.closed = False

        def write(self, frame):
            self.frames.append(frame)

        def close(self):
            self.closed = True

    class FakeProcess:
        def __init__(self, command, **kwargs):
            self.command = command
            self.stdin = FakeInput()
            self.returncode = 0
            self.path = command[-1]
            processes.append(self)

        def poll(self):
            return None

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(video_recording.shutil, "which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        video_recording.subprocess,
        "run",
        lambda *_, **__: type("Result", (), {"stdout": " V..... libx264 H.264\n"})(),
    )
    monkeypatch.setattr(subprocess, "Popen", FakeProcess)
    recorder = video_recording.RolloutVideoRecorder(str(tmp_path), fps=10)
    frame = np.empty((12, 16, 3), dtype=np.uint8)
    frame[:] = [10, 20, 30]

    recorder.submit(0.0, {"ego": frame, "wrist_left": frame, "wrist_right": frame},
                    {"ego": frame + 1, "wrist_left": frame + 1, "wrist_right": frame + 1})
    recorder.submit(0.05, {"ego": frame, "wrist_left": frame, "wrist_right": frame},
                    {"ego": frame + 1, "wrist_left": frame + 1, "wrist_right": frame + 1})
    recorder.submit(0.1, {"ego": frame, "wrist_left": frame, "wrist_right": frame},
                    {"ego": frame + 1, "wrist_left": frame + 1, "wrist_right": frame + 1})
    recorder.close()

    assert len(processes) == 6
    assert {process.path.rsplit("/", 1)[-1] for process in processes} == {
        f"{camera}_{kind}.mp4"
        for camera in video_recording.CAMERAS
        for kind in ("raw", "yoloe_tracking")
    }
    assert all(len(process.stdin.frames) == 2 and process.stdin.closed for process in processes)
    for process in processes:
        assert process.command[process.command.index("-framerate") + 1] == "10"
        pixel = list(process.stdin.frames[0][:3])
        if process.path.endswith("_raw.mp4"):
            assert pixel == [10, 20, 30]
        else:
            assert pixel == [11, 21, 31]


def test_recorder_rejects_invalid_frames(tmp_path) -> None:
    recorder = video_recording.RolloutVideoRecorder(str(tmp_path), fps=10)
    try:
        try:
            recorder.submit(0.0, {"ego": np.zeros((5, 5), dtype=np.uint8)}, {})
        except ValueError as exc:
            assert "HxWx3" in str(exc)
        else:
            raise AssertionError("Expected invalid frame shape to be rejected")
    finally:
        recorder.close()


def test_recorder_produces_decodable_mp4_files(tmp_path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    frames = subprocess.run(
        [shutil.which("ffmpeg"), "-hide_banner", "-encoders"],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    if "libx264" not in frames and "mpeg4" not in frames:
        pytest.skip("ffmpeg has no supported MP4 encoder")

    recorder = video_recording.RolloutVideoRecorder(str(tmp_path), fps=5)
    frame = np.full((16, 24, 3), 128, dtype=np.uint8)
    all_cameras = {camera: frame for camera in video_recording.CAMERAS}
    try:
        for elapsed_s in (0.0, 0.2, 0.4):
            recorder.submit(elapsed_s, all_cameras, all_cameras)
    finally:
        recorder.close()

    videos = sorted(tmp_path.glob("*.mp4"))
    assert len(videos) == 6
    for video in videos:
        subprocess.run(
            [shutil.which("ffmpeg"), "-v", "error", "-i", str(video), "-f", "null", "-"],
            capture_output=True,
            check=True,
        )
