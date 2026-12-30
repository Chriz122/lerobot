"""Asynchronous raw and annotated rollout video recording."""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import threading
from collections.abc import Mapping

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CAMERAS = ("ego", "wrist_left", "wrist_right")


def draw_ego_modes(image: np.ndarray, left: str, right: str, *, pinn_active: bool = False) -> None:
    """Render the EGO display labels without changing arm control or telemetry."""
    for i, (arm, mode) in enumerate((("LEFT", left), ("RIGHT", right))):
        if mode == "FROZEN":
            mode = "ACT"
        elif mode.partition("/")[0].strip() in ("IBVS", "PINN"):
            mode = "PINN" if pinn_active else "IBVS"
        x = i * (image.shape[1] // 2)
        color = (75, 226, 198) if mode.partition(" / ")[0] == "ACT" else (255, 202, 85)
        cv2.rectangle(image, (x, 0), (x + image.shape[1] // 2 - 1, 33), (16, 24, 36), -1)
        cv2.rectangle(image, (x, 0), (x + 4, 33), color, -1)
        cv2.putText(image, arm, (x + 12, 22), cv2.FONT_HERSHEY_SIMPLEX, .48, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(image, mode, (x + 76, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)


class RolloutVideoRecorder:
    """Write synchronized camera frames without blocking the control loop."""

    def __init__(self, directory: str, fps: float, queue_size: int = 12) -> None:
        if fps <= 0:
            raise ValueError("Video recording fps must be positive.")
        self._ffmpeg = shutil.which("ffmpeg")
        if self._ffmpeg is None:
            raise FileNotFoundError("ffmpeg is required to record rollout MP4 videos.")
        encoders = subprocess.run(
            [self._ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout
        available_encoders = {line.split()[1] for line in encoders.splitlines() if len(line.split()) > 1}
        self._codec = next((codec for codec in ("libx264", "mpeg4") if codec in available_encoders), None)
        if self._codec is None:
            raise RuntimeError("ffmpeg has neither the libx264 nor MPEG-4 encoder required for MP4 output.")
        logger.info("[IBVS] MP4 編碼器：%s", self._codec)
        self.directory = directory
        self.fps = fps
        os.makedirs(directory, exist_ok=True)
        self._interval = 1.0 / fps
        self._next_frame_time = 0.0
        self._queue: queue.Queue[dict[str, np.ndarray] | None] = queue.Queue(maxsize=queue_size)
        self._writers: dict[str, tuple[subprocess.Popen, tuple[int, int], str]] = {}
        self._error: Exception | None = None
        self._dropped = 0
        self._closed = False
        self._thread = threading.Thread(target=self._write_loop, name="rollout-video-writer", daemon=True)
        self._thread.start()

    def submit(
        self,
        elapsed_s: float,
        raw_frames: Mapping[str, np.ndarray | None],
        annotated_frames: Mapping[str, np.ndarray | None],
    ) -> None:
        """Queue one synchronized raw/annotated frame set at the configured output rate."""
        self._raise_worker_error()
        if self._closed:
            raise RuntimeError("Cannot submit frames after the video recorder is closed.")
        if elapsed_s + 1e-9 < self._next_frame_time:
            return
        self._next_frame_time = elapsed_s + self._interval

        packet: dict[str, np.ndarray] = {}
        for camera in CAMERAS:
            for kind, frames in (("raw", raw_frames), ("yoloe_tracking", annotated_frames)):
                frame = frames.get(camera)
                if frame is None:
                    continue
                image = np.asarray(frame)
                if image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError(f"{camera} {kind} frame must be an HxWx3 image.")
                packet[f"{camera}_{kind}"] = np.array(image, dtype=np.uint8, copy=True)
        if not packet:
            return
        try:
            self._queue.put_nowait(packet)
        except queue.Full:
            self._dropped += 1

    def close(self) -> None:
        """Finish writing queued frames and report encoder failures or dropped frames."""
        if self._closed:
            self._raise_worker_error()
            return
        self._closed = True
        while self._thread.is_alive():
            try:
                self._queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self._thread.join()
        self._raise_worker_error()
        if self._dropped:
            logger.warning(
                "[IBVS] 錄影佇列滿載，略過 %d 組同步影格；影片仍保留在 %s",
                self._dropped,
                self.directory,
            )
        else:
            logger.info("[IBVS] 三路 raw 與標註影片已存至：%s", self.directory)

    def _raise_worker_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("Rollout video recording failed.") from self._error

    def _write_loop(self) -> None:
        try:
            while True:
                packet = self._queue.get()
                try:
                    if packet is None:
                        return
                    for stream, rgb in packet.items():
                        height, width = rgb.shape[:2]
                        size = (width, height)
                        if stream not in self._writers:
                            path = os.path.join(self.directory, f"{stream}.mp4")
                            command = [
                                self._ffmpeg,
                                "-hide_banner",
                                "-loglevel",
                                "error",
                                "-y",
                                "-f",
                                "rawvideo",
                                "-pixel_format",
                                "rgb24",
                                "-video_size",
                                f"{width}x{height}",
                                "-framerate",
                                f"{self.fps:g}",
                                "-i",
                                "pipe:0",
                                "-an",
                                "-vf",
                                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                "-c:v",
                                self._codec,
                                *(["-preset", "ultrafast", "-crf", "23"]
                                  if self._codec == "libx264" else ["-q:v", "5"]),
                                "-pix_fmt",
                                "yuv420p",
                                "-movflags",
                                "+faststart",
                                path,
                            ]
                            process = subprocess.Popen(
                                command,
                                stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                            self._writers[stream] = (process, size, path)
                        process, expected_size, path = self._writers[stream]
                        if size != expected_size:
                            raise ValueError(
                                f"{stream} frame size changed from {expected_size} to {size}."
                            )
                        if process.poll() is not None:
                            raise RuntimeError(
                                f"ffmpeg exited early for {path} (status {process.returncode})."
                            )
                        if process.stdin is None:
                            raise RuntimeError(f"ffmpeg has no input pipe for {path}.")
                        process.stdin.write(np.ascontiguousarray(rgb).tobytes())
                finally:
                    self._queue.task_done()
        except Exception as exc:
            self._error = exc
        finally:
            for process, _, path in self._writers.values():
                try:
                    if process.stdin is not None and not process.stdin.closed:
                        process.stdin.close()
                    return_code = process.wait(timeout=30)
                    if return_code and self._error is None:
                        self._error = RuntimeError(
                            f"ffmpeg failed to finalize {path} (status {return_code})."
                        )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    if self._error is None:
                        self._error = RuntimeError(f"Could not finalize MP4 video {path}.")
                        self._error.__cause__ = exc
