"""One desktop session, from the first decoded frame through export and review."""

from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .cli import Mp4Writer, atomic_write_text, build_telemetry_csv, declared_frames, make_telemetry_row, same_path
from .core.posture_engine import PostureAssessmentEngine
from .core.renderer import draw_pose_overlay
from .core.session import FrameStream
from .core.signal_engine import OnlineCoherentClockCounter
from .core.tracker import DualStreamTracker
from .review import CountTimeline


def default_settings():
    return dict(
        camera_index=0,
        caution_asym_deg=12.0,
        alert_asym_deg=22.0,
        bone_guard_enabled=True,
        bone_dev_limit_pct=35.0,
        show_torso_axes=True,
        show_hip_trail=True,
    )


def validate_settings(settings):
    values = default_settings()
    for key in values.keys() & settings.keys():
        value = settings[key]
        if key == "camera_index":
            values[key] = int(value)
        elif isinstance(values[key], bool):
            values[key] = bool(value)
        else:
            values[key] = round(float(value), 1)
    if not 0 <= values["camera_index"] <= 16:
        raise ValueError("摄像头编号应为 0 至 16。")
    if not 1 <= values["caution_asym_deg"] < values["alert_asym_deg"] <= 90:
        raise ValueError("角度应在 1° 至 90° 之间，提醒阈值须低于警告阈值。")
    if not 10 <= values["bone_dev_limit_pct"] <= 100:
        raise ValueError("骨长偏移阈值应在 10% 至 100% 之间。")
    return values


class Capture:
    def __init__(self, source: Path | int, mode="dual", all_frames=False, settings=None, online_cfg=None):
        if mode not in ("dual", "embedder", "pose"):
            raise ValueError("未知计数模式")
        self.is_webcam = isinstance(source, int)
        self.source_path = None if self.is_webcam else Path(source).resolve()
        self.source_label = f"Live Webcam ({source})" if self.is_webcam else Path(source).name
        if self.source_path and not self.source_path.is_file():
            raise FileNotFoundError(f"找不到视频文件 {self.source_label}")
        self.settings = validate_settings(settings or {})
        self._camera_at_start = source if self.is_webcam else self.settings["camera_index"]
        self._settings_history = []
        self._pose_reset = None
        self.timeline = CountTimeline()
        self.hip_trail = deque(maxlen=42)
        self.energy_hist = deque(maxlen=160)
        self.active_hist = deque(maxlen=160)
        self.telemetry_rows = []
        self.pending = set()
        self.recording_enabled = False
        self.recording_error = self.recording = self._record_dir = None
        self.frame_idx = self.online_stride_count = 0
        self.last_live_confidence = "no_signal"
        self.last_offline_result = self.last_posture_summary = self.online_eof_count = None
        self.image = self._source_frame = None
        self.state = {}
        self.status = "TRACKING"

        with ExitStack() as opening:
            self.cap = cv2.VideoCapture(source if self.is_webcam else str(self.source_path))
            opening.callback(self.cap.release)
            if not self.cap.isOpened():
                raise ValueError(f"无法打开 {self.source_label}")
            fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
            if not 1 <= fps <= 1000:
                if not self.is_webcam:
                    raise ValueError("视频帧率超出 1 至 1000 FPS 范围。")
                fps = 25.0
            self.source_fps = fps
            self.expected_frames = 0 if self.is_webcam else declared_frames(self.cap)
            ok, frame = self.cap.read()
            if not ok or frame is None:
                raise ValueError(f"无法读取 {self.source_label} 的第一帧。")
            self.tracker = opening.enter_context(DualStreamTracker())
            self._primed = self.tracker.process_frame(frame, 0)
            self.counter = OnlineCoherentClockCounter(fps=fps, mode=mode, online_cfg=online_cfg)
            self.posture = PostureAssessmentEngine(fps=fps)
            self.configure(self.settings)
            self.session = FrameStream(self.tracker, self.counter, self.posture, all_frames=all_frames)
            opening.pop_all()

    def configure(self, settings, relearn=False):
        values = validate_settings({**self.settings, **settings})
        if self.cap is None:
            return
        self.posture.configure(
            caution_asym_deg=values["caution_asym_deg"],
            alert_asym_deg=values["alert_asym_deg"],
            bone_dev_limit=round(values["bone_dev_limit_pct"] / 100, 4),
            bone_guard_enabled=values["bone_guard_enabled"],
        )
        if relearn:
            self.posture.reset_reference()
            self.hip_trail.clear()
            self._pose_reset = self.frame_idx
        self.settings = values

    def advance(self) -> bool:
        if self.status != "TRACKING" or self.cap is None:
            return False
        try:
            first, self._primed = self._primed, None
            if first is not None:
                frame = first.frame_bgr
            else:
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    status = "DISCONNECTED" if self.is_webcam else "COMPLETED"
                    if self.frame_idx < self.expected_frames:
                        status = f"PARTIAL {self.frame_idx}/{self.expected_frames}"
                    self.finish(status)
                    return False
            self._accept(*self.session.push(frame, first))
            return True
        except Exception:
            self.status = "ERROR"
            self._release()
            raise

    def _accept(self, obs, state, snap):
        self.state = state
        self.online_stride_count = int(state["live_count"])
        if self.source_path:
            self._source_frame = obs.frame_bgr
            self.timeline.observe(self.frame_idx, self.online_stride_count, self._source_frame)
        settings = dict(self.settings, camera_index=self._camera_at_start)
        if self._pose_reset is not None:
            settings["pose_reset_from"] = self._pose_reset
        if not self._settings_history or settings != self._settings_history[-1]["settings"]:
            self._settings_history.append(dict(from_frame=self.frame_idx, settings=settings))
        hip = obs.image_landmarks[[23, 24]]
        self.hip_trail.append(tuple(map(float, hip.mean(axis=0))) if np.isfinite(hip).all() else None)
        self.energy_hist.append(state["energy_norm"])
        self.active_hist.append(state["is_active"])
        self.last_live_confidence = state["confidence_tier"]
        self.telemetry_rows.append(
            make_telemetry_row(self.frame_idx, self.frame_idx / self.source_fps, state, snap)
        )
        self.pending.add("results")
        self.frame_idx += 1
        self.image = obs.frame_bgr
        if snap.status_level != "held" or state.get("repeat_overlay"):
            self.image = draw_pose_overlay(
                self.image,
                obs.image_landmarks,
                obs.world_landmarks,
                obs.posture_confidence,
                self.hip_trail,
                show_axes=settings["show_torso_axes"],
                show_trail=settings["show_hip_trail"],
            )
        if self.recording_enabled:
            self._record_frame()

    def finish(self, status="STOPPED"):
        if self.cap is None:
            return
        try:
            try:
                if status != "ERROR":
                    self.session.drain()
            finally:
                self._release()
            if self.frame_idx and status != "ERROR":
                self._finalize()
            self.status = status
        except Exception:
            self.status = "ERROR"
            raise

    def _finalize(self):
        last = self.frame_idx - 1
        self.state = self.session.finish()
        self.online_eof_count = int(self.state["live_count"])
        self.last_live_confidence = self.state["confidence_tier"]
        self.telemetry_rows[-1] = make_telemetry_row(
            last, last / self.source_fps, self.state, self.posture.snapshots[-1], final=True
        )
        self.pending.add("results")
        self.energy_hist[-1], self.active_hist[-1] = self.state["energy_norm"], self.state["is_active"]
        if self.source_path:
            self.timeline.observe(last, self.online_eof_count, self._source_frame, eof=True)
            self._source_frame = None
        self.last_offline_result = self.counter.finalize_offline()
        self.last_posture_summary = self.posture.summary()

    def _release(self):
        self._primed = None
        with ExitStack() as closing:
            if self.cap is not None:
                closing.callback(self.cap.release)
                self.cap = None
            if self.tracker is not None:
                closing.callback(self.tracker.close)
                self.tracker = None
            if self.recording:
                self.recording.close()

    def _clear_recording(self):
        if self.recording:
            self.recording.close()
            self.recording = None
        if self._record_dir:
            self._record_dir.cleanup()
            self._record_dir = None

    def close(self):
        try:
            self._release()
        finally:
            self._clear_recording()

    def _record_frame(self):
        try:
            if not self.recording or "recording" not in self.pending:
                self._clear_recording()
                self._record_dir = tempfile.TemporaryDirectory(prefix="coherentclock_")
                self.recording = Mp4Writer(Path(self._record_dir.name) / "overlay.mp4", self.source_fps)
            self.recording.append(self.image)
            self.pending.add("recording")
        except Exception as exc:
            self.recording_enabled = False
            self.recording_error = exc

    def _target(self, path):
        target = Path(path).resolve()
        if self.source_path and (target == self.source_path or same_path(target, self.source_path)):
            raise ValueError("无法覆盖正在分析的源文件。")
        if target.is_dir():
            raise IsADirectoryError("请选择文件名。")
        if not self.telemetry_rows:
            raise ValueError("还没有可导出的分析结果。")
        return target

    def save_recording(self, path):
        if not self.recording or not self.recording.count:
            raise ValueError("尚未录制骨架视频。")
        target = self._target(path)
        self.recording_enabled = False
        self.recording.save(target)
        self.pending.discard("recording")

    def export_csv(self, path):
        atomic_write_text(self._target(path), build_telemetry_csv(self.telemetry_rows))
        self.pending.discard("results")

    def export_json(self, path):
        target = self._target(path)
        res = self.last_offline_result
        payload = {
            "source": self.source_label,
            "fps": self.source_fps,
            **self.session.summary(),
            "online_live_count": self.online_stride_count,
            "online_eof_count": self.online_eof_count,
            "online_eof_tier": self.last_live_confidence if self.online_eof_count is not None else None,
            "live_confidence_tier": self.last_live_confidence,
            "offline_recalibrated": (
                {
                    "count": res.count,
                    "stream": res.selected_stream,
                    "clock": res.selected_clock,
                    "coherence": round(res.coherence, 4),
                    "confidence_tier": res.confidence_tier,
                }
                if res
                else None
            ),
            "posture_summary": self.last_posture_summary or self.posture.summary(),
            "status": self.status,
            "declared_frames": self.expected_frames or None,
            "mode": self.counter.mode,
            "settings": self._settings_history[-1]["settings"],
            "settings_history": self._settings_history,
        }
        atomic_write_text(target, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        self.pending.discard("results")
