"""MediaPipe CPU Dual-Stream Tracker (PoseLandmarker VIDEO + ImageEmbedder)."""
from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter_ns
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import numpy as np


def default_model_paths() -> tuple[Path, Path]:
    configured = os.environ.get("COHERENTCLOCK_MODEL_DIR")
    base = Path(configured).expanduser() if configured else Path(__file__).resolve().parents[1] / "models"
    pose, embedder = base / "pose_landmarker_lite.task", base / "mobilenet_v3_small.tflite"
    missing = [model.name for model in (pose, embedder) if not model.is_file()]
    if missing:
        source = "COHERENTCLOCK_MODEL_DIR" if configured else "coherentclock_app/models"
        raise FileNotFoundError(f"Missing models in {source}: {', '.join(missing)}")
    return pose, embedder


@dataclass
class FrameObservation:
    frame_index: int
    timestamp_ms: int
    frame_bgr: np.ndarray
    aspect: float
    image_landmarks: np.ndarray
    world_landmarks: np.ndarray
    visibility: np.ndarray
    posture_confidence: np.ndarray
    embedding: np.ndarray
    infer_ms: float


class DualStreamTracker:
    """Sequential per-frame MediaPipe PoseLandmarker (VIDEO) + ImageEmbedder CPU tracker."""

    def __init__(self, pose_model: Path | None = None, embedder_model: Path | None = None):
        if pose_model is None or embedder_model is None:
            default_pose, default_emb = default_model_paths()
            self.pose_model = Path(pose_model or default_pose)
            self.embedder_model = Path(embedder_model or default_emb)
        else:
            self.pose_model = Path(pose_model)
            self.embedder_model = Path(embedder_model)
        self._landmarker = None
        self._embedder = None
        self._last_ts = -1
        self._frame_idx = 0

    def open(self):
        self.close()
        try:
            self._landmarker = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(self.pose_model), delegate=BaseOptions.Delegate.CPU),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                )
            )
            self._embedder = vision.ImageEmbedder.create_from_options(
                vision.ImageEmbedderOptions(
                    base_options=BaseOptions(model_asset_path=str(self.embedder_model), delegate=BaseOptions.Delegate.CPU),
                    l2_normalize=True,
                )
            )
        except Exception:
            self.close()
            raise
        self._last_ts = -1
        self._frame_idx = 0
        return self

    def close(self):
        errors = []
        if self._landmarker is not None:
            lm = self._landmarker
            self._landmarker = None
            try:
                lm.close()
            except Exception as exc:
                errors.append(exc)
        if self._embedder is not None:
            em = self._embedder
            self._embedder = None
            try:
                em.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def __enter__(self):
        return self.open()

    def __exit__(self, *args):
        self.close()

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FrameObservation:
        if self._landmarker is None or self._embedder is None:
            self.open()
        ts = int(timestamp_ms)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        t0 = perf_counter_ns()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        image_lm = np.full((33, 2), np.nan, dtype=np.float32)
        world_lm = np.full((33, 3), np.nan, dtype=np.float32)
        visibility = np.zeros(33, dtype=np.float32)
        posture_confidence = np.zeros(33, dtype=np.float32)

        pres = self._landmarker.detect_for_video(mp_img, ts)
        if pres.pose_landmarks and pres.pose_world_landmarks:
            pl = pres.pose_landmarks[0]
            wl = pres.pose_world_landmarks[0]
            for j in range(33):
                image_lm[j, 0] = pl[j].x
                image_lm[j, 1] = pl[j].y
                world_lm[j, 0] = wl[j].x
                world_lm[j, 1] = wl[j].y
                world_lm[j, 2] = wl[j].z
                v = pl[j].visibility if pl[j].visibility is not None else 0.0
                p = pl[j].presence if pl[j].presence is not None else 1.0
                visibility[j] = v
                posture_confidence[j] = float(v) * float(p)

        eres = self._embedder.embed(mp_img)
        emb = np.asarray(eres.embeddings[0].embedding, dtype=np.float32)
        infer_ms = (perf_counter_ns() - t0) / 1e6

        obs = FrameObservation(
            frame_index=self._frame_idx, timestamp_ms=ts, frame_bgr=frame_bgr,
            aspect=float(w) / max(float(h), 1.0),
            image_landmarks=image_lm, world_landmarks=world_lm,
            visibility=visibility, posture_confidence=posture_confidence,
            embedding=emb, infer_ms=infer_ms,
        )
        self._frame_idx += 1
        return obs
