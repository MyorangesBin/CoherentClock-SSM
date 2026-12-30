"""Preserve source time while preventing a frozen picture from driving the tracker."""
from collections import deque
from dataclasses import replace
from math import ceil

import cv2
import numpy as np

from .signal_engine import PERIOD_BOUNDS_S, POSE_COVERAGE_FLOOR


def same_scene(anchor, frame):
    """Match a held image after a small global pan and brightness shift."""
    if anchor.shape != frame.shape:
        return False
    if cv2.norm(frame, anchor, cv2.NORM_INF) <= 2:
        return True
    h, w = frame.shape[:2]
    scale = min(1., 320 / max(h, w))
    w, h = round(w * scale), round(h * scale)
    if min(h, w) < 32:
        return False
    if scale < 1:
        anchor, frame = (cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA) for x in (anchor, frame))
    a, b = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (anchor, frame))
    shift = round(cv2.mean(b)[0] - cv2.mean(a)[0])
    if abs(shift) > 24:
        return False
    margin = min(h, w) // 20
    corners = cv2.goodFeaturesToTrack(a, 32, 0.01, margin)
    if corners is not None:
        points, valid, _ = cv2.calcOpticalFlowPyrLK(cv2.add(a, shift), b, corners, None,
                                                    winSize=(15, 15), maxLevel=1)
        if valid.any():
            dx, dy = np.median((points - corners)[valid > 0], axis=0)
            if max(abs(dx), abs(dy)) > margin:
                return False
            if max(abs(dx), abs(dy)) > 0.03:
                matrix = np.float32([[1, 0, dx], [0, 1, dy]])
                anchor = cv2.warpAffine(anchor, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
                mx, my = ceil(abs(dx)), ceil(abs(dy))
                anchor, frame = (x[my:h-my, mx:w-mx] for x in (anchor, frame))
    sample = frame[::4, ::4]
    valid = (sample > 2) & (sample < 253)
    delta = sample.astype(np.int16) - anchor[::4, ::4]
    offset = int(np.median(delta[valid])) if valid.any() else shift
    if abs(offset) > 24:
        return False
    expected = cv2.add(anchor, (offset, offset, offset, 0))
    def luminance(image):
        return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1)

    gray = cv2.absdiff(luminance(frame), luminance(expected))
    if cv2.mean(gray)[0] > 2:
        return False
    grid = (w // 12, h // 12)
    if cv2.resize(gray, grid, interpolation=cv2.INTER_AREA).max() > 4:
        return False
    color = cv2.resize(cv2.absdiff(frame, expected), grid, interpolation=cv2.INTER_AREA)
    return bool(color.max() <= 24)


class FrameStream:
    """Short runs are replayed in order for counting. Long freezes consume no model time."""

    def __init__(self, tracker, counter, posture, *, all_frames=False):
        self.tracker, self.counter, self.posture = tracker, counter, posture
        self.all_frames = all_frames
        self.frames = self.repeats = self.skipped = 0
        self.obs = self.state = None
        self.pending = deque()
        self.infer_times = []
        self.limit = max(2, ceil(PERIOD_BOUNDS_S[0] * counter.fps))

    def _coverage(self):
        c = self.counter
        return dict(low_torso_coverage=c.covered_frames < POSE_COVERAGE_FLOOR * c.t,
                    visible_fraction=round(c.visible_frames / max(1, c.t), 4),
                    low_visibility=c.visible_frames < POSE_COVERAGE_FLOOR * c.t)

    def _annotate(self, state):
        state.update(self._coverage())
        return state

    def _count(self, frame, first=None):
        obs = first or self.tracker.process_frame(frame, round(self.counter.t * 1000 / self.counter.fps))
        state = self.counter.step(obs.embedding, obs.image_landmarks, obs.world_landmarks,
                                  obs.visibility, obs.aspect)
        self.infer_times.append(obs.infer_ms)
        return obs, self._annotate(state)

    def drain(self):
        while self.pending:
            self._count(self.pending[0])
            self.pending.popleft()

    def _hold(self, frame, anchor):
        self.frames += 1
        self.repeats += 1
        exact = np.array_equal(frame, anchor)
        if self.repeats < self.limit and len(self.pending) == self.repeats - 1:
            used = sum(f.nbytes for f in self.pending if f is not anchor)
            if exact or used + frame.nbytes <= 32 * 1024**2:
                self.pending.append(anchor if exact else frame)
                return dict(self._still(self.state), repeat_overlay=exact)
        self.skipped += len(self.pending) + 1
        self.pending.clear()
        return self._still(self.state)

    def push(self, frame, first=None):
        if not self.all_frames:
            anchor = self.obs.frame_bgr if self.obs else None
            if anchor is not None and same_scene(anchor, frame):
                state = self._hold(frame, anchor)
                return replace(self.obs, frame_bgr=frame), state, self.posture.hold()
            self.drain()
            self.repeats = 0
        obs, state = self._count(frame, first)
        snap = self.posture.update(obs.world_landmarks, obs.posture_confidence)
        self.obs, self.state = obs, state
        self.frames += 1
        return obs, state, snap

    @staticmethod
    def _still(state):
        return dict(state, held=True, is_active=False, energy_norm=0.0)

    def finish(self):
        state = self._annotate(self.counter.flush_end_of_stream())
        return self._still(state) if self.repeats else state

    def summary(self):
        pending = len(self.pending)
        return dict(frames=self.frames, counting_frames=self.frames - self.skipped - pending,
                    pending_frames=pending, skipped_frames=self.skipped,
                    input_policy="all_frames" if self.all_frames else "freeze_guard",
                    torso_observed=self.counter.covered_frames > 0,
                    **self._coverage(),
                    online_live_tier=self.state["confidence_tier"])
