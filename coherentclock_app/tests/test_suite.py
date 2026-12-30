"""Regression tests for signal processing, video inputs and the desktop session."""
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog

APP_DIR = Path(__file__).resolve().parent.parent
LAB_DIR = APP_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from coherentclock_app.cli import TELEMETRY_CSV_COLUMNS, process_video_file
from coherentclock_app.core.posture_engine import PostureAssessmentEngine, angle_3d_deg
from coherentclock_app.core.signal_engine import (
    CLOCKS,
    OfflineConfig,
    OnlineCoherentClockCounter,
    OnlineConfig,
    classify_count_confidence,
    dog_bandpass,
    prepare_oscillation,
    select_stream_candidate,
)


def _synth_world_frame(knee_angle_deg: float = 150.0, inverted: bool = False, right_thigh_scale: float = 1.0):
    w = np.zeros((33, 3), dtype=np.float32)
    if not inverted:
        w[11], w[12], w[23], w[24] = [-0.18, -0.45, 0.0], [0.18, -0.45, 0.0], [-0.14, 0.0, 0.0], [0.14, 0.0, 0.0]
        w[13], w[14], w[15], w[16] = [-0.22, -0.18, 0.0], [0.22, -0.18, 0.0], [-0.24, 0.08, 0.0], [0.24, 0.08, 0.0]
        flex = math.radians(180.0 - knee_angle_deg)
        w[25], w[26] = [-0.14, 0.40, 0.0], [0.14, 0.40 * right_thigh_scale, 0.0]
        w[27] = [-0.14, 0.40 + 0.40 * math.cos(flex), 0.40 * math.sin(flex)]
        w[28] = [0.14, 0.40 * right_thigh_scale + 0.40 * math.cos(flex), 0.40 * math.sin(flex)]
    else:
        w[11], w[12], w[23], w[24] = [-0.18, 0.45, 0.0], [0.18, 0.45, 0.0], [-0.14, 0.0, 0.0], [0.14, 0.0, 0.0]
        w[13], w[14], w[15], w[16] = [-0.20, 0.72, 0.0], [0.20, 0.72, 0.0], [-0.20, 0.98, 0.0], [0.20, 0.98, 0.0]
        w[25], w[26], w[27], w[28] = [-0.14, -0.40, 0.0], [0.14, -0.40, 0.0], [-0.14, -0.80, 0.0], [0.14, -0.80, 0.0]
    return w


class TestCoherentClock(unittest.TestCase):
    def test_01_k2_signal_recovery_and_confidence_tiers(self):
        self.assertEqual(CLOCKS, (0.0, 1.0))
        fps = 25.0
        t = np.arange(500, dtype=np.float32) / fps
        drift = (3.5 + 0.4 * t)[:, None]
        self.assertLess(float(np.abs(dog_bandpass(drift, fps, 3.0)[180:-180]).max()), 0.01)

        phase = np.concatenate((
            np.linspace(0.0, 3.0, 110, endpoint=False),
            np.full(55, 3.0),
            np.linspace(3.0, 5.0, 45, endpoint=False),
            np.full(55, 5.0),
            np.linspace(5.0, 7.0, 95),
        ))
        sig = np.column_stack((np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase))).astype(np.float32)
        mot = prepare_oscillation(dog_bandpass(sig, fps, 3.0), fps)
        cand, _ = select_stream_candidate(mot, fps, "embedder", OfflineConfig())
        self.assertIsNotNone(cand)
        self.assertEqual(round(cand.cycles), 7)

        zero_mot = prepare_oscillation(dog_bandpass(np.ones((120, 4), dtype=np.float32), fps, 3.0), fps)
        zcand, _ = select_stream_candidate(zero_mot, fps, "embedder", OfflineConfig())
        self.assertIsNone(zcand)

        self.assertEqual(classify_count_confidence(0.40), "high")
        self.assertEqual(classify_count_confidence(0.3999), "moderate")
        self.assertEqual(classify_count_confidence(0.25), "moderate")
        self.assertEqual(classify_count_confidence(0.01), "low")
        self.assertEqual(classify_count_confidence(0.0), "no_signal")
        self.assertEqual(classify_count_confidence(float("nan")), "no_signal")

    def test_02_posture_engine_angles_guard_and_eviction(self):
        self.assertAlmostEqual(angle_3d_deg(np.array([1.0, 0.0, 0.0]), np.zeros(3), np.array([0.0, 1.0, 0.0])), 90.0, places=4)
        pe = PostureAssessmentEngine(fps=25.0, bone_dev_limit=0.35)
        conf = np.full(33, 0.95, dtype=np.float32)

        for i in range(20):
            ang = 120.0 + 30.0 * math.sin(i * 0.3)
            snap = pe.update(_synth_world_frame(ang), conf)
            self.assertTrue(snap.pose_reliable)
            self.assertFalse(snap.inverted)

        hist_before = [len(h) for h in pe.bone_ratio_history]
        bad = pe.update(_synth_world_frame(140.0, right_thigh_scale=1.65), conf)
        self.assertFalse(bad.pose_reliable)
        self.assertEqual(bad.status_level, "occluded")
        self.assertEqual([len(h) for h in pe.bone_ratio_history], hist_before)

        torso_only = np.zeros(33, dtype=np.float32)
        torso_only[[11, 12, 23, 24]] = 0.95
        unm = pe.update(_synth_world_frame(140.0), torso_only)
        self.assertEqual(unm.status_level, "unmeasurable")
        self.assertTrue(math.isnan(unm.bilateral_asym_deg))

        pe_inv = PostureAssessmentEngine(fps=25.0)
        inv = pe_inv.update(_synth_world_frame(inverted=True), conf)
        self.assertTrue(inv.inverted)

        pe.configure(caution_asym_deg=10.0, alert_asym_deg=20.0, bone_dev_limit=0.30)
        with self.assertRaises(ValueError):
            pe.configure(caution_asym_deg=25.0, alert_asym_deg=20.0)

    def test_rom_uses_the_same_side_across_time(self):
        for moving in (False, True):
            engine = PostureAssessmentEngine(fps=25)
            for i in range(150):
                left = 180 if moving and i % 20 < 10 else 60
                world = _synth_world_frame(left)
                world[28] = _synth_world_frame(240 - left)[28]
                conf = np.ones(33)
                if not moving:
                    conf[27 + i % 2] = 0
                snap = engine.update(world, conf)
            self.assertEqual(snap.rom_deg, 120 if moving else 0)
            self.assertEqual(snap.rom_consistency_pct, 100 if moving else None)
            if moving:
                self.assertIn(snap.primary_joint, ("L_knee", "R_knee"))

    def test_rom_requires_two_observed_movements(self):
        pe = PostureAssessmentEngine(fps=10)
        conf = np.ones(33)
        for first, second, expected in ((0, 0, None), (4, 4, None), (40, 0, None), (40, 20, 50.0), (40, 40, 100.0)):
            with self.subTest(first=first, second=second):
                pe.reset()
                for t in range(20):
                    amplitude = first if t < 10 else second
                    angle = 100 + amplitude * (1 - math.cos(t * math.pi / 5)) / 2
                    snap = pe.update(_synth_world_frame(angle), conf)
                    if t < 4:
                        self.assertIsNone(snap.rom_deg)
                    if t < 19:
                        self.assertIsNone(snap.rom_consistency_pct)
                self.assertEqual(snap.rom_consistency_pct, expected)
                self.assertEqual(pe.summary()["final_rom_consistency_pct"], expected)
                self.assertEqual(snap.status_level, "caution" if expected == 50 else "good")
                if not first:
                    self.assertEqual(snap.rom_deg, 0.0)

    def test_rom_history_and_current_visibility(self):
        pe = PostureAssessmentEngine(fps=10)
        for t in range(20):
            snap = pe.update(_synth_world_frame(100 + (t % 2) * 40), np.ones(33))
        torso_only = np.zeros(33)
        torso_only[[11, 12, 23, 24]] = 0.95
        missing = pe.update(_synth_world_frame(), torso_only)
        self.assertTrue(missing.pose_reliable)
        self.assertEqual(missing.status_level, "unmeasurable")
        self.assertTrue(math.isnan(missing.bilateral_asym_deg))
        self.assertEqual(pe.summary()["symmetry_measurable_fraction"], round(20 / 21, 4))
        guarded = pe.update(_synth_world_frame(right_thigh_scale=1.65), np.ones(33))
        self.assertFalse(guarded.pose_reliable)
        self.assertTrue(math.isnan(guarded.torso_tilt_deg))
        self.assertEqual(guarded.rom_deg, snap.rom_deg)
        self.assertEqual(guarded.rom_consistency_pct, 100.0)
        for _ in range(101):
            last = pe.update(np.full((33, 3), np.nan), np.zeros(33))
        self.assertIsNone(last.rom_deg)
        self.assertIsNone(last.rom_consistency_pct)
        self.assertIsNone(pe.summary()["final_rom_deg"])
        self.assertFalse(any(pe.joint_history.values()))

    def test_held_frames_age_history_without_new_measurements(self):
        from coherentclock_app.core.renderer import render_annotated_frame
        pe = PostureAssessmentEngine(fps=10)
        for i in range(20):
            valid = pe.update(_synth_world_frame(100 + (i % 2) * 40), np.ones(33))
        bones = [list(h) for h in pe.bone_ratio_history]
        ema = pe.ema_asym, pe.ema_tilt, pe.ema_level
        held = pe.hold()
        self.assertEqual((held.frame_index, held.status_level, held.pose_reliable), (20, "held", False))
        self.assertTrue(all(math.isnan(v) for v in (held.bilateral_asym_deg, held.torso_tilt_deg,
                                                    held.primary_angle_deg, held.bone_distortion)))
        self.assertEqual(held.rom_deg, valid.rom_deg)
        self.assertEqual([len(pe.joint_history[k]) for k in ("L_knee", "R_knee")], [20, 20])
        frame = np.zeros((120, 160, 3), np.uint8)
        hud = render_annotated_frame(frame, np.full((33, 2), 0.5), _synth_world_frame(),
                                     np.ones(33), {}, held, [], [], 2.0)
        self.assertFalse(hud[66:-97].any())
        for _ in range(100):
            held = pe.hold()
        self.assertEqual([list(h) for h in pe.bone_ratio_history], bones)
        self.assertEqual((pe.ema_asym, pe.ema_tilt, pe.ema_level), ema)
        self.assertIsNone(held.rom_deg)
        self.assertIsNone(held.rom_consistency_pct)
        self.assertEqual(pe.summary()["held_fraction"], round(101 / 121, 4))
        self.assertEqual(pe.summary()["occluded_or_guarded_fraction"], 0)
        self.assertEqual(pe.summary()["reliable_fraction"], round(20 / 121, 4))
        resumed = pe.update(_synth_world_frame(), np.ones(33))
        self.assertEqual(resumed.frame_index, 121)
        self.assertEqual(len(pe.snapshots), 122)
        pe.reset()
        self.assertEqual(pe.summary()["held_fraction"], 0)

    def test_03_online_strict_causality_and_long_rest_bounded_handoff(self):
        fps = 25.0
        n_bout = 120
        phase = 2.0 * np.pi * (np.arange(n_bout, dtype=np.float32) / 40.0)
        rng = np.random.default_rng(7)
        basis = rng.normal(0.0, 1.0, size=(3, 1024)).astype(np.float32)
        basis /= np.linalg.norm(basis, axis=1, keepdims=True)
        emb = (np.sin(phase)[:, None] * basis[0:1] + 0.45 * np.cos(phase)[:, None] * basis[1:2] + 0.15 * basis[2:3]).astype(np.float32)
        img = np.zeros((n_bout, 33, 2), dtype=np.float32)
        wld = np.zeros((n_bout, 33, 3), dtype=np.float32)
        cnf = np.full((n_bout, 33), 0.95, dtype=np.float32)
        img[:, 11], img[:, 12], img[:, 23], img[:, 24] = [0.40, 0.30], [0.60, 0.30], [0.42, 0.60], [0.58, 0.60]
        wld[:, 11], wld[:, 12], wld[:, 23], wld[:, 24] = [-0.18, -0.45, 0.0], [0.18, -0.45, 0.0], [-0.14, 0.0, 0.0], [0.14, 0.0, 0.0]
        wld[:, 25] = np.stack([-0.14 + 0.08 * np.sin(phase), 0.35 + 0.12 * np.cos(phase), 0.15 * np.sin(phase)], axis=1)
        wld[:, 26] = np.stack([0.14 - 0.08 * np.sin(phase), 0.35 + 0.12 * np.cos(phase), 0.15 * np.sin(phase)], axis=1)
        wld[:, 27] = np.stack([-0.14 * np.ones(n_bout), 0.75 + 0.05 * np.cos(phase), np.zeros(n_bout)], axis=1)
        wld[:, 28] = np.stack([0.14 * np.ones(n_bout), 0.75 + 0.05 * np.cos(phase), np.zeros(n_bout)], axis=1)

        mid = n_bout // 2
        emb_p, img_p, wld_p, cnf_p = emb.copy(), img.copy(), wld.copy(), cnf.copy()
        emb_p[mid:] = rng.normal(0, 5, emb_p[mid:].shape).astype(np.float32)
        img_p[mid:] = np.nan; wld_p[mid:] = rng.normal(0, 3, wld_p[mid:].shape).astype(np.float32); cnf_p[mid:] = 0.0
        c1, c2 = OnlineCoherentClockCounter(fps=fps), OnlineCoherentClockCounter(fps=fps)
        changed = 0
        for t in range(n_bout):
            actual = c1.step(emb[t], img[t], wld[t], cnf[t], 1.333, keep_raw=False)
            altered = c2.step(emb_p[t], img_p[t], wld_p[t], cnf_p[t], 1.333, keep_raw=False)
            if t < mid:
                self.assertEqual(actual, altered)
            else:
                changed += actual != altered
        self.assertGreater(changed, 0)
        self.assertFalse(c1.raw_emb)

        accs, eofs = {}, {}
        for pause in (0, 1350, 2700):
            eng = OnlineCoherentClockCounter(fps=fps)
            for fi in [*range(n_bout), *([n_bout - 1] * pause), *range(n_bout)]:
                eng.step(emb[fi], img[fi], wld[fi], cnf[fi], 1.333, keep_raw=False)
            eofs[pause] = eng.flush_end_of_stream()["live_count"]
            accs[pause] = eng.acc_cycles_before_win
        self.assertEqual((eofs[0], eofs[1350], eofs[2700]), (6, 6, 6))
        self.assertAlmostEqual(accs[1350], accs[2700], places=6)

    def test_finite_coordinates_can_hide_sparse_observations(self):
        from coherentclock_app.core.session import FrameStream
        from coherentclock_app.core.tracker import FrameObservation

        frame = np.zeros((8, 8, 3), np.uint8)
        for stride, count in ((1, 15), (15, 5)):
            counter = OnlineCoherentClockCounter(25)
            stream = FrameStream(None, counter, PostureAssessmentEngine(25), all_frames=True)
            for i in range(300):
                wave = math.sin(2 * math.pi * i / 20)
                world = _synth_world_frame(130 + 40 * wave)
                image = .5 + .4 * world[:, :2]
                image[:, 1] += .1 * wave
                conf = np.full(33, float(i % stride == 0))
                obs = FrameObservation(i, 40*i, frame, 1.0, image, world, conf, conf, np.ones(8), 1.0)
                stream.push(frame, obs)
            end = stream.finish()
            self.assertEqual(end["pose_coverage"], 1)
            self.assertEqual(end["low_visibility"], stride > 1)
            self.assertEqual(end["visible_fraction"], round(1 / stride, 4))
            self.assertEqual(end["live_count"], count)
            self.assertEqual(counter.finalize_offline().count, count)

    def test_short_repeat_catches_up_and_freeze_keeps_source_time(self):
        from coherentclock_app.core.session import FrameStream
        from coherentclock_app.core.tracker import FrameObservation
        def analyze(values):
            seen = []
            def detect(frame, timestamp):
                seen.append((int(frame[0, 0, 0]), timestamp))
                return FrameObservation(len(seen)-1, timestamp, frame, 1.0, np.zeros((33, 2)),
                                        _synth_world_frame(), np.ones(33), np.ones(33), np.zeros(1024), 1.0)
            stream = FrameStream(Mock(process_frame=detect), OnlineCoherentClockCounter(fps=25),
                                 PostureAssessmentEngine(fps=25))
            for i, value in enumerate(values):
                _, state, pose = stream.push(np.full((8, 8, 3), value, np.uint8))
                self.assertEqual(pose.frame_index, i)
                if pose.status_level == "held":
                    self.assertFalse(state["is_active"])
                    self.assertEqual(state["energy_norm"], 0.0)
            stream.drain()
            stream.finish()
            self.assertEqual(stream.summary()["pending_frames"], 0)
            return stream, seen

        stream, seen = analyze([50, 51, 52, 53, 54])
        self.assertEqual(seen, [(50, 0), (51, 40), (52, 80), (53, 120), (54, 160)])
        self.assertEqual(stream.summary()["skipped_frames"], 0)
        stream, seen = analyze([50] + [52, 51, 49] * 10 + [58])
        self.assertEqual(seen, [(50, 0), (58, 40)])
        self.assertEqual(stream.summary()["skipped_frames"], 30)
        self.assertEqual(stream.posture.frame_count, 32)
        self.assertEqual(stream.posture.held_frames, 30)

    def test_scene_guard_keeps_local_motion(self):
        from coherentclock_app.core.session import same_scene
        rng = np.random.default_rng(9)
        anchor = cv2.GaussianBlur(rng.integers(25, 225, (240, 320, 3), np.uint8), (5, 5), 1)
        for dx, dy, level in ((2, 0, 0), (0, 0, 8), (-3.5, 1.25, -8)):
            moved = cv2.warpAffine(anchor, np.float32([[1, 0, dx], [0, 1, dy]]), (320, 240),
                                   borderMode=cv2.BORDER_REFLECT_101)
            moved = cv2.add(moved, (level, level, level, 0))
            self.assertTrue(same_scene(anchor, moved))
            moved[92:104, 130:144] = 220
            self.assertFalse(same_scene(anchor, moved))
        self.assertFalse(same_scene(anchor, anchor[1:]))

    def test_no_torso_and_cli_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "pattern.avi"
            video = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
            try:
                self.assertTrue(video.isOpened())
                for t in range(100):
                    frame = np.zeros((120, 160, 3), np.uint8)
                    x = 80 + round(50 * math.sin(2 * math.pi * t / 25))
                    cv2.circle(frame, (x, 60), 17, (30, 70, 220), -1)
                    video.write(frame)
            finally:
                video.release()
            res = process_video_file(src, caution_asym_deg=15, alert_asym_deg=26,
                                     bone_dev_limit_pct=24.5, bone_guard_enabled=False)
            self.assertFalse(res["torso_observed"])
            self.assertTrue(res["low_torso_coverage"])
            self.assertEqual(res["settings"], {"caution_asym_deg": 15, "alert_asym_deg": 26,
                                              "bone_dev_limit_pct": 24.5, "bone_guard_enabled": False})

    def test_pending_replay_preserves_display_and_recovers_progress(self):
        from coherentclock_app.core.session import FrameStream
        from coherentclock_app.core.tracker import FrameObservation

        frame = np.zeros((64, 80, 3), np.uint8)
        obs = FrameObservation(0, 0, frame, 1.25, np.zeros((33, 2)), _synth_world_frame(),
                               np.ones(33), np.ones(33), np.zeros(1024), 1.0)
        tracker = Mock()
        tracker.process_frame.side_effect = [obs, obs, RuntimeError("interrupted"), obs]
        counter = OnlineCoherentClockCounter(fps=25)
        stream = FrameStream(tracker, counter, PostureAssessmentEngine(fps=25))
        stream.push(frame)
        self.assertTrue(stream.push(frame.copy())[1]["repeat_overlay"])
        stream.push(frame.copy())
        self.assertTrue(all(f is frame for f in stream.pending))
        counter.live_count = 2
        counter.coherence = 0.55
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            stream.drain()
        meta = stream.summary()
        self.assertEqual((meta["counting_frames"], meta["pending_frames"], meta["skipped_frames"]), (2, 1, 0))
        stream.drain()
        self.assertEqual(stream.state["live_count"], 0)
        self.assertEqual(stream.summary()["online_live_tier"], "no_signal")
        self.assertEqual(stream.finish()["live_count"], 2)
        self.assertEqual(stream.summary()["counting_frames"], 3)

    def test_color_change_is_not_a_freeze(self):
        from coherentclock_app.core.session import same_scene
        a = np.full((120, 160, 3), (255, 0, 0), dtype=np.uint8)
        b = a.copy()
        b[40:70, 20:50] = (0, 0, 97)
        np.testing.assert_array_equal(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
        self.assertFalse(same_scene(a, b))

    def test_dual_clock_uniform_control(self):
        fps = 25
        t = np.arange(200) / fps
        x = np.column_stack((np.sin(2*np.pi*t), np.cos(2*np.pi*t))).astype(np.float32)
        motion = prepare_oscillation(x, fps)
        options = [select_stream_candidate(motion, fps, "pose", OfflineConfig(), clocks_grid=(k,))[0]
                   for k in (None, 0., 1.)]
        self.assertEqual([round(x.cycles) for x in options], [8, 8, 8])
        self.assertEqual([x.clock for x in options], [None, 0., 1.])

    def test_04_no_signal_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "blank.avi"
            dest = Path(tmp) / "blank.mp4"
            writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
            try:
                self.assertTrue(writer.isOpened())
                for _ in range(25):
                    writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            finally:
                writer.release()
            with patch("cv2.putText", wraps=cv2.putText) as captions:
                result = process_video_file(src, mode="pose", out_video=dest)
            self.assertEqual(result["confidence_tier"], "no_signal")
            self.assertEqual((result["frames"], result["counting_frames"], result["skipped_frames"]), (25, 1, 24))
            raw = process_video_file(src, all_frames=True)
            self.assertEqual((raw["frames"], raw["counting_frames"], raw["skipped_frames"]), (25, 25, 0))
            self.assertEqual(raw["confidence_tier"], "no_signal")
            self.assertEqual(result["offline_count"], 0)
            self.assertEqual(result["posture_summary"]["reliable_fraction"], 0)
            self.assertEqual(result["posture_summary"]["symmetry_measurable_fraction"], 0)
            self.assertIsNone(result["posture_summary"]["final_rom_deg"])
            self.assertIsNone(result["posture_summary"]["final_rom_consistency_pct"])
            self.assertIsNone(result["posture_summary"]["inverted_majority"])
            self.assertTrue(any("ROM --" in call.args[1] for call in captions.call_args_list))
            self.assertTrue(any("FINAL --" in call.args[1] for call in captions.call_args_list))
            self.assertTrue(dest.is_file())

    def test_05_standalone_samples_cli_and_export_safety(self):
        from coherentclock_app.gui import DEFAULT_SAMPLE, DEFAULT_UNSEEN
        self.assertTrue(DEFAULT_SAMPLE.is_file(), f"Missing clean sample: {DEFAULT_SAMPLE}")
        self.assertTrue(DEFAULT_UNSEEN.is_file(), f"Missing unseen sample: {DEFAULT_UNSEEN}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with self.assertRaises(ValueError):
                process_video_file(DEFAULT_SAMPLE, out_video=DEFAULT_SAMPLE)
            with self.assertRaises(FileNotFoundError):
                process_video_file(tmp_p / "does_not_exist.mp4")

            out_mp4, out_json, out_csv = tmp_p / "sq.mp4", tmp_p / "sq.json", tmp_p / "sq.csv"
            r_sq = process_video_file(DEFAULT_SAMPLE, out_video=out_mp4, out_json=out_json, out_csv=out_csv)
            self.assertEqual((r_sq["online_live_count"], r_sq["online_eof_count"], r_sq["offline_count"]), (6, 6, 5))
            self.assertEqual(json.loads(out_json.read_text()), r_sq)
            self.assertIn(r_sq["selected_clock"], (0.0, 1.0))
            self.assertTrue(out_mp4.is_file() and out_json.is_file() and out_csv.is_file())
            with out_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(tuple(rows[0].keys()), TELEMETRY_CSV_COLUMNS)
            self.assertEqual(len(rows), r_sq["frames"])

            from coherentclock_app.core.renderer import render_annotated_frame

            def check_energy(*args, **kwargs):
                self.assertEqual(args[7][-1], args[4]["energy_norm"])
                return render_annotated_frame(*args, **kwargs)

            with patch("coherentclock_app.cli.render_annotated_frame", check_energy):
                r_hs = process_video_file(DEFAULT_UNSEEN, out_video=out_mp4, out_csv=out_csv)
            with out_csv.open(encoding="utf-8") as f:
                last = list(csv.DictReader(f))[-1]
            self.assertEqual(int(last["live_count"]), r_hs["online_eof_count"])
            self.assertEqual((r_hs["online_live_count"], r_hs["online_eof_count"], r_hs["offline_count"]), (12, 12, 12))
            self.assertTrue(r_hs["posture_summary"]["inverted_majority"])

    def _studio(self):
        from coherentclock_app.gui import CoherentClockStudio
        self.qt = QApplication.instance() or QApplication([])
        self.assertEqual(self.qt.platformName(), "offscreen")
        app = CoherentClockStudio()
        self.errors = self.enterContext(patch.object(app, "_error"))
        self.confirm = self.enterContext(patch.object(app, "_may_discard", return_value=False))
        self.enterContext(patch.object(app, "_notify"))

        def cleanup():
            app._cancel_next()
            if app.capture is not None:
                app.capture.close()
                app.capture = None
            app.close()
            self.qt.processEvents()

        self.addCleanup(cleanup)
        app.show()
        self.qt.processEvents()
        return app

    def _step(self, app, count=1):
        for _ in range(count):
            app._cancel_next()
            app._process_one_frame()
        app._cancel_next()

    def test_manual_reference_preserves_session(self):
        from coherentclock_app.gui import DEFAULT_UNSEEN
        app = self._studio()
        app.start_video(DEFAULT_UNSEEN)
        self._step(app, 6)
        app.toggle_pause()
        session = app.capture
        before = list(session.posture.snapshots)
        self.assertTrue(any(session.posture.bone_ratio_history))
        app.open_settings_dialog()
        self.qt.processEvents()
        app.settings_dialog.relearn.click()
        app.settings_dialog.apply_btn.click()
        self.errors.assert_not_called()
        self.assertEqual(before, session.posture.snapshots)
        self.assertFalse(any(session.posture.bone_ratio_history))
        self.assertEqual(len(session.telemetry_rows), 6)
        app.toggle_pause()
        self._step(app)
        app.stop_and_recalibrate()
        self.assertEqual(session.frame_idx, 7)
        self.assertEqual(session.counter.t, 7)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "summary.json"
            session.export_json(target)
            history = json.loads(target.read_text())["settings_history"]
            self.assertEqual(history[-1]["settings"]["pose_reset_from"], 6)

    def test_review_rejects_mismatched_frames_and_separates_eof(self):
        from coherentclock_app.gui import DEFAULT_SAMPLE, DEFAULT_UNSEEN
        from coherentclock_app.review import CountTimeline

        cap = cv2.VideoCapture(str(DEFAULT_SAMPLE))
        try:
            ok, frame = cap.read()
            self.assertTrue(ok)
        finally:
            cap.release()
        timeline = CountTimeline()
        timeline.observe(0, 3, frame)
        timeline.observe(0, 3, frame)
        timeline.observe(0, 4, frame, eof=True)
        first, last = timeline.changes
        self.assertEqual((first.before, first.after, first.eof), (0, 3, False))
        self.assertEqual((last.before, last.after, last.eof), (3, 4, True))
        np.testing.assert_array_equal(first.read(DEFAULT_SAMPLE), frame)
        with self.assertRaises(ValueError):
            first.read(DEFAULT_UNSEEN)

    def test_input_policy_is_fixed_per_session(self):
        from coherentclock_app.gui import DEFAULT_SAMPLE

        app = self._studio()
        toggle = app.all_frames
        self.assertFalse(toggle.isChecked())
        toggle.click()
        app.start_video(DEFAULT_SAMPLE)
        self.assertFalse(toggle.isEnabled())
        self._step(app, 10)
        app.toggle_pause()
        toggle.click()
        self.assertTrue(toggle.isChecked())
        self.assertEqual(app.capture.session.summary()["counting_frames"], 10)
        app.stop_and_recalibrate()
        toggle.click()
        self.assertFalse(toggle.isChecked())
        self.assertEqual(app.capture.session.summary()["input_policy"], "all_frames")
        self.errors.assert_not_called()

    def test_06_gui_lifecycle_and_settings(self):
        from coherentclock_app.gui import DEFAULT_SAMPLE, DEFAULT_UNSEEN
        app = self._studio()
        with self.assertRaises(ValueError):
            app.apply_settings(caution_asym_deg=30.0, alert_asym_deg=20.0)
        app.recording_enabled.setChecked(True)
        app.start_video(DEFAULT_SAMPLE)
        session = app.capture
        self._step(app)
        app.apply_settings(camera_index=1, bone_dev_limit_pct=30.0)
        self._step(app)
        app.toggle_pause()
        self.assertEqual(session.status, "PAUSED")
        app.stop_and_recalibrate()
        self.assertEqual(session.status, "STOPPED")
        self.assertEqual(app.result_count.text(), "—")
        self.assertEqual(app.metrics["rom"].text(), "—")
        self.assertEqual(app.metrics["cons"].text(), "—")
        app.apply_settings(bone_guard_enabled=False, bone_dev_limit_pct=70.0)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "summary.json"
            app.start_video(Path(tmp) / "missing.mp4")
            self.errors.assert_called_once()
            app.start_video(DEFAULT_UNSEEN)
            self.confirm.assert_called_once()
            self.assertIs(app.capture, session)
            self.assertEqual((session.frame_idx, session.recording.count), (2, 2))
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")):
                app.export_json()
            saved = json.loads(target.read_text())
            self.assertIsNone(saved["posture_summary"]["final_rom_deg"])
            self.assertIsNone(saved["posture_summary"]["final_rom_consistency_pct"])
            self.assertEqual(saved["source"], DEFAULT_SAMPLE.name)
            self.assertTrue(saved["settings"]["bone_guard_enabled"])
            self.assertEqual(saved["settings"]["bone_dev_limit_pct"], 30.0)
            self.assertEqual(saved["settings"]["camera_index"], 0)
            self.assertEqual([x["from_frame"] for x in saved["settings_history"]], [0, 1])
            self.assertEqual(session.pending, {"recording"})
            self.assertFalse(app.close())
            self.assertEqual(self.confirm.call_count, 2)
            self.assertTrue(app.isVisible())
            self.assertEqual(session.recording.count, 2)

    def test_07_truncated_video_keeps_existing_outputs(self):
        from coherentclock_app.gui import DEFAULT_SAMPLE
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "broken.avi"
            cap = cv2.VideoCapture(str(DEFAULT_SAMPLE))
            writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
            try:
                for _ in range(50):
                    ok, frame = cap.read()
                    self.assertTrue(ok)
                    writer.write(cv2.resize(frame, (320, 240)))
            finally:
                writer.release()
                cap.release()
            src.write_bytes(src.read_bytes()[:src.stat().st_size // 2])
            targets = [Path(tmp) / ("result." + ext) for ext in ("mp4", "json", "csv")]
            for path in targets:
                path.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "Incomplete input"):
                process_video_file(src, out_video=targets[0], out_json=targets[1], out_csv=targets[2])
            self.assertTrue(all(path.read_bytes() == b"previous" for path in targets))
            self.assertFalse(list(Path(tmp).glob(".cc_*")))
            app = self._studio()
            app.start_video(src)
            session = app.capture
            while session.status == "TRACKING":
                self._step(app)
            self.assertLess(session.frame_idx, 50)
            self.assertEqual(session.status, f"PARTIAL {session.frame_idx}/50")
            self.assertEqual(len(session.telemetry_rows), session.frame_idx)
            self.assertIsNone(session.cap)
            self.errors.assert_not_called()

    def test_08_gui_read_error_and_eof(self):
        from coherentclock_app.gui import DEFAULT_UNSEEN
        app = self._studio()
        app.start_video(DEFAULT_UNSEEN)
        self._step(app)
        session = app.capture
        session.cap = Mock(wraps=session.cap)
        session.cap.read.side_effect = OSError("read interrupted")
        self._step(app)
        self.assertEqual(session.status, "ERROR")
        self.errors.assert_called_once()
        self.assertIsNone(session.cap)
        self.assertEqual(len(session.telemetry_rows), 1)
        self.confirm.return_value = True
        app.start_video(DEFAULT_UNSEEN)
        session = app.capture
        while session.status == "TRACKING":
            self._step(app)
        self.assertEqual(session.status, "COMPLETED")
        self.assertEqual(session.last_offline_result.count, 12)
        self.assertEqual(app.result_count.text(), "12")
        end = app.viewer.image
        app._review(-1)
        last = session.timeline.changes[-1]
        self.assertEqual(last.after, 12)
        self.assertEqual(session.timeline.selected, len(session.timeline.changes) - 1)
        np.testing.assert_array_equal(app.viewer.image, last.read(DEFAULT_UNSEEN))
        app._leave_review()
        self.assertIsNone(session.timeline.selected)
        self.assertIs(app.viewer.image, end)
        self.assertEqual(session.telemetry_rows[-1]["live_count"], session.online_eof_count)
        self.assertEqual(session.telemetry_rows[-1]["confidence_tier"], session.last_live_confidence)

    def test_recording_export_retry_and_segment_restart(self):
        from coherentclock_app.capture import Capture

        session = Capture(LAB_DIR / "samples" / "sample_handstand_unseen.mp4")
        self.addCleanup(session.close)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "overlay.mp4"
            target.write_bytes(b"previous")
            session.recording_enabled = True
            for _ in range(5):
                self.assertTrue(session.advance())
            with patch("coherentclock_app.cli._verify_mp4", side_effect=ValueError("incomplete")):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    session.save_recording(target)
            self.assertEqual(target.read_bytes(), b"previous")
            self.assertFalse(session.recording_enabled)
            self.assertEqual(session.pending, {"results", "recording"})
            session.save_recording(target)
            self.assertEqual(session.pending, {"results"})
            cap = cv2.VideoCapture(str(target))
            try:
                self.assertTrue(cap.isOpened())
                self.assertEqual(sum(cap.read()[0] for _ in range(6)), 5)
            finally:
                cap.release()
            session.recording_enabled = True
            self.assertTrue(session.advance())
            self.assertEqual((session.recording.count, session.frame_idx), (1, 6))
            self.assertEqual(session.pending, {"results", "recording"})

    def test_09_models_must_come_from_one_directory(self):
        from coherentclock_app.core.tracker import default_model_paths
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, COHERENTCLOCK_MODEL_DIR=tmp):
            (Path(tmp) / "pose_landmarker_lite.task").touch()
            with self.assertRaisesRegex(FileNotFoundError, "mobilenet_v3_small") as error:
                default_model_paths()
            self.assertNotIn(tmp, str(error.exception))

    def test_10_output_rollback(self):
        from coherentclock_app.cli import _staged_outputs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            first, new, last = root / "old.json", root / "new.csv", root / "old.mp4"
            first.write_bytes(b"original")
            last.write_bytes(b"video")
            replace = os.replace

            def fail_last(src, dst):
                if dst == last:
                    raise OSError("interrupted publication")
                replace(src, dst)

            with self.assertRaisesRegex(OSError, "interrupted publication"), patch("os.replace", fail_last):
                with _staged_outputs(first, new, last) as paths:
                    for p in paths:
                        p.write_bytes(b"updated")
            self.assertEqual(first.read_bytes(), b"original")
            self.assertEqual(last.read_bytes(), b"video")
            self.assertFalse(new.exists())
            self.assertFalse(list(root.glob(".cc_*")))

    def test_11_short_clip_coverage(self):
        counter = OnlineCoherentClockCounter(fps=25)
        image = np.zeros((33, 2), np.float32)
        world = _synth_world_frame()
        for i in range(2):
            counter.step(np.zeros(16), image, world, np.ones(33), 1.0)
            result = counter.finalize_offline()
            self.assertEqual(result.pose_coverage, 1.0)
            self.assertEqual(result.confidence_tier, "no_signal")


class TestPostureRecovery(unittest.TestCase):
    def test_damaged_first_measurements_do_not_lock_out_later_motion(self):
        shoulder = _synth_world_frame()
        shoulder[11, 1] -= 1
        displaced = _synth_world_frame()
        displaced[11, 1] += .5
        collapsed = _synth_world_frame()
        collapsed[11] = collapsed[12]
        for damage in (shoulder, displaced, collapsed, _synth_world_frame(right_thigh_scale=1.65)):
            pe = PostureAssessmentEngine(fps=25)
            for _ in range(10):
                self.assertFalse(pe.update(damage, np.ones(33)).pose_reliable)
            for angle in (100, 120, 140, 160, 140, 120):
                self.assertEqual(pe.update(_synth_world_frame(angle), np.ones(33)).status_level, "good")
            self.assertFalse(pe.update(damage, np.ones(33)).pose_reliable)

    def test_short_loss_and_prolonged_distortion_preserve_valid_reference(self):
        pe = PostureAssessmentEngine(fps=10)
        for _ in range(12):
            pe.update(_synth_world_frame(), np.ones(33))
        bones = [list(h) for h in pe.bone_ratio_history]
        for _ in range(3):
            pe.update(np.full((33, 3), np.nan), np.zeros(33))
        for _ in range(150):
            self.assertFalse(pe.update(_synth_world_frame(right_thigh_scale=1.65), np.ones(33)).pose_reliable)
        pe.configure(bone_guard_enabled=False)
        for _ in range(20):
            self.assertTrue(pe.update(_synth_world_frame(right_thigh_scale=1.65), np.ones(33)).pose_reliable)
        pe.configure(bone_guard_enabled=True)
        self.assertEqual([list(h) for h in pe.bone_ratio_history], bones)
        self.assertTrue(pe.update(_synth_world_frame(), np.ones(33)).pose_reliable)

    def test_reentry_after_torso_loss_starts_new_pose_history(self):
        old = _synth_world_frame(180)
        old[27] = _synth_world_frame(40)[27]
        new = _synth_world_frame()
        new[[25, 26, 27, 28], 1] += .2
        for frozen in (False, True):
            pe = PostureAssessmentEngine(fps=25)
            for _ in range(12):
                self.assertEqual(pe.update(old, np.ones(33)).status_level, "alert")
            for t in range(50):
                if t and frozen:
                    pe.hold()
                else:
                    pe.update(np.full((33, 3), np.nan), np.zeros(33))
            resumed = pe.update(new, np.ones(33))
            self.assertEqual((resumed.frame_index, resumed.status_level), (62, "good"))
            self.assertAlmostEqual(resumed.bilateral_asym_deg, 0)
            self.assertIsNone(resumed.rom_deg)
            self.assertEqual(pe.summary()["reliable_fraction"], round(13 / 63, 4))

    def test_long_gap_without_joint_pairs_drops_stale_symmetry_only(self):
        pe = PostureAssessmentEngine(fps=10)
        old = _synth_world_frame(180)
        old[27] = _synth_world_frame(40)[27]
        for _ in range(10):
            self.assertEqual(pe.update(old, np.ones(33)).status_level, "alert")
        torso = np.zeros(33)
        torso[[11, 12, 23, 24]] = 1
        for _ in range(20):
            self.assertEqual(pe.update(old, torso).status_level, "unmeasurable")
        self.assertFalse(pe.update(_synth_world_frame(right_thigh_scale=1.65), np.ones(33)).pose_reliable)
        self.assertEqual(pe.update(_synth_world_frame(), np.ones(33)).status_level, "good")


if __name__ == "__main__":
    unittest.main(verbosity=2)
