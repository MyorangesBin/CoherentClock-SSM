"""CoherentClock Studio desktop — local video and camera analysis."""

import argparse
import math
from pathlib import Path
import sys
from time import perf_counter

from PySide6.QtCore import QEvent, QTimer, QSize, Qt, QPoint
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QProgressBar,
    QWidget,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coherentclock_app.capture import Capture, default_settings, validate_settings
from coherentclock_app.widgets import (
    BLUE,
    DIM,
    INK,
    STYLE,
    ModePicker,
    Sample,
    Toggle,
    Trace,
    Viewer,
    Welcome,
    button,
    icon,
    label,
    layout,
    line,
    stamp,
    timecode,
)

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
DEFAULT_SAMPLE = SAMPLES / "sample_squats_compound.mp4"
DEFAULT_UNSEEN = SAMPLES / "sample_handstand_unseen.mp4"
MODES = {"dual": "双流计数", "embedder": "仅画面", "pose": "仅姿态"}
STATUS = {
    "TRACKING": "分析中",
    "PAUSED": "已暂停",
    "STOPPED": "已停止",
    "COMPLETED": "分析完成",
    "DISCONNECTED": "设备已断开",
    "ERROR": "分析中断",
}
POSE = {
    "held": "画面重复",
    "good": "未见异常",
    "caution": "建议回看",
    "alert": "偏差较大",
    "occluded": "暂停提示",
    "unmeasurable": "暂不可测",
}
KEYS = [
    ("O", "打开视频"),
    ("Space", "暂停或继续"),
    ("S", "停止并复算"),
    ("←   →", "回看计数变化"),
    ("Esc", "退出回看或专注视图"),
    ("E", "导出 JSON"),
    ("C", "导出 CSV"),
    ("F", "切换专注视图"),
]
NEUTRAL, POSITIVE, NOTICE, ALERT = (
    ("#535D6D", "#F1F3F6"),
    ("#0D7357", "#E5F6F0"),
    ("#925000", "#FFF2DA"),
    ("#AD3328", "#FEECE9"),
)


def badge(widget, text, colors=NEUTRAL):
    widget.setText(text)
    if getattr(widget, "_colors", None) != colors:
        widget.setFixedHeight(24)
        widget._colors = colors
        widget.setStyleSheet(
            f"font-size:12px; font-weight:550; color:{colors[0]}; background:{colors[1]};"
            "border-radius:11px; padding:3px 10px;"
        )


def dialog_shell(owner, title):
    window = QDialog(owner)
    window.setWindowTitle(title)
    window.setWindowModality(Qt.WindowModal)
    window.setMinimumWidth(420)
    box = layout(window, column=True, gap=14, pad=(26, 22, 26, 24))
    box.addWidget(label(title, 21, weight=600))
    return window, box


def settings_panel(owner):
    win, box = dialog_shell(owner, "分析设置")
    inputs = {}
    for key, text, low, high, unit in [
        ("camera_index", "摄像头编号", 0, 16, ""),
        ("caution_asym_deg", "左右角差提醒", 1, 90, " °"),
        ("alert_asym_deg", "左右角差警告", 1, 90, " °"),
        ("bone_dev_limit_pct", "骨长偏移上限", 10, 100, " %"),
    ]:
        row = layout()
        row.addWidget(label(text), 1)
        field = QDoubleSpinBox() if unit else QSpinBox()
        if unit:
            field.setDecimals(1)
            field.setSuffix(unit)
        field.setAccessibleName(text)
        field.setFixedWidth(90)
        field.setAlignment(Qt.AlignCenter)
        field.setButtonSymbols(QAbstractSpinBox.NoButtons)
        field.setRange(low, high)
        field.setValue(owner.settings[key])
        row.addWidget(button("", field.stepDown, "minus", "icon", "减小" + text, 16))
        row.addWidget(field)
        row.addWidget(button("", field.stepUp, "plus", "icon", "增大" + text, 16))
        box.addLayout(row)
        inputs[key] = field
    box.addWidget(line())
    for key, name in [
        ("bone_guard_enabled", "骨长异常时暂停姿态提示"),
        ("show_torso_axes", "显示躯干坐标轴"),
        ("show_hip_trail", "显示髋部轨迹"),
    ]:
        inputs[key] = Toggle(name)
        inputs[key].setChecked(owner.settings[key])
        box.addWidget(inputs[key])
    win.relearn = Toggle("重新建立姿态参照，保留计数")
    if owner.is_running:
        box.addWidget(win.relearn)
    error = label("", 13, ALERT[0])
    error.hide()
    box.addWidget(error)

    def apply():
        args = {k: v.isChecked() if isinstance(v, Toggle) else v.value() for k, v in inputs.items()}
        try:
            owner.apply_settings(relearn=win.relearn.isChecked(), **args)
        except ValueError as exc:
            error.setText(str(exc))
            error.show()
            return
        win.accept()

    def reset():
        for k, v in default_settings().items():
            (inputs[k].setChecked if isinstance(v, bool) else inputs[k].setValue)(v)
        win.relearn.setChecked(False)
        error.hide()

    row = layout(gap=8)
    row.addWidget(button("恢复默认", reset, style="flat"))
    row.addStretch()
    row.addWidget(button("取消", win.reject))
    win.apply_btn = button("应用设置", apply, style="primary")
    row.addWidget(win.apply_btn)
    box.addLayout(row)
    return win


class CoherentClockStudio(QMainWindow):
    def __init__(self, online_cfg=None):
        super().__init__()
        self.setWindowTitle("CoherentClock Studio")
        self.setWindowIcon(icon("logo", BLUE, 64))
        self.setMinimumSize(940, 640)
        self.resize(1200, 770)
        self.setAcceptDrops(True)
        font = QFont()
        font.setFamilies(
            ["Helvetica Neue", "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC"]
        )
        self.setFont(font)
        self.setStyleSheet(STYLE)
        self.capture = self.settings_dialog = None
        self.online_cfg = online_cfg
        self.settings = default_settings()
        self.timer = QTimer(self, singleShot=True)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._process_one_frame)
        self._fps = 0.0
        self._build_ui()
        self._bind_shortcuts()
        self._sync()

    @property
    def is_running(self):
        return self.capture is not None and self.capture.status in ("TRACKING", "PAUSED")

    def _build_ui(self):
        shell = QWidget()
        shell.setObjectName("paper")
        self.setCentralWidget(shell)
        box = layout(shell, column=True)
        bar = layout(gap=8, pad=(24, 14, 24, 14))
        self.back = button("", self._home, "home", "icon", "返回首页")
        bar.addWidget(self.back)
        self.brand = button(" CoherentClock", None, "logo", "brand", size=31)
        self.brand.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.brand.setFocusPolicy(Qt.NoFocus)
        bar.addWidget(self.brand)
        self.studio = label("Studio", 20, DIM)
        bar.addWidget(self.studio)
        self.filename = label("", 16, weight=550)
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.filename.installEventFilter(self)
        bar.addWidget(self.filename, 1)
        self.status = label()
        bar.addWidget(self.status)
        self.focus_reading = label("", 15, BLUE, 550)
        bar.addWidget(self.focus_reading)
        bar.addStretch(1)
        self.privacy = label("仅在本机处理", 13, DIM)
        self.lock = stamp("lock", DIM, 15)
        bar.addWidget(self.lock)
        bar.addWidget(self.privacy)
        self.open_again = button("", self.open_video_dialog, "open", "icon", "更换视频  O", 20)
        self.camera_again = button("", self.start_webcam, "camera", "icon", "使用摄像头", 20)
        bar.addWidget(self.open_again)
        bar.addWidget(self.camera_again)
        bar.addSpacing(6)
        bar.addWidget(line(True))
        self.shortcuts = button("", self._shortcuts, "keyboard", "icon", "键盘快捷键", 21)
        bar.addWidget(self.shortcuts)
        self.settings_button = button("", self.open_settings_dialog, "settings", "icon", "分析设置", 20)
        bar.addWidget(self.settings_button)
        self.export = button(" 导出", self._export_menu, "export", "primary")
        bar.addWidget(self.export)
        box.addLayout(bar)
        box.addWidget(line())
        self.stack = QStackedWidget()
        self.stack.addWidget(self._welcome())
        self.stack.addWidget(self._workspace())
        box.addWidget(self.stack, 1)
        box.addWidget(line())
        options = layout(gap=18, pad=(28, 12, 28, 12))
        options.addWidget(stamp("layers", DIM))
        self.mode = ModePicker()
        self.mode.setAccessibleName("计数模式")
        self.mode.setToolTip("选择下一次分析的模式。双流模式会在人体不可见时改用画面周期。")
        for value, text in MODES.items():
            self.mode.addItem(text, value)
        self.mode.setFixedWidth(120)
        options.addWidget(self.mode)
        self.all_frames = Toggle("逐帧分析", "不跳过定格画面，用于复现报告主实验")
        self.recording_enabled = Toggle("录制骨架", "仅录制开启期间的视频，结束后在「导出」中保存 MP4")
        self.recording_enabled.toggled.connect(self._toggle_recording)
        self.recording_enabled.clicked.connect(lambda: self.setFocus())
        options.addWidget(self.all_frames)
        options.addWidget(self.recording_enabled)
        options.addStretch()
        self.footer = label("", 13, DIM)
        options.addWidget(self.footer)
        box.addLayout(options)
        self.notice = label("", 14, "white")
        self.notice.setParent(shell)
        self.notice.setStyleSheet("background:#20242a;color:white;border-radius:12px;padding:12px 22px;")
        self.notice.hide()
        self.notice_timer = QTimer(self, singleShot=True)
        self.notice_timer.timeout.connect(self.notice.hide)
        self.drop_hint = label("松开以分析视频", 21, BLUE, 600)
        self.drop_hint.setParent(shell)
        self.drop_hint.setAlignment(Qt.AlignCenter)
        self.drop_hint.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.drop_hint.setStyleSheet(
            "background:rgba(239,245,255,240); color:#174fca; font-size:21px;"
            "border:2px dashed #5383eb; border-radius:17px;"
        )
        self.drop_hint.hide()

    def _welcome(self):
        screen = QWidget()
        outer = layout(screen, pad=(46, 24, 46, 24))
        body = QWidget()
        body.setMaximumWidth(1040)
        outer.addWidget(body)
        zone = layout(body, column=True)
        zone.addStretch()
        hero = Welcome()
        hero.setMinimumHeight(244)
        hero.setMaximumHeight(330)
        intro = layout(hero, column=True, pad=(46, 14, 0, 14))
        intro.addStretch()
        intro.addWidget(label("开始动作分析", 38, weight=650))
        intro.addSpacing(11)
        intro.addWidget(label("跟踪人体姿态，查看动作次数和节奏变化。", 16, "#4B5669"))
        intro.addSpacing(31)
        actions = layout(gap=12)
        self.open_btn = button(" 打开视频", self.open_video_dialog, "open", "primary", size=20)
        self.camera_btn = button(" 摄像头", self.start_webcam, "camera", size=20)
        for b in (self.open_btn, self.camera_btn):
            b.setFixedSize(134, 46)
            actions.addWidget(b)
        actions.addStretch()
        intro.addLayout(actions)
        intro.addSpacing(15)
        intro.addWidget(label("或将本地视频拖入窗口", 13, DIM))
        intro.addStretch()
        zone.addWidget(hero, 6)
        zone.addSpacing(30)
        zone.addWidget(label("示例视频", 18, weight=600))
        zone.addSpacing(14)
        samples = layout(gap=20)
        self.squat = Sample("变速深蹲", "两次停顿   ·   15.68 秒", DEFAULT_SAMPLE, 333)
        self.walk = Sample("倒立行走", "倒置姿态   ·   11.80 秒", DEFAULT_UNSEEN, 107)
        self.squat.clicked.connect(lambda: self.start_video(DEFAULT_SAMPLE))
        self.walk.clicked.connect(lambda: self.start_video(DEFAULT_UNSEEN))
        samples.addWidget(self.squat, 1)
        samples.addWidget(self.walk, 1)
        zone.addLayout(samples)
        zone.addStretch()
        return screen

    def _workspace(self):
        screen = QWidget()
        body = layout(screen, gap=28, pad=(28, 18, 28, 18))
        left = layout(column=True)
        self.viewer = Viewer()
        self.viewer.pressed.connect(self._viewer_clicked)
        left.addWidget(self.viewer, 6)
        controls = layout(gap=12, pad=(0, 11, 0, 11))
        self.transport = button("", self._transport, "pause", "play", "暂停", 17)
        self.stop_btn = button(
            " 停止并复算", lambda: self.stop_and_recalibrate(), "stop", "flat", "停止并复算  S", 16
        )
        self.timestamp = label("", 14, weight=550)
        self.position = QProgressBar()
        self.position.setTextVisible(False)
        self.position.setFixedHeight(4)
        self.position.setStyleSheet(
            "QProgressBar { border:none; background:#e9ebf1; border-radius:2px; } "
            "QProgressBar::chunk { background:#275ee4; border-radius:2px; }"
        )
        self.position.setAccessibleName("视频进度")
        self.speed = button("原速", self._speed, style="flat", tip="切换原速回放和快速分析，不改变原帧时间")
        self.speed.setCheckable(True)
        self.expand = button("", self._focus, "max", "icon", "专注视图  F")
        for item in (self.transport, self.stop_btn, self.timestamp, self.position, self.speed, self.expand):
            controls.addWidget(item, 1 if item is self.position else 0)
        left.addLayout(controls)
        self.chart_bar = QWidget()
        header = layout(self.chart_bar, gap=8, pad=(0, 6, 0, 3))
        self.chart_bar.setFixedHeight(45)
        self.chart_rule = line()
        left.addWidget(self.chart_rule)
        self.wave_symbol = stamp("motion", BLUE)
        header.addWidget(self.wave_symbol)
        self.wave_title = label("运动强度", 15, weight=600)
        header.addWidget(self.wave_title)
        header.addStretch()
        self.wave_hint = label("", 13, DIM)
        header.addWidget(self.wave_hint)
        self.prev_btn = button("", lambda: self._review(-1), "previous", "icon", "上一个变化点  ←")
        self.next_btn = button("", lambda: self._review(1), "next", "icon", "下一个变化点  →")
        self.leave_btn = button("", self._leave_review, "close", "icon", "退出回看  Esc")
        for b in (self.prev_btn, self.next_btn, self.leave_btn):
            header.addWidget(b)
        left.addWidget(self.chart_bar)
        self.trace = Trace()
        self.trace.picked.connect(lambda i: self._review(index=i))
        left.addWidget(self.trace, 1)
        body.addLayout(left, 1)
        self.divider = line()
        self.divider.setFixedWidth(1)
        self.divider.setMaximumHeight(16777215)
        self.divider.setMinimumHeight(0)
        body.addWidget(self.divider)
        self.aside = self._details()
        body.addWidget(self.aside)
        return screen

    def _details(self):
        panel = QWidget()
        panel.setFixedWidth(318)
        side = layout(panel, column=True, pad=(0, 4, 0, 4))
        top = layout()
        top.addWidget(label("动作计数", 19, weight=600))
        top.addStretch()
        self.conf = label()
        top.addWidget(self.conf)
        side.addLayout(top)
        side.addStretch(2)
        numbers = layout(gap=10)
        self.live_count = label("0", 49, BLUE, 550)
        self.result_count = label("—", 49, INK, 550)
        for value, name in [(self.live_count, "实时累计"), (self.result_count, "结束复算")]:
            group = layout(column=True, gap=1)
            group.addWidget(label(name, 14, DIM))
            group.addWidget(value)
            numbers.addLayout(group, 1)
        side.addLayout(numbers)
        self.meta = label("", 13, DIM)
        side.addWidget(self.meta)
        side.addStretch(2)
        self.advice = label("", 14, INK)
        self.advice.setWordWrap(True)
        self.advice.setFixedHeight(58)
        side.addWidget(self.advice)
        side.addStretch(3)
        side.addWidget(line())
        side.addStretch(3)
        row = layout(gap=7)
        row.addWidget(stamp("pose", INK, 20))
        self.pose_title = label("姿态评估", 18, weight=600)
        row.addWidget(self.pose_title)
        row.addStretch()
        self.pose_badge = label()
        row.addWidget(self.pose_badge)
        side.addLayout(row)
        side.addStretch(1)
        self.metrics = {}
        for key, title, help_text in [
            ("asym", "左右关节角差", "当前可见的左右关节对之间的平均角度差"),
            ("tilt", "躯干倾角", "躯干相对竖直方向的偏离角度"),
            ("rom", "关节活动范围", "最近 10 秒内活动范围最大的一侧关节"),
            ("cons", "前后行程比", "最近 10 秒前后两段活动范围的较小值与较大值之比"),
        ]:
            row = layout(pad=(0, 5, 0, 5))
            name = label(title, 14, DIM)
            name.setToolTip(help_text)
            row.addWidget(name)
            row.addStretch()
            self.metrics[key] = label("—", 15, weight=550)
            row.addWidget(self.metrics[key])
            side.addLayout(row)
            side.addStretch(1)
        self.feedback = label("", 13, DIM)
        self.feedback.setWordWrap(True)
        self.feedback.setFixedHeight(42)
        side.addWidget(self.feedback)
        side.addStretch(2)
        side.addWidget(line())
        side.addStretch(2)
        stats = layout()
        for attr, name, tip in [
            ("visible", "躯干可见", "计数帧中躯干可见的比例"),
            ("reliable", "可靠姿态", "源帧中通过姿态检查的比例，重复帧不新增测量"),
        ]:
            col = layout(column=True, gap=3)
            key = label(name, 13, DIM)
            key.setToolTip(tip)
            col.addWidget(key)
            value = label("—", 17, weight=550)
            col.addWidget(value)
            setattr(self, attr, value)
            stats.addLayout(col, 1)
        side.addLayout(stats)
        return panel

    def _bind_shortcuts(self):
        for key, action in [
            ("O", self.open_video_dialog),
            ("S", self.stop_and_recalibrate),
            ("E", self.export_json),
            ("C", self.export_csv),
            ("F", self._focus),
            ("Escape", self._escape),
            ("Left", lambda: self._review(-1)),
            ("Right", lambda: self._review(1)),
        ]:
            QShortcut(QKeySequence(key), self).activated.connect(action)
        self.space = QShortcut(QKeySequence("Space"), self)
        self.space.activated.connect(self.toggle_pause)
        QApplication.instance().focusChanged.connect(self._focus_changed)

    def _focus_changed(self, old, new):
        self.space.setEnabled(self.is_running and (new is self or not new or new is self.transport))

    def _sync(self):
        c = self.capture
        inside = c is not None
        self.stack.setCurrentIndex(int(inside))
        for w in (self.brand, self.studio, self.privacy, self.lock):
            w.setVisible(not inside)
        for w in (self.filename, self.back, self.open_again, self.camera_again, self.export, self.status):
            w.setVisible(inside)
        self.mode.setEnabled(not self.is_running)
        self.all_frames.setEnabled(not self.is_running)
        self._focus_changed(None, QApplication.focusWidget())
        self.trace.capture = c
        self.focus_reading.setVisible(inside and self.aside.isHidden())
        if not inside:
            self.footer.setText("支持 MP4、MOV、AVI、MKV 等格式")
            return
        self._title()
        self.recording_enabled.setText("录制中" if self.is_running and c.recording_enabled else "录制骨架")
        if c.last_offline_result and c.frame_idx:
            rate = c.last_offline_result.count * 60 * c.source_fps / c.frame_idx
            active_fraction = sum(row["is_active"] for row in c.telemetry_rows) / c.frame_idx
            self.result_count.setToolTip(f"整段复算每分钟 {rate:.1f} 次" if rate else "未检出稳定周期")
            self.wave_symbol.setToolTip(f"活动帧占比 {active_fraction:.0%}")
        else:
            self.result_count.setToolTip("分析结束或手动停止后，根据整段视频重新计数。")
            self.wave_symbol.setToolTip("最近的运动强度")
        self.export.setEnabled(bool(c.telemetry_rows))
        active = c.status == "TRACKING"
        badge(
            self.status,
            STATUS.get(c.status, c.status.replace("PARTIAL", "未读完")),
            POSITIVE if active or c.status == "COMPLETED" else NOTICE,
        )
        shape, name = (
            ("pause", "暂停") if active else ("play", "继续") if self.is_running else ("restart", "重新分析")
        )
        self.transport.setIcon(icon(shape, "white", 17))
        self.transport.setAccessibleName(name)
        self.transport.setToolTip(name + ("  Space" if self.is_running else ""))
        self.stop_btn.setVisible(self.is_running)
        self.speed.setVisible(self.is_running and not c.is_webcam)
        self.position.setVisible(c.expected_frames > 0)
        self.position.setRange(0, max(1, c.expected_frames))
        self.viewer.setCursor(
            Qt.PointingHandCursor if self.is_running or c.timeline.selected is not None else Qt.ArrowCursor
        )
        reviewable = bool(self.trace.reviewable)
        self.trace.setCursor(Qt.PointingHandCursor if reviewable else Qt.ArrowCursor)
        self.wave_symbol.setPixmap(icon("chart" if reviewable else "motion", BLUE, 18).pixmap(QSize(18, 18), 2.0))
        self.wave_title.setText("计数变化" if reviewable else "运动强度")
        self.wave_title.setToolTip(
            "标记读数变化，并非逐次动作的边界" if reviewable else "最近 160 帧的归一化运动强度"
        )
        for b in (self.prev_btn, self.next_btn):
            b.setVisible(reviewable)
        self.leave_btn.setVisible(c.timeline.selected is not None)
        if reviewable:
            self.wave_hint.setText("点击变化点查看原帧")
            self.prev_btn.setEnabled(c.timeline.selected != 0)
            self.next_btn.setEnabled(c.timeline.selected != len(c.timeline.changes) - 1)
        self._refresh()

    def _refresh(self):
        c = self.capture
        self.viewer.image = c.image
        self.viewer.update()
        self.trace.update()
        self.timestamp.setText(
            timecode(c.frame_idx / c.source_fps)
            + ("  /  " + timecode(c.expected_frames / c.source_fps) if c.expected_frames else "")
        )
        self.position.setValue(min(c.frame_idx, c.expected_frames))
        if not self.trace.reviewable:
            self.wave_hint.setText(
                "等待输入"
                if not c.frame_idx
                else "画面重复"
                if c.state.get("held")
                else "活动"
                if c.state.get("is_active")
                else "静止或低活动"
            )
        self._counts(c)
        self._pose(c.posture.snapshots[-1] if c.frame_idx else None)
        self.visible.setText(f"{c.state.get('visible_fraction', 0):.0%}" if c.frame_idx else "—")
        self.reliable.setText(f"{c.posture.reliable_frames / c.frame_idx:.0%}" if c.frame_idx else "—")
        extra = (
            f"处理 {self._fps:.1f} fps"
            if self.is_running
            else MODES[c.counter.mode] + (" · 逐帧" if c.session.all_frames else " · 定格保护")
        )
        self.footer.setText(f"{c.frame_idx:,} 帧    ·    源 {c.source_fps:.5g} fps    ·    {extra}")
        if c.frame_idx == 1:
            self.export.setEnabled(True)

    def _counts(self, c):
        final = c.last_offline_result
        value = c.online_eof_count if c.online_eof_count is not None else c.online_stride_count
        tier = final.confidence_tier if final else c.last_live_confidence
        self.live_count.setText(str(value))
        self.result_count.setText(str(final.count) if final and tier != "no_signal" else "—")
        self.focus_reading.setText(f"实时 {value}" + (f"    复算 {self.result_count.text()}" if final else ""))
        self.live_count.setToolTip(
            f"常规更新 {c.online_stride_count} 次，末帧补算 {value} 次" if final else "截至当前帧的在线累计次数"
        )
        if tier == "no_signal":
            self.meta.setText("暂未找到稳定周期")
        else:
            stream = final.selected_stream if final else c.state["stream"]
            clock = final.selected_clock if final else c.state["clock"]
            score = final.coherence if final else c.state["coherence_raw"]
            kind = "弧长" if clock >= 0.75 else "混合" if clock >= 0.25 else "活动时间"
            self.meta.setText(f"{'姿态' if stream == 'pose' else '画面'}  ·  {kind}  ·  相干度 {score:.3f}")
        self.meta.setToolTip("相干度表示周期峰的相对强度，不代表计数正确的概率。")
        if c.status.startswith("PARTIAL") or c.status in ("ERROR", "DISCONNECTED"):
            state, style, note = "结果不完整", ALERT, "输入中断，当前结果只覆盖已处理的画面。"
        elif c.state.get("low_visibility") and (value or tier != "no_signal"):
            state, style, note = "躯干可见度低", NOTICE, "画面周期可能来自背景，请核对视频中的人物动作。"
        elif tier == "no_signal":
            state, style = "无信号" if final else "等待周期", NEUTRAL
            note = (
                "未检出稳定周期，无法确定整段次数。" if final else "等待连续重复的动作。结束后将根据整段视频复算。"
            )
        elif final and final.count != value:
            state, style = "建议复核", NOTICE
            note = f"实时累计比复算{'多' if value > final.count else '少'} {abs(value - final.count)} 次。"
            note += "点击变化点回看。" if self.trace.reviewable else "请结合实际动作核对。"
        else:
            state = {"high": "周期清晰", "moderate": "周期一般", "low": "周期较弱"}[tier]
            style = POSITIVE if tier == "high" else NEUTRAL
            note = "分析结束后，将根据整段视频复算次数。"
            if final:
                note = "两种读数一致，仍可回看计数变化。" if self.trace.reviewable else "两种读数一致。"
        badge(self.conf, state, style)
        if getattr(self, "_advice_style", None) != style:
            self._advice_style = style
            self.advice.setStyleSheet(
                f"background:{style[1]}; color:{style[0]}; padding:5px 12px; border-radius:9px; font-size:13px;"
            )
        self.advice.setText(note)

    def _pose(self, s):
        def angle(v):
            return f"{v:.1f}°" if math.isfinite(v) else "—"

        status = s.status_level if s else ""
        badge(
            self.pose_badge,
            POSE.get(status, "等待画面"),
            {"good": POSITIVE, "caution": NOTICE, "alert": ALERT}.get(status, NEUTRAL),
        )
        self.pose_title.setText("原帧姿态" if self.capture.timeline.selected is not None else "姿态评估")
        self.feedback.setText(s.feedback_zh if s else "等待首帧")
        self.metrics["asym"].setText(angle(s.bilateral_asym_deg) if s else "—")
        self.metrics["tilt"].setText((angle(s.torso_tilt_deg) + (" · 倒置" if s.inverted else "")) if s else "—")
        motion = "—"
        if s and s.rom_deg is not None:
            side, _, joint = s.primary_joint.partition("_")
            part = {"knee": "膝", "hip": "髋", "elbow": "肘", "shoulder": "肩"}.get(joint, joint)
            motion = f"{'左' if side == 'L' else '右'}{part}  {s.rom_deg:.0f}°"
        self.metrics["rom"].setText(motion)
        self.metrics["cons"].setText(
            f"{s.rom_consistency_pct:.0f}%" if s and s.rom_consistency_pct is not None else "—"
        )

    def _title(self):
        if self.capture:
            text = "摄像头" if self.capture.is_webcam else self.capture.source_label
            self.filename.setToolTip(text)
            name = {DEFAULT_SAMPLE: "变速深蹲", DEFAULT_UNSEEN: "倒立行走"}.get(self.capture.source_path, text)
            self.filename.setMaximumWidth(self.filename.fontMetrics().horizontalAdvance(name) + 5)
            self.filename.setText(
                self.filename.fontMetrics().elidedText(name, Qt.ElideMiddle, max(1, self.filename.width() - 2))
            )

    def eventFilter(self, obj, event):
        if obj is self.filename and event.type() == QEvent.Resize:
            self._title()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "aside"):
            self.aside.setFixedWidth(min(400, max(288, int(self.width() * 0.275))))
            QTimer.singleShot(0, self._title)

    def _focus(self):
        if self.capture:
            self._set_details_visible(self.aside.isHidden())
            self.setFocus()

    def _set_details_visible(self, show):
        for widget in (self.aside, self.divider, self.chart_bar, self.chart_rule, self.trace):
            widget.setVisible(show)
        self.focus_reading.setVisible(not show)
        self.expand.setIcon(icon("max" if show else "min", INK, 18))
        self.expand.setToolTip("专注视图  F" if show else "恢复侧栏与时间线  F")
        self.expand.setAccessibleName(self.expand.toolTip())

    def _escape(self):
        if self.capture and self.capture.timeline.selected is not None:
            self._leave_review()
        elif self.aside.isHidden():
            self._focus()

    def _review(self, step=1, *, index=None):
        if not self.trace.reviewable:
            return
        c = self.capture
        current = c.timeline.selected
        if index is None:
            index = (0 if step > 0 else len(c.timeline.changes) - 1) if current is None else current + step
        if not 0 <= index < len(c.timeline.changes):
            return
        change = c.timeline.changes[index]
        try:
            image = change.read(c.source_path)
        except Exception:
            self._error("无法核对原帧，请确认视频文件仍在原位置且内容未变。")
            return
        c.timeline.selected = index
        self._sync()
        self.viewer.image = image
        self.viewer.update()
        s = change.frame / c.source_fps
        self.position.setValue(change.frame + 1)
        self.timestamp.setText(f"原帧 {change.frame}   ·   {s:.2f} 秒")
        self._pose(c.posture.snapshots[change.frame])
        self.wave_hint.setText(
            f"{index + 1} / {len(c.timeline.changes)}     {'末帧补算' if change.eof else '实时'} {change.before} → {change.after}"
        )

    def _leave_review(self):
        if self.capture and self.capture.timeline.selected is not None:
            self.capture.timeline.selected = self.trace.hover = None
            self._sync()

    def _transport(self):
        if self.is_running:
            self.toggle_pause()
        elif self.capture:
            c = self.capture
            self._start(c.source_path if c.source_path else self.settings["camera_index"])

    def _viewer_clicked(self):
        if self.is_running:
            self.toggle_pause()
        else:
            self._leave_review()

    def _toggle_recording(self, checked):
        if self.is_running:
            self.capture.recording_enabled = checked
            self.recording_enabled.setText("录制中" if checked else "录制骨架")

    def _speed(self, fast):
        self.speed.setText("快速" if fast else "原速")
        self.setFocus()

    def _cancel_next(self):
        self.timer.stop()

    def _schedule_next(self, delay=1):
        if self.capture and self.capture.status == "TRACKING":
            self.timer.start(max(1, delay))

    def _process_one_frame(self):
        self._cancel_next()
        c = self.capture
        if not c or c.status != "TRACKING":
            return
        start = perf_counter()
        try:
            if c.advance():
                self._refresh()
                dt = max(1e-4, perf_counter() - start)
                if not c.state.get("held"):
                    self._fps = 0.85 * self._fps + 0.15 / dt if self._fps else 1 / dt
                if c.recording_error:
                    self.recording_enabled.setChecked(False)
                    self._error(f"录制已中断，{c.recording_error}")
                    c.recording_error = None
            else:
                self._sync()
        except Exception as exc:
            self._sync()
            self._error(str(exc))
            return
        interval = 0 if self.speed.isChecked() or c.is_webcam else 1 / c.source_fps
        self._schedule_next(round((interval - (perf_counter() - start)) * 1000))

    def toggle_pause(self):
        if self.is_running:
            self.capture.status = "TRACKING" if self.capture.status == "PAUSED" else "PAUSED"
            self._cancel_next()
            self._sync()
            self.setFocus()
            self._schedule_next()

    def stop_and_recalibrate(self):
        if self.is_running:
            self._cancel_next()
            try:
                self.capture.finish()
            except Exception as exc:
                self._error(str(exc))
            self._sync()

    def _start(self, source):
        self._cancel_next()
        try:
            next_session = Capture(
                source, self.mode.currentData(), self.all_frames.isChecked(), self.settings, self.online_cfg
            )
            if self.capture:
                if self.capture.pending and not self._may_discard():
                    next_session.close()
                    return
                self.capture.close()
            self.capture = next_session
            self.trace.hover = None
            self._fps = 0.0
            self._toggle_recording(self.recording_enabled.isChecked())
            self._sync()
            self.setFocus()
            QTimer.singleShot(0, self._title)
        except Exception as exc:
            self._error(str(exc))
        finally:
            self._schedule_next()

    def start_video(self, path):
        self._start(Path(path))

    def start_webcam(self):
        self._start(self.settings["camera_index"])

    def open_video_dialog(self):
        if self.is_running:
            self.setFocus()
        self._cancel_next()
        path, _ = QFileDialog.getOpenFileName(
            self, "打开运动视频", "", "视频文件 (*.mp4 *.mov *.avi *.mkv *.m4v *.webm);;全部文件 (*)"
        )
        if path:
            self.start_video(path)
        else:
            self._schedule_next()

    def dragEnterEvent(self, event):
        paths = event.mimeData().urls()
        if len(paths) == 1 and paths[0].isLocalFile() and Path(paths[0].toLocalFile()).is_file():
            self.drop_hint.setGeometry(self.stack.geometry().adjusted(22, 18, -22, -18))
            self.drop_hint.raise_()
            self.drop_hint.show()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.drop_hint.hide()

    def dropEvent(self, event):
        self.drop_hint.hide()
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()
            self.start_video(Path(urls[0].toLocalFile()))

    def apply_settings(self, *, relearn=False, **changes):
        settings = validate_settings({**self.settings, **changes})
        if self.is_running:
            self.capture.configure(settings, relearn)
        self.settings = settings

    def _panel(self, win):
        self._cancel_next()
        win.setAttribute(Qt.WA_DeleteOnClose)
        win.finished.connect(lambda: self.setFocus())
        win.finished.connect(lambda: self._schedule_next())
        win.open()

    def open_settings_dialog(self):
        self.settings_dialog = settings_panel(self)
        self._panel(self.settings_dialog)

    def _shortcuts(self):
        win, box = dialog_shell(self, "键盘快捷键")
        for key, action in KEYS:
            row = layout()
            row.addWidget(label(action))
            row.addStretch()
            row.addWidget(label(key, 14, BLUE, 550))
            box.addLayout(row)
        box.addWidget(button("完成", win.accept, style="primary"))
        self._panel(win)

    def _export_menu(self):
        if not self.capture:
            return
        if self.is_running:
            self.setFocus()
        self._cancel_next()
        menu = QMenu(self)
        menu.setMinimumWidth(186)
        menu.setAttribute(Qt.WA_DeleteOnClose)
        menu.addAction("分析摘要    JSON", self.export_json)
        menu.addAction("逐帧数据    CSV", self.export_csv)
        menu.addSeparator()
        rec = self.capture.recording
        menu.addAction("骨架录像    MP4", self.save_recording).setEnabled(bool(rec and rec.count))
        menu.aboutToHide.connect(self._schedule_next)
        menu.popup(
            self.export.mapToGlobal(
                QPoint(self.export.width() - menu.sizeHint().width(), self.export.height() + 5)
            )
        )

    def _export(self, ext, what, method):
        c = self.capture
        if not c or not c.telemetry_rows:
            return
        self._cancel_next()
        try:
            target, _ = QFileDialog.getSaveFileName(
                self, "导出" + what, Path(c.source_label).stem + "." + ext, f"{what} (*.{ext})"
            )
            if target:
                getattr(c, method)(Path(target))
                self._notify(f"{what}已保存")
        except Exception as exc:
            self._error(str(exc))
        finally:
            if ext == "mp4":
                self.recording_enabled.setChecked(c.recording_enabled)
            self._schedule_next()

    def save_recording(self):
        self._export("mp4", "骨架录像", "save_recording")

    def export_json(self):
        self._export("json", "分析摘要", "export_json")

    def export_csv(self):
        self._export("csv", "逐帧数据", "export_csv")

    def _error(self, text):
        QMessageBox.warning(self, "操作未完成", text)

    def _notify(self, text):
        self.notice.setText(text)
        self.notice.adjustSize()
        self.notice.move((self.width() - self.notice.width()) // 2, self.height() - 118)
        self.notice.raise_()
        self.notice.show()
        self.notice_timer.start(2200)

    def _may_discard(self):
        items = "和".join(
            s for k, s in (("results", "分析结果"), ("recording", "骨架录像")) if k in self.capture.pending
        )
        dialog = QMessageBox(QMessageBox.Question, "保留当前分析", f"{items}尚未导出，确定要丢弃吗？", parent=self)
        keep = dialog.addButton("返回", QMessageBox.RejectRole)
        discard = dialog.addButton("丢弃", QMessageBox.DestructiveRole)
        dialog.setDefaultButton(keep)
        dialog.exec()
        return dialog.clickedButton() == discard

    def _release(self):
        self._cancel_next()
        if self.capture:
            if self.capture.pending and not self._may_discard():
                self._schedule_next()
                return False
            self.capture.close()
            self.capture = None
            self.viewer.image = self.trace.capture = None
        return True

    def _home(self):
        if self._release():
            self._set_details_visible(True)
            self.recording_enabled.setText("录制骨架")
            self._sync()

    def closeEvent(self, event):
        if self._release():
            event.accept()
        else:
            event.ignore()


def main():
    parser = argparse.ArgumentParser(description="CoherentClock Studio")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--mode", choices=MODES, default="dual")
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    window = CoherentClockStudio()
    window.mode.setCurrentIndex(window.mode.findData(args.mode))
    window.show()
    if args.video:
        QTimer.singleShot(0, lambda: window.start_video(args.video))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
