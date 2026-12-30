"""Drawing and controls for the local motion studio."""

from functools import lru_cache

import cv2
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

INK, DIM, BLUE, LINE = "#16181D", "#626977", "#2059E0", "#E6E8ED"
STYLE = """
QWidget { color: #16181d; font-size: 14px; }
QMainWindow, QDialog, QWidget#paper { background: white; }
QLabel { background: transparent; border: 0; }
QToolTip { color:white; background:#262933; border:none; padding:6px; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
    color:#23262e; border:1px solid #dfe1e6; border-radius:9px; background:white;
    padding:0 12px; font-weight:500;
}
QPushButton::menu-indicator { width:0; }
QPushButton#flat, QPushButton#icon, QPushButton#brand { background:transparent; border-color:transparent; }
QPushButton#flat { padding:0 9px; }
QPushButton#icon { padding:0; }
QPushButton#brand { padding:0 3px; font-size:21px; font-weight:600; letter-spacing:-0.45px; }
QPushButton:hover, QComboBox:hover { background:#f6f7fa; border-color:#c8ccd4; }
QPushButton#flat:hover, QPushButton#icon:hover, QPushButton#icon:checked { background:#edf1f7; }
QPushButton:pressed, QPushButton#flat:pressed, QPushButton#icon:pressed { background:#e5e9f1; }
QPushButton#primary { color:white; background:#17181b; border-color:#17181b; }
QPushButton#primary:hover { background:#38393e; border-color:#38393e; }
QPushButton#primary:pressed { background:#000; }
QPushButton#play { background:#1b1d21; padding:0; border:1px solid #1b1d21; border-radius:19px; }
QPushButton#play:hover { background:#393e48; }
QPushButton#sample { border:1px solid #e0e4eb; border-radius:15px; padding:0; }
QPushButton#sample:hover { border:1px solid #aebfe8; background:#f8faff; }
QPushButton#sample:pressed { background:#eef3ff; }
QPushButton#sample:focus, QPushButton:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border:2px solid #386cf5;
}
QPushButton:disabled { background:#f6f7f9; color:#858b95; border-color:#e9ebef; }
QPushButton#icon:disabled { background:transparent; }
QMenu { background:white; border:1px solid #dfe2e9; padding:6px; }
QMenu::item { padding:9px 24px 9px 12px; border-radius:6px; }
QMenu::item:selected, QComboBox QAbstractItemView::item:selected { background:#edf2fe; color:#1648c0; }
QMenu::item:disabled { color:#9298a2; }
QMenu::separator { height:1px; background:#e8eaf0; margin:4px; }
QComboBox, QDoubleSpinBox, QSpinBox { min-height:34px; padding-right:8px; }
QComboBox::drop-down { border:none; width:0px; }
QComboBox:disabled { background:#f7f8fa; color:#646a75; }
QComboBox QAbstractItemView { background:white; color:#16181d; outline:none; padding:4px; }
"""

_PATHS = {
    "logo": "M2 10C7 10 6 3.5 10 3.5S15 13 19 13Q21 13 22 10 M2 16C7 16 6 9.5 10 9.5S15 19 19 19Q21 19 22 16",
    "down": "M5 9L12 16L19 9",
    "plus": "M5 12H19M12 5V19",
    "minus": "M5 12H19",
    "open": "M3 17V6Q3 4 5 4H9L12 7H19Q21 7 21 9V10M5 20Q2 20 3 17L5 11H22L20 18Q19.5 20 18 20Z",
    "camera": "M5 5H14Q16 5 16 7V17Q16 19 14 19H5Q3 19 3 17V7Q3 5 5 5ZM16 10L22 6V18L16 14",
    "keyboard": "M4 5H20Q22 5 22 7V17Q22 19 20 19H4Q2 19 2 17V7Q2 5 4 5ZM6 9h.1M10 9h.1M14 9h.1M18 9h.1M6 12h.1M10 12h.1M14 12h.1M18 12h.1M8 15h8",
    "settings": "M10 3L10.6 2H13.4L14.2 4.5L16.6 5.9L19 5.4L21 8.6L19.2 10.6V13.4L21 15.4L19 18.6L16.6 18.1L14.2 19.5L13.4 22H10.6L9.8 19.5L7.4 18.1L5 18.6L3 15.4L4.8 13.4V10.6L3 8.6L5 5.4L7.4 5.9L9.8 4.5ZM15.3 12A3.3 3.3 0 1 1 8.7 12A3.3 3.3 0 1 1 15.3 12",
    "lock": "M6 10H18Q20 10 20 12V19Q20 21 18 21H6Q4 21 4 19V12Q4 10 6 10ZM7 10V7A5 5 0 0 1 17 7V10M12 14V17",
    "export": "M12 3V15M7 10L12 15L17 10M4 15V19Q4 21 6 21H18Q20 21 20 19V15",
    "home": "M20 12H4M11 5L4 12L11 19",
    "previous": "M15 5L8 12L15 19",
    "next": "M9 5L16 12L9 19",
    "play": "M7 4L20 12L7 20Z",
    "pause": "M6 5H9V19H6ZM15 5H18V19H15Z",
    "stop": "M6 6H18V18H6Z",
    "restart": "M4 4V10H10M4 10A8.3 8.3 0 1 1 5 17",
    "max": "M3 9V4H9M15 4H21V9M21 15V20H15M9 20H3V15",
    "min": "M9 4V9H3M21 9H15V4M15 20V15H21M3 15H9V20",
    "close": "M6 6L18 18M6 18L18 6",
    "motion": "M2 12H6L10 3L14 21L18 12H22",
    "pose": "M15 5A3 3 0 1 1 9 5A3 3 0 1 1 15 5M3 9L12 11L21 9M12 11V15M7 22L12 15L17 22",
    "layers": "M2 7L12 2L22 7L12 12ZM2 12L12 17L22 12M2 17L12 22L22 17",
    "chart": "M3 19H9V13H15V6H21",
    "info": "M21.5 12A9.5 9.5 0 1 1 2.5 12A9.5 9.5 0 1 1 21.5 12M12 11V16M12 7.5h.01",
}


@lru_cache(maxsize=80)
def icon(name, color=INK, size=20):
    fill = color if name in {"play", "pause", "stop"} else "none"
    width = 2.35 if name == "logo" else 1.8
    data = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{_PATHS[name]}" '
        f'stroke="{color}" stroke-width="{width}" fill="{fill}" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    px = QPixmap(size * 3, size * 3)
    px.fill(Qt.transparent)
    painter = QPainter(px)
    QSvgRenderer(data.encode()).render(painter)
    painter.end()
    px.setDevicePixelRatio(3)
    return QIcon(px)


def label(text="", size=14, color=INK, weight=400):
    item = QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setStyleSheet(f"font-size:{size}px; color:{color}; font-weight:{weight};")
    return item


def button(text, fn, glyph=None, style="", tip="", size=18):
    b = QPushButton(text)
    b.setObjectName(style)
    b.setAutoDefault(False)
    b.setFixedHeight(36)
    b.setCursor(Qt.PointingHandCursor)
    if glyph:
        color = "white" if style in ("primary", "play") else BLUE if style == "brand" else INK
        b.setIcon(icon(glyph, color, size))
        b.setIconSize(QSize(size, size))
    if not text:
        b.setFixedSize(38 if style == "play" else 36, 38 if style == "play" else 36)
    if tip:
        b.setToolTip(tip)
        b.setAccessibleName(tip)
    if fn:
        b.clicked.connect(fn)
    return b


def layout(parent=None, *, column=False, gap=0, pad=(0, 0, 0, 0)):
    box = (QVBoxLayout if column else QHBoxLayout)(parent)
    box.setContentsMargins(*pad)
    box.setSpacing(gap)
    return box


def line(vertical=False):
    rule = QFrame()
    rule.setStyleSheet(f"background:{LINE}")
    if vertical:
        rule.setFixedSize(1, 21)
    else:
        rule.setFixedHeight(1)
    return rule


def stamp(name, color=DIM, size=18):
    mark = QLabel()
    mark.setPixmap(icon(name, color, size).pixmap(QSize(size, size), 2.0))
    return mark


class ModePicker(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        icon("down", DIM, 16).paint(p, self.width() - 28, (self.height() - 16) // 2, 16, 16)

    def wheelEvent(self, event):
        event.ignore()


class Toggle(QCheckBox):
    def __init__(self, title, tip=""):
        super().__init__(title)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tip)
        self.setMinimumHeight(34)

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self.text()) + 48, 34)

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(3, self.height() / 2 - 9, 32, 18)
        p.setPen(Qt.NoPen)
        if self.hasFocus():
            p.setBrush(QColor("#acc6ff"))
            p.drawRoundedRect(r.adjusted(-3, -3, 3, 3), 12, 12)
        color = BLUE if self.isChecked() else "#a5adb9" if self.underMouse() else "#b9c0cc"
        p.setOpacity(1 if self.isEnabled() else 0.55)
        p.setBrush(QColor(color))
        p.drawRoundedRect(r, 9, 9)
        p.setBrush(Qt.white)
        p.drawEllipse(r.center() + QPointF(7 if self.isChecked() else -7, 0), 7, 7)
        p.setPen(QColor(INK))
        p.drawText(self.rect().adjusted(43, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, self.text())


class Welcome(QWidget):
    """A continuous family of curves, separate from the measured traces."""

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 23, 23)
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor("#f4f7fc"))
        glow = QRadialGradient(w * 0.81, h * 0.49, w * 0.5)
        glow.setColorAt(0, QColor("#cbddff"))
        glow.setColorAt(1, QColor("#f4f7fc"))
        p.fillRect(self.rect(), glow)
        p.translate(w * 0.37, 0)
        p.scale(w * 0.63 / 640, h / 300)
        ink = QLinearGradient(0, 0, 630, 0)
        for t, c in [
            (0, "#004980ff"),
            (0.08, "#085b9cff"),
            (0.25, "#786291ff"),
            (0.54, "#dd1548eb"),
            (0.81, "#b85c5af2"),
            (1, "#68527bf2"),
        ]:
            ink.setColorAt(t, QColor(c))
        for i in range(49):
            t = i / 48
            path = QPainterPath(QPointF(0, 190 + 40 * t))
            path.cubicTo(95, 190 - 55 * t, 156, 225 - 250 * t, 224, 172 - 105 * t)
            path.cubicTo(312, 96 + 208 * t, 344, 15 + 287 * t, 416, 62 + 142 * t)
            path.cubicTo(486, 115 + 17 * t, 518, 248 - 231 * t, 657, 143 - 108 * t)
            p.setPen(QPen(ink, 1.1))
            p.drawPath(path)


class Sample(QPushButton):
    def __init__(self, title, info, path, frame):
        super().__init__()
        self.setAccessibleName("播放示例 " + title)
        self.setCursor(Qt.PointingHandCursor)
        self.setObjectName("sample")
        self.setFixedHeight(114)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        row = layout(self, gap=17, pad=(12, 12, 18, 12))
        poster = QLabel()
        poster.setFixedSize(136, 88)
        poster.setStyleSheet("background:#e8edf5; border-radius:9px")
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if ok:
                tile = QPixmap(272, 176)
                tile.fill(Qt.transparent)
                p = QPainter(tile)
                p.setRenderHint(QPainter.Antialiasing)
                p.setRenderHint(QPainter.SmoothPixmapTransform)
                clip = QPainterPath()
                clip.addRoundedRect(QRectF(tile.rect()), 18, 18)
                p.setClipPath(clip)
                p.drawImage(QRectF(tile.rect()), as_image(image), crop(image, 136 / 88))
                p.end()
                tile.setDevicePixelRatio(2)
                poster.setPixmap(tile)
        finally:
            cap.release()
        row.addWidget(poster)
        text = layout(column=True, gap=6)
        text.addStretch()
        text.addWidget(label(title, 17, weight=600))
        text.addWidget(label(info, 13, DIM))
        text.addStretch()
        row.addLayout(text, 1)
        play = stamp("play", BLUE)
        play.setAlignment(Qt.AlignCenter)
        play.setFixedSize(38, 38)
        play.setStyleSheet("background:#edf3ff; border-radius:19px;")
        row.addWidget(play)
        for item in self.findChildren(QLabel):
            item.setAttribute(Qt.WA_TransparentForMouseEvents)


def as_image(frame):
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888)


def crop(frame, ratio):
    h, w = frame.shape[:2]
    cw, ch = min(w, h * ratio), min(h, w / ratio)
    return QRectF((w - cw) / 2, (h - ch) / 2, cw, ch)


class Viewer(QWidget):
    pressed = Signal()

    def __init__(self):
        super().__init__()
        self.image = None
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("骨架视频与原帧回看")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 14, 14)
        p.setClipPath(path)
        p.fillRect(self.rect(), QColor("#121417"))
        if self.image is not None:
            img = as_image(self.image)
            scale = min(self.width() / img.width(), self.height() / img.height())
            w, h = img.width() * scale, img.height() * scale
            p.drawImage(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), img)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.pressed.emit()


def timecode(seconds):
    m, s = divmod(max(0, int(seconds)), 60)
    return f"{m:02}:{s:02}"


class Trace(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.capture = None
        self.hover = None
        self.setMouseTracking(True)
        self.setMinimumHeight(78)
        self.setMaximumHeight(140)

    @property
    def reviewable(self):
        c = self.capture
        return c and c.last_offline_result and c.timeline.changes

    def mouseMoveEvent(self, event):
        if self.reviewable:
            c = self.capture
            self.hover = c.timeline.nearest(event.position().x(), self.width(), c.frame_idx - 1)
            self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def mousePressEvent(self, event):
        if self.reviewable and event.button() == Qt.LeftButton:
            self.mouseMoveEvent(event)
            self.picked.emit(self.hover)

    def paintEvent(self, event):
        c = self.capture
        if not c:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left, right, base = 22, self.width() - 22, self.height() - 22
        top = 14
        font = p.font()
        font.setPixelSize(12)
        p.setFont(font)
        end = max(0, c.frame_idx - 1)
        start = 0 if self.reviewable else max(0, c.frame_idx - c.energy_hist.maxlen)
        for i in range(5):
            x = left + (right - left) * i / 4
            p.setPen(QColor("#e9edf4"))
            p.drawLine(QPointF(x, top), QPointF(x, base))
            p.setPen(QColor(DIM))
            secs = (start + (end - start) * i / 4) / c.source_fps
            p.drawText(
                QRectF(x - 24, base + 4, 48, 18), Qt.AlignCenter, f"{secs:.1f}s" if secs < 60 else timecode(secs)
            )
        p.setPen(QColor("#dce2ed"))
        p.drawLine(left, base, right, base)
        path = QPainterPath(QPointF(left, base))
        dots = []
        if self.reviewable:
            peak = c.timeline.changes[-1].after
            y = base
            for change in c.timeline.changes:
                x = left + (right - left) * change.frame / max(1, end)
                path.lineTo(x, y)
                y = base - (base - top) * change.after / peak
                path.lineTo(x, y)
                dots.append(QPointF(x, y))
            path.lineTo(right, y)
        else:
            data = c.energy_hist
            if len(data) < 2:
                return
            peak = max(1, max(data))
            for i, v in enumerate(data):
                x = left + (right - left) * i / (len(data) - 1)
                y = base - (base - top) * max(0, v) / peak
                path.lineTo(x, y)
        fill = QPainterPath(path)
        fill.lineTo(right, base)
        wash = QLinearGradient(0, top, 0, base)
        wash.setColorAt(0, QColor("#37225aff"))
        wash.setColorAt(1, QColor("#05225aff"))
        p.fillPath(fill, wash)
        p.setPen(QPen(QColor(BLUE), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path)
        for i, point in enumerate(dots):
            active = i in (c.timeline.selected, self.hover)
            if active:
                p.setPen(QPen(QColor(BLUE), 1, Qt.DashLine))
                p.drawLine(point, QPointF(point.x(), base))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#382059e0"))
                p.drawEllipse(point, 10, 10)
            p.setPen(QPen(Qt.white, 1.6))
            p.setBrush(QColor(BLUE))
            p.drawEllipse(point, 5 if active else 4, 5 if active else 4)
        edge = right + 26
        for i in reversed(range(len(dots))):
            point = dots[i]
            if edge - point.x() >= 26 and (
                len(dots) < 12 or i in (0, len(dots) - 1, c.timeline.selected, self.hover)
            ):
                p.setPen(QColor(BLUE))
                p.drawText(
                    QRectF(point.x() - 28, point.y() - 16, 20, 16),
                    Qt.AlignRight | Qt.AlignVCenter,
                    str(c.timeline.changes[i].after),
                )
                edge = point.x()
