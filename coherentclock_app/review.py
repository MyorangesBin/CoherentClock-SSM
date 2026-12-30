"""Review the frames on which a displayed count changed, including the final flush."""

from dataclasses import dataclass
from hashlib import sha256

import cv2


@dataclass(frozen=True)
class CountChange:
    frame: int
    before: int
    after: int
    eof: bool
    digest: bytes

    def read(self, source):
        cap = cv2.VideoCapture(str(source))
        try:
            if cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame):
                ok, image = cap.read()
                if ok and sha256(image).digest() == self.digest:
                    return image
        finally:
            cap.release()
        raise ValueError("Cannot verify this frame. Reopen the original video to review it.")


class CountTimeline:
    def __init__(self):
        self.changes: list[CountChange] = []
        self.selected = None

    def observe(self, frame, count, image, *, eof=False):
        previous = self.changes[-1].after if self.changes else 0
        if count != previous:
            self.changes.append(CountChange(frame, previous, count, eof, sha256(image).digest()))

    def nearest(self, x, width, last):
        target = (x - 22) * last / max(1, width - 44)
        return min(range(len(self.changes)), key=lambda i: abs(self.changes[i].frame - target))
