"""Shared support for the fishing recognition/flow tests.

Samples live outside the repository by default at
C:\\test\\HOKWorldScript-samples and can be overridden with the
HOKWORLD_FISHING_SAMPLES (or FISHING_SAMPLES_DIR) environment variable.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SAMPLE_ROOT = r"C:\test\HOKWorldScript-samples"


def sample_root() -> Path:
    raw = (os.environ.get("HOKWORLD_FISHING_SAMPLES")
           or os.environ.get("FISHING_SAMPLES_DIR")
           or DEFAULT_SAMPLE_ROOT)
    return Path(raw)


def sample_files() -> list[Path]:
    root = sample_root()
    if not root.exists():
        return []
    out = []
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                out.append(Path(dp) / f)
    return sorted(out)


def imread(path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return img


def find_sample(suffix: str) -> Path:
    for p in sample_files():
        if suffix in p.name:
            return p
    raise FileNotFoundError(f"sample not found: {suffix} under {sample_root()}")



def scaled_variants(img: np.ndarray):
    "Return the original plus the two mandated same-image rescales."
    return (
        ("original", img),
        ("1920x1080", cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)),
        ("3840x2160", cv2.resize(img, (3840, 2160), interpolation=cv2.INTER_CUBIC)),
    )


def missing_sample_reason() -> str:
    root = sample_root()
    if not root.exists():
        return f"fishing sample root missing: {root}"
    files = sample_files()
    if len(files) != 11:
        return f"expected 11 fishing sample images under {root}, found {len(files)}"
    return ""


def button_frame(name):
    from fishing.matcher import TPL
    frame = np.full((1080, 1920, 3), 45, np.uint8)
    icon = imread(TPL / f"{name}_button.png")
    h, w = icon.shape[:2]
    frame[966:966 + h, 1780:1780 + w] = icon
    return frame


class FlowHarness:
    """Offline control-flow harness for the production FishingBot.

    It replaces only the screenshot source / clock / input sinks with recording
    doubles. The recognizer and the FishingBot state machine are the production
    implementations (no algorithm is copied).
    """

    def __init__(self, frames, count=1, foreground=None, sleep_hook=None, sleep_scale=1.0):
        self.frames = list(frames)
        self.i = 0
        self.clock = 1000.0
        self.sleep_scale = sleep_scale
        self.actions = []      # ('click', pt, t) / ('key', char, t)
        self.logs = []
        self.counts = []
        self.release_calls = 0
        self.moves = []
        self.count = count
        self.bot = None
        self.foreground = foreground if foreground is not None else (lambda: True)
        self.sleep_hook = sleep_hook
        self._patches = []

    def _grab(self):
        if self.i < len(self.frames):
            fr = self.frames[self.i]
            self.i += 1
            return fr
        if self.bot is not None:
            self.bot.stop_flag = True
        return None

    def run(self):
        import unittest.mock as mock
        import fishing.fisher as F

        s = self

        class Cap:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def grab(self):
                return s._grab()

        def safe_click(hwnd, pt, stop_check=None, foreground_check=None, log=None, down_s=0,
                       *, foreground_only=False, sync_mouse=False):
            s.actions.append(("click", round(float(pt[0]), 3), round(float(pt[1]), 3), round(s.clock, 3)))
            return True

        def safe_key(vk, stop_check=None, foreground_check=None, log=None, hold_s=0.05,
                     *, hwnd=0, foreground_only=False):
            try:
                ch = chr(int(vk))
            except Exception:
                ch = str(vk)
            s.actions.append(("key", ch, round(s.clock, 3)))
            return True

        def release(log=None):
            s.release_calls += 1

        patchers = [
            mock.patch.object(F, "find_game_hwnd", lambda: 1),
            mock.patch.object(F, "game_available", lambda h: bool(s.foreground())),
            mock.patch.object(F, "background_enabled", lambda: False),
            mock.patch.object(F, "GameCapture", lambda hwnd: Cap()),
            mock.patch.object(F, "safe_click_norm", safe_click),
            mock.patch.object(F, "safe_press_key", safe_key),
            mock.patch.object(F, "safe_move_mouse_relative", lambda *a, **k: (s.moves.append(a), True)[1]),
            mock.patch.object(F, "release_known_keys", release),
            mock.patch.object(F, "dev_log", lambda *a, **k: None),
        ]
        for p in patchers:
            p.start()
            self._patches.append(p)
        try:
            self.bot = F.FishingBot(log=self.logs.append, on_count=self.counts.append, debug=False)
            self.bot._clock = lambda: self.clock
            def sleep(sec):
                if self.sleep_hook is not None:
                    self.sleep_hook(self)
                self.clock += max(0.001, float(sec)) * self.sleep_scale
                return True
            self.bot._sleep = sleep
            self.bot._delay_cast = lambda: sleep(0.10)
            self.bot._delay_action = lambda: sleep(0.01)
            self.bot._save_debug = lambda *a, **k: None
            self.bot.run(count=self.count, startup_delay_s=0)
        finally:
            for p in self._patches:
                p.stop()
            self._patches = []
        return self

    def clicks(self):
        return [a for a in self.actions if a[0] == "click"]

    def keys(self):
        return [a for a in self.actions if a[0] == "key"]
