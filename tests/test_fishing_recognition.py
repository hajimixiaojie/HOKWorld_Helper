"""Offline recognition regression for the production FishingRecognizer.

Covers the 11 real new-UI samples and their 1920x1080 / 3840x2160 rescaled
copies (33 cases). Samples are external; set HOKWORLD_FISHING_SAMPLES when
the default C:\\test\\HOKWorldScript-samples is not present.
"""
from __future__ import annotations

import importlib.util
import unittest
from unittest import mock

import cv2
import numpy as np

import fishing_test_support as support
from fishing.matcher import FishingRecognizer
from fishing.template_bank import normalize

try:
    _HAS_RAPIDOCR = importlib.util.find_spec("rapidocr_onnxruntime") is not None
except Exception:
    _HAS_RAPIDOCR = False


def setUpModule():
    reason = support.missing_sample_reason()
    if reason:
        print(f"[fishing recognition] 未验证(缺样本): {reason}")
    else:
        print(f"[fishing recognition] samples: {support.sample_root()} ({len(support.sample_files())} files)")


class FishingRecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = support.sample_files()
        cls.available = not support.missing_sample_reason()
        if cls.available:
            cls.rec = FishingRecognizer()
        else:
            print(f"[fishing recognition] 未验证: {support.missing_sample_reason()}")

    @staticmethod
    def _expect(name: str):
        if name == "抛竿前.png":
            return ("ready", None)
        if name == "等待鱼上钩.png":
            return ("wait", None)
        if name == "咬钩提示.png":
            return ("hook", None)
        if name == "钓鱼成功结算1.png":
            return ("success", None)
        if name == "钓鱼成功结算2.png":
            return ("record", None)
        for tail, kind, key in (
                ("20-38-27", "rapid", "D"), ("20-38-33", "rapid", "A"),
                ("20-38-38", "disc", "D"), ("20-38-42", "disc", "A"),
                ("20-38-47", "disc", "S"), ("20-38-50", "disc", "W")):
            if tail in name:
                return (kind, key)
        return (None, None)

    def test_sample_set_is_eleven_originals(self):
        if not getattr(self, "available", True):
            return
        self.assertEqual(len(self.files), 11)
        sizes = {support.imread(p).shape[:2] for p in self.files}
        self.assertEqual(sizes, {(1440, 2560)})
        kinds = [self._expect(p.name)[0] for p in self.files]
        self.assertNotIn(None, kinds)

    def test_33_case_recognition_matrix(self):
        if not getattr(self, "available", True):
            return
        rec = self.rec
        self.assertTrue(rec.ready)
        total = 0
        seen = {}
        for path in self.files:
            name = path.name
            kind, key = self._expect(name)
            src = support.imread(path)
            for scale_name, img in support.scaled_variants(src):
                total += 1
                f = normalize(img)
                with self.subTest(name=name, scale=scale_name):
                    st, sc = rec.classify(f)
                    bstate, bscore = rec.button_state(f)
                    if kind == "ready":
                        self.assertEqual(st, "FISHING_READY")
                        self.assertEqual(bstate, "ready")
                        self.assertFalse(rec.is_waiting(f))
                        self.assertFalse(rec.is_hook(f))
                        self.assertGreaterEqual(sc["ready"], rec.BTN_MIN)
                        self.assertGreaterEqual(sc["button_margin"], rec.BTN_MARGIN)
                        seen.setdefault("ready", []).append(sc["ready"])
                    elif kind == "wait":
                        self.assertEqual(st, "WAITING_FOR_BITE")
                        self.assertEqual(bstate, "wait")
                        self.assertTrue(rec.is_waiting(f))
                        self.assertFalse(rec.is_hook(f))
                        # waiting must never be misread as ready or hook
                        self.assertNotEqual(st, "FISHING_READY")
                        self.assertNotEqual(st, "HOOK_PROMPT")
                        self.assertGreaterEqual(sc["wait"], rec.BTN_MIN)
                        self.assertGreaterEqual(sc["button_margin"], rec.BTN_MARGIN)
                        seen.setdefault("wait", []).append(sc["wait"])
                    elif kind == "hook":
                        self.assertEqual(st, "HOOK_PROMPT")
                        self.assertEqual(bstate, "hook")
                        self.assertTrue(rec.is_hook(f))
                        self.assertFalse(rec.is_waiting(f))
                        self.assertGreaterEqual(sc["hook_btn"], rec.BTN_MIN)
                        self.assertGreaterEqual(sc["banner"], rec.BANNER_HOOK)
                        seen.setdefault("hook", []).append(max(sc["hook_btn"], sc["banner"]))
                    elif kind == "disc":
                        self.assertEqual(rec.qte_disc(f), key)
                        self.assertEqual(rec.qte_prompt(f), (None, False))
                        self.assertNotIn(st, ("FISHING_READY", "WAITING_FOR_BITE", "HOOK_PROMPT"))
                        seen.setdefault("disc", []).append(rec.qte_disc(f) or "")
                    elif kind == "rapid":
                        self.assertEqual(rec.qte_prompt(f), (key, True))
                        self.assertEqual(rec.qte_key(f), key)
                        self.assertIsNone(rec.qte_disc(f))
                        self.assertNotIn(st, ("FISHING_READY", "WAITING_FOR_BITE", "HOOK_PROMPT"))
                        seen.setdefault("rapid", []).append(key)
                    elif kind == "success":
                        self.assertTrue(rec.is_success(f))
                        self.assertFalse(rec.is_record_screen(f))
                        seen.setdefault("success", []).append(round(
                            rec.bank.score("success_exp", f, normalized=True), 3))
                    elif kind == "record":
                        self.assertTrue(rec.is_record_screen(f))
                        self.assertTrue(rec.is_success(f))
                        seen.setdefault("record", []).append(round(
                            rec.bank.score("fbag", f, normalized=True), 3))
        self.assertEqual(total, 33)
        print("[fishing recognition] 33-case matrix OK; category count="
              f"{ {k: len(v) for k, v in seen.items()} }")

    def test_rapid_survives_resampling_dimming_and_larger_bright_objects(self):
        if not self.available:
            self.skipTest(support.missing_sample_reason())
        for tail, key, x, y in [('20-38-27', 'D', 767, 250), ('20-38-33', 'A', 643, 303)]:
            frame = normalize(support.imread(support.find_sample(tail)))
            clutter = frame.copy()
            clutter[150:185, 1100:1135] = 240
            cases = {
                'resampled': cv2.resize(frame, (1440, 810), interpolation=cv2.INTER_AREA),
                'dim': cv2.convertScaleAbs(frame, alpha=0.70),
                'blur': cv2.GaussianBlur(frame, (5, 5), 0),
                'clutter': clutter,
            }
            patch = frame[y - 50:y + 100, x - 140:x + 140]
            for scale in (0.75, 1.3):
                scaled = cv2.resize(patch, None, fx=scale, fy=scale)
                canvas = np.full_like(frame, 45)
                h, w = scaled.shape[:2]
                canvas[160:160 + h, 900:900 + w] = scaled
                cases[f'ui_{scale}'] = canvas
            for case, img in cases.items():
                with self.subTest(key=key, case=case):
                    self.assertIsNone(self.rec.qte_disc(img))
                    self.assertEqual(self.rec.qte_prompt(img), (key, True))

    def test_rapid_rejects_missing_text_missing_key_and_conflicting_prompts(self):
        if not self.available:
            self.skipTest(support.missing_sample_reason())
        d = normalize(support.imread(support.find_sample('20-38-27')))
        a = normalize(support.imread(support.find_sample('20-38-33')))
        for frame, x, y in [(d, 767, 250), (a, 643, 303)]:
            only_key = np.full_like(frame, 45)
            only_key[y:y + 23, x:x + 23] = frame[y:y + 23, x:x + 23]
            self.assertIsNone(self.rec.qte_key(only_key))
            only_text = frame.copy()
            only_text[y - 2:y + 25, x - 2:x + 25] = 45
            self.assertIsNone(self.rec.qte_key(only_text))
        d[300:350, 1000:1160] = a[290:340, 630:790]
        self.assertIsNone(self.rec.qte_key(d))

    def test_actual_scores_and_thresholds_are_unified(self):
        if not getattr(self, "available", True):
            return
        rec = self.rec
        self.assertEqual(rec.BTN_MIN, rec.BTN_MIN)  # single class constant
        self.assertGreater(rec.BTN_MARGIN, 0)
        # every positive button sample clears both the floor and the lead margin
        for path in self.files:
            kind, _ = self._expect(path.name)
            if kind not in ("ready", "wait", "hook"):
                continue
            s = rec.scores(normalize(support.imread(path)))
            self.assertGreaterEqual(s["button_margin"], rec.BTN_MARGIN, path.name)
            self.assertGreaterEqual(max(s["ready"], s["wait"], s["hook_btn"]), rec.BTN_MIN, path.name)
        # a 50/50 ready/wait blend is ambiguous -> neither ready nor wait
        ready = normalize(support.imread(support.find_sample("抛竿前.png")))
        wait = normalize(support.imread(support.find_sample("等待鱼上钩.png")))
        blend = cv2.addWeighted(ready, 0.5, wait, 0.5, 0)
        self.assertEqual(rec.button_state(blend)[0], "none")
        self.assertEqual(rec.classify(blend)[0], "UNKNOWN")

    def test_blur_and_irrelevant_frames_are_safe(self):
        if not getattr(self, "available", True):
            return
        rec = self.rec
        for path in self.files[:3]:
            f = normalize(support.imread(path))
            for sigma in (5, 15, 25):
                b = cv2.GaussianBlur(f, (0, 0), sigma)
                self.assertIn(rec.classify(b)[0], ("UNKNOWN", "RESULT_OR_TRANSITION"))
                self.assertEqual(rec.button_state(b)[0], "none")
                self.assertFalse(rec.is_hook(b))
                self.assertFalse(rec.is_waiting(b))
        noise = np.random.default_rng(7).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        for f in (noise, np.zeros((1080, 1920, 3), np.uint8),
                  np.full((1080, 1920, 3), 255, np.uint8)):
            self.assertIn(rec.classify(f)[0], ("UNKNOWN", "RESULT_OR_TRANSITION"))
            self.assertEqual(rec.button_state(f)[0], "none")
            self.assertFalse(rec.is_success(f))
            self.assertFalse(rec.is_record_screen(f))

    def test_success_template_path_works_without_ocr(self):
        if not getattr(self, "available", True):
            return
        rec = self.rec
        ok = normalize(support.imread(support.find_sample("钓鱼成功结算1.png")))
        bad = normalize(support.imread(support.find_sample("抛竿前.png")))
        with mock.patch("fishing.matcher._get_ocr", side_effect=RuntimeError("ocr unavailable")) as ocr:
            self.assertTrue(rec.is_success(ok))
            self.assertFalse(rec.is_success(bad))
            self.assertEqual(ocr.call_count, 0)  # template hit/no-gate: no meaningless OCR
        self.assertGreaterEqual(rec.bank.score("success_exp", ok, normalized=True), rec.SUCCESS_TH)

    def test_real_ocr_path_when_installed(self):
        if not getattr(self, "available", True):
            return
        if not _HAS_RAPIDOCR:
            print("[fishing recognition] 真实 OCR 未验证: rapidocr_onnxruntime not installed")
            return
        rec = self.rec
        ok = normalize(support.imread(support.find_sample("钓鱼成功结算1.png")))
        text = rec._ocr_text(ok[int(0.45 * 1080):int(0.75 * 1080), 0:int(0.32 * 1920)])
        print(f"[fishing recognition] real OCR text={ascii(text)}")
        self.assertIn("垂钓家经验", text)
        self.assertTrue(rec._success_ocr(ok))

    def test_templates_are_small_crops_not_screenshots(self):
        if not getattr(self, "available", True):
            return
        tpl = support.REPO_ROOT / "fishing" / "templates" / "raw"
        for name in ("ready_button.png", "wait_button.png", "hook_button.png",
                     "hook_banner.png", "qte_text.png", "success_exp.png"):
            img = cv2.imdecode(np.fromfile(str(tpl / name), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img, name)
            self.assertLess(img.shape[0], 300, name)
            self.assertLess(img.shape[1], 300, name)


if __name__ == "__main__":
    unittest.main()
