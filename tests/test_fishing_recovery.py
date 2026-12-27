"""Fishing regressions using only the templates shipped with the app."""
from __future__ import annotations

import unittest
from unittest import mock

import cv2
import numpy as np

from fishing_test_support import FlowHarness, button_frame
from fishing.fisher import FishingBot
from fishing.matcher import FishingRecognizer, TPL


class FishingRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ready = button_frame('ready')
        cls.wait = button_frame('wait')
        cls.hook = button_frame('hook')
        cls.black = np.zeros_like(cls.ready)
        cls.reward = np.full_like(cls.ready, 45)
        exp = cv2.imread(str(TPL / 'success_exp.png'))
        h, w = exp.shape[:2]
        cls.reward[520:520 + h, 10:10 + w] = exp

    def test_adopt_cast_at_start_or_during_recheck(self):
        for prefix in ([self.wait], [self.ready, self.wait], [self.wait] * 3):
            with self.subTest(frames=len(prefix)):
                h = FlowHarness(prefix + [self.hook, self.hook, self.reward]).run()
                self.assertEqual(h.counts, [1])
                self.assertEqual(len(h.clicks()), 1)
                self.assertFalse(any('抛竿(目标' in log for log in h.logs))

    def test_zero_count_recasts_until_stopped(self):
        cycle = [self.ready] * 2 + [self.wait] * 2 + [self.hook] * 2 + [self.reward] + [self.ready] * 2

        def stop_after_two(h):
            if h.bot.caught == 2:
                h.bot.stop()

        h = FlowHarness(cycle * 3, count=0, sleep_hook=stop_after_two).run()
        self.assertEqual(h.counts, [1, 2])
        self.assertTrue(h.bot.stop_flag)
        self.assertEqual(len(h.clicks()), 4)
        self.assertTrue(any('无限' in text for text in h.logs))
        self.assertFalse(any('/0' in text for text in h.logs))

    def test_rejected_click_does_not_advance_phase_or_count(self):
        with mock.patch.object(FishingBot, '_click', side_effect=[False, True, False, True]) as click:
            h = FlowHarness([self.ready] * 4 + [self.wait] * 2 + [self.hook] * 4 + [self.reward]).run()
        self.assertEqual(click.call_count, 4)
        self.assertEqual(h.counts, [1])
        self.assertEqual(sum('抛竿(目标' in log for log in h.logs), 1)
        self.assertEqual(sum('上钩 → 拉杆' in log for log in h.logs), 1)

    def test_persistent_hook_button_retries_once_not_on_stale_banner(self):
        prefix = [self.wait, self.hook, self.hook]
        h = FlowHarness(prefix + [self.hook] * 6 + [self.reward]).run()
        self.assertEqual(len(h.clicks()), 2)
        self.assertEqual(h.counts, [1])
        self.assertLess(h.clicks()[1][-1] - h.clicks()[0][-1], 0.4)
        banner = cv2.imread(str(TPL / 'hook_banner.png'))
        fading = self.wait.copy()
        height, width = banner.shape[:2]
        fading[310:310+height, 850:850+width] = banner
        self.assertEqual(FishingRecognizer().classify(fading)[1]['button'], 'wait')
        h = FlowHarness(prefix + [fading] * 3 + [self.reward]).run()
        self.assertEqual(len(h.clicks()), 1)
        for gap in (self.black, None):
            h = FlowHarness(prefix + [gap, self.hook, self.reward]).run()
            self.assertEqual(len(h.clicks()), 1)

    def test_confirmed_qte_skips_settlement_checks_until_first_miss(self):
        frame = np.full_like(self.wait, 45)
        frames = [self.wait, self.hook, self.hook] + [frame] * 4 + [self.reward]
        with mock.patch.object(FishingRecognizer, 'qte_disc', side_effect=['W', 'W', 'S', None, None]), \
             mock.patch.object(FishingRecognizer, 'qte_prompt', side_effect=[('D', True), ('A', False)]), \
             mock.patch.object(FishingRecognizer, 'is_record_screen', return_value=False) as record, \
             mock.patch.object(FishingRecognizer, 'is_success', side_effect=lambda f: f is self.reward) as success:
            h = FlowHarness(frames).run()
        self.assertEqual([a[1] for a in h.keys()], ['W', 'S', 'D'])
        # The harness advances time only for explicit sleeps, not key holds or recognition.
        self.assertLessEqual(h.keys()[-1][-1] - h.keys()[0][-1], 0.031)
        self.assertEqual(record.call_count, 1)
        self.assertEqual(success.call_count, 1)
        self.assertEqual(h.counts, [1])

    def test_qte_with_fading_hook_banner_does_not_retry_hook(self):
        frame = np.full_like(self.wait, 45)
        for name, x, y in [('hook_banner', 850, 310), ('qte_disc_D', 700, 490)]:
            icon = cv2.imread(str(TPL / f'{name}.png'))
            height, width = icon.shape[:2]
            frame[y:y + height, x:x + width] = icon
        cv2.circle(frame, (720, 510), 56, (240, 240, 240), 4)
        self.assertEqual(FishingRecognizer().classify(frame)[0], 'HOOK_PROMPT')
        h = FlowHarness([self.wait, self.hook, self.hook, frame, self.reward]).run()
        self.assertEqual([a[1] for a in h.keys()], ['D'])
        self.assertEqual(len(h.clicks()), 1)
        self.assertEqual(h.counts, [1])

    def test_no_pull_if_banner_outlives_button(self):
        banner = cv2.imread(str(TPL / 'hook_banner.png'))
        height, width = banner.shape[:2]
        for frame in (self.wait, self.ready):
            fading = frame.copy()
            fading[310:310+height, 850:850+width] = banner
            h = FlowHarness([self.wait, self.hook, fading]).run()
            self.assertEqual(h.clicks(), [])

    def test_no_blind_cast_on_lost_signal_or_stuck_wait(self):
        for frame in (self.wait, self.black, None):
            h = FlowHarness([self.ready] * 2 + [self.wait] * 2 + [frame] * 60,
                            sleep_scale=100).run()
            self.assertLess(h.i, 64)
            self.assertEqual(len(h.clicks()), 1)
            self.assertEqual(h.counts, [])

    def test_quiet_cast_defers_ocr_but_rechecks_before_retry(self):
        with mock.patch.object(FishingRecognizer, '_ocr_text', return_value='') as ocr:
            h = FlowHarness([self.ready] * 14 + [self.wait] * 2).run()
            self.assertEqual(len(h.clicks()), 1)
            ocr.assert_not_called()
        with mock.patch.object(FishingRecognizer, '_ocr_text', return_value='已达到等级上限') as ocr:
            h = FlowHarness([self.ready] * 40).run()
            self.assertTrue(any('等级上限' in text for text in h.logs))
            self.assertEqual(len(h.clicks()), 1)
            self.assertEqual(ocr.call_count, 1)
            self.assertGreaterEqual(h.clock - h.clicks()[0][-1], 4.0)

    def test_short_white_cast_notice_checked_before_timeout(self):
        notice = self.ready.copy()
        cv2.putText(notice, 'CAST ERROR', (790, 225), cv2.FONT_HERSHEY_SIMPLEX, 1, (245, 245, 245), 2)
        with mock.patch.object(FishingRecognizer, '_ocr_text', side_effect=['', '落点不在水面']):
            h = FlowHarness([self.ready] * 8 + [notice, self.wait, self.wait]).run()
        self.assertTrue(any('落点不在水面' in text for text in h.logs))
        self.assertEqual(len(h.clicks()), 1)
        self.assertLess(h.clock - h.clicks()[0][-1], 2.0)

    def test_settlement_clicks_are_bounded_and_interruptible(self):
        frames = [self.wait, self.hook, self.hook] + [self.reward] * 20
        h = FlowHarness(frames).run()
        self.assertEqual(h.counts, [1])
        self.assertEqual(len(h.clicks()), 1 + FishingBot.SETTLEMENT_MAX_CLICKS)
        self.assertLess(h.i, len(frames))

        def stop_after_first_click(h):
            if len(h.clicks()) == 2:
                h.bot.stop()

        h = FlowHarness(frames, sleep_hook=stop_after_first_click).run()
        self.assertEqual(len(h.clicks()), 2)
        self.assertTrue(h.bot.stop_flag)
        with mock.patch.object(FishingBot, '_click', side_effect=[True, False]) as click:
            h = FlowHarness(frames).run()
        self.assertEqual(click.call_count, 2)
        self.assertEqual(h.counts, [1])

    def test_ocr_only_reward_counts_but_never_clicks(self):
        frames = [self.wait, self.hook, self.hook] + [self.reward] * 3
        with mock.patch.object(FishingRecognizer, '_success_ocr', return_value=True) as ocr, \
             mock.patch.object(FishingRecognizer, 'SUCCESS_TH', 1.1):
            h = FlowHarness(frames).run()
        self.assertEqual(h.counts, [1])
        self.assertEqual(ocr.call_count, 1)
        self.assertEqual(len(h.clicks()), 1)

    def test_never_stuck_after_reward(self):
        prefix = [self.ready] * 2 + [self.wait] * 2 + [self.hook] * 2
        h = FlowHarness(prefix + [self.reward] * 40, count=2, sleep_scale=50).run()
        self.assertLess(h.i, len(prefix) + 40)
        self.assertEqual(h.counts, [1])
        self.assertEqual(len(h.clicks()), 2)

    def test_ready_text_with_changed_mouse_icon(self):
        frame = self.ready.copy()
        frame[991:997, 1780:1830] = 220
        rec = FishingRecognizer()
        self.assertEqual(rec.classify(frame)[0], 'FISHING_READY')
        frame[966:991, 1780:1830] = 45
        self.assertEqual(rec.classify(frame)[0], 'UNKNOWN')
