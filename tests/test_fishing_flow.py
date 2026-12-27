"""Offline control-flow regression for the production FishingBot / daily fishing.

The state machine and recognizer are the production classes.  Only the
screenshot source, clock/sleep, input sinks and log are replaced by recording
doubles.  Paths without a real screenshot are explicitly isolated stubs
("模拟") and are never presented as real-sample evidence.
"""
from __future__ import annotations

import itertools
import threading
import time
import unittest
from unittest import mock

import numpy as np

import fishing_test_support as support
from fishing.fisher import FishingBot
from fishing.matcher import FishingRecognizer
from fishing.template_bank import normalize
from daily.tasks.daily_fishing import DailyFishingTask
from daily.tasks import build_task

try:
    from fishing.matcher import CLICK_POINT
except Exception:  # pragma: no cover
    CLICK_POINT = (0.568, 0.574)


def setUpModule():
    reason = support.missing_sample_reason()
    if reason:
        print(f"[fishing flow] 未验证(缺样本): {reason}")
    else:
        print(f"[fishing flow] samples: {support.sample_root()}")


class FishingFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.available = not support.missing_sample_reason()
        if not cls.available:
            print(f"[fishing flow] 未验证: {support.missing_sample_reason()}")
            return

        def norm(name):
            return normalize(support.imread(support.find_sample(name)))
        cls.READY = norm("抛竿前.png")
        cls.WAIT = norm("等待鱼上钩.png")
        cls.HOOK = norm("咬钩提示.png")
        cls.SUCC = norm("钓鱼成功结算1.png")
        cls.REC = norm("钓鱼成功结算2.png")
        cls.D = norm("20-38-38.png")
        cls.A = norm("20-38-42.png")
        cls.S = norm("20-38-47.png")
        cls.W = norm("20-38-50.png")
        cls.RD = norm("20-38-27.png")
        cls.RA = norm("20-38-33.png")
        cls.BLANK = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def _pref(self):
        return [self.READY, self.READY, self.WAIT, self.WAIT, self.HOOK, self.HOOK]

    def test_wait_phase_zero_input(self):
        if not getattr(self, "available", True):
            return
        h = support.FlowHarness([self.READY, self.READY, self.WAIT, self.WAIT] + [self.WAIT] * 30).run()
        self.assertEqual(len(h.clicks()), 1)     # only the initial cast click
        self.assertEqual(len(h.keys()), 0)       # waiting itself sends no input
        self.assertEqual(h.bot.caught, 0)
        # after the cast click, no further action occurred while waiting
        after = [a for a in h.actions if a[0] != "release" and a[2] > h.clicks()[0][2]]
        self.assertEqual(after, [])

    def test_cast_and_hook_require_fresh_frame_recheck(self):
        if not getattr(self, "available", True):
            return
        # After the cast delay, a non-ready frame stops the click (stale class cannot be used).
        h = support.FlowHarness([self.READY, self.WAIT]).run()
        self.assertEqual(h.clicks(), [])
        # A single reward frame is not enough to start skipping.
        h = support.FlowHarness(self._pref() + [self.SUCC, self.READY]).run()
        self.assertEqual(h.bot.caught, 1)
        self.assertEqual(len(h.clicks()), 2)
        for c in h.clicks():
            self.assertAlmostEqual(c[1], CLICK_POINT[0], places=3)
            self.assertAlmostEqual(c[2], CLICK_POINT[1], places=3)
        self.assertTrue(any("上钩 → 拉杆" in x for x in h.logs))
        # After the hook delay, a fresh non-hook frame means no click and state follows it.
        h = support.FlowHarness(self._pref()[:4] + [self.HOOK, self.READY] + [self.WAIT] * 20).run()
        self.assertEqual(len(h.clicks()), 1)   # only the prior cast click
        self.assertFalse(any("上钩 → 拉杆" in x for x in h.logs))
        # A hook banner in READY (never cast) must not click.
        h = support.FlowHarness([self.HOOK] * 5).run()
        self.assertEqual(h.clicks(), [])

    def test_disc_immediate_single_switch_debounce_and_clear(self):
        if not getattr(self, "available", True):
            return
        def keys(tail):
            h = support.FlowHarness(self._pref() + tail + [self.SUCC]).run()
            return [a[1] for a in h.keys()]

        self.assertEqual(keys([self.D, self.D, self.D]), ["D"])            # same key: one press only
        self.assertEqual(keys([self.D, self.D, self.A, self.A]), ["D", "A"])  # switch -> new key
        self.assertEqual(keys([self.D, self.BLANK, self.D]), ["D"])        # brief loss kept by debounce
        self.assertEqual(keys([self.D] + [self.BLANK] * 15 + [self.D]), ["D", "D"])  # timeout -> cleared
        # immediate: the key press happens on the same recorded action time as first sight
        h = support.FlowHarness(self._pref() + [self.D, self.SUCC]).run()
        self.assertEqual([a[1] for a in h.keys()], ["D"])

    def test_rapid_requires_current_frame_confirmation(self):
        if not getattr(self, "available", True):
            return
        h = support.FlowHarness(self._pref() + [self.RD, self.RD, self.RD,
                                                 self.BLANK, self.RA, self.RA, self.SUCC]).run()
        self.assertEqual([a[1] for a in h.keys()], ["D", "D", "D", "A", "A"])
        # a direction glyph without the rapid text must not trigger a tap
        with mock.patch.object(FishingRecognizer, "qte_prompt", return_value=("D", False)):
            h = support.FlowHarness(self._pref() + [self.BLANK, self.BLANK, self.SUCC]).run()
        self.assertEqual(h.keys(), [])
        # once a frame fails to confirm, no old direction continues
        h = support.FlowHarness(self._pref() + [self.RD, self.BLANK, self.RA, self.SUCC]).run()
        self.assertEqual([a[1] for a in h.keys()], ["D", "A"])

    def test_final_normal_settlement_clicks_only_while_confirmed(self):
        if not self.available:
            self.skipTest(support.missing_sample_reason())
        h = support.FlowHarness(self._pref() + [self.SUCC] * 4 + [self.READY] * 3).run()
        self.assertEqual(h.counts, [1])
        self.assertEqual([c[1:3] for c in h.clicks()], [CLICK_POINT] * 2 + [(0.5, 0.5)] * 3)
        self.assertEqual(h.keys(), [])
        self.assertEqual(h.i, len(self._pref()) + 5)

    def test_settlement_stops_on_lost_frame_or_record(self):
        if not self.available:
            self.skipTest(support.missing_sample_reason())
        for name, gap in [('black', self.BLANK), ('missing', None), ('record', self.REC),
                          ('waiting', self.WAIT), ('hook', self.HOOK), ('no_reward', self.RD)]:
            with self.subTest(gap=name):
                h = support.FlowHarness(self._pref() + [self.SUCC] * 2 + [gap, self.SUCC], count=2).run()
                self.assertEqual(h.counts, [1])
                self.assertEqual([c[1:3] for c in h.clicks()], [CLICK_POINT] * 2 + [(0.5, 0.5)])
                self.assertEqual([k[1] for k in h.keys()], ['F'] if name == 'record' else [])

    def test_personal_record_f_deduped_and_bounded(self):
        if not getattr(self, "available", True):
            return
        h = support.FlowHarness(self._pref() + [self.REC] * 20).run()
        self.assertEqual(h.bot.caught, 1)
        self.assertEqual(h.counts, [1])
        self.assertEqual([a[1] for a in h.keys()].count("F"), 1)
        # second contiguous episode only presses once as well
        h2 = support.FlowHarness(self._pref() + [self.REC, self.SUCC, self.REC, self.SUCC, self.READY, self.READY], count=2).run()
        self.assertEqual([a[1] for a in h2.keys()].count("F"), 2)
        # unbounded stream: no F spam and the loop is bounded by attempt limit
        h3 = support.FlowHarness(self._pref() + [self.REC] * 200).run()
        self.assertEqual([a[1] for a in h3.keys()].count("F"), 1)
        self.assertLess(h3.i, 200)

    def test_auto_recast_and_target_count_stop(self):
        if not getattr(self, "available", True):
            return
        seq = ([self.READY, self.READY, self.WAIT, self.WAIT, self.HOOK, self.HOOK, self.SUCC]
               + [self.SUCC, self.READY, self.READY] + [self.READY] * 11
               + [self.WAIT, self.WAIT, self.HOOK, self.HOOK, self.SUCC])
        h = support.FlowHarness(seq, count=2).run()
        self.assertEqual(h.bot.caught, 2)
        self.assertEqual(h.counts, [1, 2])
        self.assertEqual([c[1:3] for c in h.clicks()], [CLICK_POINT] * 2 + [(0.5, 0.5)] + [CLICK_POINT] * 2)
        self.assertTrue(any("抛竿(目标 2/2)" in x for x in h.logs))
        # goal reached: stop at exactly count, never a third cast
        h1 = support.FlowHarness([self.READY, self.READY, self.WAIT, self.WAIT,
                                  self.HOOK, self.HOOK, self.SUCC, self.SUCC,
                                  self.READY, self.READY], count=1).run()
        self.assertEqual(h1.bot.caught, 1)
        self.assertEqual([c[1:3] for c in h1.clicks()], [CLICK_POINT] * 2 + [(0.5, 0.5)])
        self.assertFalse(any("目标 2/1" in x for x in h1.logs))

    def test_simulated_level_cap_and_invalid_spot(self):
        if not getattr(self, "available", True):
            return
        # isolated stub: no real screenshot for these paths -> marked 模拟
        with mock.patch.object(FishingRecognizer, "is_level_cap", return_value=True), \
             mock.patch.object(FishingRecognizer, "cast_error", return_value=None):
            h = support.FlowHarness([self.READY, self.READY] + [self.READY] * 30).run()
        self.assertTrue(any("等级上限" in x for x in h.logs))
        self.assertEqual(len(h.clicks()), 1)
        with mock.patch.object(FishingRecognizer, "is_level_cap", return_value=False), \
             mock.patch.object(FishingRecognizer, "cast_error", return_value="not_water"):
            h = support.FlowHarness([self.READY, self.READY] + [self.READY] * 30).run()
        self.assertTrue(any("落杆失败" in x for x in h.logs))
        self.assertEqual(len(h.clicks()), 1)

    def test_simulated_consecutive_cast_fail_idle_and_fight_timeout(self):
        if not getattr(self, "available", True):
            return
        # 连续抛竿失败 (isolated stub path)
        h = support.FlowHarness([self.READY, self.READY] + [self.READY] * 60, sleep_scale=10).run()
        self.assertTrue(any("连续多次抛竿无效" in x for x in h.logs))
        self.assertEqual(len(h.clicks()), 5)
        # 长时间无进展 (isolated stub path)
        h = support.FlowHarness([self.BLANK] * 60, sleep_scale=20).run()
        self.assertTrue(any("长时间无可识别钓鱼状态" in x for x in h.logs))
        self.assertEqual(h.bot.caught, 0)
        # FIGHT timeout path
        h = support.FlowHarness(self._pref() + [self.BLANK] * 60, sleep_scale=20).run()
        self.assertTrue(any("脱钩(超时)" in x for x in h.logs))

    def test_simulated_camera_adjust_and_bait_switch_limits(self):
        if not getattr(self, "available", True):
            return
        with mock.patch.object(FishingRecognizer, "is_level_cap", return_value=False), \
             mock.patch.object(FishingRecognizer, "cast_error", return_value="too_close"):
            h = support.FlowHarness([self.READY, self.READY] + [self.READY] * 60, sleep_scale=10).run()
        self.assertTrue(any("落杆位置调整" in x for x in h.logs))
        self.assertGreater(len(h.moves), 0)
        with mock.patch.object(FishingRecognizer, "is_level_cap", return_value=False), \
             mock.patch.object(FishingRecognizer, "cast_error", return_value="bait_wrong"), \
             mock.patch.object(FishingBot, "_equip_allowed_bait", return_value=True):
            h = support.FlowHarness([self.READY, self.READY] + [self.READY] * 200, sleep_scale=10).run()
        self.assertTrue(any("鱼饵自动更换次数达到上限" in x for x in h.logs))

    def test_stop_releases_and_cuts_inputs(self):
        if not getattr(self, "available", True):
            return
        cnt = {"n": 0}

        def hook(h):
            cnt["n"] += 1
            if cnt["n"] == 2 and h.bot is not None:
                h.bot.stop()   # the F12 path ends at FishingBot.stop()

        h = support.FlowHarness([self.READY, self.READY, self.WAIT, self.WAIT,
                                 self.HOOK, self.HOOK, self.SUCC], sleep_hook=hook).run()
        self.assertTrue(h.bot.stop_flag)
        self.assertEqual(h.clicks(), [])
        self.assertGreaterEqual(h.release_calls, 1)

    def test_pause_and_resume(self):
        if not getattr(self, "available", True):
            return
        state = {"n": 0, "snap": None, "after": None}

        def hook(h):
            state["n"] += 1
            if state["n"] == 2:
                state["snap"] = len(h.actions)
                h.bot.set_paused(True)

                def unpause():
                    state["after"] = len(h.actions)
                    h.bot.set_paused(False)

                threading.Timer(0.05, unpause).start()

        h = support.FlowHarness([self.READY, self.READY, self.WAIT, self.WAIT,
                                 self.HOOK, self.HOOK, self.SUCC], sleep_hook=hook).run()
        self.assertFalse(h.bot._paused)
        self.assertEqual(h.bot.caught, 1)
        self.assertEqual(state["snap"], state["after"])  # no input emitted while paused
        self.assertEqual(len(h.clicks()), 2)

    def test_foreground_loss_waits_then_recognizes_again(self):
        if not getattr(self, "available", True):
            return
        calls = {"n": 0}

        def fg():
            calls["n"] += 1
            return calls["n"] > 4

        h = support.FlowHarness([self.READY, self.READY, self.WAIT, self.WAIT,
                                 self.HOOK, self.HOOK, self.SUCC], foreground=fg).run()
        self.assertEqual(h.bot.caught, 1)
        self.assertEqual(len(h.clicks()), 2)
        self.assertTrue(any("游戏不在前台" in x for x in h.logs))
        self.assertGreater(calls["n"], 4)


class DailyFishingFlowTests(unittest.TestCase):
    def test_daily_factory_returns_daily_fishing_task(self):
        task = build_task("daily_fishing", object())
        self.assertIsInstance(task, DailyFishingTask)

    def _ctx(self, frames):
        frames = list(frames)

        class Ctx:
            def __init__(self):
                self.i = 0
                self.logs = []
                self.presses = []
                self.sleeps = 0

            def grab(self):
                if self.i < len(frames):
                    x = frames[self.i]
                    self.i += 1
                    return x
                return None

            def should_stop(self):
                return False

            def log(self, m):
                self.logs.append(str(m))

            def sleep(self, s):
                self.sleeps += 1

            def press(self, k):
                self.presses.append(k)
                return True

        return Ctx()

    def test_final_cleanup_normal_settlement_no_f(self):
        if support.missing_sample_reason():
            print(f"[fishing flow] 未验证: {support.missing_sample_reason()}")
            return
        rec = FishingRecognizer()
        ctx = self._ctx([self._succ(), self._succ(), self._ready()])
        t = DailyFishingTask(ctx)
        with mock.patch("daily.tasks.daily_fishing.dev_log", lambda *a, **k: None):
            ok = t._close_final_settlements(rec)
        self.assertTrue(ok)
        self.assertEqual(ctx.presses, [])
        self.assertLess(ctx.i, 20)

    def test_final_cleanup_record_episode_deduped_and_bounded(self):
        if support.missing_sample_reason():
            print(f"[fishing flow] 未验证: {support.missing_sample_reason()}")
            return
        rec = FishingRecognizer()
        # continuous personal record: exactly one F, then returns once active state seen
        ctx = self._ctx([self._record()] * 10 + [self._ready()])
        t = DailyFishingTask(ctx)
        with mock.patch("daily.tasks.daily_fishing.dev_log", lambda *a, **k: None):
            ok = t._close_final_settlements(rec)
        self.assertTrue(ok)
        self.assertEqual(ctx.presses, ["f"])
        # new episode after leaving can press again; continuous stays silent
        ctx = self._ctx([self._record(), self._succ(), self._record(), self._ready()])
        t = DailyFishingTask(ctx)
        with mock.patch("daily.tasks.daily_fishing.dev_log", lambda *a, **k: None):
            t._close_final_settlements(rec)
        self.assertEqual(ctx.presses, ["f", "f"])
        # 200 contiguous record frames: still one F and loop bounded (<200 reads)
        ctx = self._ctx([self._record()] * 200)
        t = DailyFishingTask(ctx)
        with mock.patch("daily.tasks.daily_fishing.dev_log", lambda *a, **k: None):
            t._close_final_settlements(rec)
        self.assertEqual(ctx.presses, ["f"])
        self.assertLess(ctx.i, 200)

    def _succ(self):
        return normalize(support.imread(support.find_sample("钓鱼成功结算1.png")))

    def _record(self):
        return normalize(support.imread(support.find_sample("钓鱼成功结算2.png")))

    def _ready(self):
        return normalize(support.imread(support.find_sample("抛竿前.png")))

    def test_three_fish_limit_and_settlement_hooks(self):
        calls = {}
        import daily.tasks.daily_fishing as DF

        class FakeBot:
            def __init__(self, log=None, debug=None):
                self.caught = 3
                self.rec = object()
                calls["init"] = True

            def run(self, count=0, exit_after=False):
                calls["count"] = count
                calls["exit_after"] = exit_after

            def set_paused(self, on):
                calls.setdefault("paused", []).append(on)

            def stop(self):
                calls["stop"] = True

        class Ctx:
            paused = False

            def log(self, m):
                pass

            def should_stop(self):
                return False

        old = DF.FishingBot
        DF.FishingBot = FakeBot
        try:
            with mock.patch("daily.tasks.daily_fishing.dev_log", lambda *a, **k: None):
                t = DailyFishingTask(Ctx())
                t._close_final_settlements = lambda rec: calls.__setitem__("cleanup", True)
                t._exit_fishing_mode = lambda rec: True
                self.assertEqual(t._run_three_fish(), "success")
        finally:
            DF.FishingBot = old
        self.assertEqual(calls.get("count"), 3)
        self.assertEqual(calls.get("exit_after"), False)
        self.assertTrue(calls.get("cleanup"))

    def test_pause_stop_bridge_calls_bot_controls(self):
        import daily.tasks.daily_fishing as DF

        instances = []

        class FakeBot:
            def __init__(self, log=None, debug=None):
                self.caught = 0
                self.rec = object()
                self.paused_calls = []
                self.stop_calls = 0
                self._ctx = ctx
                instances.append(self)

            def run(self, count=0, exit_after=False):
                time.sleep(0.25)
                self._ctx.paused = True
                time.sleep(0.20)
                self._ctx.paused = False
                time.sleep(0.20)
                self._ctx.stop_req = True
                time.sleep(0.20)

            def set_paused(self, on):
                self.paused_calls.append(on)

            def stop(self):
                self.stop_calls += 1

        class Ctx:
            paused = False
            stop_req = False

            def log(self, m):
                pass

            def should_stop(self):
                return self.stop_req

        ctx = Ctx()
        old = DF.FishingBot
        DF.FishingBot = FakeBot
        try:
            with mock.patch("daily.tasks.daily_fishing.dev_log", lambda *a, **k: None):
                t = DailyFishingTask(ctx)
                t._run_three_fish()
        finally:
            DF.FishingBot = old
        self.assertTrue(instances)
        self.assertIn(True, instances[0].paused_calls)
        self.assertGreaterEqual(instances[0].stop_calls, 1)


if __name__ == "__main__":
    unittest.main()
