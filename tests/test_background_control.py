"""Exercise the Windows boundary without sending input to any real window."""
from __future__ import annotations

import unittest
from contextlib import ExitStack
from unittest import mock

import numpy as np
import win32api
import win32con as wc
import win32gui

import capture
import runtime_guard as guard
import winenv
from config import cfg
from daily.context import DailyContext
from fishing.fisher import FishingBot
from fishing.matcher import CLICK_POINT, TPL
from fishing_test_support import button_frame, imread


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)

        def patch(*a, **kw):
            return stack.enter_context(mock.patch(*a, **kw))

        stack.enter_context(mock.patch.dict(cfg._d, background_control=True))
        patch('runtime_guard.dev_log')
        patch('capture.dev_log')
        patch('capture.ctypes.windll.user32.IsHungAppWindow', return_value=False)
        patch('window_input._relative_position', None)
        self.forbidden = [patch(name, side_effect=AssertionError(name)) for name in (
            'win32api.keybd_event', 'win32api.mouse_event', 'win32api.SetCursorPos',
            'runtime_guard._send_input_mouse_move', 'win32gui.SetForegroundWindow',
            'capture.GameCapture._blit')]
        self.post = patch('win32gui.PostMessage')
        self.iconic = patch('win32gui.IsIconic', return_value=False)
        self.title = patch('win32gui.GetWindowText', return_value=winenv.GAME_TITLE)
        self.focus = patch('win32gui.GetForegroundWindow', return_value=2)
        self.top = patch('win32gui.WindowFromPoint', return_value=1)
        self.dev_log = patch('fishing.fisher.dev_log')
        self.send = patch('window_input.send_message_bounded', return_value=True)
        patch('win32gui.IsWindow', return_value=True)
        patch('win32gui.IsWindowVisible', return_value=True)
        patch('win32gui.GetClientRect', return_value=(0, 0, 800, 600))
        patch('win32gui.ClientToScreen', side_effect=lambda h, p: (100+p[0], 30+p[1]))
        patch('win32gui.ScreenToClient', side_effect=lambda h, p: (p[0]-100, p[1]-30))
        self.pid = patch('win32process.GetWindowThreadProcessId', side_effect=lambda h: (4, h+10))
        self.ctx = DailyContext()
        self.ctx._hwnd = 1

    def tearDown(self):
        for f in self.forbidden:
            f.assert_not_called()

    def messages(self):
        return [c.args[1] for c in self.post.call_args_list]

    def test_policy_and_foreground_only_recording(self):
        self.assertFalse(winenv.is_foreground(1))
        self.assertTrue(winenv.game_available(1))
        self.assertTrue(self.ctx.foreground())
        self.iconic.return_value = True
        self.assertFalse(winenv.game_available(1))
        self.iconic.return_value = False
        self.title.return_value = 'not a game'
        self.assertFalse(winenv.game_available(1))
        cfg.set('background_control', False, save=False)
        self.title.return_value = winenv.GAME_TITLE
        self.assertFalse(winenv.game_available(1))

    def test_key_click_and_client_coordinates(self):
        self.assertTrue(guard.safe_press_key(0x46, hwnd=1, hold_s=0))
        self.assertTrue(guard.safe_click_norm(1, (0.25, 0.5), down_s=0))
        self.assertEqual(self.messages(), [wc.WM_KEYDOWN, wc.WM_KEYUP, wc.WM_MOUSEMOVE,
                                           wc.WM_LBUTTONDOWN, wc.WM_LBUTTONUP])
        self.assertTrue(all(c.args[0] == 1 for c in self.post.call_args_list))
        down, up = self.post.call_args_list[:2]
        self.assertEqual(down.args[3], 1 | (win32api.MapVirtualKey(0x46, 0) << 16))
        self.assertEqual(up.args[3], down.args[3] | 0xC0000000)
        self.assertEqual(self.post.call_args.args[-1], (300 << 16) | 200)

    def test_missing_or_invalid_target_never_uses_global_input(self):
        self.assertFalse(guard.safe_press_key(0x46, hold_s=0))
        self.iconic.return_value = True
        self.assertFalse(guard.safe_click_norm(1, (0.5, 0.5)))
        self.iconic.return_value = False
        self.assertFalse(guard.safe_press_key(0x46, hwnd=1, stop_check=lambda: True))
        with guard.input_owner('not the current task'):
            self.assertFalse(guard.safe_click_norm(1, (0.5, 0.5)))
        guard.release_known_keys()
        self.post.assert_not_called()

    def test_drag_scroll_and_camera(self):
        self.assertTrue(guard.safe_drag_norm(1, (0.1, 0.1), (0.5, 0.5), duration_s=0, steps=2))
        self.assertEqual(self.post.call_args.args, (1, wc.WM_LBUTTONUP, 0, 300 << 16 | 400))
        self.assertEqual(self.post.call_args_list[-2].args[2], wc.MK_LBUTTON)
        self.assertTrue(guard.safe_scroll_norm(1, (0.5, 0.5), -1))
        self.assertEqual(self.post.call_args.args, (1, wc.WM_MOUSEWHEEL, 0xff88 << 16, 330 << 16 | 500))
        self.assertTrue(guard.safe_move_mouse_relative(3, -3, hwnd=1))
        self.assertEqual(self.messages()[-1], wc.WM_MOUSEMOVE)

    def test_background_camera_steps_accumulate(self):
        for _ in range(3):
            self.assertTrue(guard.safe_move_mouse_relative(4, -3, hwnd=1))
        self.assertEqual(self.post.call_args.args, (1, wc.WM_MOUSEMOVE, 0, 291 << 16 | 412))

    def test_fishing_background_cast_and_pull_without_focus(self):
        bot = FishingBot(log=lambda *_: None, debug=False)
        frames = [button_frame(name) for name in ('ready', 'ready', 'wait', 'wait', 'hook', 'hook')]
        def next_frame(*args):
            if not frames:
                bot.stop_flag = True
                return None
            return frames.pop(0)

        with mock.patch('fishing.fisher.find_game_hwnd', return_value=1), \
             mock.patch.object(capture.GameCapture, '_print_window', side_effect=next_frame), \
             mock.patch.object(bot, '_sleep', return_value=True):
            bot.run(1, startup_delay_s=0)
        self.assertEqual(self.messages().count(wc.WM_LBUTTONUP), 2)
        self.assertTrue(all(c.args[0] == 1 for c in self.post.call_args_list))
        for call in self.post.call_args_list:
            x, y = call.args[3] & 0xffff, call.args[3] >> 16
            self.assertAlmostEqual(x / 800, 0.941, delta=0.01)
            self.assertAlmostEqual(y / 600, 0.865, delta=0.01)

    def test_rod_uses_native_input_only_when_exact_game_window_focused(self):
        bot = FishingBot(debug=False)
        bot._hwnd = 1
        self.focus.return_value = 1
        with mock.patch('win32api.SetCursorPos') as move, mock.patch('win32api.mouse_event') as event:
            self.assertTrue(bot._click(1))
            move.assert_called_once()
            self.assertEqual([c.args[0] for c in event.call_args_list],
                             [wc.MOUSEEVENTF_LEFTDOWN, wc.MOUSEEVENTF_LEFTUP])
            self.post.assert_not_called()
            self.focus.return_value = 2
            self.assertTrue(bot._click(1))
            self.assertEqual(self.messages().count(wc.WM_LBUTTONDOWN), 1)
            self.assertEqual(event.call_count, 2)

    def test_focus_loss_or_overlay_blocks_native_press(self):
        bot = FishingBot(debug=False)
        bot._hwnd = 1
        self.focus.return_value = 1
        self.top.return_value = 2
        self.assertFalse(bot._click(1))
        self.top.return_value = 1
        with mock.patch('win32api.SetCursorPos', side_effect=lambda pt: setattr(self.focus, 'return_value', 2)):
            self.assertFalse(bot._click(1))
        self.post.assert_not_called()

    def test_ignored_background_cast_uses_bounded_retry_only_after_timeout(self):
        bot = FishingBot(debug=False, log=lambda *_: None)
        ready = button_frame('ready')
        clock = [0.0]
        def tick(seconds):
            clock[0] += seconds * 10
            return True
        def next_frame(*args):
            if self.send.called or clock[0] > 13:
                bot.stop_flag = True
                return None
            return ready
        with mock.patch('fishing.fisher.find_game_hwnd', return_value=1), \
             mock.patch.object(capture.GameCapture, '_print_window', side_effect=next_frame), \
             mock.patch.object(bot, '_delay_cast'), \
             mock.patch.object(bot.rec, 'is_level_cap', return_value=False), \
             mock.patch.object(bot.rec, 'cast_error', return_value=None), \
             mock.patch.object(bot, '_clock', side_effect=lambda: clock[0]), \
             mock.patch.object(bot, '_sleep', side_effect=tick):
            bot.run(1, startup_delay_s=0)
        self.assertGreaterEqual(clock[0], 4.0)
        self.assertEqual(self.messages().count(wc.WM_LBUTTONDOWN), 1)
        self.assertEqual([c.args[1] for c in self.send.call_args_list],
                         [wc.WM_MOUSEMOVE, wc.WM_LBUTTONDOWN, wc.WM_LBUTTONUP])

    def test_sync_retry_targets_play_area_without_moving_cursor(self):
        bot = FishingBot(debug=False)
        bot._hwnd = 1
        bot._sync_rod = True
        with mock.patch('win32gui.GetClientRect', return_value=(0, 0, 2560, 1440)):
            self.assertTrue(bot._click(1, casting=True))
            self.assertTrue(bot._click(1))
        self.post.assert_not_called()
        x, y = int(CLICK_POINT[0] * 2560), int(CLICK_POINT[1] * 1440)
        self.assertEqual([c.args[3] for c in self.send.call_args_list], [y << 16 | x] * 6)
        self.assertTrue(any('落点' in c.args[0] for c in self.dev_log.call_args_list))

    def _background_failure(self, *, stop=False, timeout=False):
        logs, counts = [], []
        bot = FishingBot(debug=False, log=logs.append, on_count=counts.append)
        ready, wait, hook = (button_frame(n) for n in ('ready', 'wait', 'hook'))
        reward = np.full_like(ready, 45)
        exp = imread(TPL / 'success_exp.png')
        h, w = exp.shape[:2]
        reward[520:520+h, 10:10+w] = exp
        before = [ready, ready, wait, wait, hook, hook, reward, ready, ready]
        after = [wait, hook, hook, reward, ready]
        clock = 0.0
        waits = 0
        self.focus.return_value = 1
        if timeout:
            self.send.return_value = False

        def next_frame(*args):
            if before:
                return before.pop(0)
            if not waits:
                self.focus.return_value = 2
                return ready
            self.assertEqual(self.focus.return_value, 1, 'must not capture while suspended')
            return after.pop(0)

        def tick(seconds):
            nonlocal clock, waits
            clock += seconds * 10
            if seconds == 0.3 and self.focus.return_value == 2:
                waits += 1
                clock += 90
                if stop:
                    bot.stop()
                elif waits == 2:
                    self.focus.return_value = 1
            self.assertLess(clock, 220, 'unbounded cast retry or focus wait')
            return not bot.stop_flag

        with mock.patch('fishing.fisher.find_game_hwnd', return_value=1), \
             mock.patch.object(capture.GameCapture, '_print_window', side_effect=next_frame), \
             mock.patch.object(bot, '_delay_cast'), \
             mock.patch.object(bot.rec, 'is_level_cap', return_value=False), \
             mock.patch.object(bot.rec, 'cast_error', return_value=None), \
             mock.patch.object(bot, '_clock', side_effect=lambda: clock - bot._paused_total), \
             mock.patch.object(bot, '_sleep', side_effect=tick), \
             mock.patch.object(bot, '_dbg') as debug, \
             mock.patch('win32api.SetCursorPos') as move, \
             mock.patch('win32api.mouse_event') as event, \
             mock.patch('fishing.fisher.safe_click_norm', wraps=guard.safe_click_norm) as click:
            bot.run(2, startup_delay_s=0)
            self.assertEqual(counts, [1] if stop else [1, 2])
            self.assertEqual(waits, 1 if stop else 2)
            self.assertEqual(move.call_count, 2 if stop else 3)
            self.assertEqual(event.call_count, move.call_count * 2)
            self.assertEqual(self.messages().count(wc.WM_LBUTTONDOWN), 1)
            self.assertEqual(self.send.call_count, 1 if timeout else 3)
            background_holds = [c.args[5] for c in click.call_args_list if not c.kwargs['foreground_only']]
            self.assertEqual(len(background_holds), 2)
            self.assertGreater(background_holds[1], background_holds[0])
            tags = [c.args[1] for c in debug.call_args_list if c.args[1].startswith('cast_')]
            self.assertEqual(tags, ['cast_post_fail', 'cast_sync_timeout' if timeout else 'cast_sync_fail'])
            self.assertTrue(any('changed=0/' in c.args[0] and 'OCR=' in c.args[0]
                                for c in self.dev_log.call_args_list))
            self.assertTrue(any('切回游戏' in text for text in logs))
            self.focus.return_value = 2
            self.assertFalse(bot._click(1))
            self.assertEqual(self.messages().count(wc.WM_LBUTTONDOWN), 1)

    def test_background_failure_preserves_count_and_rescans_on_focus(self):
        self._background_failure()

    def test_sync_timeout_waits_instead_of_losing_progress(self):
        self._background_failure(timeout=True)

    def test_background_failure_can_be_stopped_while_waiting(self):
        self._background_failure(stop=True)

    def test_background_down_timeout_only_posts_release(self):
        bot = FishingBot(debug=False)
        bot._hwnd = 1
        self.send.side_effect = [True, False]
        self.assertFalse(bot._click(1, retry=True))
        self.assertEqual([c.args[1] for c in self.send.call_args_list],
                         [wc.WM_MOUSEMOVE, wc.WM_LBUTTONDOWN])
        self.assertEqual(self.messages(), [wc.WM_LBUTTONUP])

    def test_qte_switches_back_to_window_messages_after_focus_loss(self):
        bot = FishingBot(debug=False)
        bot._hwnd = 1
        self.focus.return_value = 1
        with mock.patch('win32api.keybd_event') as key:
            self.assertTrue(bot._press_key('A'))
            self.assertEqual(key.call_count, 2)
            self.assertEqual(self.messages(), [])
            self.focus.return_value = 2
            self.assertTrue(bot._press_key('D'))
            self.assertEqual(key.call_count, 2)
            self.assertEqual(self.messages(), [wc.WM_KEYDOWN, wc.WM_KEYUP])

    def test_stop_releases_held_input_only_once_even_when_minimized(self):
        scheduler = guard.SafeKeyScheduler(hwnd_provider=lambda: 1)
        try:
            self.assertTrue(scheduler.press_mapped_key(0x57, 60))
            self.assertTrue(scheduler.press_mouse('right', 60, cursor_position=(300, 330)))
            self.iconic.return_value = True
            guard.release_known_keys()
            self.assertIn(wc.WM_KEYUP, self.messages())
            self.assertIn(wc.WM_RBUTTONUP, self.messages())
        finally:
            scheduler.close()
        self.assertEqual(self.messages().count(wc.WM_KEYUP), 1)
        self.assertEqual(self.messages().count(wc.WM_RBUTTONUP), 1)

    def test_capture_failure_does_not_reuse_frame_or_desktop(self):
        frame = np.zeros((600, 800, 3), np.uint8)
        frame[:, :400] = (50, 100, 150)
        cap = capture.GameCapture(1)
        with mock.patch.object(cap, '_print_window', side_effect=[frame, None, frame]) as grab:
            self.assertIsNotNone(cap.grab())
            self.assertIsNone(cap.grab())
            regions = cap.grab_regions_compact([(0, 0, 0.25, 0.25), (0.75, 0.75, 1, 1)])
            self.assertEqual(grab.call_count, 3)
            self.assertEqual(regions.shape, (1440, 1920, 3))
            self.assertTrue(np.all(regions.patches[0].pixels == (50, 100, 150)))
            self.assertFalse(regions.patches[1].pixels.any())
            self.iconic.return_value = True
            self.assertIsNone(cap.grab())
            self.assertIsNone(cap.grab_regions_compact([(0, 0, 1, 1)]))
            self.assertEqual(grab.call_count, 3)

    def test_black_frame_retries_same_window_only(self):
        cap = capture.GameCapture(1)
        bmp = mock.Mock()
        empty = bytes(8 * 8 * 4)
        bmp.GetBitmapBits.side_effect = [empty, empty, empty, bytes([100] * len(empty))]
        mem = mock.Mock()
        mem.GetSafeHdc.return_value = 5
        with mock.patch.object(cap, '_ensure', return_value=(mem, bmp)), \
             mock.patch('win32gui.PatBlt'), \
             mock.patch('capture.ctypes.windll.user32.PrintWindow', return_value=True) as draw:
            self.assertIsNone(cap._print_window(1, 8, 8))
            self.assertEqual(cap._print_window(1, 8, 8).shape, (8, 8, 3))
        self.assertEqual([c.args[2] for c in draw.call_args_list], [3, 1, 3, 1])
        self.assertTrue(all(c.args[0].value == 1 for c in draw.call_args_list))

    def test_no_global_fallback_on_access_denied(self):
        self.post.side_effect = win32gui.error(5, 'PostMessage', 'Access denied')
        with self.assertRaisesRegex(RuntimeError, '后台消息投递失败'):
            guard.safe_press_key(0x46, hwnd=1, hold_s=0, log=lambda *_: None)

    def test_held_key_not_released_to_reused_handle(self):
        with guard.safe_hold_key(0x46, hwnd=1) as held:
            self.assertTrue(held)
            self.pid.side_effect = lambda h: (5, 60)
        self.assertEqual(self.messages(), [wc.WM_KEYDOWN])


if __name__ == '__main__':
    unittest.main()
