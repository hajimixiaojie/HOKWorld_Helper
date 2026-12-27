"""Offline loop-count checks for the route player and task controls."""
from __future__ import annotations

import tempfile
import unittest
from unittest import mock

from PySide6.QtWidgets import QApplication

from app_ui.independent import FishingInterface
from config import DEFAULTS, cfg
from route_script import RouteEvent, RouteMetadata, RouteScript, RouteStore
from route_script.controller import RouteScriptInterface
from route_script.player import RoutePlayer


class RouteLoopTests(unittest.TestCase):
    def test_finite_and_unlimited_playback(self):
        route = RouteScript(RouteMetadata('test'), (RouteEvent(0, 'wait'),))
        for loops in (0, 2):
            with self.subTest(loops=loops), \
                 mock.patch('route_script.player.DailyContext') as context, \
                 mock.patch('route_script.player.SafeKeyScheduler'), \
                 mock.patch('route_script.player.release_known_keys'):
                ctx = context.return_value
                ctx.should_stop.return_value = False
                ctx.logical_time.return_value = 0.0
                ctx.hwnd = 0
                progress = []
                logs = []

                def on_progress(current, total):
                    progress.append((current, total))
                    if len(progress) == 3:
                        player.stop()

                player = RoutePlayer(route, loop_count=loops, log=logs.append,
                                     on_progress=on_progress, store=mock.Mock())
                result = player.run()
                if loops:
                    self.assertEqual(result.reason, 'completed')
                    self.assertEqual(progress, [(1, 2), (2, 2)])
                else:
                    self.assertEqual(result.reason, 'stopped')
                    self.assertEqual(progress, [(1, 0), (2, 0), (3, 0)])
                    self.assertTrue(any('无限' in text for text in logs))
                ctx.close.assert_called_once()

    def test_task_controls_default_to_unlimited_and_share_route_count(self):
        app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(cfg, '_d', dict(DEFAULTS, route_seed_initialized=True)), \
             mock.patch.object(cfg, 'save'):
            store = RouteStore(directory)
            tasks = FishingInterface(route_store=store)
            studio = RouteScriptInterface(store=store)
            tasks.bind_route_interface(studio)
            quick = tasks.route_card.loop_spin
            full = studio.card.loop_spin
            for spin in (tasks.count_spin, quick, full):
                self.assertEqual((spin.value(), spin.text()), (0, '无限'))
            quick.setValue(3)
            self.assertEqual(full.value(), 3)
            self.assertEqual(cfg.get('route_loop_count'), 3)
            full.setValue(0)
            self.assertEqual(quick.text(), '无限')
            self.assertEqual(cfg.get('route_loop_count'), 0)
            tasks.close()
            studio.close()
