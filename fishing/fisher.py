'HOKWord 钓鱼自动化引擎。'
from __future__ import annotations

import random
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from capture import GameCapture  # noqa: E402
from config import background_enabled  # noqa: E402
from winenv import find_game_hwnd, game_available, game_focused  # noqa: E402
from fishing.matcher import CLICK_POINT, ROD_BUTTON_POINT, FishingRecognizer  # noqa: E402
from fishing.template_bank import normalize  # noqa: E402
from paths import is_dev, sessions_dir  # noqa: E402
from runtime_guard import (  # noqa: E402
    dev_log,
    release_known_keys,
    safe_click_norm,
    safe_move_mouse_relative,
    safe_press_key,
)


_CAST_REASON = {
    "too_close": "落点过近", "too_far": "超出落杆范围",
    "not_water": "落点不在水面", "shallow": "水域深度不足",
    "bait_wrong": "当前鱼饵不适用", "bait_empty": "需要装备鱼饵",
    "invalid_position": "当前位置无法钓鱼",
}


class FishingBot:
    MAX_CAST_CAMERA_ADJUSTMENTS = 10
    INITIAL_CAST_CAMERA_STEP_PX = 95
    MIN_CAST_CAMERA_STEP_PX = 30
    HOOK_RETRY_WINDOW_S = 0.36
    BACKGROUND_CAST_RETRY_HOLD_S = 0.22
    SETTLEMENT_MAX_CLICKS = 6
    SETTLEMENT_CLICK_GAP_S = 0.05
    SETTLEMENT_WINDOW_S = 1.5

    def __init__(self, log=print, on_count=lambda n: None, debug=True) -> None:
        self.rec = FishingRecognizer()
        self.log = log
        self.on_count = on_count
        self.stop_flag = False
        self.caught = 0
        self.debug = bool(debug) and is_dev()
        self._dbgdir = None
        self._last_qdbg = 0.0
        self.cast_pt = list(CLICK_POINT)
        self._cast_camera_step = self.INITIAL_CAST_CAMERA_STEP_PX
        self._last_cast_error: str | None = None
        self._hwnd = None
        self._require_focus = False
        self._sync_rod = False
        self._rod_input = ""
        self._no_frame_since = None
        self._pause_cond = threading.Condition()
        self._paused = False
        self._paused_total = 0.0
        self._pause_started: float | None = None

    def stop(self) -> None:
        self.stop_flag = True
        with self._pause_cond:
            self._pause_cond.notify_all()
        release_known_keys(self.log)

    def set_paused(self, on: bool) -> None:
        '暂停截图、识别和输入；恢复后沿用原状态及已钓数量。'
        on = bool(on)
        with self._pause_cond:
            if self._paused == on:
                return
            now = time.monotonic()
            if on:
                self._paused = True
                self._pause_started = now
            else:
                if self._pause_started is not None:
                    self._paused_total += now - self._pause_started
                self._pause_started = None
                self._paused = False
            self._pause_cond.notify_all()
        dev_log("[钓鱼] 手动暂停" if on else "[钓鱼] 手动恢复")
        if on:
            self._release_all()

    def _clock(self) -> float:
        '不计暂停时长的逻辑时钟，避免恢复后看门狗立即超时。'
        with self._pause_cond:
            now = time.monotonic()
            current_pause = now - self._pause_started if self._pause_started is not None else 0.0
            return now - self._paused_total - current_pause

    def _wait_if_paused(self) -> bool:
        with self._pause_cond:
            while self._paused and not self.stop_flag:
                self._pause_cond.wait(0.2)
        return not self.stop_flag

    def _sleep(self, seconds: float) -> bool:
        '可被暂停/停止打断，且暂停时间不消耗原等待时长。'
        deadline = self._clock() + max(0.0, seconds)
        while not self.stop_flag:
            if not self._wait_if_paused():
                return False
            remaining = deadline - self._clock()
            if remaining <= 0:
                return True
            with self._pause_cond:
                self._pause_cond.wait(min(0.05, remaining))
        return False

    def _dbg(self, frame, tag: str) -> None:
        if not self.debug or frame is None or self._dbgdir is None:
            return
        try:
            cv2.imwrite(str(self._dbgdir / f"{tag}_{time.strftime('%H%M%S')}_{time.perf_counter()%100:.2f}.jpg"),
                        frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        except Exception as exc:
            dev_log("钓鱼调试帧保存失败", exc)

    def _send_key(self, vk: int, hold_s: float) -> bool:
        native = not background_enabled() or game_focused(self._hwnd)
        return safe_press_key(vk, self._stopped, self._foreground, self.log, hold_s,
                              hwnd=self._hwnd, foreground_only=native)

    def _press_f(self) -> bool:
        return self._send_key(0x46, 0.05)

    def _dbg_qte(self, frame, tag: str) -> None:
        'QTE 审计抓帧(限频 ~4/s):记录每刻画面 + 机器人判定,供事后核对。'
        now = time.perf_counter()
        if now - self._last_qdbg >= 0.25:
            self._dbg(frame, tag)
            self._last_qdbg = now

    _VK = {"1": 0x31, "4": 0x34, "A": 0x41, "D": 0x44, "W": 0x57, "S": 0x53, "F": 0x46}

    QTE_POLL_S = 0.008
    TAP_DOWN_S = 0.012
    TAP_GAP = (0.006, 0.010)

    def _press_key(self, k: str) -> bool:
        vk = self._VK.get(k.upper())
        return bool(vk and self._send_key(vk, 0.02))

    def _tap(self, k: str) -> None:
        '大鱼 QTE 用的快速点按(按下→极短保持→抬起→很小间隔)。'
        vk = self._VK.get(k.upper())
        if not vk:
            return
        self._send_key(vk, self.TAP_DOWN_S)
        self._sleep(random.uniform(*self.TAP_GAP))

    def _release_all(self) -> None:
        '急停/退出时把方向键全部抬起,防止某次点按的抬键漏发导致角色卡键乱走。'
        release_known_keys(self.log)

    def _stopped(self) -> bool:
        with self._pause_cond:
            return bool(self.stop_flag or self._paused)

    def _foreground(self) -> bool:
        if self._require_focus:
            return game_focused(self._hwnd)
        return bool(self._hwnd and game_available(self._hwnd))

    def _require_foreground(self, reason: str) -> None:
        self._require_focus = True
        self._sync_rod = False
        dev_log(f"[钓鱼] {reason}，本轮仅前台继续 caught={self.caught}")

    def _delay_action(self) -> None:
        self._sleep(random.uniform(0.10, 0.45))

    def _delay_cast(self) -> None:
        self._sleep(random.uniform(0.5, 3.0))


    def _grab(self, sct, hwnd):
        if not self._wait_if_paused():
            return None
        start = time.monotonic()
        frame = sct.grab()
        elapsed = time.monotonic() - start
        if frame is None:
            if self._no_frame_since is None:
                self._no_frame_since = start
                dev_log(f"[钓鱼] 暂未获取到画面 hwnd={hwnd}")
        elif self._no_frame_since is not None:
            dev_log(f"[钓鱼] 画面恢复，间隔={time.monotonic() - self._no_frame_since:.2f}s")
            self._no_frame_since = None
        if elapsed >= 0.5:
            dev_log(f"[钓鱼] 截图耗时={elapsed:.2f}s 有帧={frame is not None}")
        return frame

    def _click(self, hwnd, pt=None, *, retry=False, casting=False) -> bool:
        native = not background_enabled() or game_focused(hwnd)
        if self._require_focus and not native:
            return False
        rod = pt is None
        sync = rod and not native and (not self._sync_rod if retry else self._sync_rod)
        if rod:
            # 右下角可能只是左键提示；同步重试使用已验证的前台落点，但仍只发窗口消息。
            pt = self.cast_pt if native or sync else ROD_BUTTON_POINT
            self._rod_input = "前台" if native else ("后台同步" if sync else "后台异步")
        hold = 0.04 if native else 0.07
        if casting and sync:
            hold = self.BACKGROUND_CAST_RETRY_HOLD_S
        start = time.monotonic()
        sent = safe_click_norm(hwnd, pt, self._stopped, self._foreground, self.log,
                               hold, foreground_only=native, sync_mouse=sync)
        if rod and not native:
            target = "落点" if sync else "按钮"
            dev_log(f"[钓鱼] {self._rod_input} 目标={target}({pt[0]:.4f},{pt[1]:.4f}) "
                    f"按压={hold*1000:.0f}ms 点击耗时={(time.monotonic()-start)*1000:.0f}ms sent={sent}")
        return sent

    def _adjust_cast_camera(self, error: str, attempt: int) -> bool:
        '按落杆提示上下修正镜头，等待画面稳定后再允许重抛。'
        if error not in ("too_close", "too_far"):
            return False

        if self._last_cast_error is not None and error != self._last_cast_error:
            self._cast_camera_step = max(
                self.MIN_CAST_CAMERA_STEP_PX,
                round(self._cast_camera_step * 0.65),
            )
        self._last_cast_error = error

        dy = -self._cast_camera_step if error == "too_close" else self._cast_camera_step
        if not safe_move_mouse_relative(
                0, dy, duration_s=0.14, hwnd=self._hwnd,
                stop_check=self._stopped,
                foreground_check=self._foreground,
                log=self.log):
            return False
        self._sleep(0.45)
        self.log(
            f"落杆{_CAST_REASON[error]}，镜头"
            f"{'上移' if error == 'too_close' else '下移'}"
            f"{self._cast_camera_step}px 后重试"
            f"({attempt}/{self.MAX_CAST_CAMERA_ADJUSTMENTS})")
        return True

    def _esc(self) -> None:
        self._send_key(0x1B, 0.05)

    @staticmethod
    def _water_center(frame) -> list:
        '重新检测水域中央(蓝青色大片区域质心),用作落杆点兜底。'
        h, w = frame.shape[:2]
        y0 = int(0.20 * h)
        band = cv2.cvtColor(frame[y0:int(0.66 * h), :], cv2.COLOR_BGR2HSV)
        H, _, V = band[:, :, 0], band[:, :, 1], band[:, :, 2]
        mask = (((H > 80) & (H < 140)) & (V > 40) & (V < 235)).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            m = cv2.moments(c)
            if m["m00"] > 0.04 * mask.size:
                cx = (m["m10"] / m["m00"]) / w
                cy = (m["m01"] / m["m00"] + y0) / h
                return [float(np.clip(cx, 0.32, 0.68)), float(np.clip(cy, 0.34, 0.58))]
        return [0.50, 0.45]

    def _foreground_ok(self, hwnd) -> bool:
        '按当前模式等待窗口可用，等待期间不消耗超时预算。'
        if not self._wait_if_paused():
            return False
        suspended_at = None
        while not self._foreground():
            if self.stop_flag or find_game_hwnd() != hwnd:
                return False
            if suspended_at is None:
                suspended_at = self._clock()
                dev_log(f"[钓鱼] 等待窗口恢复 仅前台={self._require_focus}")
                if self._require_focus:
                    self.log(f"后台抛竿无响应，已钓 {self.caught} 条。请切回游戏，本轮仅在前台继续")
                else:
                    self.log("请恢复游戏窗口，暂停动作…" if background_enabled() else "游戏不在前台,暂停动作…")
            if not self._sleep(0.3):
                return False
        if suspended_at is not None:
            with self._pause_cond:
                suspended_s = self._clock() - suspended_at
                self._paused_total += suspended_s
            dev_log(f"[钓鱼] 窗口恢复，等待={suspended_s:.2f}s")
            if self._require_focus:
                self.log(f"游戏已回到前台，重新识别钓鱼状态，已钓 {self.caught} 条")
        return True

    def _save_debug(self, frame, tag, scores=None) -> None:
        if getattr(sys, "frozen", False):
            return
        d = sessions_dir() / "_debug"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{tag}_{time.strftime('%H%M%S')}.png"
        cv2.imwrite(str(p), frame)
        self.log(f"调试帧已存: sessions/_debug/{p.name}" + (f"  scores={scores}" if scores else ""))

    @staticmethod
    def _is_black(frame) -> bool:
        return float(cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2GRAY).mean()) < 12.0

    def _wait_bait_panel(self, sct, hwnd, timeout: float = 3.0):
        '等待鱼饵面板出现，成功时返回面板状态。'
        deadline = self._clock() + timeout
        while self._clock() < deadline and not self.stop_flag:
            if not self._foreground_ok(hwnd):
                return None
            frame = self._grab(sct, hwnd)
            if frame is not None:
                state = self.rec.bait_panel_state(frame)
                if state["open"]:
                    return state
            self._sleep(0.15)
        return None

    def _open_bait_panel(self, sct, hwnd):
        '从角色 HUD 或钓鱼预备态进入鱼饵面板。'
        for attempt in range(1, 4):
            frame = self._grab(sct, hwnd)
            if frame is None:
                continue
            state = self.rec.bait_panel_state(frame)
            if state["open"]:
                return state
            fishing_state, _ = self.rec.classify(frame)
            if fishing_state not in ("FISHING_READY", "WAITING_FOR_BITE"):
                self.log(f"鱼饵异常后已回角色界面，重新进入钓鱼({attempt}/3)")
                self._press_key("4")
                self._sleep(0.65)
                continue
            self._press_key("1")
            state = self._wait_bait_panel(sct, hwnd)
            if state is not None:
                return state
        return None

    def _equip_allowed_bait(self, sct, hwnd, reason: str) -> bool:
        '仅在普通鱼饵和浓香拟饵之间选择并验证装备结果。'
        state = self._open_bait_panel(sct, hwnd)
        if state is None:
            self.log("无法打开鱼饵面板，停止钓鱼")
            return False

        current = state["current"]
        if current == "普通鱼饵":
            order = ("浓香拟饵", "普通鱼饵")
        elif current == "浓香拟饵":
            order = ("普通鱼饵", "浓香拟饵")
        else:
            order = ("普通鱼饵", "浓香拟饵")

        for name in order:
            frame = self._grab(sct, hwnd)
            if frame is None:
                continue
            state = self.rec.bait_panel_state(frame)
            point = state["allowed"].get(name) if state else None
            if point is None or name in state["unavailable"]:
                continue
            if reason == "bait_wrong" and name == current:
                continue
            self._click(hwnd, point)
            self._sleep(0.30)
            frame = self._grab(sct, hwnd)
            if frame is None:
                continue
            selected = self.rec.bait_panel_state(frame)
            use_point = selected["use_point"] if selected else None
            if use_point is None:
                continue
            self._click(hwnd, use_point)
            self._sleep(0.45)
            frame = self._grab(sct, hwnd)
            if frame is None:
                continue
            verified = self.rec.bait_panel_state(frame)
            if verified and verified["current"] == name:
                self.log(f"已更换为{name}")
                self._esc()
                self._sleep(0.45)
                frame = self._grab(sct, hwnd)
                if frame is not None and self.rec.bait_panel_state(frame)["open"]:
                    self._esc()
                    self._sleep(0.45)
                    frame = self._grab(sct, hwnd)
                    if frame is not None and self.rec.bait_panel_state(frame)["open"]:
                        self.log("鱼饵已装备，但鱼饵面板未关闭，停止钓鱼")
                        return False
                return True
        self.log("普通鱼饵和浓香拟饵均不可用，停止钓鱼")
        return False


    def run(self, count: int = 0, exit_after: bool = False,
            startup_delay_s: float = 3.0) -> None:

        if self.stop_flag:
            return
        self.caught = 0
        if count < 0:
            count = 1
        target = str(count) if count else "无限"
        hwnd = find_game_hwnd()
        if not hwnd:
            self.log("未找到游戏窗口『王者荣耀世界』,请先运行游戏")
            return
        self._hwnd = hwnd
        if not getattr(self.rec, "ready", False):
            self.log("钓鱼识别未标定:缺 fishing/templates/raw 关键模板,已停止,不会发送键鼠输入")
            dev_log("钓鱼启动失败:识别模板未就绪")
            return
        if self.debug:
            self._dbgdir = sessions_dir() / "_debug" / f"run_{time.strftime('%H%M%S')}"
            self._dbgdir.mkdir(parents=True, exist_ok=True)
            self.log(f"调试抓帧 → sessions/_debug/{self._dbgdir.name}")
        self.log(f"开始钓鱼，目标 {count} 条" if count else "开始钓鱼，无限循环")
        if background_enabled():
            self.log("钓鱼：游戏在前台时使用真实键鼠，切走后只投递窗口消息，请勿最小化")
        startup_delay_s = max(0.0, float(startup_delay_s))
        self.log(f"{startup_delay_s:g} 秒后开始 — 请站在钓鱼点，持竿待抛或等待咬钩")
        if not self._sleep(startup_delay_s):
            self.log("已取消")
            return

        IDLE_STOP_S = 60.0
        CAST_CONFIRM_S = 4.0
        MAX_CAST_FAIL = 5
        MAX_BAIT_SWITCHES = 4
        MAX_ADJUST = self.MAX_CAST_CAMERA_ADJUSTMENTS
        ERR_CHECK_S = 0.8
        FIGHT_TIMEOUT_S = 15.0
        DISC_GRACE_S = 0.30
        RECORD_EPISODE_MAX_PRESSES = 1

        t_start = self._clock()
        phase = "READY"
        cast_count = 0
        last_cast = None
        cast_at = 0.0
        consec_cast_fail = 0
        self._require_focus = False
        self._sync_rod = False
        cast_sample = None
        cast_frames = changed_frames = ready_frames = 0
        cast_ocr_s = 0.0
        hook_retry_until = None
        cast_adjust = 0
        bait_switches = 0
        next_cast_error_check = 0.0
        wait_streak = 0
        adjusted_retry = False
        last_progress = self._clock()
        stop_reason = ""
        pulled = False
        counted = False
        end_streak = 0
        settle_streak = 0
        settle_clicks_left = 0
        disc_key = None
        disc_last_seen = 0.0
        rapid_key = None
        record_episode = False
        record_episode_presses = 0
        record_total_presses = 0

        self.cast_pt = list(CLICK_POINT)
        self._cast_camera_step = self.INITIAL_CAST_CAMERA_STEP_PX
        self._last_cast_error = None
        with GameCapture(hwnd) as sct:
          try:
            while not self.stop_flag and (count == 0 or self.caught < count or settle_clicks_left > 0):
                if not self._foreground_ok(hwnd):
                    break
                frame = self._grab(sct, hwnd)
                now = self._clock()
                # 同一画面反复命中不是进展；无帧、黑屏和结算也必须受超时保护。
                if now - last_progress > IDLE_STOP_S:
                    if frame is not None:
                        self._save_debug(frame, "stuck", self.rec.scores(frame))
                    reason = "未获取到游戏画面" if frame is None else "长时间无可识别钓鱼状态变化"
                    stop_reason = f"{reason}（阶段 {phase}）"
                    break
                if frame is None:
                    hook_retry_until = None
                    settle_clicks_left = 0
                    self._sleep(0.1)
                    continue
                frame = normalize(frame)
                state, scores = self.rec.classify(frame)

                # 只检查拉杆后的第一帧。必须仍看见“拉杆”按钮，单独横幅不足以补点。
                if hook_retry_until is not None:
                    deadline, hook_retry_until = hook_retry_until, None
                    if (phase == "FIGHTING" and state == "HOOK_PROMPT"
                            and scores["button"] == "hook" and time.monotonic() < deadline):
                        sent = self._click(hwnd, retry=True)
                        dev_log(f"[钓鱼] 拉杆按钮仍在，补点一次 input={self._rod_input} sent={sent}")
                        self._sleep(0.05)
                        continue

                # 上钩横幅可能残留。溜鱼时优先响应当前帧的方向提示，未命中再匹配结算。
                if phase == "FIGHTING" and state not in ("FISHING_READY", "WAITING_FOR_BITE"):
                    end_streak = 0
                    dk = self.rec.qte_disc(frame)
                    if dk is not None:
                        rapid_key = None
                        if dk != disc_key and self._press_key(dk):
                            disc_key = dk
                            self.log(f"QTE 按键:{dk}")
                        disc_last_seen = now
                        last_progress = now
                        self._sleep(self.QTE_POLL_S)
                        continue
                    if disc_key is not None and now - disc_last_seen > DISC_GRACE_S:
                        disc_key = None

                    key = self.rec.qte_key(frame)
                    if key is not None:
                        disc_key = None
                        if key != rapid_key:
                            self.log(f"快速连点:{key}")
                        rapid_key = key
                        self._tap(key)
                        last_progress = now
                        continue
                    rapid_key = None

                if state == "UNKNOWN" and self.rec.is_record_screen(frame):
                    settle_clicks_left = 0
                    if not record_episode:
                        record_episode = True
                        record_episode_presses = 0
                    # 无限模式按实际进度增加按键额度，避免卡在同一画面时无限按 F。
                    record_press_limit = max(6, (count or self.caught + 1) * 3)
                    if (record_episode_presses < RECORD_EPISODE_MAX_PRESSES
                            and record_total_presses < record_press_limit):
                        self._delay_action()
                        if self._press_f():
                            record_episode_presses += 1
                            record_total_presses += 1
                            self.log("个人记录 → F 放入背包")
                    if phase in ("FIGHTING", "SETTLEMENT") and pulled and not counted:
                        counted = True
                        self.caught += 1
                        self.on_count(self.caught)
                        self.log(f"✓ 钓到记录鱼! 已钓 {self.caught}/{target}")
                        pulled = False
                        last_progress = now
                    if phase in ("FIGHTING", "SETTLEMENT"):
                        phase = "SETTLEMENT"
                    disc_key = None
                    rapid_key = None
                    self._sleep(0.2)
                    continue
                record_episode = False
                record_episode_presses = 0

                # 拉杆窗口很短，立刻重取新帧复核，不在两次截图之间随机等待。
                if phase in ("CASTING", "WAITING") and state == "HOOK_PROMPT":
                    seen_at = time.monotonic()
                    confirm = self._grab(sct, hwnd)
                    confirm_state = self.rec.classify(confirm)[0] if confirm is not None else None
                    if confirm_state == "HOOK_PROMPT" and self._click(hwnd):
                        hook_retry_until = seen_at + self.HOOK_RETRY_WINDOW_S
                        elapsed = round((time.monotonic() - seen_at) * 1000)
                        dev_log(f"[钓鱼] 拉杆请求 input={self._rod_input} 复核及点击={elapsed}ms")
                        self._dbg(frame, "hookfire")
                        self.log(f"上钩 → 拉杆（{self._rod_input}）")
                        pulled = True
                        counted = False
                        phase = "FIGHTING"
                        end_streak = 0
                        disc_key = None
                        rapid_key = None
                        last_progress = self._clock()
                        self._sleep(0.065)
                        continue
                    dev_log(f"[钓鱼] 拉杆未发送 复核={confirm_state} scores={scores}")
                    if confirm_state == "FISHING_READY":
                        phase = "READY"
                    elif confirm_state == "WAITING_FOR_BITE":
                        phase = "WAITING"
                    self._sleep(0.03)
                    continue

                if phase == "READY":
                    if state == "FISHING_READY":
                        if last_cast is None or now - last_cast >= 2.0:
                            recheck_start = time.monotonic()
                            if adjusted_retry:
                                adjusted_retry = False
                                check = frame
                                check_state = state
                            else:
                                if not (self._sync_rod and consec_cast_fail and not game_focused(hwnd)):
                                    self._delay_cast()
                                check = self._grab(sct, hwnd)
                                check_state = self.rec.classify(check)[0] if check is not None else None
                            if self._sync_rod and consec_cast_fail:
                                dev_log(f"[钓鱼] 重试复核={check_state} 耗时={time.monotonic()-recheck_start:.2f}s")
                            if check_state == "WAITING_FOR_BITE":
                                phase = "WAITING"
                                last_progress = self._clock()
                                continue
                            if check_state == "FISHING_READY":
                                if not self._click(hwnd, casting=True):
                                    if self._rod_input == "后台同步" and not self._stopped() and self._foreground():
                                        self._dbg(check, "cast_sync_timeout")
                                        self._require_foreground("后台抛竿消息未确认送达")
                                        last_cast = None
                                        consec_cast_fail = 0
                                        last_progress = self._clock()
                                    self._sleep(0.1)
                                    continue
                                cast_count += 1
                                cast_frames = changed_frames = ready_frames = 0
                                cast_ocr_s = 0.0
                                cast_sample = (cv2.resize(normalize(check), (96, 54))
                                               if self._rod_input != "前台" else None)
                                dev_log(f"[钓鱼] 抛竿请求 input={self._rod_input} attempt={consec_cast_fail + 1}")
                                self.log(f"抛竿(目标 {self.caught + 1}/{target}) · {self._rod_input}")
                                t_now = self._clock()
                                last_cast = t_now
                                cast_at = t_now
                                phase = "CASTING"
                                next_cast_error_check = t_now
                                wait_streak = 0
                                last_progress = t_now
                                continue
                            self._sleep(0.03)
                            continue
                        self._sleep(0.15)
                        continue
                    if state == "WAITING_FOR_BITE":
                        phase = "WAITING"
                        last_progress = now
                        self.log("检测到已抛竿，接管等待咬钩")
                        continue
                    self._sleep(0.1)
                    continue

                if phase == "CASTING":
                    if cast_sample is not None:
                        sample = cv2.resize(frame, (96, 54))
                        cast_frames += 1
                        ready_frames += int(state == "FISHING_READY")
                        changed_frames += int(not np.array_equal(sample, cast_sample))
                        cast_sample = sample
                    if state == "WAITING_FOR_BITE":
                        wait_streak += 1
                        if wait_streak < 2:
                            self._sleep(0.05)
                            continue
                        phase = "WAITING"
                        dev_log(f"[钓鱼] 抛竿后已进入等待 input={self._rod_input}")
                        wait_streak = 0
                        consec_cast_fail = 0
                        cast_adjust = 0
                        self._cast_camera_step = self.INITIAL_CAST_CAMERA_STEP_PX
                        self._last_cast_error = None
                        last_progress = now
                        continue
                    wait_streak = 0
                    timed_out = now - cast_at >= CAST_CONFIRM_S
                    # 大部分帧只有水面。疑似提示立即识别，超时前不依赖亮度预筛。
                    if timed_out or (now >= next_cast_error_check and (
                            self.rec.has_cast_notice(frame) or
                            (state == "UNKNOWN" and now - cast_at > ERR_CHECK_S))):
                        ocr_start = time.monotonic()
                        if self.rec.is_level_cap(frame):
                            self._save_debug(frame, "level_cap")
                            stop_reason = "已达等级上限"
                            break
                        err = self.rec.cast_error(frame)
                        cast_ocr_s += time.monotonic() - ocr_start
                        next_cast_error_check = self._clock() + 0.4
                        if err in ("bait_wrong", "bait_empty"):
                            self._save_debug(frame, err)
                            bait_switches += 1
                            if bait_switches > MAX_BAIT_SWITCHES:
                                stop_reason = "鱼饵自动更换次数达到上限"
                                break
                            self.log(f"检测到{_CAST_REASON[err]}，开始更换允许的鱼饵")
                            if not self._equip_allowed_bait(sct, hwnd, err):
                                stop_reason = "未能更换鱼饵"
                                break
                            phase = "READY"
                            consec_cast_fail = 0
                            last_cast = None
                            last_progress = self._clock()
                            continue
                        if err in ("too_close", "too_far"):
                            cast_adjust += 1
                            if cast_adjust > MAX_ADJUST:
                                self._save_debug(frame, "cast_adjust_fail")
                                stop_reason = f"落杆位置调整 {MAX_ADJUST} 次仍失败（{_CAST_REASON[err]}）"
                                break
                            if not self._adjust_cast_camera(err, cast_adjust):
                                stop_reason = "落杆镜头调整失败"
                                break
                            phase = "READY"
                            last_cast = None
                            adjusted_retry = True
                            consec_cast_fail = 0
                            last_progress = self._clock()
                            continue
                        if err in ("not_water", "shallow", "invalid_position"):
                            self._save_debug(frame, "cast_err")
                            stop_reason = f"落杆失败：{_CAST_REASON[err]}，请调整位置或朝向"
                            break
                    if timed_out:
                        consec_cast_fail += 1
                        trace = (f" changed={changed_frames}/{cast_frames} 抛竿按钮={ready_frames}/{cast_frames}"
                                 if cast_sample is not None else "")
                        dev_log(f"[钓鱼] 抛竿未生效 input={self._rod_input} state={state}{trace} "
                                f"总耗时={self._clock()-cast_at:.2f}s OCR={cast_ocr_s:.2f}s scores={scores}")
                        if self._rod_input == "后台异步" and state == "FISHING_READY":
                            self._dbg(frame, "cast_post_fail")
                            self._sync_rod = True
                            self.log("后台按钮未生效，复核后向游戏画面落点发送一次限时同步点击")
                        elif self._rod_input == "后台同步" and state == "FISHING_READY":
                            self._dbg(frame, "cast_sync_fail")
                            reason = "后台画面未检测到变化" if not changed_frames else "后台画面在更新，但抛竿未生效"
                            self._require_foreground(reason)
                            phase = "READY"
                            last_cast = None
                            consec_cast_fail = 0
                            last_progress = self._clock()
                            continue
                        else:
                            self.log(f"抛竿未进入等待({consec_cast_fail}/{MAX_CAST_FAIL})")
                        if consec_cast_fail >= MAX_CAST_FAIL:
                            self._save_debug(frame, "cast_fail")
                            stop_reason = ("连续多次抛竿无效，游戏可能不接受后台输入，请停用后台控制"
                                           if background_enabled() else "连续多次抛竿无效，请检查鱼饵和朝向")
                            break
                        phase = "READY"
                        continue
                    self._sleep(0.15)
                    continue

                if phase == "WAITING":
                    if state == "FISHING_READY":
                        phase = "READY"
                    self._sleep(0.03)
                    continue

                if phase == "FIGHTING":
                    if self.rec.is_success(frame):
                        if not counted:
                            counted = True
                            self.caught += 1
                            self.on_count(self.caught)
                            self.log(f"✓ 钓到! 已钓 {self.caught}/{target}")
                        pulled = False
                        phase = "SETTLEMENT"
                        settle_streak = 0
                        settle_clicks_left = self.SETTLEMENT_MAX_CLICKS if state == "UNKNOWN" else 0
                        disc_key = None
                        rapid_key = None
                        last_progress = now
                        self._sleep(self.SETTLEMENT_CLICK_GAP_S)
                        continue
                    if state in ("FISHING_READY", "WAITING_FOR_BITE"):
                        end_streak += 1
                        if end_streak >= 2:
                            if not counted:
                                self.log("✗ 脱钩/结束,重抛")
                            pulled = False
                            counted = False
                            phase = "READY" if state == "FISHING_READY" else "WAITING"
                            end_streak = 0
                            disc_key = None
                            rapid_key = None
                            last_progress = now
                        self._sleep(0.03)
                        continue
                    if now - last_progress > FIGHT_TIMEOUT_S:
                        self.log("✗ 脱钩(超时),重抛")
                        pulled = False
                        counted = False
                        phase = "READY"
                        disc_key = None
                        rapid_key = None
                        self._sleep(0.03)
                        continue
                    self._sleep(self.QTE_POLL_S if state == "UNKNOWN" else 0.03)
                    continue

                if phase == "SETTLEMENT":
                    # Recheck each fresh frame; OCR alone must never trigger a click.
                    if settle_clicks_left:
                        if (state == "UNKNOWN" and now - last_progress <= self.SETTLEMENT_WINDOW_S
                                and self.rec.is_success(frame, allow_ocr=False)
                                and self._click(hwnd, (0.5, 0.5))):
                            settle_clicks_left -= 1
                            self._sleep(self.SETTLEMENT_CLICK_GAP_S)
                            continue
                        settle_clicks_left = 0
                        if count > 0 and self.caught >= count:
                            break
                    if state in ("FISHING_READY", "WAITING_FOR_BITE"):
                        settle_streak += 1
                        if settle_streak >= 2:
                            phase = "READY" if state == "FISHING_READY" else "WAITING"
                            last_cast = None
                            settle_streak = 0
                            pulled = False
                            counted = False
                            last_progress = now
                            continue
                    else:
                        settle_streak = 0
                    self._sleep(0.15)
                    continue

                self._sleep(0.1)
          finally:
            self._release_all()
        dt = self._clock() - t_start
        mins = dt / 60.0
        rate = (self.caught / mins) if mins > 0 else 0.0
        if stop_reason:
            dev_log(f"钓鱼停止: {stop_reason} phase={phase} caught={self.caught}/{target}")
        result = f"{stop_reason} · " if stop_reason else ""
        self.log(f"{result}钓鱼结束,共钓到 {self.caught} 条 · 抛竿 {cast_count} 次 · "
                 f"用时 {int(dt // 60)}分{int(dt % 60)}秒 · 约 {rate:.1f} 条/分")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    FishingBot().run(n)
