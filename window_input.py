"""定向投递游戏客户区消息，不激活窗口或操作系统光标。"""
from __future__ import annotations

import ctypes
import threading

import win32api
import win32con as wc
import win32gui
import win32process


_BUTTONS = {
    1: (wc.WM_LBUTTONDOWN, wc.WM_LBUTTONUP, wc.MK_LBUTTON),
    2: (wc.WM_RBUTTONDOWN, wc.WM_RBUTTONUP, wc.MK_RBUTTON),
    3: (wc.WM_MBUTTONDOWN, wc.WM_MBUTTONUP, wc.MK_MBUTTON),
}
_lock = threading.RLock()
_held = set()
_relative_position = None


_send_timeout = ctypes.windll.user32.SendMessageTimeoutW
_send_timeout.restype = ctypes.c_ssize_t
_send_timeout.argtypes = [
    ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t,
    ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_size_t),
]


def send_message_bounded(hwnd, msg, wparam, lparam, timeout_ms=250) -> bool:
    '仅确认窗口过程已返回，不代表游戏动作已生效。'
    result = ctypes.c_size_t()
    return bool(_send_timeout(hwnd, msg, wparam, lparam, 0x0002, timeout_ms, ctypes.byref(result)))


def _pack(x, y):
    return (int(x) & 0xffff) | ((int(y) & 0xffff) << 16)


def _client_point(hwnd, screen_point):
    _, _, w, h = win32gui.GetClientRect(hwnd)
    if w <= 0 or h <= 0:
        raise ValueError("游戏客户区尺寸无效")
    if screen_point is None:
        return w // 2, h // 2
    x, y = win32gui.ScreenToClient(hwnd, screen_point)
    return max(0, min(w - 1, x)), max(0, min(h - 1, y))


def _valid(hwnd):
    from winenv import game_available
    return bool(hwnd and game_available(hwnd))


def _post(hwnd, message, wp, lp):
    global _relative_position
    try:
        win32gui.PostMessage(hwnd, message, wp, lp)
        if message == wc.WM_MOUSEMOVE:
            _relative_position = (hwnd, lp & 0xffff, (lp >> 16) & 0xffff)
    except win32gui.error as exc:
        raise RuntimeError(f"后台消息投递失败，请检查游戏和脚本权限: {exc}") from exc


def press(hwnd, key, screen_point=None, *, sync_mouse=False):
    """返回绑定到原窗口、可重复调用的抬键函数；无效目标不投递。"""
    with _lock:
        if not _valid(hwnd):
            return None
        owner = win32process.GetWindowThreadProcessId(hwnd)
        kind, code = key
        if kind == 'mouse':
            down, up, flags = _BUTTONS[code]
            lp = _pack(*_client_point(hwnd, screen_point))
            if sync_mouse:
                if not send_message_bounded(hwnd, wc.WM_MOUSEMOVE, 0, lp, 40):
                    return None
                if not _valid(hwnd) or win32process.GetWindowThreadProcessId(hwnd) != owner:
                    return None
                if not send_message_bounded(hwnd, down, flags, lp, 40):
                    # 超时后按下可能已到达，不重复按下，只补发释放。
                    if win32gui.IsWindow(hwnd) and win32process.GetWindowThreadProcessId(hwnd) == owner:
                        _post(hwnd, up, 0, lp)
                    return None
            else:
                _post(hwnd, wc.WM_MOUSEMOVE, 0, lp)
                _post(hwnd, down, flags, lp)
            up_wp, up_lp = 0, lp
        else:
            if kind == 'scan':
                scan, vk = code, win32api.MapVirtualKey(code, 1)
            else:
                vk, scan = code, win32api.MapVirtualKey(code, 0)
            if not vk:
                return None
            lp = 1 | ((scan & 0xff) << 16)
            _post(hwnd, wc.WM_KEYDOWN, vk, lp)
            up, up_wp, up_lp = wc.WM_KEYUP, vk, lp | 0xc0000000

        def release(final_point=None):
            with _lock:
                if release not in _held:
                    return
                _held.remove(release)
                # 最小化和暂停不能阻止抬键，但句柄被复用时不能发给新进程。
                if not win32gui.IsWindow(hwnd) or win32process.GetWindowThreadProcessId(hwnd) != owner:
                    return
                end = up_lp if final_point is None else _pack(*_client_point(hwnd, final_point))
                if not sync_mouse or not send_message_bounded(hwnd, up, up_wp, end, 40):
                    _post(hwnd, up, up_wp, end)

        _held.add(release)
        return release


def release_all(log):
    global _relative_position
    with _lock:
        _relative_position = None
        for release in tuple(_held):
            try:
                release()
            except Exception as exc:
                log(f"后台抬键失败: {exc}")


def move(hwnd, screen_point, flags=0):
    if not _valid(hwnd):
        return False
    _post(hwnd, wc.WM_MOUSEMOVE, flags, _pack(*_client_point(hwnd, screen_point)))
    return True


def move_relative(hwnd, dx, dy):
    # WM_MOUSEMOVE 是客户区绝对坐标；分段转向需累计虚拟光标位置。
    with _lock:
        if not _valid(hwnd):
            return False
        _, _, w, h = win32gui.GetClientRect(hwnd)
        if w <= 0 or h <= 0:
            return False
        if _relative_position is None or _relative_position[0] != hwnd:
            x, y = w // 2, h // 2
            _post(hwnd, wc.WM_MOUSEMOVE, 0, _pack(x, y))
        else:
            _, x, y = _relative_position
        x, y = max(0, min(w - 1, x + dx)), max(0, min(h - 1, y + dy))
        _post(hwnd, wc.WM_MOUSEMOVE, 0, _pack(x, y))
        return True


def scroll(hwnd, notches, screen_point=None):
    if not _valid(hwnd):
        return False
    point = _client_point(hwnd, screen_point)
    _post(hwnd, wc.WM_MOUSEMOVE, 0, _pack(*point))
    # WM_MOUSEWHEEL 与其他鼠标消息不同，使用屏幕坐标。
    _post(hwnd, wc.WM_MOUSEWHEEL, _pack(0, notches * 120),
          _pack(*win32gui.ClientToScreen(hwnd, point)))
    return True
