"""Win32 helper to locate the BlueStacks window without touching desktop input."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class BlueStacksWindowInfo:
    hwnd: int
    title: str
    window_left: int
    window_top: int
    window_width: int
    window_height: int
    client_left: int
    client_top: int
    client_width: int
    client_height: int
    is_minimized: bool


def _enable_dpi_awareness() -> None:
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def find_bluestacks_window(title_query: str = "WHATNOT GIVVY FARM") -> Optional[BlueStacksWindowInfo]:
    """Locate the BlueStacks window by title substring (DPI-aware)."""
    _enable_dpi_awareness()
    user32 = ctypes.windll.user32

    matches: List[tuple[int, str]] = []
    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if title_query.lower() in title.lower():
            matches.append((hwnd, title))
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    if not matches and title_query.lower() != "bluestacks":
        # Fallback if user renamed instance back to BlueStacks App Player
        return find_bluestacks_window("BlueStacks")
    if not matches:
        return None

    hwnd, title = matches[0]
    w_rect = wintypes.RECT()
    c_rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(w_rect))
    user32.GetClientRect(hwnd, ctypes.byref(c_rect))

    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    minimized = bool(user32.IsIconic(hwnd))

    return BlueStacksWindowInfo(
        hwnd=hwnd,
        title=title,
        window_left=w_rect.left,
        window_top=w_rect.top,
        window_width=w_rect.right - w_rect.left,
        window_height=w_rect.bottom - w_rect.top,
        client_left=pt.x,
        client_top=pt.y,
        client_width=c_rect.right - c_rect.left,
        client_height=c_rect.bottom - c_rect.top,
        is_minimized=minimized,
    )
