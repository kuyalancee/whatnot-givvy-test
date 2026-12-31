"""Locate BlueStacks and optionally capture its Android surface without desktop input."""

from __future__ import annotations

import ctypes
import struct
from contextlib import ExitStack
from ctypes import wintypes
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from src.adb_client import ScreenSize


class WindowCaptureError(RuntimeError):
    """The configured BlueStacks window cannot supply a usable frame."""


class BlankWindowFrameError(WindowCaptureError):
    """The display was captured but has no visible content yet."""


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


def find_bluestacks_window(
    title_query: str = "WHATNOT GIVVY FARM", *, exact: bool = False
) -> Optional[BlueStacksWindowInfo]:
    """Require a unique exact title for capture. Allow partial matches for preview placement."""
    _enable_dpi_awareness()
    user32 = ctypes.windll.user32
    query = title_query.casefold()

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
        if title.casefold() == query or (not exact and query in title.casefold()):
            matches.append((hwnd, title))
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    if exact and len(matches) != 1:
        return None
    if not matches and query != "bluestacks":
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


def _print_client(hwnd: int, width: int, height: int) -> np.ndarray:
    """Copy just this client to a top-down, 32-bit Windows bitmap."""
    import win32gui

    with ExitStack() as resources:
        dc = win32gui.GetDC(hwnd)
        resources.callback(win32gui.ReleaseDC, hwnd, dc)
        memory_dc = win32gui.CreateCompatibleDC(dc)
        resources.callback(win32gui.DeleteDC, memory_dc)
        bitmap = win32gui.CreateCompatibleBitmap(dc, width, height)
        resources.callback(win32gui.DeleteObject, bitmap)
        previous = win32gui.SelectObject(memory_dc, bitmap)
        try:
            # PW_CLIENTONLY | PW_RENDERFULLCONTENT (include the accelerated video surface).
            if not ctypes.windll.user32.PrintWindow(wintypes.HWND(hwnd), wintypes.HDC(int(memory_dc)), 3):
                raise WindowCaptureError("PrintWindow failed for the BlueStacks display.")
        finally:
            # GetDIBits requires the bitmap to be deselected even on the success path.
            win32gui.SelectObject(memory_dc, previous)

        header = ctypes.create_string_buffer(40)  # BITMAPINFOHEADER, negative height for top-down
        struct.pack_into("<IiiHH", header, 0, 40, width, -height, 1, 32)
        pixels = np.empty((height, width, 4), dtype=np.uint8)
        rows = ctypes.windll.gdi32.GetDIBits(
            ctypes.c_void_p(int(dc)), ctypes.c_void_p(int(bitmap)), 0, height,
            ctypes.c_void_p(pixels.ctypes.data), header, 0,
        )
        if rows != height:
            raise WindowCaptureError("Incomplete BlueStacks window capture.")
        return pixels


def android_frame(surface: np.ndarray, size: ScreenSize) -> np.ndarray:
    """Map the rendered video to the Android coordinate space used for ADB touches."""
    height, width = surface.shape[:2]
    if abs(width * size.height / (height * size.width) - 1.0) > 0.02:
        raise WindowCaptureError("BlueStacks display aspect ratio differs from the ADB device.")
    frame = cv2.cvtColor(surface, cv2.COLOR_BGRA2BGR)
    darkest, lightest, _, _ = cv2.minMaxLoc(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if darkest == lightest:
        raise BlankWindowFrameError("BlueStacks returned a blank frame. Check the renderer or use --capture adb.")
    if (width, height) != (size.width, size.height):
        frame = cv2.resize(frame, (size.width, size.height), interpolation=cv2.INTER_LINEAR)
    return frame


def capture_bluestacks(hwnd: int, size: ScreenSize) -> np.ndarray:
    """Read the Android child only. Never substitute the desktop or an ADB screenshot."""
    import win32gui

    children = []

    def collect(child, _):
        if win32gui.IsWindowVisible(child) and win32gui.GetClassName(child) == "BlueStacksApp":
            children.append(child)
        return True

    try:
        if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            raise WindowCaptureError("BlueStacks is hidden or minimized. Restore the window and relaunch.")
        win32gui.EnumChildWindows(hwnd, collect, None)
        if len(children) != 1:
            raise WindowCaptureError("Expected one BlueStacks Android display. Check the window title or use --capture adb.")
        child = children[0]
        _, _, width, height = win32gui.GetClientRect(child)
        if width <= 0 or height <= 0:
            raise WindowCaptureError("BlueStacks display has no visible area.")
        return android_frame(_print_client(child, width, height), size)
    except win32gui.error as exc:
        raise WindowCaptureError(f"Cannot capture BlueStacks display: {exc}") from exc
