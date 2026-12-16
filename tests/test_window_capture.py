"""Offline checks for the optional BlueStacks capture path."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import bluestacks_window as windows
from src.adb_client import ScreenSize


def test_window_capture_selects_only_android_surface(monkeypatch) -> None:
    gui = pytest.importorskip("win32gui")
    monkeypatch.setattr(gui, "IsIconic", lambda _: False)
    monkeypatch.setattr(gui, "IsWindowVisible", lambda _: True)
    monkeypatch.setattr(gui, "GetClassName", lambda hwnd: "BlueStacksApp" if hwnd == 3 else "Qt")
    monkeypatch.setattr(gui, "GetClientRect", lambda _: (0, 0, 9, 16))
    monkeypatch.setattr(gui, "EnumChildWindows", lambda h, cb, arg: [cb(c, arg) for c in (2, 3)])
    surface = np.zeros((16, 9, 4), dtype=np.uint8)
    surface[:8] = (11, 22, 180, 255)
    capture = Mock(return_value=surface)
    monkeypatch.setattr(windows, "_print_client", capture)
    frame = windows.capture_bluestacks(1, ScreenSize(18, 32))
    capture.assert_called_once_with(3, 9, 16)
    assert frame.shape == (32, 18, 3)
    assert frame[0, 0].tolist() == [11, 22, 180]
    assert frame[-1, -1].tolist() == [0, 0, 0]

    monkeypatch.setattr(gui, "IsIconic", lambda _: True)
    with pytest.raises(windows.WindowCaptureError):
        windows.capture_bluestacks(1, ScreenSize(18, 32))
    assert capture.call_count == 1


@pytest.mark.parametrize("color", [0, 128, 255])
def test_blank_window_frames_are_rejected(color) -> None:
    size = ScreenSize(540, 960)
    empty = np.full((960, 540, 4), color, dtype=np.uint8)
    empty[:, :, 3] = 255
    with pytest.raises(windows.WindowCaptureError):
        windows.android_frame(empty, size)


def test_wrong_aspect_window_frames_are_rejected() -> None:
    size = ScreenSize(540, 960)
    landscape = np.zeros((540, 960, 4), dtype=np.uint8)
    landscape[:200] = 255
    with pytest.raises(windows.WindowCaptureError):
        windows.android_frame(landscape, size)


@pytest.mark.parametrize("names", [["BlueStacks"], ["Farm 2"], ["Farm", "Farm"]])
def test_capture_never_uses_an_ambiguous_or_partial_title(monkeypatch, names) -> None:
    if not hasattr(windows.ctypes, "WINFUNCTYPE"):
        pytest.skip("Win32 window enumeration")
    user32 = Mock()
    user32.EnumWindows.side_effect = lambda callback, arg: [callback(i + 1, arg) for i in range(len(names))]
    user32.IsWindowVisible.return_value = True
    user32.GetWindowTextLengthW.side_effect = lambda hwnd: len(names[hwnd - 1])
    user32.GetWindowTextW.side_effect = lambda hwnd, buf, n: setattr(buf, "value", names[hwnd - 1])
    monkeypatch.setattr(windows.ctypes, "windll", SimpleNamespace(user32=user32))
    assert windows.find_bluestacks_window("Farm", exact=True) is None
    user32.EnumWindows.assert_called_once()


def test_print_failure_releases_all_gdi_resources(monkeypatch) -> None:
    gui = pytest.importorskip("win32gui")
    handles = Mock()
    handles.GetDC.return_value = 10
    handles.CreateCompatibleDC.return_value = 11
    handles.CreateCompatibleBitmap.return_value = 12
    handles.SelectObject.return_value = 13
    for name in (
        "GetDC", "ReleaseDC", "CreateCompatibleDC", "DeleteDC",
        "CreateCompatibleBitmap", "DeleteObject", "SelectObject",
    ):
        monkeypatch.setattr(gui, name, getattr(handles, name))
    user32 = SimpleNamespace(PrintWindow=lambda *_: 0)
    monkeypatch.setattr(windows.ctypes, "windll", SimpleNamespace(user32=user32))
    with pytest.raises(windows.WindowCaptureError):
        windows._print_client(1, 9, 16)
    handles.SelectObject.assert_called_with(11, 13)
    handles.DeleteObject.assert_called_once_with(12)
    handles.DeleteDC.assert_called_once_with(11)
    handles.ReleaseDC.assert_called_once_with(1, 10)
