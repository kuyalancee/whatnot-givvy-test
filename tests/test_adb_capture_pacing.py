"""Tests for ADB screencap serialization and capture-interval pacing."""

from __future__ import annotations

import threading
import time

import numpy as np

from main import AsyncFrameGrabber
from src.adb_client import AdbClient


def test_adb_client_screencap_is_serialized(monkeypatch) -> None:
    adb = AdbClient("dummy_adb.exe", "127.0.0.1:5555")
    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_raw() -> np.ndarray:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return np.zeros((16, 16, 3), dtype=np.uint8)

    monkeypatch.setattr(adb, "_try_raw_screencap", fake_raw)

    threads = [threading.Thread(target=adb.screencap) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_active == 1


def test_async_frame_grabber_paces_captures() -> None:
    calls = 0

    class CountingAdb:
        def screencap(self) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.zeros((16, 16, 3), dtype=np.uint8)

    grabber = AsyncFrameGrabber(adb_client=CountingAdb(), min_interval_sec=0.08)  # type: ignore[arg-type]
    grabber.start()
    time.sleep(0.22)
    grabber.stop()

    # With 0.08s pacing over 0.22s, captures should be throttled (<= 5), not spinning unbounded
    assert 1 <= calls <= 5


def test_adb_client_touchscreen_swipe_flag(monkeypatch) -> None:
    recorded = []

    def fake_run(self, *args, binary=False):
        recorded.append(args)

        class Res:
            returncode = 0
            stderr = ""

        return Res()

    monkeypatch.setattr(AdbClient, "_run", fake_run)

    adb_default = AdbClient("dummy.exe", "127.0.0.1:5555")
    adb_default._screen_size = type("Size", (), {"width": 900, "height": 1600})()
    adb_default.swipe(450, 1150, 450, 380, 340)
    assert recorded[-1][:3] == ("shell", "input", "swipe")

    adb_pie64 = AdbClient("dummy.exe", "127.0.0.1:5555", swipe_touchscreen=True)
    adb_pie64._screen_size = type("Size", (), {"width": 900, "height": 1600})()
    adb_pie64.swipe(500, 680, 580, 220, 600)
    assert recorded[-1] == ("shell", "input", "touchscreen", "swipe", "500", "680", "580", "220", "600")
