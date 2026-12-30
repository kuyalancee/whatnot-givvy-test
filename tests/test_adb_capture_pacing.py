"""Tests for ADB screencap serialization and capture-interval pacing."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from main import AsyncFrameGrabber, capture_interval_for, is_out_of_memory, recover_if_external_app
from src.adb_client import AdbClient, AdbError, ScreenSize
from src.state_machine import BotState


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


def test_window_source_replaces_all_adb_captures(monkeypatch) -> None:
    size = ScreenSize(540, 960)
    results = iter([np.zeros((size.height, size.width, 3), dtype=np.uint8), None])

    def capture(viewport):
        assert viewport == size
        frame = next(results)
        if frame is None:
            raise RuntimeError("window unavailable")
        return frame

    adb = AdbClient("dummy.exe", frame_source=capture)
    adb._screen_size = size
    monkeypatch.setattr(adb, "_try_raw_screencap", lambda: pytest.fail("unexpected raw ADB capture"))
    monkeypatch.setattr(adb, "_png_screencap", lambda: pytest.fail("unexpected PNG capture"))
    assert adb.screencap().shape == (960, 540, 3)
    with pytest.raises(RuntimeError, match="window unavailable"):
        adb.screencap()


def test_capture_failure_after_good_frame_propagates_without_retry(monkeypatch) -> None:
    adb = AdbClient("dummy.exe")
    calls = 0

    def capture():
        nonlocal calls
        calls += 1
        if calls > 1:
            raise MemoryError("capture allocation failed")
        return np.zeros((16, 16, 3), dtype=np.uint8)

    monkeypatch.setattr(adb, "screencap", capture)
    grabber = AsyncFrameGrabber(adb_client=adb, min_interval_sec=0)
    grabber.start()
    try:
        _, seq = grabber.get_frame(0, 0)
        with pytest.raises(MemoryError, match="capture allocation failed"):
            grabber.get_frame(seq, 0, timeout_sec=0.2)
        assert calls == 2
    finally:
        grabber.stop()


@pytest.mark.parametrize("last_seq,min_started_at", [(1, 0.0), (0, float("inf"))])
def test_capture_timeout_never_returns_an_old_frame(last_seq, min_started_at) -> None:
    grabber = AsyncFrameGrabber(adb_client=CountingAdb(), min_interval_sec=10)
    grabber.start()
    try:
        _, seq = grabber.get_frame(0, 0)
        assert seq == 1
        with pytest.raises(AdbError, match="Timed out"):
            grabber.get_frame(last_seq, min_started_at, timeout_sec=0.01)
    finally:
        grabber.stop()


class CountingAdb:
    """Fake ADB client recording capture start/end times."""

    def __init__(self, capture_sec: float = 0.0) -> None:
        self.capture_sec = capture_sec
        self.spans: list[tuple[float, float]] = []

    def screencap(self) -> np.ndarray:
        start = time.monotonic()
        if self.capture_sec:
            time.sleep(self.capture_sec)
        self.spans.append((start, time.monotonic()))
        return np.zeros((16, 16, 3), dtype=np.uint8)


def _consume(grabber: AsyncFrameGrabber, duration_sec: float) -> int:
    seq, consumed = 0, 0
    end = time.monotonic() + duration_sec
    while time.monotonic() < end:
        _, seq = grabber.get_frame(last_seq=seq, min_started_at=0.0)
        consumed += 1
    return consumed


def test_async_frame_grabber_paces_captures() -> None:
    adb = CountingAdb()
    grabber = AsyncFrameGrabber(adb_client=adb, min_interval_sec=0.08)  # type: ignore[arg-type]
    grabber.start()
    _consume(grabber, 0.22)
    grabber.stop()

    # With 0.08s pacing over 0.22s, captures should be throttled (<= 5), not spinning unbounded
    assert 1 <= len(adb.spans) <= 5


def test_async_frame_grabber_captures_only_on_demand() -> None:
    """Avoid unnecessary BlueStacks captures while the main loop is busy with OCR."""
    adb = CountingAdb()
    grabber = AsyncFrameGrabber(adb_client=adb, min_interval_sec=0.0)  # type: ignore[arg-type]
    grabber.start()
    time.sleep(0.2)  # Consumer busy: nothing requested
    assert len(adb.spans) == 0

    seq = 0
    for _ in range(3):
        _, seq = grabber.get_frame(last_seq=seq, min_started_at=0.0)
        time.sleep(0.05)  # Simulated processing; no captures should pile up meanwhile
    grabber.stop()
    assert len(adb.spans) == 3


def test_async_frame_grabber_no_speculative_capture_after_slow_capture() -> None:
    """Requests re-armed while a slow capture is in flight must be satisfied by that capture."""
    adb = CountingAdb(capture_sec=0.12)
    grabber = AsyncFrameGrabber(adb_client=adb, min_interval_sec=0.0)  # type: ignore[arg-type]
    grabber.start()
    seq = 0
    for _ in range(3):
        _, seq = grabber.get_frame(last_seq=seq, min_started_at=0.0)
        time.sleep(0.2)  # Slow OCR step; no capture should run meanwhile
    grabber.stop()
    assert len(adb.spans) == 3


def test_async_frame_grabber_leaves_idle_gap_between_captures() -> None:
    """Pacing is measured from the end of the previous capture, so a slow capture
    cannot eat the interval and run captures back-to-back."""
    adb = CountingAdb(capture_sec=0.06)
    grabber = AsyncFrameGrabber(adb_client=adb, min_interval_sec=0.05)  # type: ignore[arg-type]
    grabber.start()
    _consume(grabber, 0.4)
    grabber.stop()

    gaps = [nxt[0] - prev[1] for prev, nxt in zip(adb.spans, adb.spans[1:])]
    assert gaps and min(gaps) >= 0.045, gaps


def test_async_frame_grabber_interval_can_change_at_runtime() -> None:
    adb = CountingAdb()
    grabber = AsyncFrameGrabber(adb_client=adb, min_interval_sec=0.0)  # type: ignore[arg-type]
    grabber.start()
    grabber.set_min_interval(0.1)
    _consume(grabber, 0.35)
    grabber.stop()
    gaps = [nxt[0] - prev[1] for prev, nxt in zip(adb.spans, adb.spans[1:])]
    assert gaps and min(gaps) >= 0.095, gaps


@pytest.mark.parametrize(
    "state,paused,expected",
    [
        (BotState.SCANNING, False, 0.25),
        (BotState.ENTERING, False, 0.25),
        (BotState.VERIFYING_OUTCOME, False, 0.25),
        (BotState.ENTERED_WAITING, False, 1.0),
        (BotState.RELAUNCHING, False, 1.0),
        (BotState.SCANNING, True, 1.0),
    ],
)
def test_capture_interval_slows_when_nothing_is_time_critical(state: BotState, paused: bool, expected: float) -> None:
    behavior = {"poll_interval_sec": 0.25, "idle_poll_interval_sec": 1.0}
    assert capture_interval_for(state, paused, behavior) == expected


def test_out_of_memory_is_detected_through_exception_chain() -> None:
    """cv2 surfaces numpy OOM as SystemError chained from MemoryError (seen in live crash logs)."""
    try:
        try:
            raise MemoryError("Unable to allocate 1.07 MiB")
        except MemoryError as inner:
            raise SystemError("<built-in function merge> returned a result with an exception set") from inner
    except SystemError as exc:
        assert is_out_of_memory(exc)
    assert is_out_of_memory(RuntimeError("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : bad allocation"))
    assert is_out_of_memory(
        RuntimeError(
            "[ONNXRuntimeError] : 1 : FAIL : Load model from ch_PP-OCRv3_rec_infer.onnx failed:bad allocation"
        )
    )
    assert is_out_of_memory(RuntimeError("Unable to allocate 4.22 MiB for an array with shape (384, 960, 3)"))
    assert not is_out_of_memory(RuntimeError("ONNXRuntime inference failed."))
    assert not is_out_of_memory(RuntimeError("ONNXRuntime inferece failed."))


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


def test_adb_client_get_foreground_package_parses_dumpsys(monkeypatch) -> None:
    adb = AdbClient("dummy.exe", "127.0.0.1:5555")
    samples = [
        b"  mCurrentFocus=Window{1619efc u0 com.whatnot_mobile/com.whatnot.MainActivity}\n",
        b"  mCurrentFocus=null\n  mFocusedApp=ActivityRecord{abc u0 com.google.android.gms/.auth.uiflows.minutemaid.MinuteMaidActivity t665}\n",
        b"  mCurrentFocus=Window{2ad610c u0 com.android.chrome/org.chromium.chrome.browser.firstrun.FirstRunActivity}\n",
    ]
    idx = 0

    def fake_socket(_service: str, timeout: float = 5.0):
        nonlocal idx
        out = samples[idx]
        idx += 1
        return out

    monkeypatch.setattr(adb, "_exec_adb_socket", fake_socket)
    assert adb.get_foreground_package() == "com.whatnot_mobile"
    assert adb.get_foreground_package() == "com.google.android.gms"
    assert adb.get_foreground_package() == "com.android.chrome"


def test_recover_if_external_app_only_backs_out_of_non_whatnot() -> None:
    class FakeAdb:
        def __init__(self, pkg: str | None) -> None:
            self.pkg = pkg
            self.backs = 0

        def get_foreground_package(self) -> str | None:
            return self.pkg

        def back(self) -> None:
            self.backs += 1

    # Never call back() inside Whatnot or when unknown
    for safe_pkg in ("com.whatnot_mobile", None):
        adb_ok = FakeAdb(safe_pkg)
        assert recover_if_external_app(adb_ok, sleeper=lambda _: None) is None  # type: ignore[arg-type]
        assert adb_ok.backs == 0

    # Back out of Chrome / Google Sign-In / Play Store redirects
    for ext_pkg in ("com.android.chrome", "com.google.android.gms", "com.android.vending"):
        adb_ext = FakeAdb(ext_pkg)
        assert recover_if_external_app(adb_ext, sleeper=lambda _: None) == ext_pkg  # type: ignore[arg-type]
        assert adb_ext.backs == 1
