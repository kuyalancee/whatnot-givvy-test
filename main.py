"""CLI entrypoint for the Whatnot BlueStacks giveaway automation."""

from __future__ import annotations

import argparse
import copy
import logging
import threading
import time
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from src.adb_client import AdbClient, AdbError
from src.bluestacks_window import (
    BlankWindowFrameError,
    WindowCaptureError,
    capture_bluestacks,
    find_bluestacks_window,
)
from src.debug_overlay import DebugOverlay
from src.state_machine import RELAUNCH_TIMEOUT_SEC, BotState, GiveawayStateMachine, RunMode
from src.vision import OcrFatalError, VisionDetector, is_out_of_memory

try:
    import msvcrt
except ImportError:  # pragma: no cover - Windows only
    msvcrt = None  # type: ignore


class AsyncFrameGrabber:
    """Captures frames on demand on a background thread with serialization and pacing.

    Avoid speculative screencaps while OCR is busy. Repeated ADB screenshots can increase
    BlueStacks memory usage. The idle gap starts at the end of the previous capture.
    """

    def __init__(
        self,
        adb_path: str = "",
        serial: str = "127.0.0.1:5555",
        adb_client: Optional[AdbClient] = None,
        min_interval_sec: float = 0.25,
    ) -> None:
        self._adb = adb_client if adb_client is not None else AdbClient(adb_path, serial)
        self._min_interval_sec = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._request_event = threading.Event()
        self._stop_event = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_started_at: float = 0.0
        self._last_capture_end: float = 0.0
        self._seq: int = 0
        self._last_error: Optional[Exception] = None
        self._thread = threading.Thread(target=self._run, name="AdbFrameGrabber", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._request_event.set()
        self._new_frame_event.set()
        self._thread.join(timeout=2.0)

    def set_min_interval(self, min_interval_sec: float) -> None:
        self._min_interval_sec = max(0.0, float(min_interval_sec))

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._request_event.wait()
            if self._stop_event.is_set():
                break

            remaining = self._min_interval_sec - (time.monotonic() - self._last_capture_end)
            if remaining > 0.0 and self._stop_event.wait(remaining):
                break

            started_at = time.monotonic()
            try:
                frame = self._adb.screencap()
            except Exception as exc:
                self._last_capture_end = time.monotonic()
                with self._lock:
                    self._last_error = exc
                    self._request_event.clear()
                    self._new_frame_event.set()
                continue
            self._last_capture_end = time.monotonic()

            with self._lock:
                self._latest_frame = frame
                self._latest_started_at = started_at
                self._seq += 1
                self._last_error = None
                self._request_event.clear()
                self._new_frame_event.set()

    def get_frame(self, last_seq: int, min_started_at: float, timeout_sec: float = 2.0) -> tuple[np.ndarray, int]:
        """Wait for a frame strictly newer than `last_seq` and captured after `min_started_at`."""
        deadline = time.monotonic() + timeout_sec
        while not self._stop_event.is_set():
            with self._lock:
                if self._last_error is not None:
                    err, self._last_error = self._last_error, None
                    raise err
                if (
                    self._latest_frame is not None
                    and self._seq > last_seq
                    and self._latest_started_at >= min_started_at
                ):
                    return self._latest_frame, self._seq
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AdbError("Timed out waiting for a fresh frame.")
                self._new_frame_event.clear()
                self._request_event.set()
            self._new_frame_event.wait(remaining)
        raise AdbError("Frame grabber stopped.")


def capture_interval_for(state: BotState, paused: bool, behavior: dict) -> float:
    """Capture pacing: fast while hunting/entering giveaways, slow while nothing is time-critical."""
    fast = float(behavior.get("poll_interval_sec", 0.25))
    if paused or state in (BotState.ENTERED_WAITING, BotState.RELAUNCHING):
        return max(fast, float(behavior.get("idle_poll_interval_sec", 1.0)))
    return fast


EXTERNAL_REDIRECT_PACKAGES = frozenset(
    {
        "com.android.chrome",
        "com.google.android.gms",
        "com.android.vending",
        "com.bluestacks.gamecenter",
        "com.android.browser",
    }
)


def recover_if_external_app(
    adb: AdbClient,
    *,
    dry_run: bool = False,
    sleeper=time.sleep,
) -> Optional[str]:
    """Back out if Whatnot redirected into an external browser, Google Sign-In, or Play Store."""
    pkg = adb.get_foreground_package()
    if pkg not in EXTERNAL_REDIRECT_PACKAGES:
        return None
    if not dry_run:
        adb.back()
        sleeper(0.6)
    return pkg


def _poll_console_hotkey() -> Optional[str]:
    if msvcrt is None or not msvcrt.kbhit():
        return None
    ch = msvcrt.getwch().lower()
    if ch == "m":
        return "toggle"
    if ch == "p":
        return "pause"
    if ch == "q":
        return "quit"
    return None


def apply_pie64_profile(config: dict) -> dict:
    """Return a config copy tuned for BlueStacks Pie 64 touchscreen swipes (500,680 -> 580,220 @ ~600ms)."""
    updated = copy.deepcopy(config)
    hum = updated.setdefault("humanize", {})
    hum["swipe_touchscreen"] = True
    hum["swipe_start_x"] = 500.0 / 900.0
    hum["swipe_start_y"] = 680.0 / 1600.0
    hum["swipe_end_x"] = 580.0 / 900.0
    hum["swipe_end_y"] = 220.0 / 1600.0
    # Exact inverse for upward swipes
    hum["swipe_up_start_x"] = 580.0 / 900.0
    hum["swipe_up_start_y"] = 220.0 / 1600.0
    hum["swipe_up_end_x"] = 500.0 / 900.0
    hum["swipe_up_end_y"] = 680.0 / 1600.0
    hum["swipe_jitter_px"] = 8
    hum["swipe_duration_min_ms"] = 560
    hum["swipe_duration_max_ms"] = 640
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description="Whatnot BlueStacks Giveaway Automation (ADB + OpenCV)")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--mode", choices=["stay", "hop"], default=None, help="Initial mode (default from config.yaml)")
    parser.add_argument(
        "--giftcard", action="store_true",
        help="Only enter giveaways labeled '$X Whatnot Gift Card'. Hop past others even in stay mode. "
             "Wait on any existing checkmark.",
    )
    parser.add_argument("--debug", action="store_true", help="Show live OpenCV debug overlay window")
    parser.add_argument(
        "--capture", choices=["adb", "window"], default="adb",
        help="Capture via ADB (default) or the BlueStacks window to avoid repeated ADB screenshots",
    )
    parser.add_argument("--dry-run", action="store_true", help="Detect and log without sending taps or swipes")
    parser.add_argument(
        "--pie64",
        action="store_true",
        help="Use Pie 64 touchscreen swipe preset (500,680 -> 580,220 @ ~600ms and inverse up)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"Config file not found: {cfg_path}. Copy config.yaml.example to config.yaml first.")
        return 1
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.pie64:
        config = apply_pie64_profile(config)

    log_cfg = config.get("logging", {})
    logging.basicConfig(
        level=getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("main")

    bs_cfg = config["bluestacks"]
    window_title = bs_cfg.get("window_title", "WHATNOT GIVVY FARM")
    bs_win = find_bluestacks_window(window_title, exact=args.capture == "window")
    frame_source = None
    if args.capture == "window":
        if bs_win is None or bs_win.is_minimized:
            logger.error("Window capture requires one restored BlueStacks window titled '%s'.", window_title)
            return 1
        frame_source = partial(capture_bluestacks, bs_win.hwnd)
        logger.info("Using window capture for '%s' with ADB input on %s.", bs_win.title, bs_cfg["adb_serial"])
    if bs_win is not None:
        logger.info(
            "Found BlueStacks window '%s' (%dx%d at %d,%d%s)",
            bs_win.title,
            bs_win.window_width,
            bs_win.window_height,
            bs_win.window_left,
            bs_win.window_top,
            ", MINIMIZED" if bs_win.is_minimized else "",
        )
        if bs_win.is_minimized:
            logger.warning("BlueStacks is minimized; restore it if Android rendering pauses while minimized.")
    else:
        logger.warning("BlueStacks window not matched by title; continuing via ADB directly.")

    use_touchscreen = bool(config.get("humanize", {}).get("swipe_touchscreen", False))
    adb = AdbClient(
        bs_cfg["adb_path"], bs_cfg["adb_serial"], swipe_touchscreen=use_touchscreen, frame_source=frame_source
    )
    try:
        adb.ensure_connected()
        adb.get_screen_size()
    except AdbError as exc:
        logger.error("%s", exc)
        return 1

    vision = VisionDetector(config)
    init_mode = RunMode(args.mode) if args.mode else None
    bot = GiveawayStateMachine(
        adb, vision, config, mode=init_mode, dry_run=args.dry_run, giftcard_only=args.giftcard
    )

    overlay: Optional[DebugOverlay] = None
    if args.debug:
        overlay = DebugOverlay(
            save_debug_frames=bool(log_cfg.get("save_debug_frames", False)),
            debug_frames_dir=str(log_cfg.get("debug_frames_dir", "logs/debug_frames")),
            bs_window=bs_win,
        )

    poll_interval = float(config["behavior"].get("poll_interval_sec", 0.25))
    grabber = AsyncFrameGrabber(adb_client=adb, min_interval_sec=poll_interval)
    grabber.start()

    paused = False
    waiting_for_window = False
    last_seq = 0
    exit_code = 0
    consecutive_adb_errors = 0
    last_focus_check_at = 0.0
    logger.info(
        "Started Whatnot Giveaway Bot | mode=%s | giftcard=%s | dry_run=%s | pie64=%s | blocked_hosts=%d | Hotkeys: [m]=toggle stay/hop, [p]=pause, [q]=quit",
        bot.mode.value.upper(),
        args.giftcard,
        args.dry_run,
        args.pie64,
        len(bot.blocked_hosts),
    )

    try:
        while True:
            t0 = time.monotonic()
            try:
                if paused:
                    time.sleep(0.05)
                else:
                    interval = capture_interval_for(bot.state, paused, config["behavior"])
                    grabber.set_min_interval(interval)
                    frame, last_seq = grabber.get_frame(
                        last_seq=last_seq, min_started_at=bot.last_input_at, timeout_sec=interval + 2.0
                    )
                    waiting_for_window = False
                    snap = bot.step(frame)
                    now_m = time.monotonic()
                    if bot.state != BotState.RELAUNCHING and now_m - last_focus_check_at >= 5.0:
                        last_focus_check_at = now_m
                        ext_pkg = recover_if_external_app(adb, dry_run=args.dry_run)
                        if ext_pkg is not None:
                            logger.warning(
                                "Detected external redirect app '%s'; %s to return to Whatnot.",
                                ext_pkg,
                                "[DRY-RUN] would send BACK" if args.dry_run else "sent BACK",
                            )
                            if not args.dry_run:
                                bot.last_input_at = time.monotonic()
                                bot.vision.debouncer.reset()
                    if overlay is not None:
                        overlay.render(frame, snap, config["vision"]["rois"])
                consecutive_adb_errors = 0
            except WindowCaptureError as exc:
                # A blank startup screen is normal. Skip this tick, keeping hotkeys and capture pacing active.
                if (
                    isinstance(exc, BlankWindowFrameError)
                    and bot.state == BotState.RELAUNCHING
                    and time.monotonic() - bot.state_entered_at < RELAUNCH_TIMEOUT_SEC
                ):
                    if not waiting_for_window:
                        logger.info("BlueStacks display is blank while Whatnot loads. Waiting for the next frame.")
                        waiting_for_window = True
                else:
                    logger.error("Window capture stopped: %s", exc)
                    exit_code = 1
                    break
            except AdbError as exc:
                consecutive_adb_errors += 1
                backoff = min(10.0, float(consecutive_adb_errors))
                logger.warning("Transient ADB error (%s); attempting reconnect in %.0fs...", exc, backoff)
                if consecutive_adb_errors == 3:
                    logger.error("BlueStacks ADB disconnected repeatedly — emulator may have frozen or crashed.")
                try:
                    adb.ensure_connected()
                except AdbError:
                    pass
                time.sleep(backoff)
                continue
            except Exception as exc:
                if is_out_of_memory(exc):
                    logger.error(
                        "Memory allocation failed (%s). Check Python and HD-Player private bytes. "
                        "If HD-Player keeps growing, restart BlueStacks and try --capture window.",
                        exc,
                    )
                    exit_code = 1
                    break
                if isinstance(exc, OcrFatalError):
                    logger.error("%s; shutting down cleanly.", exc)
                    exit_code = 1
                    break
                raise

            cmd = overlay.poll_hotkey() if overlay is not None else None
            if cmd is None:
                cmd = _poll_console_hotkey()

            if cmd == "toggle":
                new_mode = bot.toggle_mode()
                print(f"\n>>> Runtime mode switched to: {new_mode.value.upper()} <<<")
            elif cmd == "pause":
                paused = not paused
                if paused and overlay is not None:
                    overlay.render(frame, snap, config["vision"]["rois"], paused=True)
                if not paused:
                    vision.debouncer.reset()
                logger.info("Bot %s", "PAUSED" if paused else "RESUMED")
            elif cmd == "quit":
                logger.info("Quit hotkey pressed.")
                break

            # In --debug mode, let the background capture thread pace frames without extra forced sleep
            if overlay is None and not paused:
                elapsed = time.monotonic() - t0
                sleep_for = poll_interval - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)

    except KeyboardInterrupt:
        logger.info("Interrupted by Ctrl+C.")
    finally:
        grabber.stop()
        if overlay is not None:
            overlay.close()
        logger.info(
            "Session summary: streams=%d, entered=%d, giftcard_filter_skipped=%d, buyer_skipped=%d, region_skipped=%d, blocked_skipped=%d, ended_skipped=%d, stalls=%d",
            bot.stats.streams_visited,
            bot.stats.giveaways_entered,
            bot.stats.giftcard_filter_skipped,
            bot.stats.buyer_giveaways_skipped,
            bot.stats.region_restricted_skipped,
            bot.stats.blocked_hosts_skipped,
            bot.stats.ended_streams_skipped,
            bot.stats.stalls_recovered,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
