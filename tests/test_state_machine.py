"""Deterministic unit tests for GiveawayStateMachine transitions and edge cases."""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from src.state_machine import BotState, GiveawayStateMachine, RunMode
from src.vision import (
    BannerDetection,
    BannerStatus,
    ModalAction,
    ModalDetection,
    PillDetection,
    PillState,
    VisionDetector,
)

ROOT = Path(__file__).resolve().parent.parent


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, sec: float) -> None:
        self.t += sec


class FakeController:
    def __init__(self, frame_shape: Tuple[int, int, int] = (951, 535, 3)) -> None:
        self.taps: List[Tuple[int, int]] = []
        self.swipes: List[Tuple[int, int, int, int, int]] = []
        self.backs: int = 0
        self.next_frame = np.zeros(frame_shape, dtype=np.uint8)

    def screencap(self) -> np.ndarray:
        return self.next_frame.copy()

    def tap(self, x: int, y: int, jitter_px: int = 5) -> Tuple[int, int]:
        self.taps.append((x, y))
        return x, y

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 340) -> None:
        self.swipes.append((x1, y1, x2, y2, duration_ms))

    def back(self) -> None:
        self.backs += 1


class StubVision:
    """Controllable VisionDetector stub for deterministic state-machine testing."""

    def __init__(self, confirm_frames: int = 2) -> None:
        from src.vision import FrameDebouncer

        self.debouncer = FrameDebouncer(confirm_frames)
        self.raw_pill = PillState.NONE
        self.modal_action = ModalAction.NONE
        self.is_gift_card_modal = Mock(return_value=False)
        self.another_time_center: Optional[Tuple[int, int]] = None
        self.poll_close_center: Optional[Tuple[int, int]] = None
        self.banner_status = BannerStatus.NONE
        self.ended_full = False
        self.android_homepage_point = None
        self.homepage_point = None
        self.streamer_handle = None
        self.video_diff = 10.0
        self.header_diff = 10.0
        self.banner_diff = 0.0
        self.ocr_calls: List[str] = []
        # Simulated OCR latency: OCR-backed detectors advance this clock when set
        self.ocr_clock: Optional[FakeClock] = None
        self.ocr_cost_sec = 0.0

    def _ocr(self, name: str) -> None:
        self.ocr_calls.append(name)
        if self.ocr_clock is not None:
            self.ocr_clock.advance(self.ocr_cost_sec)

    def detect_pill(self, frame: np.ndarray, use_debouncer: bool = True) -> PillDetection:
        conf = self.debouncer.update(self.raw_pill) if use_debouncer else self.raw_pill
        return PillDetection(
            raw_state=self.raw_pill,
            confirmed_state=conf,
            gift_score=0.85 if self.raw_pill == PillState.GIFT else 0.30,
            check_score=0.90 if self.raw_pill == PillState.CHECKMARK else 0.30,
            gift_center=(480, 140),
            check_center=(480, 140),
            roi_box=(385, 48, 530, 238),
        )

    def detect_enter_modal(self, frame: np.ndarray, allow_full_roi_fallback: bool = True) -> ModalDetection:
        self._ocr("modal")
        return ModalDetection(
            action=self.modal_action,
            button_center=(260, 200) if self.modal_action == ModalAction.ENTER_BUTTON else None,
            button_box=(20, 180, 500, 220) if self.modal_action == ModalAction.ENTER_BUTTON else None,
            ocr_texts=["Enter Giveaway"] if self.modal_action == ModalAction.ENTER_BUTTON else [],
        )

    def detect_another_time_prompt(self, frame: np.ndarray) -> ModalDetection:
        self._ocr("another_time")
        if self.another_time_center is not None:
            cx, cy = self.another_time_center
            return ModalDetection(
                action=ModalAction.ANOTHER_TIME,
                button_center=(cx, cy),
                button_box=(cx - 60, cy - 16, cx + 60, cy + 16),
                ocr_texts=["Another time"],
            )
        return ModalDetection(
            action=ModalAction.NONE,
            button_center=None,
            button_box=None,
            ocr_texts=[],
        )

    def detect_banner_status(self, frame: np.ndarray) -> BannerDetection:
        self._ocr("banner")
        return BannerDetection(
            status=self.banner_status,
            ocr_texts=[],
            roi_box=(10, 38, 524, 228),
        )

    def detect_stream_ended_full(self, frame: np.ndarray) -> bool:
        self._ocr("stream_ended")
        return self.ended_full

    def detect_android_homepage(self, frame: np.ndarray):
        return self.android_homepage_point

    def detect_homepage(self, frame: np.ndarray):
        self._ocr("homepage")
        return self.homepage_point

    def detect_streamer_handle(self, frame: np.ndarray):
        self._ocr("handle")
        return self.streamer_handle

    def detect_poll_close(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        return self.poll_close_center

    def roi_diff(self, frame_a: np.ndarray, frame_b: np.ndarray, roi_name: str) -> float:
        if roi_name == "banner":
            return self.banner_diff
        return self.header_diff if roi_name == "streamer_header" else self.video_diff


@pytest.fixture
def config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml.example").read_text(encoding="utf-8"))


@pytest.mark.parametrize("on_homepage", [True, False])
def test_hop_releases_previous_stream_image(config: dict, on_homepage: bool) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    if on_homepage:
        vis.homepage_point = (120, 250)
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    bot.state = BotState.HOPPING
    frame = ctrl.screencap()
    ref = weakref.ref(frame)
    bot.step(frame)
    del frame
    assert ref() is None


@pytest.mark.parametrize("debug", [False, True])
def test_pause_stops_captures_and_keeps_hotkeys_responsive(config: dict, monkeypatch, debug: bool) -> None:
    import main

    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    grabber = Mock()
    grabber.get_frame.side_effect = [(ctrl.screencap(), i) for i in (1, 2)]
    overlay = Mock()
    keys = iter(["pause", None, "toggle", "pause", "quit"])
    argv = ["main.py", "--config", str(ROOT / "config.yaml.example")]
    if debug:
        argv.append("--debug")
        overlay.poll_hotkey.side_effect = keys
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(main, "find_bluestacks_window", lambda *args, **kwargs: None)
    monkeypatch.setattr(main, "AdbClient", Mock())
    monkeypatch.setattr(main, "VisionDetector", lambda _: vis)
    monkeypatch.setattr(main, "GiveawayStateMachine", lambda *args, **kwargs: bot)
    monkeypatch.setattr(main, "AsyncFrameGrabber", lambda **kwargs: grabber)
    monkeypatch.setattr(main, "DebugOverlay", lambda **kwargs: overlay)
    monkeypatch.setattr(main, "_poll_console_hotkey", lambda: None if debug else next(keys))
    monkeypatch.setattr(main.time, "sleep", clock.advance)
    assert main.main() == 0
    assert bot.mode == RunMode.STAY
    assert grabber.get_frame.call_count == 2
    if debug:
        assert overlay.render.call_count == 3  # Two live previews and one frozen pause indicator.
        assert overlay.render.call_args_list[1].kwargs["paused"]


def test_no_giveaway_mode_timeouts(config: dict) -> None:
    config["behavior"]["no_giveaway_timeout_hop_sec"] = 10.0
    config["behavior"]["no_giveaway_timeout_stay_sec"] = 20.0
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    assert bot.mode == RunMode.HOP
    bot.step()
    assert bot.state == BotState.SCANNING

    clock.advance(10.5)
    bot.step()
    assert bot.state == BotState.HOPPING

    bot.step()
    assert len(ctrl.swipes) == 1
    assert bot.state == BotState.SCANNING

    # In STAY mode, uses no_giveaway_timeout_stay_sec (20s) before hopping
    bot.toggle_mode()
    assert bot.mode == RunMode.STAY
    clock.advance(12.0)
    bot.step()
    assert bot.state == BotState.SCANNING

    clock.advance(8.5)
    bot.step()
    assert bot.state == BotState.HOPPING


def test_gift_enter_checkmark_wait_and_330s_stall(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Two frames confirm gift -> taps pill -> ENTERING
    vis.raw_pill = PillState.GIFT
    bot.step()
    assert bot.state == BotState.SCANNING
    bot.step()
    assert bot.state == BotState.ENTERING
    assert ctrl.taps == [(480, 140)]

    # Enter modal detected -> taps Enter Giveaway -> ENTERED_WAITING
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    assert bot.stats.giveaways_entered == 1
    assert ctrl.taps[-1] == (260, 200)

    # Checkmark stays active for 300s -> still waiting
    vis.raw_pill = PillState.CHECKMARK
    clock.advance(300.0)
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING

    # Crosses 330s timeout -> assumed stalled -> HOPPING
    clock.advance(31.0)
    bot.step()
    assert bot.state == BotState.HOPPING
    assert bot.stats.stalls_recovered == 1


def _tap_enter_without_checkmark(config, *, mode=RunMode.HOP, host="card_corner"):
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=mode, clock=clock, sleeper=clock.advance)
    vis.streamer_handle = host
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    assert bot.stats.giveaways_entered == 1
    vis.modal_action = ModalAction.NONE
    return bot, ctrl, vis, clock


def _enter_then_see_new_gift(config, *, verify, mode=RunMode.HOP, host="card_corner"):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config, mode=mode, host=host)
    vis.streamer_handle = "card_corner"
    vis.raw_pill = PillState.CHECKMARK
    clock.advance(4.0)
    bot.step()
    bot.step()
    if verify:
        # During a manual swipe, the pill may vanish before the next stream loads.
        vis.raw_pill = PillState.NONE
        bot.step()
        bot.step()
        assert bot.state == BotState.VERIFYING_OUTCOME
    vis.raw_pill = PillState.GIFT
    return bot, ctrl, vis


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("blocked_hosts", [[], ["other_host"]])
def test_manual_swipe_after_entry_scans_and_enters_new_stream(config, verify, blocked_hosts) -> None:
    config["behavior"]["blocked_hosts"] = blocked_hosts
    bot, ctrl, vis = _enter_then_see_new_gift(config, verify=verify)
    assert vis.ocr_calls.count("handle") == 1
    vis.streamer_handle = "comic_shop"
    vis.ocr_calls.clear()
    bot.step()
    assert "handle" not in vis.ocr_calls  # First gift frame is still unconfirmed.
    bot.step()
    assert bot.state == BotState.SCANNING
    assert bot.stats.streams_visited == 2
    assert bot.stats.giveaways_entered == 1
    assert bot._enter_attempts_on_stream == 0

    bot.step()
    assert bot.state == BotState.SCANNING  # Confirm again on the new host.
    bot.step()
    assert bot.state == BotState.ENTERING
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    assert bot.stats.giveaways_entered == 2
    assert ctrl.taps == [(480, 140), (260, 200)] * 2
    assert not ctrl.swipes and ctrl.backs == 0
    assert vis.ocr_calls.count("handle") == 1


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("mode", [RunMode.HOP, RunMode.STAY])
def test_same_host_cycle_reset_preserves_mode(config, verify, mode) -> None:
    bot, ctrl, vis = _enter_then_see_new_gift(config, verify=verify, mode=mode)
    vis.streamer_handle = "card_corner_"  # Minor OCR variation on the same host.
    vis.header_diff = 40.0  # Video motion alone is not evidence of a manual swipe.
    bot.step()
    bot.step()
    assert bot.state == (BotState.HOPPING if mode == RunMode.HOP else BotState.SCANNING)
    if mode == RunMode.HOP:
        assert "Cycle reset detected" in bot.last_action
    assert bot.stats.streams_visited == 1
    assert len(ctrl.taps) == 2


def test_manual_swipe_rechecks_blocklist_when_starting_already_entered(config) -> None:
    config["behavior"]["blocked_hosts"] = ["blocked_host"]
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    vis.streamer_handle = "card_corner"
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    clock.advance(4.0)
    vis.streamer_handle = "blocked_host"
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.SCANNING
    assert not ctrl.swipes
    vis.detect_streamer_handle = Mock(side_effect=["blocked_host", "third_store"])
    bot.step()
    assert bot.stats.blocked_hosts_skipped == 1
    assert len(ctrl.swipes) == 1
    assert not ctrl.taps


@pytest.mark.parametrize("retry_handle", ["comic_shop", None])
def test_cycle_reset_retries_unreadable_destination_once(config, retry_handle) -> None:
    bot, ctrl, vis = _enter_then_see_new_gift(config, verify=True)
    vis.streamer_handle = None
    bot.step()
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    vis.streamer_handle = retry_handle
    bot.step()
    assert bot.state == (BotState.SCANNING if retry_handle else BotState.HOPPING)
    assert not ctrl.swipes


def test_unreadable_modal_handle_can_be_recovered_from_checkmark(config) -> None:
    bot, ctrl, vis = _enter_then_see_new_gift(config, verify=False, host=None)
    vis.streamer_handle = "comic_shop"
    bot.step()
    bot.step()
    assert bot.state == BotState.SCANNING
    assert bot.stats.streams_visited == 2
    assert not ctrl.swipes


@pytest.fixture
def waiting_bot(config: dict):
    config["behavior"]["checkmark_banner_interval_sec"] = 5.0
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    bot._transition(BotState.ENTERED_WAITING, "Entered giveaway")
    return bot, vis, clock


def test_stable_checkmark_slows_banner_ocr_but_still_checks_for_stream_end(waiting_bot) -> None:
    bot, vis, clock = waiting_bot
    vis.raw_pill = PillState.CHECKMARK

    # Keep the one-second pill checks. Only the banner OCR is throttled.
    for _ in range(10):
        bot.step()
        clock.advance(1.0)
    assert vis.ocr_calls.count("banner") == 2  # At 0 and 5 seconds
    assert bot.state == BotState.ENTERED_WAITING
    vis.banner_status = BannerStatus.STREAM_ENDED
    bot.step()
    assert vis.ocr_calls.count("banner") == 3
    assert bot.state == BotState.HOPPING
    assert bot.stats.ended_streams_skipped == 1


@pytest.mark.parametrize("blank_first", [False, True])
def test_brief_winner_while_checkmark_disappears_bypasses_banner_timer(waiting_bot, blank_first):
    bot, vis, clock = waiting_bot
    bot.set_mode(RunMode.HOP)
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    clock.advance(1.0)
    bot.step()
    clock.advance(4.0)
    bot.step()  # Just ran the five-second check with a stable checkmark.
    assert vis.ocr_calls.count("banner") == 2

    vis.raw_pill = PillState.NONE
    if blank_first:
        clock.advance(1.0)
        bot.step()  # The checkmark disappears before the winner text is drawn.
    clock.advance(1.0)
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    snap = bot.step()
    assert snap.banner.status == BannerStatus.GIVEAWAY_WINNER
    assert snap.state == BotState.VERIFYING_OUTCOME

    vis.banner_status = BannerStatus.NONE
    clock.advance(0.25)
    snap = bot.step()
    assert snap.state == BotState.HOPPING
    assert "Winner announced" in snap.last_action


@pytest.mark.parametrize("raw", [PillState.NONE, PillState.GIFT])
def test_checkmark_loss_restores_normal_banner_interval_before_debounce(waiting_bot, raw: PillState) -> None:
    bot, vis, clock = waiting_bot
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    clock.advance(1.0)
    bot.step()
    clock.advance(1.0)
    bot.step()
    assert vis.ocr_calls.count("banner") == 1

    vis.raw_pill = raw
    vis.banner_status = BannerStatus.SELECTING_WINNER
    clock.advance(0.25)
    snap = bot.step()
    assert snap.pill.confirmed_state == PillState.CHECKMARK
    assert snap.state == BotState.VERIFYING_OUTCOME
    assert vis.ocr_calls.count("banner") == 2
    vis.raw_pill = PillState.NONE
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    clock.advance(0.25)
    bot.step()
    assert bot.state == BotState.HOPPING
    assert vis.ocr_calls.count("banner") == 3


def test_unconfirmed_checkmark_keeps_normal_banner_interval(waiting_bot) -> None:
    bot, vis, clock = waiting_bot
    bot.step()
    clock.advance(1.5)
    vis.raw_pill = PillState.CHECKMARK
    vis.banner_status = BannerStatus.SELECTING_WINNER
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    assert vis.ocr_calls.count("banner") == 2


def test_selecting_winner_grace_window_stay_vs_hop(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.STAY, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Already entered (checkmark confirmed)
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING

    # Selecting winner banner masks checkmark -> moves to VERIFYING_OUTCOME (does NOT hop away)
    clock.advance(5.0)
    vis.raw_pill = PillState.NONE
    vis.banner_status = BannerStatus.SELECTING_WINNER
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    assert len(ctrl.swipes) == 0

    # Winner announced in STAY mode -> returns to SCANNING after brief display
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    clock.advance(4.5)
    bot.step()
    assert bot.state == BotState.SCANNING

    # Now toggle live to HOP mode and repeat winner announcement
    new_mode = bot.toggle_mode()
    assert new_mode == RunMode.HOP
    vis.banner_status = BannerStatus.NONE
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING

    clock.advance(3.0)
    vis.raw_pill = PillState.NONE
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    bot.step()
    assert bot.state == BotState.HOPPING


def test_verifying_outcome_does_not_bounce_back_on_stale_checkmark_debouncer(config: dict) -> None:
    """Regression: stale CHECKMARK in debouncer must not bounce VERIFYING_OUTCOME back to ENTERED_WAITING."""
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Enter waiting with confirmed checkmark (2 frames in ENTERED_WAITING so debouncer holds CHECKMARK)
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    bot.step()
    bot.step()

    # Banner appears while debouncer still has [CHECKMARK, CHECKMARK]
    clock.advance(2.0)
    vis.banner_status = BannerStatus.SELECTING_WINNER
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME

    # Next tick: checkmark is now gone (covered by banner), must stay in VERIFYING_OUTCOME
    vis.raw_pill = PillState.NONE
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME

    # Winner announced -> must hop cleanly
    vis.banner_diff = 20.0
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    bot.step()
    assert bot.state == BotState.HOPPING
    assert len(ctrl.swipes) == 0  # HOPPING executes on next tick or immediately
    bot.step()
    assert len(ctrl.swipes) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_giftcard_cli_is_opt_in(monkeypatch, enabled):
    import main

    argv = ["main.py", "--config", str(ROOT / "config.yaml.example"), "--dry-run"]
    if enabled:
        argv.append("--giftcard")
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(main, "find_bluestacks_window", Mock(return_value=None))
    monkeypatch.setattr(main, "AdbClient", Mock())
    monkeypatch.setattr(main, "VisionDetector", Mock(return_value=StubVision()))
    factory = Mock(wraps=GiveawayStateMachine)
    monkeypatch.setattr(main, "GiveawayStateMachine", factory)
    grabber = Mock()
    grabber.get_frame.return_value = (FakeController().screencap(), 1)
    monkeypatch.setattr(main, "AsyncFrameGrabber", Mock(return_value=grabber))
    monkeypatch.setattr(main, "_poll_console_hotkey", lambda: "quit")
    monkeypatch.setattr(main.time, "sleep", lambda _: None)
    assert main.main() == 0
    assert factory.call_args.kwargs["giftcard_only"] is enabled


@pytest.mark.parametrize("mode", [RunMode.HOP, RunMode.STAY])
@pytest.mark.parametrize("is_card", [False, True])
def test_giftcard_filter_checks_before_enter(config, mode, is_card):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=mode, giftcard_only=True, clock=clock, sleeper=clock.advance)
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert ctrl.taps == [(480, 140)]  # Inspecting the pill does not enter.
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    vis.is_gift_card_modal.return_value = is_card
    frame = ctrl.screencap()
    bot.step(frame)
    vis.is_gift_card_modal.assert_called_once_with(frame, 200, retry=False)
    if not is_card:
        assert bot.state == BotState.ENTERING
        assert not ctrl.swipes
        assert bot.stats.giftcard_filter_skipped == 0
        bot.step()
        assert vis.is_gift_card_modal.call_count == 2
    assert bot.stats.giveaways_entered == int(is_card)
    assert bot.stats.giftcard_filter_skipped == int(not is_card)
    assert bot.mode == mode
    assert ctrl.backs == 0
    if is_card:
        assert ctrl.taps == [(480, 140), (260, 200)]
        assert not ctrl.swipes
        assert bot.state == BotState.ENTERED_WAITING
        vis.raw_pill = PillState.CHECKMARK
        bot.step()
        bot.step()
        assert bot.state == BotState.ENTERED_WAITING
        vis.is_gift_card_modal.assert_called_once()
    else:
        assert ctrl.taps == [(480, 140)]
        assert len(ctrl.swipes) == 1
        assert bot.state == BotState.SCANNING


def test_giftcard_rechecks_missed_label_on_a_fresh_frame(config):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, giftcard_only=True, clock=clock, sleeper=clock.advance)
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    vis.is_gift_card_modal.side_effect = [False, True]
    bot.step()
    assert bot.state == BotState.ENTERING
    assert ctrl.taps == [(480, 140)] and not ctrl.swipes

    # The modal moved as it finished opening. Only the new button is safe to tap.
    fresh = ctrl.screencap()
    vis.detect_enter_modal = Mock(return_value=ModalDetection(
        ModalAction.ENTER_BUTTON, (265, 310), None, ["Enter Giveaway"]
    ))
    bot.step(fresh)
    vis.is_gift_card_modal.assert_called_with(fresh, 310, retry=True)
    assert bot.state == BotState.ENTERED_WAITING
    assert ctrl.taps == [(480, 140), (265, 310)] and not ctrl.swipes
    assert bot.stats.giveaways_entered == 1
    assert bot.stats.giftcard_filter_skipped == 0


def test_giftcard_retry_respects_restriction_on_new_frame(config):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, giftcard_only=True, clock=clock, sleeper=clock.advance)
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    bot.step()
    vis.modal_action = ModalAction.REGION_RESTRICTED
    bot.step()
    vis.is_gift_card_modal.assert_called_once()
    assert not ctrl.taps and len(ctrl.swipes) == 1
    assert bot.stats.region_restricted_skipped == 1
    assert bot.stats.giftcard_filter_skipped == 0


def test_giftcard_rechecks_open_modal_on_retry(config):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, giftcard_only=True, clock=clock, sleeper=clock.advance)
    vis.modal_action = ModalAction.ENTER_BUTTON
    vis.is_gift_card_modal.side_effect = [False, True, False, False]
    bot.step()
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    clock.advance(1.6)
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING
    bot.step()
    assert [call.kwargs["retry"] for call in vis.is_gift_card_modal.call_args_list] == [False, True, False, True]
    assert ctrl.taps == [(260, 200)]
    assert len(ctrl.swipes) == 1
    assert bot.stats.giveaways_entered == 0


@pytest.mark.parametrize("open_pill", [True, False])
def test_giftcard_resumes_confirmed_checkmark_with_amount_hidden(config, open_pill):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, giftcard_only=True, clock=clock, sleeper=clock.advance)
    if open_pill:
        vis.raw_pill = PillState.GIFT
        bot.step()
        bot.step()
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    assert bot.state == (BotState.ENTERING if open_pill else BotState.SCANNING)
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    clock.advance(2.0)
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    vis.is_gift_card_modal.assert_not_called()
    assert not ctrl.swipes and not ctrl.backs
    assert len(ctrl.taps) == int(open_pill)
    assert bot.stats.giveaways_entered == 0
    assert bot.stats.giftcard_filter_skipped == 0


def test_resumed_checkmark_does_not_bypass_next_giftcard_filter(config):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(
        ctrl, vis, config, mode=RunMode.STAY, giftcard_only=True, clock=clock, sleeper=clock.advance
    )
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    clock.advance(4.0)
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.SCANNING
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    bot.step()
    assert vis.is_gift_card_modal.call_count == 2
    assert ctrl.taps == [(480, 140)]
    assert len(ctrl.swipes) == 1
    assert bot.stats.giveaways_entered == 0
    assert bot.stats.giftcard_filter_skipped == 1


def test_default_mode_resumes_existing_checkmark(config):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    vis.is_gift_card_modal.assert_not_called()
    assert not ctrl.taps and not ctrl.swipes


def test_giftcard_unreadable_modal_times_out_and_hops(config, caplog):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, giftcard_only=True, clock=clock, sleeper=clock.advance)
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    vis.raw_pill = PillState.NONE
    clock.advance(4.6)
    with caplog.at_level("INFO"):
        bot.step()
    assert "Enter button not found" in caplog.text
    vis.is_gift_card_modal.assert_not_called()
    assert ctrl.taps == [(480, 140)]
    assert len(ctrl.swipes) == 1
    assert bot.stats.giftcard_filter_skipped == 1


def test_giftcard_dry_run_never_taps_or_swipes(config):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, giftcard_only=True, dry_run=True, clock=clock, sleeper=clock.advance)
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    bot.step()
    bot.step()
    assert bot.state == BotState.SCANNING
    assert not ctrl.swipes and not ctrl.taps and ctrl.backs == 0


def test_default_mode_does_not_check_for_gift_cards(config):
    bot, ctrl, vis, _ = _tap_enter_without_checkmark(config)
    assert bot.stats.giveaways_entered == 1
    vis.is_gift_card_modal.assert_not_called()


def test_buyer_giveaway_skips_and_hops(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING

    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.BUYER_ONLY
    bot.step()
    assert ctrl.backs == 0
    assert bot.stats.buyer_giveaways_skipped == 1
    assert len(ctrl.swipes) == 1
    assert bot.state == BotState.SCANNING


def test_region_restricted_giveaway_skips_and_hops(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING

    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.REGION_RESTRICTED
    bot.step()
    assert ctrl.backs == 0
    assert bot.stats.region_restricted_skipped == 1
    assert len(ctrl.swipes) == 1
    assert bot.state == BotState.SCANNING


def test_open_buyer_modal_in_scanning_skips_immediately(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.BUYER_ONLY
    clock.advance(1.6)
    bot.step()
    assert bot.stats.buyer_giveaways_skipped == 1
    assert len(ctrl.swipes) == 1
    assert bot.state == BotState.SCANNING


def test_scanning_in_hop_mode_skips_just_announced_winner(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    bot.step()
    assert len(ctrl.swipes) == 1
    assert bot.state == BotState.SCANNING


def test_scanning_hops_immediately_on_stream_ended_banner(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.STAY, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.banner_status = BannerStatus.STREAM_ENDED
    bot.step()
    assert bot.stats.ended_streams_skipped == 1
    assert len(ctrl.swipes) == 1
    assert bot.state == BotState.SCANNING


def test_random_up_down_after_2_hops_and_dead_up_recovery(config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Even if random always favors UP (0.0 < 0.5), the first 2 hops must go DOWN
    monkeypatch.setattr("src.state_machine.random.random", lambda: 0.1)
    bot._handle_hopping(ctrl.screencap())
    assert ctrl.swipes[-1][1] > ctrl.swipes[-1][3]
    assert bot._hop_direction == "down"

    bot._handle_hopping(ctrl.screencap())
    assert ctrl.swipes[-1][1] > ctrl.swipes[-1][3]
    # After 2 hops down, random=0.1 selects UP
    assert bot._hop_direction == "up"

    # Next hop goes UP (start_y < end_y)
    bot._handle_hopping(ctrl.screencap())
    assert ctrl.swipes[-1][1] < ctrl.swipes[-1][3]

    # 3 consecutive dead hops while going UP -> forces DOWN
    bot._hop_direction = "up"
    for _ in range(3):
        bot._pending_hop_dead = True
        bot._advance_ping_pong()
    assert bot._hop_direction == "down"


def test_homepage_recovery_taps_first_stream(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.homepage_point = (140, 340)
    bot.step()
    assert ctrl.taps == [(140, 340)]
    assert bot.state == BotState.SCANNING
    assert bot.stats.streams_visited == 2


@pytest.mark.parametrize(
    "state",
    [BotState.SCANNING, BotState.ENTERING, BotState.ENTERED_WAITING, BotState.VERIFYING_OUTCOME, BotState.HOPPING],
)
def test_android_homepage_preempts_stream_actions(config: dict, state: BotState) -> None:
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision(confirm_frames=1)
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    bot.state = state
    vis.raw_pill = PillState.GIFT
    vis.modal_action = ModalAction.ENTER_BUTTON
    vis.android_homepage_point = (430, 174)
    clock.advance(60)
    snap = bot.step()
    assert ctrl.taps == [(430, 174)]
    assert not ctrl.swipes and not ctrl.backs
    assert snap.state == BotState.RELAUNCHING
    assert snap.pill is None
    assert bot.last_input_at == clock()
    assert bot.stats.streams_visited == 1
    assert vis.ocr_calls == []


def test_relaunch_waits_for_first_stream_and_resumes_hopping(config: dict) -> None:
    config["behavior"].update(no_giveaway_timeout_hop_sec=2, stale_frame_timeout_sec=4)
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=clock.advance)
    bot._hop_direction = "up"
    bot._known_stream_handle = "old_host"
    vis.android_homepage_point = (430, 174)
    bot.step()
    assert ctrl.taps == [(430, 174)]
    clock.advance(1)
    bot.step()  # Launcher still visible while the app starts.
    vis.android_homepage_point = None
    vis.video_diff = 0
    vis.raw_pill = PillState.GIFT
    for _ in range(9):
        clock.advance(1)
        bot.step()
    assert ctrl.taps == [(430, 174)]
    assert not ctrl.swipes and not ctrl.backs
    assert bot.stats.streams_visited == 1
    assert bot.stats.stalls_recovered == 0

    vis.homepage_point = (140, 460)
    clock.advance(1)
    bot.step()
    assert ctrl.taps == [(430, 174), (140, 460)]
    assert bot.last_input_at == clock()
    assert bot.state == BotState.SCANNING
    assert bot.stats.streams_visited == 2
    assert bot._known_stream_handle is None
    vis.homepage_point = None
    vis.raw_pill = PillState.NONE
    clock.advance(2.1)
    bot.step()
    assert bot.state == BotState.HOPPING
    bot.step()
    assert len(ctrl.swipes) == 1
    assert ctrl.swipes[0][1] > ctrl.swipes[0][3]


def test_crash_abandons_unconfirmed_entry(config: dict) -> None:
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.STAY, clock=clock, sleeper=clock.advance)
    bot.state = BotState.ENTERING
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    assert bot.stats.giveaways_entered == 1
    vis.modal_action = ModalAction.NONE
    vis.android_homepage_point = (430, 174)
    bot.step()
    assert bot.stats.giveaways_entered == 0
    assert bot.mode == RunMode.STAY


def test_crash_during_hop_relaunches_before_swipe_retry(config: dict) -> None:
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    vis.header_diff = 0
    vis.detect_android_homepage = Mock(side_effect=[None, (430, 174)])
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    bot.state = BotState.HOPPING
    bot.step()
    assert ctrl.taps == [(430, 174)]
    assert len(ctrl.swipes) == 1
    assert bot.stats.streams_visited == 1
    assert bot.state == BotState.RELAUNCHING


def test_relaunch_retries_only_when_launcher_is_still_visible(config: dict) -> None:
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    vis.android_homepage_point = (430, 174)
    bot.step()
    clock.advance(9)
    bot.step()
    assert ctrl.taps == [(430, 174)]
    vis.android_homepage_point = (265, 174)
    clock.advance(7)
    bot.step()
    assert ctrl.taps == [(430, 174), (265, 174)]
    vis.android_homepage_point = None
    clock.advance(35)
    bot.step()
    assert bot.state == BotState.SCANNING
    assert len(ctrl.taps) == 2 and not ctrl.swipes


def test_android_homepage_dry_run_does_not_send_input(config: dict) -> None:
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    vis.android_homepage_point = (430, 174)
    bot = GiveawayStateMachine(ctrl, vis, config, dry_run=True, clock=clock, sleeper=clock.advance)
    snap = bot.step()
    assert "DRY-RUN" in snap.last_action and "Whatnot" in snap.last_action
    assert not ctrl.taps and not ctrl.swipes and not ctrl.backs


@pytest.fixture
def relaunch_cli(config: dict, monkeypatch):
    import main

    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    grabber = Mock()
    monkeypatch.setattr("sys.argv", ["main.py", "--config", str(ROOT / "config.yaml.example")])
    monkeypatch.setattr(main, "time", Mock(monotonic=clock, sleep=clock.advance))
    monkeypatch.setattr(main, "AdbClient", Mock())
    monkeypatch.setattr(main, "VisionDetector", Mock(return_value=vis))
    monkeypatch.setattr(main, "GiveawayStateMachine", Mock(return_value=bot))
    monkeypatch.setattr(main, "AsyncFrameGrabber", Mock(return_value=grabber))
    return clock, ctrl, vis, grabber


def test_main_defers_external_app_back_during_relaunch(relaunch_cli, monkeypatch) -> None:
    import main

    _, ctrl, vis, grabber = relaunch_cli
    vis.android_homepage_point = (430, 174)
    grabber.get_frame.return_value = (ctrl.screencap(), 1)
    recover = Mock(return_value=None)
    monkeypatch.setattr(main, "find_bluestacks_window", Mock(return_value=None))
    monkeypatch.setattr(main, "recover_if_external_app", recover)
    monkeypatch.setattr(main, "_poll_console_hotkey", lambda: "quit")
    assert main.main() == 0
    assert ctrl.taps == [(430, 174)]
    recover.assert_not_called()


@pytest.mark.parametrize(
    "gap, expected_frames, exit_code, opened_stream",
    [
        pytest.param(["blank"] * 10, 12, 0, True, id="home-after-loading"),
        pytest.param(["blank"] * 30, 31, 1, False, id="persistent-blank"),
        pytest.param(["blank"], 2, 0, False, id="quit-while-loading"),
        pytest.param(["wrong-aspect"], 2, 1, False, id="other-capture-error"),
    ],
)
def test_window_capture_during_relaunch(relaunch_cli, monkeypatch, gap, expected_frames, exit_code, opened_stream) -> None:
    import main
    import sys

    from src.adb_client import ScreenSize
    from src.bluestacks_window import android_frame

    clock, ctrl, vis, grabber = relaunch_cli
    vis.detect_android_homepage = Mock(side_effect=[(430, 174), None])
    vis.homepage_point = (143, 504)
    # Run BlueStacks' actual frame validation between the launcher and the Home feed.
    blank = np.zeros((16, 9, 4), dtype=np.uint8)
    visible = blank.copy()
    visible[:8] = 255
    surfaces = {"blank": blank, "wrong-aspect": visible.transpose(1, 0, 2)}
    frames = iter([visible, *(surfaces[kind] for kind in gap), visible])

    def get_frame(*, last_seq, **kwargs):
        clock.advance(1)
        return android_frame(next(frames), ScreenSize(540, 960)), last_seq + 1

    window = Mock(hwnd=1, is_minimized=False, window_width=414, window_height=696, window_left=533, window_top=0)
    grabber.get_frame.side_effect = get_frame
    sys.argv.extend(["--capture", "window"])
    monkeypatch.setattr(main, "find_bluestacks_window", Mock(return_value=window))
    monkeypatch.setattr(main, "_poll_console_hotkey", Mock(side_effect=[None] * (expected_frames - 1) + ["quit"]))

    assert main.main() == exit_code
    assert grabber.get_frame.call_count == expected_frames
    assert ctrl.taps == ([(430, 174), (143, 504)] if opened_stream else [(430, 174)])
    assert vis.ocr_calls == (["homepage"] if opened_stream else [])
    assert not ctrl.swipes and not ctrl.backs
    grabber.stop.assert_called_once()


def test_hopping_up_detects_top_of_feed_by_matching_streamer_handle(config: dict) -> None:
    """Even when video motion makes header_diff > threshold, matching handle detects top-of-feed."""
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    vis.header_diff = 18.0  # Simulate moving live video behind the transparent header
    vis.streamer_handle = "redlinepulls"
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    bot._hop_direction = "up"
    bot._hops_in_direction = 3
    bot._handle_hopping(ctrl.screencap())

    # First swipe was UP, handle stayed 'redlinepulls', so it must immediately swipe DOWN
    assert len(ctrl.swipes) == 2
    assert ctrl.swipes[0][1] < ctrl.swipes[0][3]  # UP
    assert ctrl.swipes[1][1] > ctrl.swipes[1][3]  # corrective DOWN
    assert bot._hop_direction == "down"
    assert bot._hops_in_direction == 1


def test_pie64_swipe_profile_down_and_inverse_up(config: dict) -> None:
    from main import apply_pie64_profile

    # Default config uses the chat-free Android 13 swipe corridor
    assert config["humanize"].get("swipe_touchscreen", False) is False
    assert config["humanize"]["swipe_start_x"] == 0.815
    assert config["humanize"]["swipe_start_y"] == 0.64

    pie_cfg = apply_pie64_profile(config)
    assert pie_cfg["humanize"]["swipe_touchscreen"] is True

    clock = FakeClock()
    ctrl = FakeController(frame_shape=(1600, 900, 3))
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, pie_cfg, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Downward swipe centered near (500, 680) -> (580, 220), ~600ms
    sx, sy, ex, ey, dur = bot._swipe_coords(900, 1600, "down")
    assert abs(sx - 500) <= 12
    assert abs(sy - 680) <= 12
    assert abs(ex - 580) <= 12
    assert abs(ey - 220) <= 12
    assert 550 <= dur <= 650

    # Upward swipe is the exact inverse: centered near (580, 220) -> (500, 680), ~600ms
    ux, uy, uex, uey, udur = bot._swipe_coords(900, 1600, "up")
    assert abs(ux - 580) <= 12
    assert abs(uy - 220) <= 12
    assert abs(uex - 500) <= 12
    assert abs(uey - 680) <= 12
    assert 550 <= udur <= 650


def test_pending_pill_confirmation_skips_slow_ocr_checks(config: dict) -> None:
    """A raw gift awaiting debounce confirmation must not wait behind banner/homepage OCR
    (0.5-7s per call on live frames); the confirming frame should be processed right away."""
    config["behavior"]["blocked_hosts"] = []
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.raw_pill = PillState.GIFT
    bot.step()  # Raw GIFT seen, not yet confirmed (first frame of a stream: all OCR checks are due)
    assert bot.state == BotState.SCANNING
    assert vis.ocr_calls == []

    bot.step()  # Confirming frame -> tap immediately
    assert bot.state == BotState.ENTERING
    assert ctrl.taps == [(480, 140)]
    assert vis.ocr_calls == []


def test_pending_pill_still_respects_no_giveaway_timeout(config: dict) -> None:
    """A flickering raw detection that never confirms must not pin the bot on a dead stream."""
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    timeout = float(config["behavior"]["no_giveaway_timeout_hop_sec"])
    clock.advance(timeout + 0.5)
    vis.raw_pill = PillState.GIFT
    vis.debouncer.update(PillState.NONE)  # Previous frame was NONE, so this GIFT stays unconfirmed
    bot.step()
    assert bot.state == BotState.HOPPING


@pytest.mark.parametrize("on_homepage", [False, True])
def test_hop_marks_input_before_verification_ocr(config: dict, on_homepage: bool) -> None:
    """Frames captured while the post-swipe handle/homepage OCR runs already show the new
    stream; the frame gate (last_input_at) must not discard them."""
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    vis.ocr_clock = clock
    vis.ocr_cost_sec = 1.0
    vis.streamer_handle = None
    vis.header_diff = 50.0  # Stream changed
    vis.homepage_point = (140, 340) if on_homepage else None

    settled_at: List[float] = []

    def sleeper(sec: float) -> None:
        clock.advance(sec)
        settled_at.append(clock())

    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=sleeper)  # type: ignore[arg-type]
    bot._handle_hopping(ctrl.screencap())

    assert bot.state == BotState.SCANNING
    # Gate opens when the last input settles, not after the trailing verification OCR
    assert bot.last_input_at == settled_at[-1]
    if not on_homepage:
        assert clock() - bot.last_input_at >= 2.0  # homepage + handle OCR ran after settling


def test_scanning_clicks_another_time_immediately_to_continue(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.raw_pill = PillState.NONE
    vis.another_time_center = (140, 845)
    bot.step()

    assert ctrl.taps == [(140, 845)]
    assert ctrl.swipes == []
    assert ctrl.backs == 0
    assert bot.state == BotState.SCANNING
    # Prompt dismissal runs before homepage OCR (which would otherwise run extra passes because chat is covered)
    assert "homepage" not in vis.ocr_calls

    # Once dismissed, gift pill detection and entry continue normally
    vis.another_time_center = None
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING
    assert ctrl.taps == [(140, 845), (480, 140)]


def test_entering_throttles_prompt_ocr_but_still_checks_every_button(config):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    bot.step()  # Prompt OCR in SCANNING must not delay the first ENTERING check.
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    vis.raw_pill = PillState.NONE
    vis.ocr_calls.clear()
    for _ in range(6):
        bot.step()
        clock.advance(0.25)
    assert vis.ocr_calls.count("another_time") == 1
    assert vis.ocr_calls.count("modal") == 6
    vis.another_time_center = (140, 845)
    bot.step()
    assert ctrl.taps[-1] == vis.another_time_center
    assert bot.state == BotState.SCANNING


def test_entering_spaces_full_modal_reads_and_checks_at_timeout(config):
    clock, ctrl, vis = FakeClock(), FakeController(), StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, clock=clock, sleeper=clock.advance)
    bot._transition(BotState.ENTERING, "Tapped pill")
    vis.detect_enter_modal = Mock(wraps=vis.detect_enter_modal)
    for elapsed in (0, 1.5, 1.75, 2.25, 3.25, 3.5, 4.5):
        clock.advance(bot.state_entered_at + elapsed - clock())
        bot.step()
    full_reads = [call.kwargs["allow_full_roi_fallback"] for call in vis.detect_enter_modal.call_args_list]
    assert full_reads == [False, True, False, False, True, False, True]
    assert bot.state == BotState.SCANNING


def test_entering_and_waiting_dismiss_another_time_prompt(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Trigger popup while in ENTERING before modal timeout elapses
    bot._transition(BotState.ENTERING, "Tapped pill")
    vis.another_time_center = (140, 845)
    clock.advance(0.5)
    bot.step()

    assert ctrl.taps == [(140, 845)]
    assert bot.state == BotState.SCANNING
    assert ctrl.swipes == []

    # Trigger popup after already entered (ENTERED_WAITING -> checkmark hidden by scrim)
    vis.another_time_center = None
    bot._transition(BotState.ENTERED_WAITING, "Entered giveaway")
    clock.advance(2.5)
    vis.raw_pill = PillState.NONE
    vis.another_time_center = (140, 845)
    bot.step()

    assert ctrl.taps == [(140, 845), (140, 845)]
    assert bot.state == BotState.ENTERED_WAITING
    assert ctrl.swipes == []


def test_repeated_stuck_another_time_hops_instead_of_looping(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.raw_pill = PillState.NONE
    vis.another_time_center = (140, 845)

    for _ in range(3):
        clock.advance(1.6)
        bot.step()
    assert len(ctrl.taps) == 3
    assert len(ctrl.swipes) == 0

    # 4th consecutive stuck prompt on the same stream gives up and hops
    clock.advance(1.6)
    bot.step()
    assert len(ctrl.taps) == 3
    assert len(ctrl.swipes) == 1
    assert bot.state == BotState.SCANNING


def test_blocked_host_skips_immediately_without_entering_giveaway(config: dict) -> None:
    config["behavior"]["blocked_hosts"] = ["@Bad_Seller"]
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    # Initial stream handle -> before_handle inside hop -> after_handle on new stream
    handles = iter(["bad_seller", "bad_seller", "other_seller"])
    vis.detect_streamer_handle = lambda _f: (vis._ocr("handle") or next(handles))  # type: ignore[method-assign]
    vis.raw_pill = PillState.GIFT
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    bot.step()
    assert ctrl.taps == []
    assert len(ctrl.swipes) == 1
    assert bot.stats.blocked_hosts_skipped == 1
    assert bot.state == BotState.SCANNING


def test_hopping_into_blocked_host_uses_cached_handle_and_marks_dead_hop(
    config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    config["behavior"]["blocked_hosts"] = ["bad_seller"]
    monkeypatch.setattr("src.state_machine.random.random", lambda: 0.1)
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Simulate landing on bad_seller right after an UP hop
    bot._hop_direction = "up"
    bot._hops_in_direction = 3
    # before_handle in _handle_hopping -> 'good_seller', after_handle -> 'bad_seller'
    handles = iter(["good_seller", "bad_seller", "bad_seller", "third_seller"])
    vis.ocr_calls.clear()

    def next_handle(_frame):
        vis._ocr("handle")
        return next(handles)

    vis.detect_streamer_handle = next_handle  # type: ignore[method-assign]
    bot._handle_hopping(ctrl.screencap())
    assert len(ctrl.swipes) == 1

    # Next step in SCANNING sees cached 'bad_seller' without re-scanning handle first, skips & marks dead UP
    ocr_before_step = len(vis.ocr_calls)
    bot.step()
    assert bot.stats.blocked_hosts_skipped == 1
    assert len(ctrl.swipes) == 2
    assert bot._consecutive_dead_up_hops == 1
    # Only the handle reads inside the 2nd _handle_hopping happened (before + after), not an extra pre-check
    assert vis.ocr_calls[ocr_before_step:].count("handle") == 2


def test_non_blocked_host_only_checks_handle_once_per_stream(config: dict) -> None:
    config["behavior"]["blocked_hosts"] = ["bad_seller"]
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    vis.streamer_handle = "good_seller"
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.raw_pill = PillState.GIFT
    bot.step()
    clock.advance(0.3)
    bot.step()

    assert bot.state == BotState.ENTERING
    assert len(ctrl.taps) == 1
    assert vis.ocr_calls.count("handle") == 1


def test_poll_close_clicks_once_and_uncovers_giveaway(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    vis.raw_pill = PillState.NONE
    vis.poll_close_center = (474, 157)
    bot.step()
    assert ctrl.taps == [(474, 157)]
    assert ctrl.swipes == []
    assert bot.state == BotState.SCANNING

    # Cooldown prevents double-clicking if animation lags on the next tick
    clock.advance(0.5)
    bot.step()
    assert ctrl.taps == [(474, 157)]

    # Once poll disappears and gift pill is uncovered, normal entry proceeds
    vis.poll_close_center = None
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING
    assert ctrl.taps == [(474, 157), (480, 140)]


def test_default_swipes_avoid_chat_and_retry_clears_overlay(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController(frame_shape=(960, 540, 3))
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Both DOWN and UP swipe trajectories stay in the verified clear channel between chat/heart (<=421) and toolbar (>=455),
    # and between the $10 gift-card pill (<=271) and bid widget (>=635) at 540x960.
    for direction in ("down", "up"):
        for _ in range(20):
            sx, sy, ex, ey, dur = bot._swipe_coords(540, 960, direction)
            assert int(540 * 0.79) <= sx <= int(540 * 0.84)
            assert int(540 * 0.79) <= ex <= int(540 * 0.84)
            assert int(960 * 0.285) <= sy <= int(960 * 0.645)
            assert int(960 * 0.285) <= ey <= int(960 * 0.645)
            assert 135 <= dur <= 175

    # When a DOWN swipe lands on the same stream, retry taps neutral video first and swipes crisp without entering pill zone
    vis.streamer_handle = "same_host"
    bot._handle_hopping(ctrl.screencap())
    assert len(ctrl.swipes) == 2
    assert len(ctrl.taps) == 1
    tx, ty = ctrl.taps[0]
    assert int(540 * 0.79) <= tx <= int(540 * 0.84)
    assert int(960 * 0.55) <= ty <= int(960 * 0.62)
    first_dur = ctrl.swipes[0][4]
    _rsx, _rsy, _rex, rey, retry_dur = ctrl.swipes[1]
    assert rey >= int(960 * 0.28)
    assert 115 <= retry_dur <= first_dur


def test_entering_timeout_tap_avoids_chat_zone(config: dict) -> None:
    clock = FakeClock()
    ctrl = FakeController(frame_shape=(960, 540, 3))
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    bot._transition(BotState.ENTERING, "Tapped pill")
    clock.advance(4.6)
    bot.step()

    assert bot.state == BotState.SCANNING
    assert len(ctrl.taps) == 1
    tx, ty = ctrl.taps[0]
    # Must tap clear space BELOW gift-card modal Terms & Conditions (<=0.52) and ABOVE bid box (>=0.65),
    # while staying right of chat/heart (<=421px) and left of toolbar (>=455px).
    assert int(540 * 0.79) <= tx <= int(540 * 0.84)
    assert int(960 * 0.55) <= ty <= int(960 * 0.62)


@pytest.mark.parametrize("mode", [RunMode.HOP, RunMode.STAY])
@pytest.mark.parametrize("next_pill", [PillState.GIFT, PillState.NONE])
def test_single_winner_frame_before_checkmark_completes_cycle(config, mode, next_pill):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config, mode=mode)
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    clock.advance(2.1)
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    vis.banner_status = BannerStatus.NONE
    vis.raw_pill = next_pill
    if next_pill == PillState.GIFT:
        bot.step()  # Wait for the second frame before acting on a possible manual swipe.
        assert bot.state == BotState.VERIFYING_OUTCOME
    clock.advance(4.1)
    bot.step()
    assert bot.state == (BotState.HOPPING if mode == RunMode.HOP else BotState.SCANNING)
    if mode == RunMode.HOP:
        assert "Winner announced" in bot.last_action
    assert bot.stats.giveaways_entered == 1
    assert len(ctrl.taps) == 2


def test_single_winner_frame_preserves_manually_selected_stream(config):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    clock.advance(2.1)
    bot.step()
    vis.banner_status = BannerStatus.NONE
    vis.streamer_handle = "different_store"
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.SCANNING
    assert bot.stats.streams_visited == 2
    assert bot.stats.giveaways_entered == 1
    assert not ctrl.swipes


@pytest.mark.parametrize("confirmed", [False, True])
def test_stream_end_keeps_only_settled_entries(config, confirmed):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    if confirmed:
        vis.raw_pill = PillState.CHECKMARK
        bot.step()
        bot.step()
    vis.banner_status = BannerStatus.STREAM_ENDED
    clock.advance(6.0)
    bot.step()
    assert bot.state == BotState.HOPPING
    assert bot.stats.giveaways_entered == int(confirmed)


def test_verification_reuses_unchanged_banner_until_change_or_refresh(config):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    clock.advance(2.1)
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    vis.ocr_calls.clear()
    for _ in range(8):
        bot.step()
        clock.advance(0.25)
    assert vis.ocr_calls.count("banner") == 2
    assert bot.state == BotState.VERIFYING_OUTCOME
    bot.step()
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    vis.banner_diff = 12.0
    clock.advance(0.25)
    bot.step()
    assert bot.state == BotState.HOPPING
    assert vis.ocr_calls.count("banner") == 4


def test_verification_forces_fresh_banner_on_deadline(config):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    clock.advance(2.1)
    bot.step()
    clock.advance(19.75)
    bot.step()
    vis.ocr_calls.clear()
    vis.banner_status = BannerStatus.STREAM_ENDED
    clock.advance(0.25)
    bot.step()
    assert vis.ocr_calls == ["banner"]
    assert bot.stats.ended_streams_skipped == 1
    assert bot.state == BotState.HOPPING


def test_verification_rechecks_selecting_banner_when_checkmark_returns(config):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    vis.banner_status = BannerStatus.SELECTING_WINNER
    bot.step()
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    vis.ocr_calls.clear()
    vis.banner_status = BannerStatus.NONE
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    assert not vis.ocr_calls
    clock.advance(0.25)
    bot.step()
    assert vis.ocr_calls == ["banner"]
    assert bot.state == BotState.ENTERED_WAITING
    assert not ctrl.swipes


def test_verifying_outcome_waits_20s_and_fast_confirms_returning_checkmark(config: dict) -> None:
    """Break wheels that mask the checkmark for ~15-20s must not lose a returning checkmark to OCR lag."""
    assert float(config["behavior"]["outcome_verify_sec"]) == 20.0
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    vis.ocr_clock = clock
    vis.ocr_cost_sec = 0.8
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Confirmed checkmark -> ENTERED_WAITING -> masked for >= 2s -> VERIFYING_OUTCOME
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING

    vis.raw_pill = PillState.NONE
    clock.advance(2.5)
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME

    # At 15s (past old 14s limit), break wheel may still be finishing -> stay verifying
    clock.advance(15.0)
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME

    # Checkmark returns right near the 20s deadline (t=19.7s): frame 1 skips slow banner OCR so frame 2 confirms cleanly
    clock.advance(19.7 - (clock() - bot.state_entered_at))
    vis.ocr_calls.clear()
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    assert vis.ocr_calls == []

    clock.advance(0.4)  # Now at 20.1s elapsed, frame 2 confirms CHECKMARK and restores ENTERED_WAITING
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    assert len(ctrl.swipes) == 0


def test_verifying_outcome_pending_checkmark_respects_bounded_timeout(config: dict) -> None:
    """A perpetually flickering unconfirmed checkmark past verify_window + 3s must still hop cleanly."""
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    bot._transition(BotState.VERIFYING_OUTCOME, "Checkmark vanished")
    clock.advance(23.5)
    vis.raw_pill = PillState.CHECKMARK
    vis.debouncer.update(PillState.NONE)  # Force raw CHECKMARK without 2-frame confirmation
    bot.step()
    assert bot.state == BotState.HOPPING


def test_active_checkmark_prevents_false_winner_announced_hop(config: dict) -> None:
    """False GIVEAWAY_WINNER OCR from background/chat must not hop while an entered CHECKMARK is active."""
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Confirmed CHECKMARK in ENTERED_WAITING -> background GIVEAWAY_WINNER must be ignored while checkmark stays
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING

    clock.advance(2.0)
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    assert len(ctrl.swipes) == 0

    # Even if already in VERIFYING_OUTCOME, 2 fresh CHECKMARK frames restore ENTERED_WAITING over false banner
    bot._transition(BotState.VERIFYING_OUTCOME, "Brief occlusion")
    bot.step()  # raw=CHECKMARK (confirmed=NONE) -> waits for frame 2
    assert bot.state == BotState.VERIFYING_OUTCOME
    bot.step()  # confirmed=CHECKMARK -> restores ENTERED_WAITING instead of false "Winner announced -> hopping"
    assert bot.state == BotState.ENTERED_WAITING
    assert len(ctrl.swipes) == 0


@pytest.mark.parametrize("via_verify", [False, True])
@pytest.mark.parametrize("destination", ["blocked_host", "comic_shop"])
def test_manual_swipe_to_open_modal_before_confirmation(config, via_verify, destination):
    config["behavior"]["blocked_hosts"] = ["blocked_host"]
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    if via_verify:
        clock.advance(2.5)
        bot.step()
        assert bot.state == BotState.VERIFYING_OUTCOME

    vis.detect_streamer_handle = lambda _: "next_host" if ctrl.swipes else destination
    vis.modal_action = ModalAction.ENTER_BUTTON
    clock.advance(1.6)
    bot.step()
    bot.step()
    if destination == "blocked_host":
        assert bot.stats.blocked_hosts_skipped == 1
        assert len(ctrl.swipes) == 1
        assert ctrl.taps == [(480, 140), (260, 200)]
    else:
        assert bot.stats.streams_visited == 2
        assert bot.state == BotState.ENTERING
        bot.step()
        assert bot.state == BotState.ENTERED_WAITING
        assert not ctrl.swipes


@pytest.mark.parametrize("has_modal", [True, False])
def test_unreadable_host_during_recovery_cannot_reuse_blocklist_result(config, has_modal):
    config["behavior"]["blocked_hosts"] = ["blocked_host"]
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    vis.streamer_handle = None
    vis.modal_action = ModalAction.ENTER_BUTTON if has_modal else ModalAction.NONE
    vis.raw_pill = PillState.NONE if has_modal else PillState.GIFT
    clock.advance(3.2)
    for _ in range(5):
        bot.step()
        clock.advance(1.1)
    assert ctrl.taps == [(480, 140), (260, 200)]
    assert not ctrl.swipes

    vis.detect_streamer_handle = lambda _: "next_host" if ctrl.swipes else "blocked_host"
    clock.advance(3.1)
    bot.step()
    assert bot.stats.blocked_hosts_skipped == 1
    assert len(ctrl.swipes) == 1
    assert len(ctrl.taps) == 2


@pytest.mark.parametrize("finish", ["winner", "timeout", "brief_winner"])
def test_stay_new_giveaway_gets_fresh_retries_after_unconfirmed_entry(config, finish):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config, mode=RunMode.STAY)

    def interrupt_twice():
        vis.modal_action = ModalAction.ENTER_BUTTON
        for _ in range(2):
            clock.advance(1.6)
            bot.step()
            assert bot.state == BotState.ENTERING
            bot.step()
            assert bot.state == BotState.ENTERED_WAITING
        vis.modal_action = ModalAction.NONE

    interrupt_twice()
    clock.advance(2.5)
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    if finish == "timeout":
        clock.advance(20.1)
        bot.step()
    else:
        vis.banner_status = BannerStatus.GIVEAWAY_WINNER
        clock.advance(1.0 if finish == "brief_winner" else 4.1)
        bot.step()
        vis.banner_status = BannerStatus.NONE
        if finish == "brief_winner":
            vis.raw_pill = PillState.GIFT
            bot.step()
            bot.step()
    assert bot.state == BotState.SCANNING
    assert bot.stats.giveaways_entered == (0 if finish == "timeout" else 1)

    # Giveaway two should tolerate a missing modal and two more interrupted taps.
    for action in (ModalAction.NONE, ModalAction.ENTER_BUTTON):
        vis.raw_pill = PillState.GIFT
        bot.step()
        bot.step()
        assert bot.state == BotState.ENTERING
        vis.raw_pill = PillState.NONE
        vis.modal_action = action
        clock.advance(4.6)
        bot.step()
        assert bot.state == (BotState.SCANNING if action == ModalAction.NONE else BotState.ENTERED_WAITING)
    interrupt_twice()
    assert not ctrl.swipes


@pytest.mark.parametrize("via_verify", [False, True])
def test_recovery_detects_region_restriction_without_white_capsule(config, via_verify):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    if via_verify:
        vis.banner_status = BannerStatus.SELECTING_WINNER
        bot.step()
        assert bot.state == BotState.VERIFYING_OUTCOME
        vis.banner_status = BannerStatus.NONE

    def read_modal(frame, allow_full_roi_fallback=True):
        vis.modal_action = ModalAction.REGION_RESTRICTED if allow_full_roi_fallback else ModalAction.NONE
        return StubVision.detect_enter_modal(vis, frame, allow_full_roi_fallback)

    vis.detect_enter_modal = read_modal
    vis.detect_streamer_handle = lambda _: "next_host" if ctrl.swipes else "card_corner"
    clock.advance(0.25)
    bot.step()
    assert not ctrl.swipes
    clock.advance(1.6)
    bot.step()
    assert bot.stats.region_restricted_skipped == 1
    assert bot.stats.giveaways_entered == 0
    assert len(ctrl.swipes) == 1 and ctrl.backs == 0


def test_full_modal_ocr_throttled_across_verification_transition(config):
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)
    vis.detect_enter_modal = Mock(wraps=vis.detect_enter_modal)
    clock.advance(2.2)
    bot.step()
    assert bot.state == BotState.VERIFYING_OUTCOME
    for _ in range(5):
        clock.advance(1.1)
        bot.step()
    full_reads = [call.kwargs["allow_full_roi_fallback"] for call in vis.detect_enter_modal.call_args_list]
    assert full_reads == [True, False, False, False, False, True]
    assert not ctrl.swipes


@pytest.mark.parametrize("via_verify", [False, True])
def test_interrupted_enter_reemerging_modal_retries_instead_of_hopping(config: dict, via_verify: bool) -> None:
    """When a break spin interrupts an Enter tap and the modal reemerges, retry entry instead of hopping."""
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config)

    # Break spin obscures modal (modal_action=NONE) and blocks previous tap
    if via_verify:
        clock.advance(2.5)
        bot.step()
        assert bot.state == BotState.VERIFYING_OUTCOME

    # Break spin finishes and Enter Giveaway modal reemerges -> must retry ENTERING, never hop
    clock.advance(1.6)
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    assert bot.state == BotState.ENTERING
    assert bot.stats.giveaways_entered == 0
    assert len(ctrl.swipes) == 0

    bot.step()  # Re-taps Enter Giveaway
    assert bot.state == BotState.ENTERED_WAITING
    assert bot.stats.giveaways_entered == 1
    vis.modal_action = ModalAction.NONE
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    assert bot.stats.giveaways_entered == 1
    assert len(ctrl.swipes) == 0


@pytest.mark.parametrize("via_verify", [False, True])
@pytest.mark.parametrize("mode", [RunMode.HOP, RunMode.STAY])
def test_interrupted_enter_unconfirmed_gift_rescans_instead_of_cycle_reset(
    config: dict, via_verify: bool, mode: RunMode
) -> None:
    """If an Enter tap never produced a CHECKMARK and GIFT returns on the same host, rescan instead of cycle-reset hopping."""
    bot, ctrl, vis, clock = _tap_enter_without_checkmark(config, mode=mode)
    if via_verify:
        clock.advance(2.5)
        bot.step()
        assert bot.state == BotState.VERIFYING_OUTCOME
    else:
        clock.advance(3.2)

    # Break spin cleared and unentered GIFT pill is visible again (no CHECKMARK was ever observed)
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.SCANNING
    assert bot.stats.giveaways_entered == 0
    assert len(ctrl.swipes) == 0

    # Re-enter cleanly on SCANNING -> ENTERING -> ENTERED_WAITING -> CHECKMARK confirmed
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    vis.modal_action = ModalAction.NONE
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERED_WAITING
    assert bot.stats.giveaways_entered == 1
    assert len(ctrl.swipes) == 0


def test_stay_mode_resets_enter_attempts_after_confirmed_entry_and_caps_retries(config: dict) -> None:
    """Confirmed entry resets per-giveaway retry budget in STAY mode; repeated unconfirmed retries still hop cleanly."""
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    vis.streamer_handle = "break_host"
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.STAY, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    # Giveaway #1 succeeds -> confirmed CHECKMARK must reset _enter_attempts_on_stream
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    vis.modal_action = ModalAction.NONE
    vis.raw_pill = PillState.CHECKMARK
    bot.step()
    bot.step()
    assert bot._enter_attempts_on_stream == 0

    # Giveaway #1 finishes in STAY mode -> back to SCANNING for Giveaway #2
    vis.raw_pill = PillState.NONE
    vis.banner_status = BannerStatus.GIVEAWAY_WINNER
    clock.advance(2.5)
    bot.step()
    clock.advance(4.5)
    bot.step()
    assert bot.state == BotState.SCANNING

    # Giveaway #2 interrupted once in ENTERING (4.5s timeout) -> must return to SCANNING (not hop!)
    vis.banner_status = BannerStatus.NONE
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    assert bot.state == BotState.ENTERING
    vis.raw_pill = PillState.NONE
    clock.advance(4.6)
    bot.step()
    assert bot.state == BotState.SCANNING
    assert len(ctrl.swipes) == 0

    # Repeated unconfirmed entry loops in HOP mode are strictly bounded and hop instead of infinite retries
    bot.set_mode(RunMode.HOP)
    vis.raw_pill = PillState.GIFT
    bot.step()
    bot.step()
    vis.raw_pill = PillState.NONE
    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()
    clock.advance(1.5)
    for _ in range(3):
        if bot.state == BotState.HOPPING:
            break
        bot.step()
        if bot.state == BotState.ENTERING:
            bot.step()
        clock.advance(1.5)
    assert bot.state == BotState.HOPPING
    assert bot.stats.giveaways_entered == 1  # Giveaway #1 stayed counted; unconfirmed Giveaway #2 rolled back
    assert ctrl.backs == 0


def test_entering_single_slow_ocr_frame_checks_fresh_frame_before_timeout(config: dict) -> None:
    """A single slow OCR pass in ENTERING must check a post-OCR frame before tapping neutral space to exit."""
    clock = FakeClock()
    ctrl = FakeController()
    vis = StubVision()
    vis.ocr_clock = clock
    vis.ocr_cost_sec = 5.0
    bot = GiveawayStateMachine(ctrl, vis, config, mode=RunMode.HOP, clock=clock, sleeper=lambda _: None)  # type: ignore[arg-type]

    bot._transition(BotState.ENTERING, "Tapped pill")
    vis.modal_action = ModalAction.NONE
    bot.step()  # Frame 1 captured at state_elapsed=0.0, OCR burns 5.0s -> must not tap neutral yet
    assert bot.state == BotState.ENTERING
    assert ctrl.taps == []

    vis.modal_action = ModalAction.ENTER_BUTTON
    bot.step()  # Fresh frame at state_elapsed=5.0s finds reemerged button and enters!
    assert bot.state == BotState.ENTERED_WAITING
    assert len(ctrl.taps) == 1
