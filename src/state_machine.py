"""Finite-state machine driving Whatnot giveaway scanning, entry, waiting, and hopping."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Optional, Protocol, Tuple

import numpy as np

from src.vision import (
    BannerDetection,
    BannerStatus,
    ModalAction,
    ModalDetection,
    PillDetection,
    PillState,
    VisionDetector,
)

logger = logging.getLogger(__name__)

RELAUNCH_RETRY_SEC = 15.0
RELAUNCH_TIMEOUT_SEC = 30.0


class BotState(str, Enum):
    SCANNING = "SCANNING"
    ENTERING = "ENTERING"
    ENTERED_WAITING = "ENTERED_WAITING"
    VERIFYING_OUTCOME = "VERIFYING_OUTCOME"
    HOPPING = "HOPPING"
    RELAUNCHING = "RELAUNCHING"


class RunMode(str, Enum):
    STAY = "stay"
    HOP = "hop"


class EntryStatus(Enum):
    IDLE = "idle"
    PENDING = "pending"  # Counted provisionally after tapping Enter.
    CONFIRMED = "confirmed"
    COMPLETED = "completed"


class DeviceController(Protocol):
    """Protocol satisfied by AdbClient and test mocks."""

    def screencap(self) -> np.ndarray: ...
    def tap(self, x: int, y: int, jitter_px: int = 5) -> Tuple[int, int]: ...
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 340) -> None: ...
    def back(self) -> None: ...


@dataclass
class BotStats:
    streams_visited: int = 1
    giveaways_entered: int = 0
    buyer_giveaways_skipped: int = 0
    region_restricted_skipped: int = 0
    blocked_hosts_skipped: int = 0
    stalls_recovered: int = 0
    ended_streams_skipped: int = 0
    giftcard_filter_skipped: int = 0


@dataclass
class StepSnapshot:
    state: BotState
    mode: RunMode
    state_elapsed_sec: float
    pill: Optional[PillDetection]
    modal: Optional[ModalDetection]
    banner: Optional[BannerDetection]
    last_action: str
    stats: BotStats


class GiveawayStateMachine:
    """State machine managing Whatnot giveaway lifecycle on a single BlueStacks instance."""

    def __init__(
        self,
        controller: DeviceController,
        vision: VisionDetector,
        config: Dict,
        mode: Optional[RunMode] = None,
        dry_run: bool = False,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        *,
        giftcard_only: bool = False,
    ) -> None:
        self.controller = controller
        self.vision = vision
        self.cfg = config
        self.beh = config["behavior"]
        self.vis_cfg = config["vision"]
        self.hum = config["humanize"]

        default_mode = RunMode(self.beh.get("default_mode", "stay"))
        self.mode: RunMode = mode or default_mode
        self.dry_run = dry_run
        self.giftcard_only = giftcard_only
        self.clock = clock
        self.sleeper = sleeper

        raw_blocked = self.beh.get("blocked_hosts") or []
        if isinstance(raw_blocked, str):
            raw_blocked = [raw_blocked]
        self.blocked_hosts: Tuple[str, ...] = tuple(str(h).strip() for h in raw_blocked if str(h).strip())

        self.state: BotState = BotState.SCANNING
        self.state_entered_at: float = self.clock()
        self.stats = BotStats()
        self.last_action: str = "Initialized"

        self._last_frame: Optional[np.ndarray] = None
        self._last_motion_at: float = self.clock()
        self._last_banner_check_at: float = 0.0
        self._last_homepage_check_at: float = 0.0
        self._last_modal_check_at: float = 0.0
        self._next_full_modal_check_at: float = 0.0
        self._last_prompt_check_at: float = 0.0
        self._last_handle_check_at: float = 0.0
        self._known_stream_handle: Optional[str] = None
        self._stream_handle_checked: bool = False
        self._retry_entry_handle = False
        self._retry_recovery_handle = False
        self.last_input_at: float = 0.0
        self._last_modal_detect: Optional[ModalDetection] = None
        self._last_banner_detect: Optional[BannerDetection] = None
        self._enter_attempts_on_stream: int = 0
        self._retry_gift_card_label = False
        self._entry_status = EntryStatus.IDLE
        self._unconfirmed_retries: int = 0
        self._prompt_dismiss_attempts: int = 0
        self._last_prompt_dismiss_at: float = 0.0
        self._last_poll_dismiss_at: float = 0.0
        self._reset_hops()

    def toggle_mode(self) -> RunMode:
        """Toggle between STAY and HOP cleanly at runtime."""
        self.mode = RunMode.HOP if self.mode == RunMode.STAY else RunMode.STAY
        logger.info("Mode toggled -> %s", self.mode.value.upper())
        self.last_action = f"Mode -> {self.mode.value.upper()}"
        return self.mode

    def set_mode(self, mode: RunMode) -> None:
        self.mode = mode
        logger.info("Mode set -> %s", self.mode.value.upper())

    def _transition(self, new_state: BotState, reason: str) -> None:
        now = self.clock()
        prev_state = self.state
        logger.info("State %s -> %s (%s)", prev_state.value, new_state.value, reason)
        self.state = new_state
        self.state_entered_at = now
        self.last_action = reason
        if new_state in (
            BotState.SCANNING,
            BotState.ENTERED_WAITING,
            BotState.VERIFYING_OUTCOME,
            BotState.HOPPING,
            BotState.RELAUNCHING,
        ):
            self.vision.debouncer.reset()
        if new_state in (BotState.SCANNING, BotState.RELAUNCHING):
            self._last_modal_detect = None
            self._last_banner_detect = None
            self._last_banner_check_at = 0.0
            self._last_homepage_check_at = 0.0
            self._last_modal_check_at = 0.0
            self._last_prompt_check_at = 0.0
        elif new_state == BotState.ENTERING:
            self._retry_gift_card_label = False
            self._last_prompt_check_at = -float("inf")
            self._next_full_modal_check_at = now + 1.5
        elif new_state == BotState.ENTERED_WAITING:
            self._last_prompt_check_at = 0.0
            self._last_modal_check_at = 0.0
            if prev_state != BotState.ENTERED_WAITING:
                self._prompt_dismiss_attempts = 0
        elif new_state == BotState.VERIFYING_OUTCOME:
            self._last_banner_check_at = -float("inf")
            self._last_prompt_check_at = 0.0
            self._last_modal_check_at = 0.0
        elif new_state == BotState.HOPPING:
            self._set_entry_status(EntryStatus.IDLE)
            self._prompt_dismiss_attempts = 0

    def _update_motion(self, frame: np.ndarray, now: float) -> float:
        if self._last_frame is not None:
            diff = self.vision.roi_diff(self._last_frame, frame, "video_center")
            if diff >= float(self.vis_cfg.get("stale_diff_threshold", 1.2)):
                self._last_motion_at = now
        self._last_frame = frame
        return now - self._last_motion_at

    def step(self, frame: Optional[np.ndarray] = None) -> StepSnapshot:
        """Execute one tick of the state machine on a captured frame."""
        now = self.clock()
        if frame is None:
            frame = self.controller.screencap()

        # A crash can interrupt any action, including a pending swipe or Enter tap.
        if self._try_relaunch_whatnot(frame):
            return self._snapshot(None)
        if self.state == BotState.RELAUNCHING:
            if not self._try_open_first_stream(frame) and now - self.state_entered_at >= RELAUNCH_TIMEOUT_SEC:
                # Whatnot may have restored a stream directly. Resume on a fresh frame.
                self._last_motion_at = self.clock()
                self._transition(BotState.SCANNING, "Whatnot launch timeout -> rescanning")
            return self._snapshot(None)

        previous_frame = self._last_frame if self.state == BotState.VERIFYING_OUTCOME else None
        stale_elapsed = self._update_motion(frame, now)
        state_elapsed = now - self.state_entered_at

        pill = self.vision.detect_pill(frame)

        # Periodically check for ended stream if video is completely frozen
        stale_timeout = float(self.beh.get("stale_frame_timeout_sec", 20.0))
        if self.state in (BotState.SCANNING, BotState.ENTERED_WAITING) and stale_elapsed >= stale_timeout:
            if self.vision.detect_stream_ended_full(frame):
                self.stats.ended_streams_skipped += 1
                self._pending_hop_dead = True
                self._transition(BotState.HOPPING, f"Stream ended (stale {stale_elapsed:.1f}s)")
            elif stale_elapsed >= stale_timeout * 1.5:
                self.stats.stalls_recovered += 1
                self._pending_hop_dead = True
                self._transition(BotState.HOPPING, f"Video frozen ({stale_elapsed:.1f}s)")

        if self.state == BotState.SCANNING:
            self._handle_scanning(frame, pill, state_elapsed, now)
        elif self.state == BotState.ENTERING:
            self._handle_entering(frame, pill, state_elapsed)
        elif self.state == BotState.ENTERED_WAITING:
            self._handle_entered_waiting(frame, pill, state_elapsed, now)
        elif self.state == BotState.VERIFYING_OUTCOME:
            self._handle_verifying_outcome(frame, pill, state_elapsed, previous_frame)
        elif self.state == BotState.HOPPING:
            self._handle_hopping(frame)

        return self._snapshot(pill)

    def _snapshot(self, pill: Optional[PillDetection]) -> StepSnapshot:
        return StepSnapshot(
            state=self.state,
            mode=self.mode,
            state_elapsed_sec=self.clock() - self.state_entered_at,
            pill=pill,
            modal=self._last_modal_detect,
            banner=self._last_banner_detect,
            last_action=self.last_action,
            stats=self.stats,
        )

    def _handle_scanning(
        self,
        frame: np.ndarray,
        pill: PillDetection,
        state_elapsed: float,
        now: float,
    ) -> None:
        if self._check_blocked_host(frame, now):
            return
        if self._unconfirmed_retries and self.blocked_hosts and not self._stream_handle_checked:
            # Do not tap through a possible manual swipe while the header is unreadable.
            self._check_scan_timeout(state_elapsed)
            return

        if pill.confirmed_state == PillState.CHECKMARK:
            self._begin_giveaway_wait(frame, "Checkmark already active -> waiting")
            return

        if pill.confirmed_state == PillState.GIFT and pill.gift_center is not None:
            tx, ty = pill.gift_center
            if self.dry_run:
                self.last_action = f"[DRY-RUN] Would tap giveaway pill at ({tx}, {ty})"
                logger.info(self.last_action)
                return
            self._enter_attempts_on_stream += 1
            tapped = self.controller.tap(tx, ty, jitter_px=int(self.hum.get("tap_jitter_px", 5)))
            self._settle_after_input(float(self.beh.get("post_tap_pill_wait_sec", 0.85)))
            self._transition(BotState.ENTERING, f"Tapped gift pill at {tapped}")
            return

        # Fast Sobel poll 'X' close check before slow OCR checks
        if pill.raw_state == PillState.NONE and self._try_dismiss_poll(frame, now):
            return

        # A raw gift/checkmark is awaiting debounce confirmation: skip the slow OCR checks
        # (0.5-7s on live frames) so the confirming frame is processed without delay.
        if pill.raw_state == PillState.NONE and self._run_scanning_ocr_checks(frame, now):
            return

        self._check_scan_timeout(state_elapsed)

    def _check_scan_timeout(self, state_elapsed: float) -> None:
        if self.mode == RunMode.HOP:
            no_givvy_timeout = float(
                self.beh.get("no_giveaway_timeout_hop_sec", self.beh.get("no_giveaway_timeout_sec", 10.0))
            )
        else:
            no_givvy_timeout = float(
                self.beh.get("no_giveaway_timeout_stay_sec", self.beh.get("no_giveaway_timeout_sec", 20.0))
            )
        if state_elapsed >= no_givvy_timeout:
            self._pending_hop_dead = True
            self._transition(BotState.HOPPING, f"No giveaway for {no_givvy_timeout:.0f}s")

    def _read_banner(self, frame: np.ndarray) -> BannerDetection:
        banner = self.vision.detect_banner_status(frame)
        self._last_banner_check_at = self.clock()
        self._last_banner_detect = banner
        return banner

    def _run_scanning_ocr_checks(self, frame: np.ndarray, now: float) -> bool:
        """Run periodic banner / homepage / modal checks. Returns True if it acted or transitioned."""
        # Periodic banner check during scanning (immediate on frame #1 of a stream)
        banner_interval = 0.8 if self.mode == RunMode.HOP else 2.5
        if now - self._last_banner_check_at >= banner_interval:
            banner = self._read_banner(frame)
            if banner.status == BannerStatus.STREAM_ENDED:
                self.stats.ended_streams_skipped += 1
                self._pending_hop_dead = True
                self._transition(BotState.HOPPING, "Stream ended banner detected")
                self._handle_hopping(frame)
                return True
            if self.mode == RunMode.HOP and banner.status in (
                BannerStatus.GIVEAWAY_WINNER,
                BannerStatus.SELECTING_WINNER,
            ):
                self._pending_hop_dead = False
                self._transition(BotState.HOPPING, f"Giveaway ending ({banner.status.value}) -> hopping")
                self._handle_hopping(frame)
                return True

        # Fast white-capsule-only check if pill isn't visible (~1ms when no modal is open)
        if now - self._last_modal_check_at >= 1.5:
            modal = self.vision.detect_enter_modal(frame, allow_full_roi_fallback=False)
            self._last_modal_check_at = self.clock()
            self._last_modal_detect = modal
            if modal.action in (ModalAction.BUYER_ONLY, ModalAction.REGION_RESTRICTED):
                self._skip_ineligible_stream(frame, modal.action)
                return True
            if modal.action == ModalAction.ENTER_BUTTON:
                self._transition(BotState.ENTERING, "Open Enter Giveaway modal detected")
                return True

        # Dismiss blocking 'Another time' prompts (e.g., Verified Buyer to bid) before homepage OCR
        if self._try_dismiss_another_time(frame, next_state=BotState.SCANNING, now=now):
            return True

        # Decoupled homepage recovery check (every 3.0s to avoid extra OCR calls per frame)
        if now - self._last_homepage_check_at >= 3.0:
            return self._try_open_first_stream(frame)
        return False

    def _try_relaunch_whatnot(self, frame: np.ndarray) -> bool:
        """Consume launcher frames without repeating the tap during a slow launch."""
        icon = self.vision.detect_android_homepage(frame)
        if icon is None:
            return False
        if self.state == BotState.RELAUNCHING and self.clock() - self.state_entered_at < RELAUNCH_RETRY_SEC:
            return True
        if self.dry_run:
            self.last_action = f"[DRY-RUN] Android launcher -> would tap Whatnot at {icon}"
            logger.info(self.last_action)
            return True

        tapped = self.controller.tap(*icon, jitter_px=int(self.hum.get("tap_jitter_px", 5)))
        self.last_input_at = self.clock()
        self._last_frame = None
        self._set_entry_status(EntryStatus.IDLE)
        self._reset_stream_handle_state()
        self._reset_hops()
        self._transition(BotState.RELAUNCHING, f"Android launcher -> tapped Whatnot at {tapped}, waiting for Home")
        return True

    def _try_open_first_stream(self, frame: np.ndarray) -> bool:
        first_stream = self.vision.detect_homepage(frame)
        self._last_homepage_check_at = self.clock()
        if first_stream is None:
            return False
        if self.dry_run:
            self.last_action = f"[DRY-RUN] Homepage detected -> would tap first stream at {first_stream}"
            logger.info(self.last_action)
            return True
        tapped = self.controller.tap(*first_stream, jitter_px=int(self.hum.get("tap_jitter_px", 5)))
        self._settle_after_input(float(self.beh.get("post_swipe_settle_sec", 0.9)))
        if self.state == BotState.HOPPING:
            self._advance_ping_pong(hit_top=True)
        self._start_new_stream(f"Homepage detected -> tapped first stream at {tapped}")
        return True

    def _start_new_stream(self, reason: str, cached_handle: Optional[str] = None) -> None:
        """Start fresh after a stream change, whether the user or the bot swiped."""
        self.stats.streams_visited += 1
        self._last_frame = None
        self._last_motion_at = self.clock()
        self._set_entry_status(EntryStatus.IDLE)
        self._prompt_dismiss_attempts = 0
        self._last_prompt_dismiss_at = 0.0
        self._reset_stream_handle_state(cached_handle)
        self._transition(BotState.SCANNING, reason)

    def _reset_stream_handle_state(self, cached_handle: Optional[str] = None) -> None:
        """Allow the blocklist check to reuse an already recognized host."""
        self._known_stream_handle = cached_handle
        self._stream_handle_checked = False
        self._last_handle_check_at = 0.0
        self._last_poll_dismiss_at = 0.0

    def _try_dismiss_poll(self, frame: np.ndarray, now: float) -> bool:
        """Click a live poll's 'X' button once if visible so obscured pills become readable."""
        if now - self._last_poll_dismiss_at < 4.0:
            return False
        pt = self.vision.detect_poll_close(frame)
        if pt is None:
            return False

        self._last_poll_dismiss_at = now
        px, py = pt
        if self.dry_run:
            self.last_action = f"[DRY-RUN] Would tap poll close 'X' at ({px}, {py})"
            logger.info(self.last_action)
            return True

        jitter = min(3, int(self.hum.get("tap_jitter_px", 5)))
        tapped = self.controller.tap(px, py, jitter_px=jitter)
        self._settle_after_input(0.5)
        self.vision.debouncer.reset()
        self._last_frame = None
        self._last_motion_at = self.clock()
        self.last_action = f"Dismissed poll 'X' at {tapped}"
        logger.info(self.last_action)
        return True

    def _check_blocked_host(self, frame: np.ndarray, now: float) -> bool:
        """Immediately skip streams hosted by anyone in behavior.blocked_hosts."""
        if not self.blocked_hosts or self._stream_handle_checked:
            return False

        if self._known_stream_handle is None:
            if now - self._last_handle_check_at < 3.0:
                return False
            self._last_handle_check_at = now
            self._known_stream_handle = self.vision.detect_streamer_handle(frame)

        handle = self._known_stream_handle
        self._stream_handle_checked = handle is not None
        if VisionDetector.is_host_blocked(handle, self.blocked_hosts):
            self.stats.blocked_hosts_skipped += 1
            self._pending_hop_dead = True
            self._transition(BotState.HOPPING, f"Blocked host '@{handle}' skipped -> hopping")
            self._handle_hopping(frame)
            return True
        return False

    def _settle_after_input(self, settle_sec: float) -> None:
        """Wait for the UI to react to a tap/swipe, then gate out frames captured before now."""
        self.sleeper(settle_sec)
        self.last_input_at = self.clock()

    def _tap_neutral(self, frame: np.ndarray, settle_sec: float = 0.3) -> None:
        """Tap empty space below giveaway modals/Terms & Conditions without hitting chat, icons, or bid buttons."""
        h, w = frame.shape[:2]
        self.controller.tap(int(w * 0.815), int(h * 0.58), jitter_px=4)
        self._settle_after_input(settle_sec)

    def _try_dismiss_another_time(
        self,
        frame: np.ndarray,
        next_state: BotState,
        *,
        now: Optional[float] = None,
        keep_entered_at: bool = False,
    ) -> bool:
        """Click 'Another time' if visible so stream overlays/pills become readable again."""
        ts = self.clock() if now is None else now
        if ts - self._last_prompt_check_at < 1.5:
            return False

        prompt = self.vision.detect_another_time_prompt(frame)
        self._last_prompt_check_at = self.clock()
        self._last_modal_detect = prompt
        if prompt.action != ModalAction.ANOTHER_TIME or prompt.button_center is None:
            return False

        if ts - self._last_prompt_dismiss_at > 15.0:
            self._prompt_dismiss_attempts = 0
        self._last_prompt_dismiss_at = ts

        ax, ay = prompt.button_center
        if self.dry_run:
            self.last_action = f"[DRY-RUN] Would tap 'Another time' at ({ax}, {ay})"
            logger.info(self.last_action)
            return True

        if self._prompt_dismiss_attempts >= 3:
            logger.warning(
                "'Another time' prompt persisted after %d taps -> hopping",
                self._prompt_dismiss_attempts,
            )
            self._pending_hop_dead = True
            self._transition(BotState.HOPPING, "Repeated 'Another time' prompt stuck -> hopping")
            self._handle_hopping(frame)
            return True

        self._prompt_dismiss_attempts += 1
        tapped = self.controller.tap(ax, ay, jitter_px=int(self.hum.get("tap_jitter_px", 5)))
        self._settle_after_input(float(self.beh.get("post_dismiss_prompt_wait_sec", 0.6)))
        self._last_frame = None
        self._last_motion_at = self.clock()

        reason = f"Dismissed 'Another time' prompt at {tapped}"
        prev_entered_at = self.state_entered_at
        self._transition(next_state, reason)
        if keep_entered_at:
            self.state_entered_at = prev_entered_at
        self._last_modal_detect = prompt
        self._last_prompt_check_at = self.clock()
        return True

    def _skip_ineligible_stream(self, frame: np.ndarray, action: ModalAction) -> None:
        """Record an ineligible giveaway and swipe directly to the next stream without KEYCODE_BACK."""
        if action == ModalAction.REGION_RESTRICTED:
            self.stats.region_restricted_skipped += 1
            reason = "Region-restricted giveaway ('Only Giveaway') skipped -> hopping"
        else:
            self.stats.buyer_giveaways_skipped += 1
            reason = "Buyer's giveaway ('How to Enter') skipped -> hopping"
        self._pending_hop_dead = True
        self._transition(BotState.HOPPING, reason)
        self._handle_hopping(frame)

    def _skip_unverified_gift_card(self, frame: np.ndarray, reason: str) -> None:
        self.stats.giftcard_filter_skipped += 1
        self._pending_hop_dead = True
        self._transition(BotState.HOPPING, f"{reason} -> hopping")
        self._handle_hopping(frame)

    def _handle_entering(self, frame: np.ndarray, pill: PillDetection, state_elapsed: float = 0.0) -> None:
        if pill.confirmed_state == PillState.CHECKMARK:
            # A checkmark before the Enter tap doesn't establish a new gift card entry.
            if not self.giftcard_only:
                self.stats.giveaways_entered += 1
            self._begin_giveaway_wait(frame, "Checkmark confirmed -> waiting")
            return

        # Check the capsule on every frame. Always try the full region before giving up.
        timed_out = state_elapsed >= 4.5
        full_check = timed_out or self.clock() >= self._next_full_modal_check_at
        modal = self.vision.detect_enter_modal(frame, allow_full_roi_fallback=full_check)
        if full_check:
            self._next_full_modal_check_at = self.clock() + 1.5
        self._last_modal_detect = modal

        if modal.action == ModalAction.ENTER_BUTTON and modal.button_center is not None:
            bx, by = modal.button_center
            if self.giftcard_only and not self.vision.is_gift_card_modal(frame, by, retry=self._retry_gift_card_label):
                if self._retry_gift_card_label:
                    self._skip_unverified_gift_card(frame, "Whatnot Gift Card label not verified on two frames")
                else:
                    # Re-detect both the button and the label on the next capture.
                    self._retry_gift_card_label = True
                    self.last_action = "Rechecking Whatnot Gift Card label on a fresh frame"
                    logger.info(self.last_action)
                return
            if self.dry_run:
                self.last_action = f"[DRY-RUN] Would tap Enter button at ({bx}, {by})"
                logger.info(self.last_action)
                return
            tapped = self.controller.tap(bx, by, jitter_px=int(self.hum.get("tap_jitter_px", 5)))
            self._settle_after_input(float(self.beh.get("post_enter_wait_sec", 1.0)))
            title_note = f" ({modal.title_guess})" if modal.title_guess else ""
            self._begin_giveaway_wait(frame, f"Tapped Enter{title_note} at {tapped}", EntryStatus.PENDING)
            return

        if modal.action in (ModalAction.BUYER_ONLY, ModalAction.REGION_RESTRICTED):
            self._skip_ineligible_stream(frame, modal.action)
            return

        if self._try_dismiss_another_time(frame, next_state=BotState.SCANNING):
            return

        # Modal timeout (~4.5s based on capture time so one slow OCR pass inspects a fresh frame first)
        if timed_out:
            if self.giftcard_only:
                self._skip_unverified_gift_card(frame, "Enter button not found before modal timeout")
                return
            if not self.dry_run:
                self._tap_neutral(frame, settle_sec=0.6)
            if self._enter_attempts_on_stream >= 2:
                self._pending_hop_dead = True
                self._transition(BotState.HOPPING, "Unknown/ineligible modal after retry -> hopping")
            else:
                self._transition(BotState.SCANNING, "Modal button not found -> rescanning")

    def _begin_giveaway_wait(
        self, frame: np.ndarray, reason: str, status: EntryStatus = EntryStatus.CONFIRMED
    ) -> None:
        """Remember the original host without delaying the gift or Enter tap."""
        if self._known_stream_handle is None:
            self._known_stream_handle = self.vision.detect_streamer_handle(frame)
        self._retry_entry_handle = self._known_stream_handle is None
        self._retry_recovery_handle = False
        self._next_full_modal_check_at = self.clock() + 1.5
        self._set_entry_status(status)
        self._transition(BotState.ENTERED_WAITING, reason)

    def _set_entry_status(self, status: EntryStatus, *, retry: bool = False) -> None:
        """Only an abandoned pending tap can undo the provisional entry count."""
        if status == EntryStatus.PENDING and self._entry_status != EntryStatus.PENDING:
            self.stats.giveaways_entered += 1
        elif status == EntryStatus.IDLE and self._entry_status == EntryStatus.PENDING:
            self.stats.giveaways_entered -= 1
        self._entry_status = status
        if status != EntryStatus.PENDING and not retry:
            self._unconfirmed_retries = 0
            self._enter_attempts_on_stream = 0

    def _check_reemerged_enter_modal(self, frame: np.ndarray, pill: PillDetection, now: float) -> bool:
        """Recover when an interrupted Enter modal reemerges before CHECKMARK confirmation."""
        if self._entry_status != EntryStatus.PENDING or pill.raw_state != PillState.NONE:
            return False
        if now - self._last_modal_check_at < 1.0:
            return False
        # Region restrictions can lack a white capsule. Keep the slower OCR on a
        # separate timer so entering VERIFYING_OUTCOME cannot trigger it twice.
        full_check = now >= self._next_full_modal_check_at
        modal = self.vision.detect_enter_modal(frame, allow_full_roi_fallback=full_check)
        self._last_modal_check_at = self.clock()
        if full_check:
            self._next_full_modal_check_at = self._last_modal_check_at + 5.0
        self._last_modal_detect = modal
        if modal.action == ModalAction.ENTER_BUTTON:
            if not self._recheck_giveaway_host(frame):
                self._retry_unconfirmed_entry(modal_open=True)
            return True
        if modal.action in (ModalAction.BUYER_ONLY, ModalAction.REGION_RESTRICTED):
            self._skip_ineligible_stream(frame, modal.action)
            return True
        return False

    def _recheck_giveaway_host(self, frame: np.ndarray) -> bool:
        """Return True when a host change, blocked host or moving header interrupts recovery."""
        previous = self._known_stream_handle
        if previous is None and not self.blocked_hosts:
            return False
        current = self.vision.detect_streamer_handle(frame)
        if current is None:
            if not self._retry_recovery_handle:
                # The header may still be moving. Give it one more fresh frame.
                self._retry_recovery_handle = True
                return True
            self._reset_stream_handle_state()
            return False
        if VisionDetector.handles_match(previous, current) is False:
            self._start_new_stream(f"Stream changed @{previous} -> @{current}, rescanning", current)
            return True

        # Even a fuzzy match can be a different blocked handle.
        self._known_stream_handle = current
        self._stream_handle_checked = False
        return self._check_blocked_host(frame, self.clock())

    def _retry_unconfirmed_entry(self, *, modal_open: bool) -> None:
        if self._unconfirmed_retries >= 2:
            self._pending_hop_dead = True
            self._transition(BotState.HOPPING, "Repeated unconfirmed giveaway entry -> hopping")
            return
        self._set_entry_status(EntryStatus.IDLE, retry=True)
        self._unconfirmed_retries += 1
        if modal_open and (not self.blocked_hosts or self._stream_handle_checked):
            self._transition(BotState.ENTERING, "Enter Giveaway modal reemerged -> retrying entry")
        else:
            self._enter_attempts_on_stream = 0
            self._transition(BotState.SCANNING, "Entry unconfirmed -> rescanning")

    def _handle_gift_reset(self, frame: np.ndarray) -> None:
        """A new gift may belong to a stream the user already swiped to, or an interrupted entry."""
        if self._recheck_giveaway_host(frame):
            return
        if self._entry_status == EntryStatus.PENDING:
            self._retry_unconfirmed_entry(modal_open=False)
        elif self.mode == RunMode.HOP:
            reason = "Winner announced" if self._entry_status == EntryStatus.COMPLETED else "Cycle reset detected"
            self._transition(BotState.HOPPING, f"{reason} -> hopping")
        else:
            self._transition(BotState.SCANNING, "Next giveaway detected -> staying")

    def _handle_entered_waiting(
        self,
        frame: np.ndarray,
        pill: PillDetection,
        state_elapsed: float,
        now: float,
    ) -> None:
        # Check timeout guard first (330s default)
        max_wait = float(self.beh.get("entered_max_wait_sec", 330.0))
        if state_elapsed >= max_wait:
            self.stats.stalls_recovered += 1
            self._transition(BotState.HOPPING, f"Entered wait exceeded {max_wait:.0f}s -> stalled")
            return

        stable_check = pill.raw_state == pill.confirmed_state == PillState.CHECKMARK
        if stable_check and self._entry_status != EntryStatus.CONFIRMED:
            self._set_entry_status(EntryStatus.CONFIRMED)

        # A modal may have obscured the host. Retry once while the checkmark is visible.
        if self._retry_entry_handle and pill.raw_state == PillState.CHECKMARK:
            self._retry_entry_handle = False
            self._known_stream_handle = self.vision.detect_streamer_handle(frame)

        # A brief winner banner can cover the checkmark between scheduled reads.
        # Inspect those frames immediately, even before the pill debouncer catches up.
        banner_interval = 1.5
        if stable_check:
            configured = float(self.beh.get("checkmark_banner_interval_sec", banner_interval))
            banner_interval = max(banner_interval, configured)
        elif self._entry_status == EntryStatus.CONFIRMED and pill.raw_state == PillState.NONE:
            banner_interval = 0.0
        if now - self._last_banner_check_at >= banner_interval:
            banner = self._read_banner(frame)
            winner = banner.status == BannerStatus.GIVEAWAY_WINNER and pill.raw_state != PillState.CHECKMARK
            if winner:
                # The winner may only be visible on the frame that triggers verification.
                self._set_entry_status(EntryStatus.COMPLETED)
            if banner.status == BannerStatus.SELECTING_WINNER or winner:
                self._transition(BotState.VERIFYING_OUTCOME, f"Banner: {banner.status.value}")
                return
            if banner.status == BannerStatus.STREAM_ENDED:
                self.stats.ended_streams_skipped += 1
                self._transition(BotState.HOPPING, "Stream ended while waiting")
                return

        # If checkmark disappears (e.g. covered by Selecting Winner banner, poll, or cycle reset), check overlays
        if pill.raw_state == PillState.NONE and self._try_dismiss_poll(frame, now):
            return
        if pill.raw_state == PillState.NONE and self._try_dismiss_another_time(
            frame, next_state=BotState.ENTERED_WAITING, now=now, keep_entered_at=True
        ):
            return
        if self._check_reemerged_enter_modal(frame, pill, now):
            return
        if pill.raw_state == PillState.NONE and pill.confirmed_state == PillState.NONE and state_elapsed >= 2.0:
            self._transition(BotState.VERIFYING_OUTCOME, "Checkmark vanished -> verifying outcome")
        elif pill.raw_state == pill.confirmed_state == PillState.GIFT and state_elapsed >= 3.0:
            self._handle_gift_reset(frame)

    def _handle_verifying_outcome(
        self,
        frame: np.ndarray,
        pill: PillDetection,
        state_elapsed: float,
        previous_frame: Optional[np.ndarray],
    ) -> None:
        verify_window = float(self.beh.get("outcome_verify_sec", 20.0))
        pending_pill = (
            pill.raw_state in (PillState.CHECKMARK, PillState.GIFT)
            and pill.confirmed_state == PillState.NONE
        )
        if pending_pill and state_elapsed < verify_window + 3.0:
            # Skip slow banner OCR while a returning checkmark or reset gift pill awaits 2-frame confirmation
            return

        # Reuse OCR for at most a second on a quiet banner. Always read on entry,
        # a visible change, a returning pill or the final timeout decision.
        banner = self._last_banner_detect
        quiet_threshold = float(self.vis_cfg.get("stale_diff_threshold", 1.2))
        if (
            banner is None
            or previous_frame is None
            or pill.raw_state != PillState.NONE
            or state_elapsed >= verify_window
            or self.clock() - self._last_banner_check_at >= 1.0
            or self.vision.roi_diff(previous_frame, frame, "banner") >= quiet_threshold
        ):
            banner = self._read_banner(frame)

        if banner.status == BannerStatus.STREAM_ENDED:
            self.stats.ended_streams_skipped += 1
            self._pending_hop_dead = True
            self._transition(BotState.HOPPING, "Stream ended during outcome check")
            return

        # Two fresh post-transition checkmarks prove the entered giveaway is still active
        if banner.status != BannerStatus.SELECTING_WINNER and pill.confirmed_state == PillState.CHECKMARK:
            self._set_entry_status(EntryStatus.CONFIRMED)
            self._transition(BotState.ENTERED_WAITING, "Checkmark restored -> continue waiting")
            return

        if banner.status == BannerStatus.GIVEAWAY_WINNER:
            self._set_entry_status(EntryStatus.COMPLETED)
        if self._entry_status == EntryStatus.COMPLETED:
            if pill.raw_state == pill.confirmed_state == PillState.GIFT:
                self._handle_gift_reset(frame)
                return
            if self.mode == RunMode.HOP:
                self._transition(BotState.HOPPING, "Winner announced -> hopping")
            else:
                # Wait briefly for banner to clear before scanning for next giveaway
                if state_elapsed >= 4.0:
                    self._transition(BotState.SCANNING, "Winner announced -> staying for next")
            return

        if banner.status == BannerStatus.NONE and pill.raw_state == PillState.NONE and self._try_dismiss_poll(
            frame, self.clock()
        ):
            return

        if banner.status == BannerStatus.NONE and self._try_dismiss_another_time(
            frame, next_state=BotState.VERIFYING_OUTCOME, keep_entered_at=True
        ):
            return

        if banner.status == BannerStatus.NONE and self._check_reemerged_enter_modal(frame, pill, self.clock()):
            return

        if pill.raw_state == pill.confirmed_state == PillState.GIFT:
            self._handle_gift_reset(frame)
            return

        if state_elapsed >= verify_window:
            if self.mode == RunMode.HOP:
                self._transition(BotState.HOPPING, "Outcome verified -> hopping")
            else:
                self._set_entry_status(EntryStatus.IDLE)
                self._transition(BotState.SCANNING, "Outcome verified -> staying to scan")

    def _swipe_coords(self, width: int, height: int, direction: str) -> Tuple[int, int, int, int, int]:
        jitter = int(self.hum.get("swipe_jitter_px", 4))
        if direction == "up":
            sx = int(width * float(self.hum.get("swipe_up_start_x", self.hum.get("swipe_start_x", 0.815))))
            ex = int(width * float(self.hum.get("swipe_up_end_x", self.hum.get("swipe_end_x", 0.815))))
            sy = int(height * float(self.hum.get("swipe_up_start_y", 0.29)))
            ey = int(height * float(self.hum.get("swipe_up_end_y", 0.64)))
        else:
            sx = int(width * float(self.hum.get("swipe_start_x", 0.815)))
            ex = int(width * float(self.hum.get("swipe_end_x", 0.815)))
            sy = int(height * float(self.hum.get("swipe_start_y", 0.64)))
            ey = int(height * float(self.hum.get("swipe_end_y", 0.29)))
        sx += random.randint(-jitter, jitter)
        ex += random.randint(-jitter, jitter)
        sy += random.randint(-jitter, jitter)
        ey += random.randint(-jitter, jitter)
        dur = random.randint(
            int(self.hum.get("swipe_duration_min_ms", 135)),
            int(self.hum.get("swipe_duration_max_ms", 175)),
        )
        return sx, sy, ex, ey, dur

    def _reset_hops(self, down_hops: int = 0) -> None:
        self._hop_direction = "down"
        self._hops_in_direction = down_hops
        self._consecutive_dead_up_hops = 0
        self._pending_hop_dead = False

    def _advance_ping_pong(self, hit_top: bool = False) -> None:
        min_down = int(self.beh.get("min_down_hops_before_random", 2))
        up_chance = float(self.beh.get("random_up_chance", 0.50))
        if self.mode != RunMode.HOP or up_chance <= 0.0:
            self._reset_hops()
            return

        if hit_top:
            # Hit top of feed while swiping UP and immediately swiped DOWN once
            self._reset_hops(down_hops=1)
            return

        if self._hop_direction == "down":
            self._hops_in_direction += 1
            self._consecutive_dead_up_hops = 0
        else:
            if self._pending_hop_dead:
                self._consecutive_dead_up_hops += 1
            else:
                self._consecutive_dead_up_hops = 0

        self._pending_hop_dead = False

        if self._consecutive_dead_up_hops >= 3:
            logger.info("3 consecutive dead UP hops -> forcing DOWN")
            self._hop_direction = "down"
            self._consecutive_dead_up_hops = 0
            return

        if self._hops_in_direction < min_down:
            self._hop_direction = "down"
            return

        self._hop_direction = "up" if random.random() < up_chance else "down"

    def _handle_hopping(self, frame: np.ndarray) -> None:
        up_chance = float(self.beh.get("random_up_chance", 0.50))
        direction = self._hop_direction if (self.mode == RunMode.HOP and up_chance > 0.0) else "down"
        if self.dry_run:
            self.last_action = f"[DRY-RUN] Would swipe {direction.upper()} to next stream"
            logger.info(self.last_action)
            self._advance_ping_pong()
            self._reset_stream_handle_state()
            self._transition(BotState.SCANNING, "Dry-run hop complete")
            return

        h, w = frame.shape[:2]
        before_handle = self.vision.detect_streamer_handle(frame)
        sx, sy, ex, ey, dur = self._swipe_coords(w, h, direction)

        self.controller.swipe(sx, sy, ex, ey, duration_ms=dur)
        settle = float(self.beh.get("post_swipe_settle_sec", 0.9))
        extra = random.uniform(
            float(self.hum.get("hop_cooldown_min_sec", 0.2)),
            float(self.hum.get("hop_cooldown_max_sec", 0.6)),
        )
        # Gate opens at settle time (not after the verification OCR below) so frames the grabber
        # captures during that OCR already count toward the next SCANNING step.
        self._settle_after_input(settle + extra)

        # Verify stream changed (handle equality first, pixel diff fallback) or recover homepage
        after_frame = self.controller.screencap()
        if self._try_relaunch_whatnot(after_frame) or self._try_open_first_stream(after_frame):
            return

        after_handle = self.vision.detect_streamer_handle(after_frame)
        same_handle = VisionDetector.handles_match(before_handle, after_handle)
        header_diff = self.vision.roi_diff(frame, after_frame, "streamer_header")
        min_diff = float(self.vis_cfg.get("swipe_change_threshold", 4.5))
        same_stream = same_handle if same_handle is not None else (header_diff < min_diff)

        hit_top = False
        if same_stream:
            if direction == "up":
                # Hit top of feed -> reverse downward immediately
                logger.info(
                    "Reached top of feed while swiping UP (handle=%s->%s, diff=%.2f); switching DOWN",
                    before_handle,
                    after_handle,
                    header_diff,
                )
                hit_top = True
                sx, sy, ex, ey, dur = self._swipe_coords(w, h, "down")
                self.controller.swipe(sx, sy, ex, ey, duration_ms=dur)
                self._settle_after_input(settle)
            else:
                logger.warning(
                    "Stream unchanged after DOWN swipe (handle=%s->%s, diff=%.2f); clearing overlay & retrying swipe",
                    before_handle,
                    after_handle,
                    header_diff,
                )
                self._tap_neutral(frame, settle_sec=0.3)
                retry_ey = max(int(h * 0.285), ey - 10)
                retry_dur = max(115, dur - 20)
                self.controller.swipe(sx, sy, ex, retry_ey, duration_ms=retry_dur)
                self._settle_after_input(settle)

        self._advance_ping_pong(hit_top=hit_top)
        self._start_new_stream(f"Swiped {direction.upper()} to next stream", None if same_stream else after_handle)
