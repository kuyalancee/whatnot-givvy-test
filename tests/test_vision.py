"""Offline vision & OCR tests against all reference screenshots in refs/."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest
import yaml

from src.vision import (
    BannerStatus,
    ModalAction,
    OcrFatalError,
    PillState,
    VisionDetector,
    crop_bluestacks_screenshot,
    roi_to_pixels,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def detector() -> VisionDetector:
    cfg = yaml.safe_load((ROOT / "config.yaml.example").read_text(encoding="utf-8"))
    return VisionDetector(cfg)


def _load_viewport(filename: str):
    img = cv2.imread(str(ROOT / "refs" / filename))
    assert img is not None, f"Missing ref image: {filename}"
    return crop_bluestacks_screenshot(img)


@pytest.mark.parametrize("threads", [None, 2])
def test_ocr_limits_reach_both_onnx_sessions(monkeypatch: pytest.MonkeyPatch, threads) -> None:
    import onnxruntime as ort

    # Observe the actual models, including RapidOCR versions that import the class by name.
    sessions = []
    original = ort.InferenceSession.__init__

    def record_options(session, *args, **kwargs):
        original(session, *args, **kwargs)
        sessions.append(session.get_session_options())

    monkeypatch.setattr(ort.InferenceSession, "__init__", record_options)
    cfg = yaml.safe_load((ROOT / "config.yaml.example").read_text(encoding="utf-8"))
    if threads is None:
        cfg["vision"].pop("ocr_threads", None)
    else:
        cfg["vision"]["ocr_threads"] = threads
    vision = VisionDetector(cfg)
    engine = vision.ocr
    assert vision.ocr is engine
    assert len(sessions) >= 2
    for options in sessions:
        assert options.intra_op_num_threads == (threads or 0)
        assert options.inter_op_num_threads == 1
        assert not options.enable_mem_pattern
        assert not options.enable_cpu_mem_arena


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("unentered_whole_screen.png", PillState.GIFT),
        ("entered_whole_screen.png", PillState.CHECKMARK),
        ("no_giveaways_running.png", PillState.NONE),
    ],
)
def test_window_frame_in_android_coordinates(detector: VisionDetector, filename: str, expected: PillState) -> None:
    from src.adb_client import ScreenSize
    from src.bluestacks_window import android_frame

    # Existing BlueStacks desktop captures include chrome. Only the child surface is sent to CV.
    surface = cv2.cvtColor(_load_viewport(filename), cv2.COLOR_BGR2BGRA)
    frame = android_frame(surface, ScreenSize(540, 960))
    assert frame.shape == (960, 540, 3)
    assert detector.detect_pill(frame, use_debouncer=False).raw_state == expected


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("unentered_whole_screen.png", PillState.GIFT),
        ("gift_card_unentered_whole_screen.png", PillState.GIFT),
        ("540x960_Whole_Screen.png", PillState.GIFT),
        ("540x960_GiftCard_NotEntered.png", PillState.GIFT),
        ("entered_whole_screen.png", PillState.CHECKMARK),
        ("gift_card_entered_whole_screen.png", PillState.CHECKMARK),
        ("540x960_GiftCard_Entered.png", PillState.CHECKMARK),
        ("no_giveaways_running.png", PillState.NONE),
        ("selecting_winner.png", PillState.NONE),
        ("giveaway_winner.png", PillState.NONE),
        ("enter_giveaway_whole_screen.png", PillState.NONE),
        ("unfollowed_host_unentered_giveaway.png", PillState.NONE),
        ("gift_card_enter_whole_screen.png", PillState.NONE),
        ("540x960_GiftCard_Entering.png", PillState.NONE),
        ("buyers_giveaway_whole_screen.png", PillState.NONE),
        ("region_restricted_giveaway.png", PillState.NONE),
        ("gift_card_region_restricted_giveaway.png", PillState.NONE),
        ("FinishedStream_whole_screen.png", PillState.NONE),
        ("VerifiedBuyer_whole_screen.png", PillState.NONE),
        ("poll_position_whole_screen.png", PillState.NONE),
        ("homepage.png", PillState.NONE),
        ("android_homepage.png", PillState.NONE),
    ],
)
def test_pill_detection_across_all_refs(detector: VisionDetector, filename: str, expected: PillState) -> None:
    detector.debouncer.reset()
    frame = _load_viewport(filename)
    det = detector.detect_pill(frame, use_debouncer=False)
    assert det.raw_state == expected, (
        f"{filename}: expected {expected}, got {det.raw_state} "
        f"(gift={det.gift_score:.3f}, check={det.check_score:.3f})"
    )


def _window_crop(filename: str):
    """Restore a top-right crop to its original 540x960 Android coordinates."""
    crop = _load_viewport(filename)
    h, w = crop.shape[:2]
    return cv2.copyMakeBorder(crop, 0, 960 - h, 540 - w, 0, cv2.BORDER_CONSTANT)


def test_expeditionbreaks_checkmark_over_bright_cards(detector: VisionDetector) -> None:
    detector.debouncer.reset()
    frame = _window_crop("expeditionbreaks_checkmark_crop.png")
    first = detector.detect_pill(frame)
    assert first.raw_state == PillState.CHECKMARK
    assert first.confirmed_state == PillState.NONE
    assert detector.detect_pill(frame).confirmed_state == PillState.CHECKMARK


@pytest.mark.parametrize("size", [None, (540, 960)])
def test_checkmark_when_notification_covers_amount(detector: VisionDetector, size) -> None:
    frame = _load_viewport("edge_case_giftcard_flag_3.png")
    if size:
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    detector.debouncer.reset()
    assert detector.detect_pill(frame).confirmed_state == PillState.NONE
    assert detector.detect_pill(frame).confirmed_state == PillState.CHECKMARK


def test_gift_over_bright_cards_and_lookalike(detector: VisionDetector) -> None:
    detector.debouncer.reset()
    assert detector.detect_pill(_window_crop("bright_background_no_gift_crop.png")).raw_state == PillState.NONE
    first = detector.detect_pill(_window_crop("gift_over_bright_cards_crop.png"))
    assert first.raw_state == PillState.GIFT
    assert first.confirmed_state == PillState.NONE
    second = detector.detect_pill(_window_crop("gift_over_bright_cards_21_entries_crop.png"))
    assert second.raw_state == second.confirmed_state == PillState.GIFT
    for detection in (first, second):
        assert detection.gift_center is not None
        x, y = detection.gift_center
        assert 0.75 < x / 540 < 0.94 and 0.14 < y / 960 < 0.22


def test_debouncer_requires_confirm_frames(detector: VisionDetector) -> None:
    detector.debouncer.reset()
    unentered = _load_viewport("unentered_whole_screen.png")
    none_img = _load_viewport("no_giveaways_running.png")

    d1 = detector.detect_pill(unentered, use_debouncer=True)
    assert d1.raw_state == PillState.GIFT
    assert d1.confirmed_state == PillState.NONE  # 1 frame not confirmed yet

    d2 = detector.detect_pill(unentered, use_debouncer=True)
    assert d2.confirmed_state == PillState.GIFT  # 2nd consecutive frame confirms

    d3 = detector.detect_pill(none_img, use_debouncer=True)
    assert d3.confirmed_state == PillState.GIFT  # Single blip doesn't clear confirmed state


@pytest.mark.parametrize(
    "filename,min_y_ratio,max_y_ratio,is_gift_card",
    [
        ("enter_giveaway_whole_screen.png", 0.10, 0.25, False),
        ("unfollowed_host_unentered_giveaway.png", 0.10, 0.25, False),
        ("gift_card_enter_whole_screen.png", 0.24, 0.42, True),
        ("540x960_GiftCard_Entering.png", 0.42, 0.60, True),
    ],
)
def test_enter_modal_detection(
    detector: VisionDetector,
    filename: str,
    min_y_ratio: float,
    max_y_ratio: float,
    is_gift_card: bool,
) -> None:
    frame = _load_viewport(filename)
    modal = detector.detect_enter_modal(frame)
    assert modal.action == ModalAction.ENTER_BUTTON, f"{filename}: got {modal}"
    assert modal.button_center is not None
    y_ratio = modal.button_center[1] / float(frame.shape[0])
    assert min_y_ratio <= y_ratio <= max_y_ratio, f"{filename}: y_ratio={y_ratio:.3f}"
    assert detector.is_gift_card_modal(frame, modal.button_center[1]) is is_gift_card


@pytest.mark.parametrize("size", [None, (540, 960)])
def test_gift_card_label_over_chat(detector: VisionDetector, size) -> None:
    desktop = _load_viewport("edge_case_giftcard_flag_1.png")
    h, w = desktop.shape[:2]
    # Only the Android viewport in this desktop capture, excluding the adjacent terminal.
    x1, y1, x2, y2 = roi_to_pixels([0.0054, 0.0472, 0.2883, 0.9167], w, h)
    frame = desktop[y1:y2, x1:x2]
    if size:
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    modal = detector.detect_enter_modal(frame, allow_full_roi_fallback=False)
    assert modal.action == ModalAction.ENTER_BUTTON
    assert modal.button_center is not None
    # The dim chat ending in "or leafs?" touches the white $5 label.
    assert detector.is_gift_card_modal(frame, modal.button_center[1])


@pytest.mark.parametrize("top_fraction", [0.141, 0.144])
def test_gift_card_label_with_dropped_dollar_sign(detector: VisionDetector, top_fraction: float) -> None:
    desktop = _load_viewport("edge_case_giftcard_flag_2.png")
    # This screenshot clips the top and left edges of the Android viewport.
    # Try two nearby alignments since the exact window origin is missing.
    width = round(desktop.shape[1] * 0.292)
    height = round(width * 16 / 9)
    top, left = round(height * top_fraction), round(width * 0.016)
    visible = desktop[:height - top, :width - left]
    viewport = cv2.copyMakeBorder(visible, top, 0, left, 0, cv2.BORDER_CONSTANT)
    frame = cv2.resize(viewport, (540, 960), interpolation=cv2.INTER_LINEAR)
    modal = detector.detect_enter_modal(frame, allow_full_roi_fallback=False)
    assert modal.action == ModalAction.ENTER_BUTTON
    assert modal.button_center is not None
    assert detector.is_gift_card_modal(frame, modal.button_center[1])
    assert detector.is_gift_card_modal(frame, modal.button_center[1], retry=True)


def test_gift_card_depends_on_label_alone(detector: VisionDetector) -> None:
    frame = _load_viewport("540x960_GiftCard_Entering.png")
    h = frame.shape[0]
    modal = detector.detect_enter_modal(frame)
    assert modal.action == ModalAction.ENTER_BUTTON
    y = modal.button_center[1]
    # Hide the artwork but leave the printed amount and label intact.
    no_art = frame.copy()
    no_art[:round(h * 0.34)] = 0
    assert detector.is_gift_card_modal(no_art, y)
    # Preserve the art and the amount, obscuring only "Whatnot Gift Card".
    frame[round(h * 0.36):round(h * 0.40), round(frame.shape[1] * 0.12):] = 0
    assert not detector.is_gift_card_modal(frame, y)
    assert not detector.is_gift_card_modal(frame, y, retry=True)


@pytest.mark.parametrize("filename,window_width,expected", [
    ("gift_card_enter_whole_screen.png", 480, True),  # Original OCR lost the dollar sign.
    ("gift_card_enter_whole_screen.png", 288, True),  # Original OCR read "Whstnat".
    ("540x960_GiftCard_Entering.png", 225, True),
    ("enter_giveaway_whole_screen.png", 480, False),
    ("unfollowed_host_unentered_giveaway.png", 480, False),
])
def test_gift_card_retry_on_rescaled_window(detector, filename, window_width, expected):
    # Window capture scales a rendered BlueStacks child back to the Android resolution.
    window = cv2.resize(_load_viewport(filename), (window_width, round(window_width * 16 / 9)))
    frame = cv2.resize(window, (540, 960))
    modal = detector.detect_enter_modal(frame, allow_full_roi_fallback=False)
    assert modal.action == ModalAction.ENTER_BUTTON
    assert detector.is_gift_card_modal(frame, modal.button_center[1], retry=True) is expected


@pytest.mark.parametrize("text,expected", [
    ("$15 Whatnot Gift Card", True),
    ("$ 25.00 WHATNOT GiftCard", True),
    ("S5WhatnotGiftCard", True),  # RapidOCR can confuse $ with S.
    ("5WhatnotGiftCard", True),  # Resizing can erase the currency symbol.
    ("5WhatnotGiftCardorleafs?", False),
    ("5 Gift Card", False),
    ("5 Whatnot Gift Card Sleeve", False),
    ("$5", False),
    ("$15 Giveaway", False),
    ("$10 Amazon Gift Card", False),
    ("Whatnot Gift Card", False),
    ("Win a $10 Whatnot Gift Card", False),
    ("$10 Whatnot Gift Card Sleeve", False),
    ("", False),
])
def test_gift_card_requires_complete_label(detector, monkeypatch, text, expected):
    frame = _load_viewport("gift_card_enter_whole_screen.png")
    hits = [([], text, 0.9)] if text else []
    monkeypatch.setattr(detector, "_run_ocr", lambda crop: hits)
    assert detector.is_gift_card_modal(frame, round(frame.shape[0] * 0.30)) is expected
    assert detector.is_gift_card_modal(frame, round(frame.shape[0] * 0.30), retry=True) is expected


@pytest.mark.parametrize("filename,window_width,expected", [
    ("giveaway_winner.png", 250, BannerStatus.GIVEAWAY_WINNER),  # Civeaway Winner
    ("giveaway_winner.png", 400, BannerStatus.GIVEAWAY_WINNER),  # GiveawaywWinner
    ("giveaway_winner.png", 440, BannerStatus.GIVEAWAY_WINNER),  # Giveawaywinner
    ("selecting_winner.png", 430, BannerStatus.SELECTING_WINNER),  # SelectingWinner
])
def test_rescaled_winner_headings(detector, filename, window_width, expected):
    window = cv2.resize(_load_viewport(filename), (window_width, round(window_width * 16 / 9)))
    frame = cv2.resize(window, (540, 960))
    banner = detector.detect_banner_status(frame)
    assert banner.status == expected, banner.ocr_texts


def test_banner_ocr_selecting_and_winner(detector: VisionDetector) -> None:
    sel = detector.detect_banner_status(_load_viewport("selecting_winner.png"))
    assert sel.status == BannerStatus.SELECTING_WINNER, f"Got {sel}"

    win = detector.detect_banner_status(_load_viewport("giveaway_winner.png"))
    assert win.status == BannerStatus.GIVEAWAY_WINNER, f"Got {win}"

    none_b = detector.detect_banner_status(_load_viewport("no_giveaways_running.png"))
    assert none_b.status == BannerStatus.NONE, f"Got {none_b}"

    ended_b = detector.detect_banner_status(_load_viewport("FinishedStream_whole_screen.png"))
    assert ended_b.status == BannerStatus.STREAM_ENDED, f"Got {ended_b}"


def test_buyers_giveaway_how_to_enter_detection(detector: VisionDetector) -> None:
    frame = _load_viewport("buyers_giveaway_whole_screen.png")
    modal = detector.detect_enter_modal(frame, allow_full_roi_fallback=False)
    assert modal.action == ModalAction.BUYER_ONLY, f"Got {modal}"

    none_frame = _load_viewport("no_giveaways_running.png")
    assert detector.detect_enter_modal(none_frame, allow_full_roi_fallback=False).action == ModalAction.NONE


@pytest.mark.parametrize(
    "filename",
    [
        "region_restricted_giveaway.png",
        "gift_card_region_restricted_giveaway.png",
    ],
)
def test_region_restricted_giveaway_detection(detector: VisionDetector, filename: str) -> None:
    frame = _load_viewport(filename)
    modal = detector.detect_enter_modal(frame)
    assert modal.action == ModalAction.REGION_RESTRICTED, f"{filename}: got {modal}"


def test_verified_buyer_another_time_detection(detector: VisionDetector) -> None:
    frame = _load_viewport("VerifiedBuyer_whole_screen.png")
    det = detector.detect_another_time_prompt(frame)
    assert det.action == ModalAction.ANOTHER_TIME, f"Got {det}"
    assert det.button_center is not None
    assert det.button_box is not None
    h, w = frame.shape[:2]
    x_ratio = det.button_center[0] / float(w)
    y_ratio = det.button_center[1] / float(h)
    assert 0.04 <= x_ratio <= 0.45, f"x_ratio={x_ratio:.3f}"
    assert 0.84 <= y_ratio <= 0.93, f"y_ratio={y_ratio:.3f}"

    for clean_name in (
        "no_giveaways_running.png",
        "unentered_whole_screen.png",
        "540x960_Whole_Screen.png",
        "FinishedStream_whole_screen.png",
        "homepage.png",
    ):
        other = detector.detect_another_time_prompt(_load_viewport(clean_name))
        assert other.action == ModalAction.NONE, f"{clean_name}: got {other}"


def test_another_time_detection_handles_split_ocr_tokens(
    detector: VisionDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _load_viewport("VerifiedBuyer_whole_screen.png")
    split_hits = [
        ([[60.0, 50.0], [135.0, 50.0], [135.0, 74.0], [60.0, 74.0]], "Another", 0.98),
        ([[140.0, 50.0], [198.0, 50.0], [198.0, 74.0], [140.0, 74.0]], "time", 0.97),
    ]
    monkeypatch.setattr(detector, "_run_ocr", lambda _img: split_hits)
    det = detector.detect_another_time_prompt(frame)
    assert det.action == ModalAction.ANOTHER_TIME
    assert det.button_center is not None
    assert det.button_box is not None


@pytest.mark.parametrize(
    "size,small_window", [(None, False), ((540, 960), False), ((900, 1600), False), ((540, 960), True)]
)
def test_android_homepage_finds_whatnot_icon(detector: VisionDetector, size, small_window: bool) -> None:
    frame = _load_viewport("android_homepage.png")
    if small_window:
        # Window capture maps a small BlueStacks surface back to Android input coordinates.
        frame = cv2.resize(frame, (224, 398), interpolation=cv2.INTER_AREA)
    if size:
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    h, w = frame.shape[:2]
    point = detector.detect_android_homepage(frame)
    assert point is not None
    assert 0.77 <= point[0] / w <= 0.82
    assert 0.16 <= point[1] / h <= 0.20


def test_android_homepage_follows_moved_icon(detector: VisionDetector) -> None:
    frame = _load_viewport("android_homepage.png")
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi_to_pixels([0.70, 0.13, 0.20, 0.13], w, h)
    offset = round(0.30 * w)
    frame[y1:y2, x1 - offset:x2 - offset] = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = 0
    point = detector.detect_android_homepage(frame)
    assert point is not None
    assert 0.47 <= point[0] / w <= 0.52
    assert 0.16 <= point[1] / h <= 0.20


@pytest.mark.parametrize("missing", [[0, 0, 1, 0.11], [0.70, 0.13, 0.20, 0.09], [0.70, 0.22, 0.20, 0.04]])
def test_android_homepage_requires_launcher_icon_and_label(detector: VisionDetector, missing) -> None:
    frame = _load_viewport("android_homepage.png")
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi_to_pixels(missing, w, h)
    frame[y1:y2, x1:x2] = 0
    assert detector.detect_android_homepage(frame) is None


@pytest.mark.parametrize("filename", ["homepage.png", "unentered_whole_screen.png", "no_giveaways_running.png"])
def test_android_homepage_ignores_whatnot(detector: VisionDetector, filename: str) -> None:
    assert detector.detect_android_homepage(_load_viewport(filename)) is None


def test_homepage_detector_ignores_live_streams(detector: VisionDetector) -> None:
    assert detector.detect_homepage(_load_viewport("unentered_whole_screen.png")) is None
    assert detector.detect_homepage(_load_viewport("no_giveaways_running.png")) is None
    assert detector.detect_homepage(_load_viewport("android_homepage.png")) is None


@pytest.mark.parametrize("filename", ["readmepic.png", "540x960_Whole_Screen.png"])
def test_homepage_detector_exits_after_chat_ocr_when_spaces_dropped(
    detector: VisionDetector, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    """RapidOCR often reads the chat bar as 'Saysomething.'; the live-stream guard must still
    short-circuit after one OCR pass instead of running the slow navigation check."""
    calls = []
    original = detector._run_ocr

    def counting_ocr(img):
        hits = original(img)
        calls.append([txt for _, txt, _ in hits])
        return hits

    monkeypatch.setattr(detector, "_run_ocr", counting_ocr)
    assert detector.detect_homepage(_load_viewport(filename)) is None
    assert any("saysomething" in t.lower().replace(" ", "") for t in calls[0]), (
        f"precondition ({filename}): chat OCR was {calls[0]!r}"
    )
    assert len(calls) == 1, f"{filename}: expected 1 OCR pass, got {len(calls)}"


def test_homepage_detector_finds_first_stream(detector: VisionDetector) -> None:
    frame = _load_viewport("homepage.png")
    pt = detector.detect_homepage(frame)
    assert pt is not None
    h, w = frame.shape[:2]
    assert int(w * 0.10) <= pt[0] <= int(w * 0.42)
    assert int(h * 0.45) <= pt[1] <= int(h * 0.73)


def test_homepage_waits_for_first_stream_to_load(detector: VisionDetector) -> None:
    frame = _load_viewport("homepage.png")
    h, w = frame.shape[:2]
    # The navigation, category tabs and second stream can appear before the first card.
    frame[round(h * 0.33):round(h * 0.90), :w // 2] = 30
    assert detector.detect_homepage(frame) is None


@pytest.mark.parametrize(
    "filename,expected_handle",
    [
        ("unentered_whole_screen.png", "endless_one_piece"),
        ("entered_whole_screen.png", "endless_one_piece"),
        ("giveaway_winner.png", "redlinepulls"),
        ("buyers_giveaway_whole_screen.png", "redlinepulls"),
        ("gift_card_enter_whole_screen.png", "sumosell"),
        ("selecting_winner.png", "fishbankstcg"),
        ("540x960_Whole_Screen.png", "pahtec"),
        ("540x960_GiftCard_NotEntered.png", "grabtronics"),
    ],
)
def test_detect_streamer_handle(detector: VisionDetector, filename: str, expected_handle: str) -> None:
    frame = _load_viewport(filename)
    handle = detector.detect_streamer_handle(frame)
    assert handle == expected_handle, f"{filename}: got {handle!r}"


def test_is_host_blocked_handles_formatting_and_truncation(detector: VisionDetector) -> None:
    assert VisionDetector.is_host_blocked("redlinepulls", ["@RedlinePulls"]) is True
    assert VisionDetector.is_host_blocked("endlessonepiece", ["endless_one_piece"]) is True
    assert VisionDetector.is_host_blocked("pokecards1", ["pokecards2"]) is False
    assert VisionDetector.is_host_blocked(None, ["redlinepulls"]) is False
    assert VisionDetector.is_host_blocked("redlinepulls", []) is False

    # Real UI ellipsis truncation (e.g., 'akagami_no_ke...' on VerifiedBuyer screenshot)
    trunc_handle = detector.detect_streamer_handle(_load_viewport("VerifiedBuyer_whole_screen.png"))
    assert trunc_handle is not None
    assert VisionDetector.is_host_blocked(trunc_handle, ["akagami_no_kendama"]) is True
    assert VisionDetector.is_host_blocked(trunc_handle, ["akagami_no_ke..."]) is True
    assert VisionDetector.is_host_blocked(trunc_handle, ["someone_else"]) is False


def test_poll_close_x_detection(detector: VisionDetector) -> None:
    frame = _load_viewport("poll_position_whole_screen.png")
    pt = detector.detect_poll_close(frame)
    assert pt is not None
    h, w = frame.shape[:2]
    assert 0.84 <= pt[0] / float(w) <= 0.93
    assert 0.14 <= pt[1] / float(h) <= 0.21

    for clean_name in (
        "unentered_whole_screen.png",
        "gift_card_unentered_whole_screen.png",
        "540x960_Whole_Screen.png",
        "FinishedStream_whole_screen.png",
        "VerifiedBuyer_whole_screen.png",
        "homepage.png",
    ):
        assert detector.detect_poll_close(_load_viewport(clean_name)) is None, clean_name


def test_run_ocr_recovers_after_inference_error(detector: VisionDetector) -> None:
    class FlakyOcr:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, _img):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("ONNXRuntime inferece failed.")
            return [], None

    original_ocr = detector._ocr_engine
    flaky = FlakyOcr()
    detector._ocr_engine = flaky
    try:
        dummy = _load_viewport("no_giveaways_running.png")[:64, :64]
        assert detector._run_ocr(dummy) == []
        assert detector._ocr_engine is None  # Engine reset so next call rebuilds cleanly
        detector._ocr_engine = flaky
        assert detector._run_ocr(dummy) == []
        assert detector._consecutive_ocr_failures == 0
    finally:
        detector._ocr_engine = original_ocr
        detector._consecutive_ocr_failures = 0


def test_run_ocr_reraises_out_of_memory_immediately(detector: VisionDetector) -> None:
    """OOM / 'bad allocation' must propagate immediately so main() exits cleanly instead of segfaulting."""

    class OomOcr:
        def __call__(self, _img):
            raise RuntimeError(
                "[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Load model from ch_PP-OCRv3_rec_infer.onnx "
                "failed:Failed to load model with error: bad allocation"
            )

    original_ocr = detector._ocr_engine
    oom_engine = OomOcr()
    detector._ocr_engine = oom_engine
    try:
        dummy = _load_viewport("no_giveaways_running.png")[:64, :64]
        with pytest.raises(RuntimeError, match="bad allocation"):
            detector._run_ocr(dummy)
        assert detector._ocr_engine is oom_engine  # Do not drop session and force another OOM reload
    finally:
        detector._ocr_engine = original_ocr
        detector._consecutive_ocr_failures = 0


def test_run_ocr_stops_after_consecutive_failures(detector: VisionDetector) -> None:
    """Repeated non-OOM ONNX errors must stop resetting after 3 consecutive failures instead of looping."""

    class AlwaysFailOcr:
        def __call__(self, _img):
            raise RuntimeError("ONNXRuntime inferece failed.")

    original_ocr = detector._ocr_engine
    fail_engine = AlwaysFailOcr()
    try:
        dummy = _load_viewport("no_giveaways_running.png")[:64, :64]
        detector._consecutive_ocr_failures = 0
        for _ in range(2):
            detector._ocr_engine = fail_engine
            assert detector._run_ocr(dummy) == []
            assert detector._ocr_engine is None
        detector._ocr_engine = fail_engine
        with pytest.raises(OcrFatalError, match="ONNXRuntime inferece failed"):
            detector._run_ocr(dummy)
    finally:
        detector._ocr_engine = original_ocr
        detector._consecutive_ocr_failures = 0


def test_enter_modal_fallback_ignores_chat_chatter(
    detector: VisionDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no white modal capsule is open, chat messages mentioning 'enter giveaway' must not be tapped."""
    frame = _load_viewport("no_giveaways_running.png")
    chat_hits = [
        ([[40.0, 120.0], [320.0, 120.0], [320.0, 150.0], [40.0, 150.0]], "@bob can u enter giveaway", 0.96),
        ([[40.0, 170.0], [340.0, 170.0], [340.0, 200.0], [40.0, 200.0]], "did anyone enter givvy?", 0.95),
        ([[40.0, 220.0], [300.0, 220.0], [300.0, 250.0], [40.0, 250.0]], "cant enter the giveaway", 0.95),
    ]
    monkeypatch.setattr(detector, "_run_ocr", lambda _img: chat_hits)
    modal = detector.detect_enter_modal(frame, allow_full_roi_fallback=True)
    assert modal.action == ModalAction.NONE

    cta_hits = [
        ([[140.0, 320.0], [380.0, 320.0], [380.0, 360.0], [140.0, 360.0]], "Enter Giveaway", 0.99),
    ]
    monkeypatch.setattr(detector, "_run_ocr", lambda _img: cta_hits)
    clean_modal = detector.detect_enter_modal(frame, allow_full_roi_fallback=True)
    assert clean_modal.action == ModalAction.ENTER_BUTTON
    assert clean_modal.button_center is not None


@pytest.mark.parametrize("width,height", [(540, 960), (900, 1600)])
def test_modal_fallback_maps_capped_ocr_to_android_pixels(detector, monkeypatch, width, height) -> None:
    # Use a viewport without white capsules so the full ROI fallback handles the synthetic OCR hit.
    frame = cv2.resize(_load_viewport("no_giveaways_running.png"), (width, height))

    def centered_cta(image):
        h, w = image.shape[:2]
        assert max(h, w) == 960
        box = [[w * x, h * y] for x, y in [(0.3, 0.45), (0.7, 0.45), (0.7, 0.55), (0.3, 0.55)]]
        return [(box, "Enter Giveaway", 0.99)]

    monkeypatch.setattr(detector, "_run_ocr", centered_cta)
    result = detector.detect_enter_modal(frame)
    assert result.action == ModalAction.ENTER_BUTTON
    x, y, w, h = detector.rois["enter_modal"]
    assert result.button_center == pytest.approx(((x + w / 2) * width, (y + h / 2) * height), abs=1.5)


def test_detect_banner_status_ignores_split_tokens_and_chat_questions(
    detector: VisionDetector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unrelated 'Giveaway' + 'winner' fragments or chat questions must not fake GIVEAWAY_WINNER."""
    frame = _load_viewport("no_giveaways_running.png")

    split_hits = [
        ([[400.0, 120.0], [490.0, 120.0], [490.0, 145.0], [400.0, 145.0]], "Giveaway", 0.99),
        ([[80.0, 160.0], [260.0, 160.0], [260.0, 185.0], [80.0, 185.0]], "winner", 0.96),
    ]
    monkeypatch.setattr(detector, "_run_ocr", lambda _img: split_hits)
    assert detector.detect_banner_status(frame).status == BannerStatus.NONE

    chat_hits = [
        ([[60.0, 200.0], [320.0, 200.0], [320.0, 225.0], [60.0, 225.0]], "who won the giveaway?", 0.95),
        ([[60.0, 230.0], [320.0, 230.0], [320.0, 255.0], [60.0, 255.0]], "i never won the giveaway", 0.95),
        ([], "giveawaywinner?", 0.96),
        ([], "next giveawaywinner is me", 0.98),
    ]
    monkeypatch.setattr(detector, "_run_ocr", lambda _img: chat_hits)
    assert detector.detect_banner_status(frame).status == BannerStatus.NONE

    winner_hits = [
        ([[180.0, 70.0], [340.0, 70.0], [340.0, 95.0], [180.0, 95.0]], "Giveaway Winner", 0.99),
        ([[160.0, 105.0], [360.0, 105.0], [360.0, 130.0], [160.0, 130.0]], "user won the giveaway!", 0.98),
    ]
    monkeypatch.setattr(detector, "_run_ocr", lambda _img: winner_hits)
    assert detector.detect_banner_status(frame).status == BannerStatus.GIVEAWAY_WINNER
