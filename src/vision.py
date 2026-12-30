"""Computer vision & OCR detectors for Whatnot giveaways in BlueStacks."""

from __future__ import annotations

import gc
import logging
import re
import threading
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)
_ocr_init_lock = threading.Lock()


class PillState(str, Enum):
    NONE = "none"
    GIFT = "gift"
    CHECKMARK = "checkmark"


class ModalAction(str, Enum):
    NONE = "none"
    ENTER_BUTTON = "enter_button"
    BUYER_ONLY = "buyer_only"
    REGION_RESTRICTED = "region_restricted"
    ANOTHER_TIME = "another_time"


class BannerStatus(str, Enum):
    NONE = "none"
    SELECTING_WINNER = "selecting_winner"
    GIVEAWAY_WINNER = "giveaway_winner"
    STREAM_ENDED = "stream_ended"


class OcrFatalError(RuntimeError):
    """Raised when RapidOCR fails repeatedly without recovery."""


def is_out_of_memory(exc: BaseException) -> bool:
    """True if `exc` (or anything in its cause/context chain) is an allocation failure."""
    markers = ("bad allocation", "unable to allocate", "insufficient memory")
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        msg = str(cur).lower()
        if isinstance(cur, MemoryError) or any(tok in msg for tok in markers):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


@dataclass(frozen=True)
class _PillGlyphs:
    gifts: List[np.ndarray]
    checks: List[np.ndarray]
    white_gifts: List[np.ndarray]
    white_checks: List[np.ndarray]


@dataclass(frozen=True)
class PillDetection:
    raw_state: PillState
    confirmed_state: PillState
    gift_score: float
    check_score: float
    gift_center: Optional[Tuple[int, int]]
    check_center: Optional[Tuple[int, int]]
    roi_box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class ModalDetection:
    action: ModalAction
    button_center: Optional[Tuple[int, int]]
    button_box: Optional[Tuple[int, int, int, int]]
    ocr_texts: List[str]
    title_guess: Optional[str] = None


@dataclass(frozen=True)
class BannerDetection:
    status: BannerStatus
    ocr_texts: List[str]
    roi_box: Tuple[int, int, int, int]


def crop_bluestacks_screenshot(img: np.ndarray) -> np.ndarray:
    """Strip BlueStacks window chrome (top titlebar + right toolbar) from desktop PNGs.

    Intended for offline testing against Windows screenshots like refs/*.png (~582x1000).
    If the image already looks like a 9:16 Android framebuffer, returns it unchanged.
    """
    h, w = img.shape[:2]
    aspect = w / float(h)
    # Pure 9:16 portrait is ~0.5625; BlueStacks frame with chrome is slightly wider (~0.582)
    # and has a ~49px top bar and ~47px right bar at 1000px height.
    if 0.575 <= aspect <= 0.62 and h >= 700:
        top = int(round(h * 0.049))
        right = int(round(w * (535.0 / 582.0)))
        return img[top:h, 0:right]
    return img


def roi_to_pixels(roi_norm: List[float], width: int, height: int) -> Tuple[int, int, int, int]:
    """Convert normalized [x, y, w, h] into clamped (x1, y1, x2, y2) pixel bounds."""
    nx, ny, nw, nh = roi_norm
    x1 = max(0, min(width - 1, int(round(nx * width))))
    y1 = max(0, min(height - 1, int(round(ny * height))))
    x2 = max(x1 + 1, min(width, int(round((nx + nw) * width))))
    y2 = max(y1 + 1, min(height, int(round((ny + nh) * height))))
    return x1, y1, x2, y2


def _white_intensity(bgr: np.ndarray) -> np.ndarray:
    """Keep gradations of white while suppressing colorful edges behind the glyph."""
    b, g, r = cv2.split(bgr)
    return cv2.subtract(cv2.min(cv2.min(b, g), r), 150)


def sobel_magnitude(image: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude from a BGR or single-channel crop."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def preprocess_for_ocr(bgr: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Upscale small crops and enhance local contrast (CLAHE) for OCR on dark overlays."""
    h, w = bgr.shape[:2]
    max_dim = max(h, w)
    if scale > 1.0 and max_dim * scale > 960.0:
        scale = max(1.0, 960.0 / float(max(1, max_dim)))
    if abs(scale - 1.0) > 0.05:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class FrameDebouncer:
    """Requires N consecutive identical non-NONE states (or N NONEs) to confirm transitions."""

    def __init__(self, confirm_frames: int = 2) -> None:
        self.confirm_frames = max(1, confirm_frames)
        self._history: Deque[PillState] = deque(maxlen=self.confirm_frames)
        self._confirmed: PillState = PillState.NONE

    def reset(self) -> None:
        self._history.clear()
        self._confirmed = PillState.NONE

    def update(self, raw_state: PillState) -> PillState:
        self._history.append(raw_state)
        if len(self._history) == self.confirm_frames and all(s == raw_state for s in self._history):
            self._confirmed = raw_state
        return self._confirmed


class VisionDetector:
    """Encapsulates Sobel template matching, white-capsule detection, and RapidOCR."""

    def __init__(self, config: Dict) -> None:
        self.cfg = config
        vision_cfg = config["vision"]
        bs_cfg = config.get("bluestacks", {})

        self.refs_dir = Path(vision_cfg.get("refs_dir", "refs"))
        self.native_refs_dir = Path(vision_cfg.get("native_refs_dir", "refs/native"))
        self.ref_viewport_width = int(bs_cfg.get("ref_viewport_width", 535))

        self.gift_threshold = float(vision_cfg.get("gift_sobel_threshold", 0.68))
        self.check_threshold = float(vision_cfg.get("check_sobel_threshold", 0.60))
        self.poll_threshold = float(vision_cfg.get("poll_sobel_threshold", 0.65))
        self.glyph_scales = [float(s) for s in vision_cfg.get("glyph_scales", [1.0, 1.65])]
        self.ocr_threads = max(0, int(vision_cfg.get("ocr_threads", 0)))
        self.rois = vision_cfg["rois"]

        self.debouncer = FrameDebouncer(int(vision_cfg.get("confirm_frames", 2)))
        self._ocr_engine = None  # Lazy-loaded to keep non-OCR startup instant
        self._consecutive_ocr_failures = 0

        self._gift_glyph, self._gift_base_w, self._gift_is_native = self._load_glyph_template(
            native_name="gift_glyph.png",
            fallback_name="not_entered_gift_icon.png",
            fallback_crop=(22, 50, 4, 32),  # y1, y2, x1, x2 inside 81x54 pill
        )
        self._check_glyph, self._check_base_w, self._check_is_native = self._load_glyph_template(
            native_name="check_glyph.png",
            fallback_name="entered_checkmark.png",
            fallback_crop=(24, 54, 6, 34),  # y1, y2, x1, x2 inside 87x58 pill
        )
        self._poll_glyph: Optional[np.ndarray] = None
        self._poll_base_w: int = self.ref_viewport_width
        poll_path = self.refs_dir / "poll_close_x.png"
        if poll_path.exists():
            poll_img = cv2.imread(str(poll_path))
            if poll_img is not None:
                self._poll_glyph = poll_img
        self._scaled_cache: Dict[int, _PillGlyphs] = {}
        self._poll_scaled_cache: Dict[int, List[np.ndarray]] = {}

    def _load_glyph_template(
        self,
        native_name: str,
        fallback_name: str,
        fallback_crop: Tuple[int, int, int, int],
    ) -> Tuple[np.ndarray, int, bool]:
        native_path = self.native_refs_dir / native_name
        if native_path.exists():
            img = cv2.imread(str(native_path))
            if img is None:
                raise FileNotFoundError(f"Failed to read native template: {native_path}")
            # Native templates may store optional metadata or use current viewport; check companion meta if any
            meta_path = self.native_refs_dir / "meta.txt"
            base_w = self.ref_viewport_width
            if meta_path.exists():
                m = re.search(r"viewport_width=(\d+)", meta_path.read_text(encoding="utf-8"))
                if m:
                    base_w = int(m.group(1))
            logger.info("Loaded native glyph template: %s (base_w=%d)", native_path, base_w)
            return img, base_w, True

        fallback_path = self.refs_dir / fallback_name
        img = cv2.imread(str(fallback_path))
        if img is None:
            raise FileNotFoundError(
                f"Reference template not found: {fallback_path} (and no {native_path})"
            )
        y1, y2, x1, x2 = fallback_crop
        glyph = img[y1:y2, x1:x2]
        logger.info("Loaded cropped glyph from %s -> shape %s", fallback_path, glyph.shape)
        return glyph, self.ref_viewport_width, False

    @staticmethod
    def _scale_sobel_glyph(tmpl: np.ndarray, base_w: int, viewport_width: int, mult: float) -> np.ndarray:
        scale = (viewport_width / float(base_w)) * mult
        if abs(scale - 1.0) > 0.02:
            interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            resized = cv2.resize(
                tmpl,
                (max(8, int(round(tmpl.shape[1] * scale))), max(8, int(round(tmpl.shape[0] * scale)))),
                interpolation=interp,
            )
        else:
            resized = tmpl
        return sobel_magnitude(resized)

    def _get_sobel_glyphs(self, viewport_width: int) -> _PillGlyphs:
        if viewport_width in self._scaled_cache:
            return self._scaled_cache[viewport_width]

        scales = [1.0] if (self._gift_is_native and self._check_is_native) else self.glyph_scales

        def scaled(glyph: np.ndarray, base_w: int) -> List[np.ndarray]:
            return [self._scale_sobel_glyph(glyph, base_w, viewport_width, mult) for mult in scales]

        glyphs = _PillGlyphs(
            gifts=scaled(self._gift_glyph, self._gift_base_w),
            checks=scaled(self._check_glyph, self._check_base_w),
            white_gifts=scaled(_white_intensity(self._gift_glyph), self._gift_base_w),
            white_checks=scaled(_white_intensity(self._check_glyph), self._check_base_w),
        )
        self._scaled_cache[viewport_width] = glyphs
        return glyphs

    def _get_poll_sobel_glyphs(self, viewport_width: int) -> List[np.ndarray]:
        if viewport_width in self._poll_scaled_cache:
            return self._poll_scaled_cache[viewport_width]
        if self._poll_glyph is None:
            return []
        templates = [
            self._scale_sobel_glyph(self._poll_glyph, self._poll_base_w, viewport_width, mult)
            for mult in (0.65, 0.85, 1.0)
        ]
        self._poll_scaled_cache[viewport_width] = templates
        return templates

    @property
    def ocr(self):
        if self._ocr_engine is not None:
            return self._ocr_engine
        with _ocr_init_lock:
            if self._ocr_engine is not None:
                return self._ocr_engine
            import onnxruntime as ort
            from rapidocr_onnxruntime import RapidOCR, utils

            # RapidOCR imports InferenceSession by name. Scope the override to its own
            # binding (utils in 1.2.3, utils.infer_engine in later releases).
            backend = getattr(utils, "infer_engine", utils)
            orig_session = backend.InferenceSession

            def _lean_session(path_or_bytes, sess_options=None, *args, **kwargs):
                opts = sess_options or ort.SessionOptions()
                opts.intra_op_num_threads = self.ocr_threads
                opts.inter_op_num_threads = 1
                opts.enable_cpu_mem_arena = False
                opts.enable_mem_pattern = False
                return orig_session(path_or_bytes, opts, *args, **kwargs)

            backend.InferenceSession = _lean_session
            try:
                # Cap longest side to prevent 736x3424 ConvTranspose spikes.
                self._ocr_engine = RapidOCR(
                    det_model_path=None,
                    det_limit_type="max",
                    det_limit_side_len=960,
                    use_angle_cls=False,
                )
            finally:
                backend.InferenceSession = orig_session
        return self._ocr_engine

    def _run_ocr(self, bgr: np.ndarray) -> List[Tuple[List[List[float]], str, float]]:
        try:
            result, _ = self.ocr(bgr)
        except Exception as exc:
            # Propagate OS allocation failures immediately instead of looping ONNX model reloads into SIGSEGV.
            if is_out_of_memory(exc):
                raise
            self._consecutive_ocr_failures += 1
            logger.warning("RapidOCR inference failed (%s); resetting OCR session.", exc)
            self._ocr_engine = None
            gc.collect()
            if self._consecutive_ocr_failures >= 3:
                raise OcrFatalError(
                    f"RapidOCR failed {self._consecutive_ocr_failures} times consecutively: {exc}"
                ) from exc
            return []
        self._consecutive_ocr_failures = 0
        if not result:
            return []
        return result

    @staticmethod
    def _match_best_glyph(
        f_roi: np.ndarray,
        templates: List[np.ndarray],
        roi_x1: int,
        roi_y1: int,
        center_offset: Tuple[float, float] = (0.9, 0.4),
    ) -> Tuple[float, Optional[Tuple[int, int]]]:
        best_score = 0.0
        best_center: Optional[Tuple[int, int]] = None
        roi_h, roi_w = f_roi.shape[:2]
        off_x, off_y = center_offset
        for tmpl in templates:
            th, tw = tmpl.shape[:2]
            if roi_h < th or roi_w < tw:
                continue
            res = cv2.matchTemplate(f_roi, tmpl, cv2.TM_CCOEFF_NORMED)
            # Suppress uniform/flat patches where TM_CCOEFF_NORMED divides by near-zero variance (returns ~1.0)
            local_mean = cv2.blur(f_roi, (tw, th))
            valid = local_mean[th // 2 : th // 2 + res.shape[0], tw // 2 : tw // 2 + res.shape[1]] >= 35.0
            if valid.shape == res.shape:
                res = np.where(valid, res, 0.0)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score > best_score:
                best_score = float(score)
                best_center = (roi_x1 + loc[0] + int(tw * off_x), roi_y1 + loc[1] + int(th * off_y))
        return best_score, best_center

    def detect_pill(self, frame: np.ndarray, use_debouncer: bool = True) -> PillDetection:
        """Detect unentered gift icon vs entered checkmark inside the top-right ROI."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = roi_to_pixels(self.rois["giveaway_pill"], w, h)
        roi = frame[y1:y2, x1:x2]

        glyphs = self._get_sobel_glyphs(w)
        f_roi = sobel_magnitude(roi)

        gift_score, gift_center = self._match_best_glyph(f_roi, glyphs.gifts, x1, y1)
        check_score, check_center = self._match_best_glyph(f_roi, glyphs.checks, x1, y1)

        # Bright video behind the translucent pill can drown out either white glyph.
        # Compare both on the same filtered crop only when the normal pass misses.
        if gift_score < self.gift_threshold and check_score < self.check_threshold:
            white_roi = sobel_magnitude(_white_intensity(roi))
            score, center = self._match_best_glyph(white_roi, glyphs.white_gifts, x1, y1)
            if score > gift_score:
                gift_score, gift_center = score, center
            score, center = self._match_best_glyph(white_roi, glyphs.white_checks, x1, y1)
            if score > check_score:
                check_score, check_center = score, center

        raw_state = PillState.NONE
        if gift_score >= self.gift_threshold and gift_score > check_score:
            raw_state = PillState.GIFT
        elif check_score >= self.check_threshold and check_score >= gift_score:
            raw_state = PillState.CHECKMARK

        confirmed = self.debouncer.update(raw_state) if use_debouncer else raw_state
        return PillDetection(
            raw_state=raw_state,
            confirmed_state=confirmed,
            gift_score=float(gift_score),
            check_score=float(check_score),
            gift_center=gift_center,
            check_center=check_center,
            roi_box=(x1, y1, x2, y2),
        )

    def detect_poll_close(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """Detect the circular 'X' close button on an active live poll overlay."""
        if self._poll_glyph is None:
            return None
        h, w = frame.shape[:2]
        roi_norm = self.rois.get("poll_close", [0.80, 0.12, 0.16, 0.12])
        x1, y1, x2, y2 = roi_to_pixels(roi_norm, w, h)
        f_roi = sobel_magnitude(frame[y1:y2, x1:x2])
        templates = self._get_poll_sobel_glyphs(w)
        score, center = self._match_best_glyph(
            f_roi,
            templates,
            x1,
            y1,
            center_offset=(0.5, 0.5),
        )
        if score >= self.poll_threshold and center is not None:
            return center
        return None

    def is_gift_card_modal(self, frame: np.ndarray, button_y: int, *, retry: bool = False) -> bool:
        """Read the Whatnot gift card label just above the current Enter button."""
        h, w = frame.shape[:2]
        x1, y1, x2, _ = roi_to_pixels(self.rois["enter_modal"], w, h)
        # Leave more room around the text on retry in case the layout or OCR boxes shifted.
        above, gap, width = (0.18, 0.035, 0.85) if retry else (0.15, 0.04, 0.65)
        top = max(y1, button_y - round(h * above))
        bottom = button_y - round(h * gap)
        right = min(x2, round(w * width))
        if top >= bottom or x1 >= right:
            return False
        crop = frame[top:bottom, x1:right]
        if retry:
            # CLAHE can distort small lettering in a rescaled BlueStacks window.
            scale = min(2.0, 960.0 / max(crop.shape[:2]))
            ocr_input = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            # Dim chat behind the translucent modal can merge into the white label.
            white = cv2.normalize(_white_intensity(crop), None, 0, 255, cv2.NORM_MINMAX)
            ocr_input = preprocess_for_ocr(cv2.cvtColor(white, cv2.COLOR_GRAY2BGR))
        hits = self._run_ocr(ocr_input)
        for _, text, _ in hits:
            # Rescaling can turn "$5" into "S5" or "5". Keep the amount and full label mandatory.
            compact = "".join(text.lower().split())
            if re.fullmatch(r"[$s]?\d+(?:\.\d{2})?whatnotgiftcard", compact):
                return True
        logger.debug("Gift card label miss at %dx%d (retry=%s): %r", w, h, retry, [t for _, t, _ in hits])
        return False

    def detect_enter_modal(
        self,
        frame: np.ndarray,
        allow_full_roi_fallback: bool = True,
    ) -> ModalDetection:
        """Find the 'Enter Giveaway' / 'Follow Host & Enter Giveaway' white capsule or buyer gate."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = roi_to_pixels(self.rois["enter_modal"], w, h)
        roi = frame[y1:y2, x1:x2]
        roi_h, roi_w = roi.shape[:2]

        # 1. Primary path: locate opaque white capsule buttons (y varies between standard & gift card modals)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, (0, 0, 215), (180, 40, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw >= int(roi_w * 0.65) and int(h * 0.022) <= bh <= int(h * 0.085):
                if bw / float(max(1, bh)) >= 4.0:
                    candidates.append((bx, by, bw, bh))

        all_texts: List[str] = []
        for bx, by, bw, bh in sorted(candidates, key=lambda b: b[1]):
            # Trim blank white capsule margins horizontally (skip rounded corners) so Rec doesn't squish text
            crop = roi[by : by + bh, bx : bx + bw]
            margin_x = min(14, max(0, bw // 12))
            if bw > margin_x * 2 + 16 and bh >= 8:
                mid_band = cv2.cvtColor(crop[bh // 4 : (3 * bh) // 4, margin_x : bw - margin_x], cv2.COLOR_BGR2GRAY)
                ink_cols = np.where(np.min(mid_band, axis=0) < 150)[0]
                if len(ink_cols) > 0:
                    tx1 = max(0, margin_x + int(ink_cols[0]) - 14)
                    tx2 = min(bw, margin_x + int(ink_cols[-1]) + 15)
                    crop = crop[:, tx1:tx2]
            pad = 4
            crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            upscaled = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            ocr_hits = self._run_ocr(upscaled)
            joined = " ".join(txt for _, txt, _ in ocr_hits).strip()
            if joined:
                all_texts.append(joined)

            norm = joined.lower()
            if self._is_enter_text(norm):
                full_box = (x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh)
                center = (x1 + bx + bw // 2, y1 + by + bh // 2)
                return ModalDetection(
                    action=ModalAction.ENTER_BUTTON,
                    button_center=center,
                    button_box=full_box,
                    ocr_texts=all_texts,
                )
            if self._is_buyer_text(norm):
                return ModalDetection(
                    action=ModalAction.BUYER_ONLY,
                    button_center=None,
                    button_box=(x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh),
                    ocr_texts=all_texts,
                )
            if self._is_region_restricted_text(norm):
                return ModalDetection(
                    action=ModalAction.REGION_RESTRICTED,
                    button_center=None,
                    button_box=(x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh),
                    ocr_texts=all_texts,
                )

        if not allow_full_roi_fallback:
            return ModalDetection(
                action=ModalAction.NONE,
                button_center=None,
                button_box=None,
                ocr_texts=all_texts,
            )

        # 2. Fallback: OCR the full enter_modal ROI (useful if button color differs or buyer prompt has no white capsule)
        ocr_input = preprocess_for_ocr(roi, scale=2.0)
        hits = self._run_ocr(ocr_input)
        title_guess: Optional[str] = None
        for box, txt, _score in hits:
            clean = txt.strip()
            if not clean:
                continue
            all_texts.append(clean)
            if title_guess is None and len(clean) >= 3 and "entries" not in clean.lower():
                title_guess = clean

            norm = clean.lower()
            if self._is_fallback_enter_cta(clean):
                # Preprocessing caps the longest side. Undo the actual resize on each axis.
                full_box, center = self._ocr_boxes_bounds(
                    [box], x1, y1, scale_x=ocr_input.shape[1] / roi_w, scale_y=ocr_input.shape[0] / roi_h
                )
                return ModalDetection(
                    action=ModalAction.ENTER_BUTTON,
                    button_center=center,
                    button_box=full_box,
                    ocr_texts=all_texts,
                    title_guess=title_guess,
                )
            if self._is_buyer_text(norm):
                return ModalDetection(
                    action=ModalAction.BUYER_ONLY,
                    button_center=None,
                    button_box=None,
                    ocr_texts=all_texts,
                    title_guess=title_guess,
                )
            if self._is_region_restricted_text(norm):
                return ModalDetection(
                    action=ModalAction.REGION_RESTRICTED,
                    button_center=None,
                    button_box=None,
                    ocr_texts=all_texts,
                    title_guess=title_guess,
                )

        return ModalDetection(
            action=ModalAction.NONE,
            button_center=None,
            button_box=None,
            ocr_texts=all_texts,
            title_guess=title_guess,
        )

    def detect_another_time_prompt(self, frame: np.ndarray) -> ModalDetection:
        """Detect the 'Another time' button on 'Become a Verified Buyer' modals."""
        h, w = frame.shape[:2]
        roi_norm = self.rois.get("another_time_prompt", [0.03, 0.84, 0.45, 0.12])
        x1, y1, x2, y2 = roi_to_pixels(roi_norm, w, h)
        hits = self._run_ocr(preprocess_for_ocr(frame[y1:y2, x1:x2], scale=1.0))
        clean_hits = [(box, txt.strip()) for box, txt, _score in hits if txt.strip()]
        texts = [clean for _, clean in clean_hits]

        for box, clean in clean_hits:
            if self._is_another_time_text(clean):
                full_box, center = self._ocr_boxes_bounds([box], x1, y1)
                return ModalDetection(
                    action=ModalAction.ANOTHER_TIME,
                    button_center=center,
                    button_box=full_box,
                    ocr_texts=texts,
                )

        for idx in range(len(clean_hits) - 1):
            box_a, txt_a = clean_hits[idx]
            box_b, txt_b = clean_hits[idx + 1]
            if self._is_another_time_text(f"{txt_a} {txt_b}"):
                full_box, center = self._ocr_boxes_bounds([box_a, box_b], x1, y1)
                return ModalDetection(
                    action=ModalAction.ANOTHER_TIME,
                    button_center=center,
                    button_box=full_box,
                    ocr_texts=texts,
                )

        return ModalDetection(
            action=ModalAction.NONE,
            button_center=None,
            button_box=None,
            ocr_texts=texts,
        )

    def detect_banner_status(self, frame: np.ndarray) -> BannerDetection:
        """Read top banners for 'Selecting Winner', 'Giveaway Winner', or ended-stream notices."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = roi_to_pixels(self.rois["banner"], w, h)
        roi = frame[y1:y2, x1:x2]
        ocr_img = preprocess_for_ocr(roi, scale=2.0)
        hits = self._run_ocr(ocr_img)
        texts = [txt.strip() for _, txt, _ in hits if txt.strip()]
        lowered_lines = [txt.lower() for txt in texts]
        combined = " ".join(lowered_lines)

        status = BannerStatus.NONE
        if any(self._is_winner_banner_line(line) for line in lowered_lines):
            status = BannerStatus.GIVEAWAY_WINNER
        elif any(re.search(r"\b(?:selecting|drawing)\s*winner\b", line) for line in lowered_lines):
            status = BannerStatus.SELECTING_WINNER
        elif self._is_ended_text(combined):
            status = BannerStatus.STREAM_ENDED

        return BannerDetection(status=status, ocr_texts=texts, roi_box=(x1, y1, x2, y2))

    def detect_stream_ended_full(self, frame: np.ndarray) -> bool:
        """Check center screen for ended-stream notices when video appears stale."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = roi_to_pixels(self.rois["video_center"], w, h)
        roi = frame[y1:y2, x1:x2]
        hits = self._run_ocr(preprocess_for_ocr(roi, scale=1.5))
        combined = " ".join(txt.lower() for _, txt, _ in hits)
        return self._is_ended_text(combined)

    def detect_android_homepage(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """Find the yellow Whatnot logo and its label on the BlueStacks launcher."""
        h, w = frame.shape[:2]
        # Reject stream frames cheaply using the white Play search bar above the dark app grid.
        x1, y1, x2, y2 = roi_to_pixels([0.18, 0.055, 0.64, 0.025], w, h)
        if min(cv2.mean(frame[y1:y2, x1:x2])[:3]) < 215:
            return None
        if max(cv2.mean(frame[round(h * 0.09):round(h * 0.11), x1:x2])[:3]) > 100:
            return None

        # The app can move between slots. Only OCR labels below logo-sized yellow shapes.
        top = round(h * 0.11)
        grid = frame[top:round(h * 0.84)]
        yellow = cv2.inRange(grid, (0, 180, 210), (85, 255, 255))
        contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if not (0.04 * w <= width <= 0.11 * w and 1.35 <= width / height <= 2.1):
                continue
            cx, cy = x + width // 2, top + y + height // 2
            label = [cx / w - 0.10, cy / h + 0.037, 0.20, 0.04]
            lx1, ly1, lx2, ly2 = roi_to_pixels(label, w, h)
            # The label already has high contrast. CLAHE distorts it on small window captures.
            hits = self._run_ocr(frame[ly1:ly2, lx1:lx2])
            if "".join(text for _, text, _ in hits).lower().replace(" ", "") == "whatnot":
                return cx, cy
        return None

    def detect_homepage(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """Detect if Whatnot is on the Home feed and return the tap point for the first stream."""
        h, w = frame.shape[:2]

        # Safeguard: live streams show "Say something..." in the chat input bar.
        # Compare space-free: RapidOCR often merges it to "Saysomething.", and missing this
        # early exit costs an extra navigation OCR pass on every live-stream check.
        chat_roi_norm = self.rois.get("chat_input", [0.02, 0.78, 0.65, 0.10])
        cx1, cy1, cx2, cy2 = roi_to_pixels(chat_roi_norm, w, h)
        chat_hits = self._run_ocr(preprocess_for_ocr(frame[cy1:cy2, cx1:cx2], scale=1.5))
        chat_txt = "".join(t.lower() for _, t, _ in chat_hits).replace(" ", "")
        if "saysomething" in chat_txt:
            return None

        top_norm = self.rois.get("homepage_top", [0.02, 0.03, 0.96, 0.16])
        bot_norm = self.rois.get("homepage_bottom", [0.02, 0.88, 0.96, 0.12])
        tx1, ty1, tx2, ty2 = roi_to_pixels(top_norm, w, h)
        bx1, by1, bx2, by2 = roi_to_pixels(bot_norm, w, h)

        top_crop = frame[ty1:ty2, tx1:tx2]
        bot_crop = frame[by1:by2, bx1:bx2]
        if top_crop.shape[1] == bot_crop.shape[1]:
            stacked = np.vstack((top_crop, bot_crop))
            nav_hits = self._run_ocr(preprocess_for_ocr(stacked, scale=1.5))
        else:
            nav_hits = self._run_ocr(preprocess_for_ocr(top_crop, scale=1.5)) + self._run_ocr(
                preprocess_for_ocr(bot_crop, scale=1.5)
            )
        tokens = " ".join(t.lower() for _, t, _ in nav_hits)

        home_markers = (
            "search whatnot",
            "for you",
            "followed hosts",
            "following",
            "categories",
            "browse",
            "activity",
            "account",
            "profile",
            "sell",
            "search",
        )
        matches = sum(1 for m in home_markers if m in tokens)
        if matches < 2:
            return None

        # Navigation can render before the feed. Wait for the red viewer-count badge
        # on the first thumbnail, then tap inside the video below it.
        card_norm = self.rois.get("homepage_first_card", [0.03, 0.15, 0.47, 0.42])
        fx1, fy1, fx2, fy2 = roi_to_pixels(card_norm, w, h)
        red = cv2.inRange(frame[fy1:fy2, fx1:fx2], (15, 15, 205), (80, 80, 255))
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for x, y, width, height in sorted(map(cv2.boundingRect, contours), key=lambda box: box[1]):
            if x < 0.10 * w and 0.05 * w <= width <= 0.22 * w and 0.012 * h <= height <= 0.05 * h:
                return (fx1 + fx2) // 2, fy1 + y + round(h * 0.12)
        return None

    def detect_streamer_handle(self, frame: np.ndarray) -> Optional[str]:
        """Extract the streamer's handle from the top-left header for reliable stream-change checks."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = roi_to_pixels(self.rois["streamer_header"], w, h)
        crop = preprocess_for_ocr(frame[y1:y2, x1:x2], scale=2.0)
        hits = self._run_ocr(crop)
        for _box, txt, _score in hits:
            cleaned = re.sub(r"[^a-z0-9_.]", "", txt.strip().lower())
            if len(cleaned) < 3:
                continue
            if cleaned in ("follow", "following", "sponsored"):
                continue
            if re.fullmatch(r"[\d.]+", cleaned):
                continue
            return cleaned
        return None

    @staticmethod
    def handles_match(handle_a: Optional[str], handle_b: Optional[str]) -> Optional[bool]:
        """Return True if two handles refer to the same stream, None if either is unavailable."""
        if not handle_a or not handle_b:
            return None
        if handle_a == handle_b:
            return True
        return SequenceMatcher(None, handle_a, handle_b).ratio() >= 0.80

    @staticmethod
    def _parse_handle_stem(raw_handle: str) -> Tuple[str, bool]:
        raw = str(raw_handle).strip().lower().lstrip("@")
        truncated = raw.endswith("..")
        stem_alnum = re.sub(r"[^a-z0-9]", "", raw.rstrip("."))
        return stem_alnum, truncated

    @staticmethod
    def is_host_blocked(handle: Optional[str], blocked_hosts: Iterable[str]) -> bool:
        """Return True if a detected streamer handle matches any configured blocked host."""
        if not handle:
            return False
        stem_alnum, truncated = VisionDetector._parse_handle_stem(handle)
        if len(stem_alnum) < 3:
            return False

        for entry in blocked_hosts:
            b_alnum, b_truncated = VisionDetector._parse_handle_stem(entry)
            if len(b_alnum) < 3:
                continue
            if stem_alnum == b_alnum:
                return True
            if truncated and len(stem_alnum) >= 5 and b_alnum.startswith(stem_alnum):
                return True
            if b_truncated and len(b_alnum) >= 5 and stem_alnum.startswith(b_alnum):
                return True
        return False

    def roi_diff(self, frame_a: np.ndarray, frame_b: np.ndarray, roi_name: str) -> float:
        """Mean absolute grayscale difference inside a named ROI."""
        if frame_a.shape != frame_b.shape:
            return 255.0
        h, w = frame_a.shape[:2]
        x1, y1, x2, y2 = roi_to_pixels(self.rois[roi_name], w, h)
        ga = cv2.cvtColor(frame_a[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(frame_b[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        return float(np.mean(cv2.absdiff(ga, gb)))

    @staticmethod
    def _is_enter_text(norm: str) -> bool:
        if "enter" in norm and ("giveaway" in norm or "givvy" in norm or "follow host" in norm):
            return (
                not VisionDetector._is_buyer_text(norm)
                and not VisionDetector._is_region_restricted_text(norm)
            )
        return False

    @staticmethod
    def _is_fallback_enter_cta(text: str) -> bool:
        """Reject conversational chat lines mentioning 'enter giveaway' when no white modal capsule exists."""
        clean = text.strip()
        if not clean or len(clean) > 34 or any(ch in clean for ch in ("@", "?", "!")):
            return False
        norm = clean.lower()
        if not VisionDetector._is_enter_text(norm):
            return False
        if re.search(r"\b(cant|can't|wont|won't|did|how|why|anyone|someone|please|plz|help|you|u|i)\b", norm):
            return False
        return True

    @staticmethod
    def _is_winner_banner_line(line: str) -> bool:
        """Match real winner banner lines while ignoring split-token merges and chat questions."""
        if "?" in line:
            return False
        if re.search(r"\b(who|never|haven't|havent|didn't|didnt|anyone|if)\b", line):
            return False
        # Rescaling can join the heading, duplicate its W, or turn the G into a C.
        # Only tolerate these readings when the entire OCR line is the heading.
        if re.fullmatch(r"[gc]iveaway\s*w{1,2}inner", line):
            return True
        return "giveaway winner" in line or "won the giveaway" in line

    @staticmethod
    def _is_buyer_text(norm: str) -> bool:
        compact = norm.replace(" ", "")
        return any(
            tok in compact
            for tok in ("howtoenter", "buyer", "buytoenter", "purchasetoenter", "mustpurchase")
        )

    @staticmethod
    def _is_region_restricted_text(norm: str) -> bool:
        compact = norm.replace(" ", "")
        return any(
            tok in compact
            for tok in ("onlygiveaway", "onlygivvy", "notavailableinyour", "regionrestricted")
        )

    @staticmethod
    def _is_ended_text(norm: str) -> bool:
        """Match ended-stream banner text regardless of RapidOCR spacing."""
        compact = norm.lower().replace(" ", "")
        return any(
            tok in compact
            for tok in (
                "streamhasended",
                "livehasended",
                "thislivehasended",
                "showhasended",
                "thisshowhasended",
                "broadcasthasended",
                "broadcastended",
                "showended",
            )
        )

    @staticmethod
    def _is_another_time_text(norm: str) -> bool:
        """Match 'Another time' button text regardless of RapidOCR spacing."""
        compact = re.sub(r"[^a-z]", "", norm.lower())
        return "anothertime" in compact

    @staticmethod
    def _ocr_boxes_bounds(
        boxes: List,
        origin_x: int,
        origin_y: int,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> Tuple[Tuple[int, int, int, int], Tuple[int, int]]:
        """Convert one or more OCR polygon boxes to (bounding_box, center) in frame pixels."""
        xs = [p[0] / scale_x for box in boxes for p in box]
        ys = [p[1] / scale_y for box in boxes for p in box]
        bx1, bx2 = int(origin_x + min(xs)), int(origin_x + max(xs))
        by1, by2 = int(origin_y + min(ys)), int(origin_y + max(ys))
        return (bx1, by1, bx2, by2), ((bx1 + bx2) // 2, (by1 + by2) // 2)
