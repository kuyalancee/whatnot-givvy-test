"""Live OpenCV debug preview window with ROI boxes, scores, FPS, and hotkeys."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2

from src.bluestacks_window import BlueStacksWindowInfo
from src.state_machine import RunMode, StepSnapshot
from src.vision import PillState, roi_to_pixels


class DebugOverlay:
    """Renders annotated frames in a separate window without touching BlueStacks input."""

    WINDOW_NAME = "WN GIVVY FARM - DEBUG"

    def __init__(
        self,
        save_debug_frames: bool = False,
        debug_frames_dir: str = "logs/debug_frames",
        bs_window: Optional[BlueStacksWindowInfo] = None,
    ) -> None:
        self.save_debug_frames = save_debug_frames
        self.debug_frames_dir = Path(debug_frames_dir)
        if self.save_debug_frames:
            self.debug_frames_dir.mkdir(parents=True, exist_ok=True)
        self._positioned = False
        self._bs_window = bs_window
        self._frame_idx = 0
        self._last_render_at = time.monotonic()
        self._fps_ema = 0.0

    def render(self, frame, snap: StepSnapshot, rois: dict, paused: bool = False) -> None:
        """Downscale first and draw diagnostic overlays."""
        now = time.monotonic()
        dt = max(1e-4, now - self._last_render_at)
        self._last_render_at = now
        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.25 * inst_fps + 0.75 * self._fps_ema)

        orig_h, orig_w = frame.shape[:2]
        if orig_h > 920:
            scale = 920.0 / float(orig_h)
            vis = cv2.resize(frame, (int(orig_w * scale), 920), interpolation=cv2.INTER_LINEAR)
        else:
            scale = 1.0
            vis = frame.copy()

        h, w = vis.shape[:2]

        # Draw ROIs on already-scaled preview
        px1, py1, px2, py2 = roi_to_pixels(rois["giveaway_pill"], w, h)
        cv2.rectangle(vis, (px1, py1), (px2, py2), (255, 255, 0), 2)

        bx1, by1, bx2, by2 = roi_to_pixels(rois["banner"], w, h)
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 220, 255), 1)

        hx1, hy1, hx2, hy2 = roi_to_pixels(rois["streamer_header"], w, h)
        cv2.rectangle(vis, (hx1, hy1), (hx2, hy2), (200, 160, 255), 1)

        if "another_time_prompt" in rois:
            ax1, ay1, ax2, ay2 = roi_to_pixels(rois["another_time_prompt"], w, h)
            cv2.rectangle(vis, (ax1, ay1), (ax2, ay2), (120, 220, 140), 1)

        if "poll_close" in rois:
            cx1, cy1, cx2, cy2 = roi_to_pixels(rois["poll_close"], w, h)
            cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), (0, 140, 255), 1)

        if snap.pill is not None:
            if snap.pill.gift_center is not None and snap.pill.raw_state == PillState.GIFT:
                pt = (int(snap.pill.gift_center[0] * scale), int(snap.pill.gift_center[1] * scale))
                cv2.drawMarker(vis, pt, (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
            if snap.pill.check_center is not None and snap.pill.raw_state == PillState.CHECKMARK:
                pt = (int(snap.pill.check_center[0] * scale), int(snap.pill.check_center[1] * scale))
                cv2.drawMarker(vis, pt, (255, 160, 0), cv2.MARKER_CROSS, 18, 2)

        if snap.modal is not None and snap.modal.button_box is not None:
            mx1, my1, mx2, my2 = snap.modal.button_box
            cv2.rectangle(
                vis,
                (int(mx1 * scale), int(my1 * scale)),
                (int(mx2 * scale), int(my2 * scale)),
                (255, 0, 255),
                2,
            )

        # Compact HUD panel at bottom
        hud_h = 115
        cv2.rectangle(vis, (0, h - hud_h), (w, h), (20, 20, 24), -1)

        mode_color = (80, 220, 120) if snap.mode == RunMode.STAY else (80, 180, 255)
        state_label = f"PAUSED ({snap.state.value})" if paused else snap.state.value
        cv2.putText(
            vis,
            f"STATE: {state_label} ({snap.state_elapsed_sec:.1f}s) | {self._fps_ema:.1f} FPS",
            (10, h - 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            f"MODE: {snap.mode.value.upper()} [M:toggle P:pause Q:quit]",
            (10, h - 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            mode_color,
            1,
        )

        if snap.pill is not None:
            cv2.putText(
                vis,
                f"Sobel gift={snap.pill.gift_score:.3f} check={snap.pill.check_score:.3f} ({snap.pill.confirmed_state.value})",
                (10, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (200, 240, 255),
                1,
            )

        cv2.putText(
            vis,
            f"Entered={snap.stats.giveaways_entered} Streams={snap.stats.streams_visited} BuyerSkip={snap.stats.buyer_giveaways_skipped}",
            (10, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 220, 180),
            1,
        )

        cv2.imshow(self.WINDOW_NAME, vis)
        if not self._positioned and self._bs_window is not None:
            self._positioned = True
            target_x = self._bs_window.window_left + self._bs_window.window_width + 12
            target_y = max(20, self._bs_window.window_top)
            cv2.moveWindow(self.WINDOW_NAME, target_x, target_y)

        if self.save_debug_frames and not paused and self._frame_idx % 5 == 0:
            out_path = self.debug_frames_dir / f"frame_{self._frame_idx:06d}.png"
            cv2.imwrite(str(out_path), vis)
        self._frame_idx += 1

    @staticmethod
    def poll_hotkey() -> Optional[str]:
        """Pump window events even while the preview is frozen."""
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("m"), ord("M")):
            return "toggle"
        if key in (ord("p"), ord("P")):
            return "pause"
        if key in (ord("q"), ord("Q"), 27):
            return "quit"
        return None

    def close(self) -> None:
        cv2.destroyAllWindows()
