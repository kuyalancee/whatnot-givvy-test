"""ADB wrapper for cursor-free capture and touch input in BlueStacks."""

from __future__ import annotations

import logging
import random
import re
import socket
import struct
import subprocess
import threading
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class AdbError(RuntimeError):
    """Raised when BlueStacks ADB is unavailable or returns an invalid response."""


@dataclass(frozen=True)
class ScreenSize:
    width: int
    height: int


class AdbClient:
    """Thin wrapper around BlueStacks HD-Adb.exe for screencap and touch injection."""

    def __init__(
        self,
        adb_path: str,
        serial: str = "127.0.0.1:5555",
        timeout_sec: float = 10.0,
        swipe_touchscreen: bool = False,
        frame_source: Optional[Callable[[ScreenSize], np.ndarray]] = None,
    ) -> None:
        self.adb_path = adb_path
        self.serial = serial
        self.timeout_sec = timeout_sec
        self.swipe_touchscreen = swipe_touchscreen
        self._screen_size: Optional[ScreenSize] = None
        self._raw_supported: Optional[bool] = None
        self._socket_ok: bool = True
        self._capture_lock = threading.Lock()
        self._frame_source = frame_source

    def _run(self, *args: str, binary: bool = False) -> subprocess.CompletedProcess:
        cmd = [self.adb_path, "-s", self.serial, *args]
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=not binary,
                timeout=self.timeout_sec,
                creationflags=_CREATE_NO_WINDOW,
            )
        except FileNotFoundError as exc:
            raise AdbError(f"ADB binary not found at: {self.adb_path}") from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"ADB command timed out: {' '.join(cmd)}") from exc

    def _run_global(self, *args: str) -> subprocess.CompletedProcess:
        cmd = [self.adb_path, *args]
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                creationflags=_CREATE_NO_WINDOW,
            )
        except FileNotFoundError as exc:
            raise AdbError(f"ADB binary not found at: {self.adb_path}") from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"ADB command timed out: {' '.join(cmd)}") from exc

    def ensure_connected(self) -> None:
        """Connect to the BlueStacks ADB endpoint and verify device readiness."""
        conn = self._run_global("connect", self.serial)
        logger.debug("ADB connect output: %s", (conn.stdout or "").strip())

        devices = self._run_global("devices")
        out = devices.stdout or ""
        for line in out.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == self.serial and parts[1] == "device":
                return

        raise AdbError(
            f"BlueStacks ADB device '{self.serial}' is not connected.\n"
            "Enable Settings -> Advanced -> Android debug bridge (ADB) inside BlueStacks "
            f"and confirm {self.serial} appears in '{self.adb_path} devices'.\n"
            f"ADB output:\n{out.strip()}"
        )

    def get_screen_size(self, force_refresh: bool = False) -> ScreenSize:
        """Return the active Android viewport resolution (Override size preferred over Physical)."""
        if self._screen_size is not None and not force_refresh:
            return self._screen_size

        res = self._run("shell", "wm", "size")
        if res.returncode != 0:
            raise AdbError(f"Failed to query wm size: {res.stderr.strip()}")

        text = res.stdout or ""
        override_match = re.search(r"Override size:\s*(\d+)x(\d+)", text)
        physical_match = re.search(r"Physical size:\s*(\d+)x(\d+)", text)
        match = override_match or physical_match
        if not match:
            raise AdbError(f"Could not parse wm size output: {text!r}")

        self._screen_size = ScreenSize(width=int(match.group(1)), height=int(match.group(2)))
        logger.info("Detected Android viewport size: %dx%d", self._screen_size.width, self._screen_size.height)
        return self._screen_size

    def screencap(self) -> np.ndarray:
        """Return a BGR frame in Android coordinates, including for post-swipe checks."""
        with self._capture_lock:
            if self._frame_source is not None:
                return self._frame_source(self.get_screen_size())
            if self._raw_supported is not False:
                raw_frame = self._try_raw_screencap()
                if raw_frame is not None:
                    self._raw_supported = True
                    return raw_frame
                if self._raw_supported is None:
                    self._raw_supported = False
                    logger.info("Raw screencap unavailable; using PNG screencap.")
            return self._png_screencap()

    def _exec_adb_socket(self, service: str) -> Optional[bytes]:
        """Fast direct TCP call to local ADB daemon (127.0.0.1:5037) avoiding subprocess spawn."""
        if not self._socket_ok:
            return None
        try:
            with socket.create_connection(("127.0.0.1", 5037), timeout=self.timeout_sec) as sock:
                def _send(cmd: str) -> bool:
                    payload = cmd.encode("ascii")
                    sock.sendall(f"{len(payload):04x}".encode("ascii") + payload)
                    status = sock.recv(4)
                    return status == b"OKAY"

                if not _send(f"host:transport:{self.serial}"):
                    return None
                if not _send(service):
                    return None

                chunks = []
                while True:
                    buf = sock.recv(262144)
                    if not buf:
                        break
                    chunks.append(buf)
                return b"".join(chunks)
        except OSError:
            self._socket_ok = False
            return None

    def _try_raw_screencap(self) -> Optional[np.ndarray]:
        """Try uncompressed `screencap` via direct ADB socket (or subprocess fallback)."""
        data = self._exec_adb_socket("exec:screencap")
        if data is None:
            res = self._run("exec-out", "screencap", binary=True)
            if res.returncode != 0:
                return None
            data = res.stdout

        if len(data) < 16:
            return None

        width, height, fmt = struct.unpack_from("<III", data, 0)
        if width <= 0 or height <= 0 or fmt != 1:  # RGBA_8888 == 1
            return None

        expected_pixels = width * height * 4
        if len(data) == expected_pixels + 16:
            header_size = 16  # Android 8+ includes 4th uint32 colorspace field
        elif len(data) == expected_pixels + 12:
            header_size = 12
        else:
            return None

        arr = np.frombuffer(data, dtype=np.uint8, offset=header_size).reshape((height, width, 4))
        self._screen_size = ScreenSize(width=width, height=height)
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)

    def _png_screencap(self) -> np.ndarray:
        data = self._exec_adb_socket("exec:screencap -p")
        if data is None:
            res = self._run("exec-out", "screencap", "-p", binary=True)
            if res.returncode != 0 or not res.stdout:
                raise AdbError(f"ADB screencap -p failed (code {res.returncode}).")
            data = res.stdout

        buf = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise AdbError("Failed to decode PNG returned by ADB screencap -p.")
        h, w = img.shape[:2]
        self._screen_size = ScreenSize(width=w, height=h)
        return img

    def tap(self, x: int, y: int, jitter_px: int = 5) -> Tuple[int, int]:
        """Tap inside Android viewport with small Gaussian jitter."""
        size = self.get_screen_size()
        if jitter_px > 0:
            dx = int(round(random.gauss(0.0, jitter_px / 2.0)))
            dy = int(round(random.gauss(0.0, jitter_px / 2.0)))
            dx = max(-jitter_px, min(jitter_px, dx))
            dy = max(-jitter_px, min(jitter_px, dy))
        else:
            dx = dy = 0

        tx = max(1, min(size.width - 2, x + dx))
        ty = max(1, min(size.height - 2, y + dy))
        res = self._run("shell", "input", "tap", str(tx), str(ty))
        if res.returncode != 0:
            raise AdbError(f"ADB tap failed: {res.stderr.strip()}")
        return tx, ty

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 340) -> None:
        """Swipe inside Android viewport."""
        size = self.get_screen_size()
        sx1 = max(1, min(size.width - 2, x1))
        sy1 = max(1, min(size.height - 2, y1))
        sx2 = max(1, min(size.width - 2, x2))
        sy2 = max(1, min(size.height - 2, y2))
        dur = max(120, int(duration_ms))

        if self.swipe_touchscreen:
            res = self._run("shell", "input", "touchscreen", "swipe", str(sx1), str(sy1), str(sx2), str(sy2), str(dur))
        else:
            res = self._run("shell", "input", "swipe", str(sx1), str(sy1), str(sx2), str(sy2), str(dur))
        if res.returncode != 0:
            raise AdbError(f"ADB swipe failed: {res.stderr.strip()}")

    def back(self) -> None:
        """Send Android KEYCODE_BACK (4) to dismiss unexpected modals."""
        res = self._run("shell", "input", "keyevent", "4")
        if res.returncode != 0:
            raise AdbError(f"ADB keyevent BACK failed: {res.stderr.strip()}")

    def get_foreground_package(self) -> Optional[str]:
        """Return the focused Android package name via `dumpsys window displays`, or None."""
        data = self._exec_adb_socket("shell:dumpsys window displays")
        if data is not None:
            text = data.decode("utf-8", errors="replace")
        else:
            res = self._run("shell", "dumpsys", "window", "displays")
            if res.returncode != 0:
                return None
            text = res.stdout or ""
        for pattern in (
            r"mCurrentFocus=Window\{[^\r\n]*?\s([a-zA-Z0-9_.]+)/",
            r"mFocusedApp=ActivityRecord\{[^\r\n]*?\s([a-zA-Z0-9_.]+)/",
        ):
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        return None
