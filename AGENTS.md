# AGENTS.md

Guidance for coding agents working in `whatnot_givvy_macro`.

## 1. Project Overview
Cursor-free Python automation that detects, enters, and tracks Whatnot giveaways inside a non-fullscreen BlueStacks 5 Android emulator via **ADB + OpenCV Sobel + RapidOCR**.

### Repository Map
- `main.py` — CLI entrypoint (`--mode`, `--debug`, `--dry-run`) and `AsyncFrameGrabber` capture thread (gated by `bot.last_input_at` to prevent stale pre-action frames).
- `config.yaml` — Runtime mode (`hop` default), scan/wait timeouts (`no_giveaway_timeout_hop_sec`, `no_giveaway_timeout_stay_sec`, `entered_max_wait_sec`), normalized `[0.0, 1.0]` ROIs, Sobel thresholds, and tap/swipe jitter.
- `src/adb_client.py` — Direct ADB daemon socket (`127.0.0.1:5037`) with `HD-Adb.exe` fallback, raw/PNG `screencap`, jittered `tap`/`swipe`.
- `src/bluestacks_window.py` — DPI-aware Win32 window locator (`EnumWindows` / `GetClientRect`) used only to position the `--debug` preview and warn if minimized.
- `src/vision.py` — Isolated glyph **Sobel gradient magnitude** detector (`cv2.Sobel` + `FrameDebouncer`), white-capsule + RapidOCR modal detector, CLAHE banner OCR, and homepage recovery detector.
- `src/state_machine.py` — Finite-state machine (`SCANNING`, `ENTERING`, `ENTERED_WAITING`, `VERIFYING_OUTCOME`, `HOPPING`) with runtime `HOP ↔ STAY` toggle and 50/50 post-2-down random walk.
- `src/debug_overlay.py` — Downscale-first OpenCV HUD showing ROIs, Sobel scores, FPS, and `[m]`/`[p]`/`[q]` hotkeys.
- `scripts/capture_refs.py` — Helper to crop 1:1 native ADB glyph templates into `refs/native/`.
- `tests/` — Offline unit & regression tests (`test_vision.py` against `refs/*.png`, `test_state_machine.py` with `FakeClock` / `FakeController` / `StubVision`).

---

## 2. Mandatory TDD Workflow (All Changes)
Every bugfix, threshold tweak, UI adaptation, or new feature **must** follow **Red → Green → Refactor**:

1. **Red (Test First):**
   - For **vision / UI changes**: place the new BlueStacks/Whatnot screenshot in `refs/` and add a test case in `tests/test_vision.py` asserting the expected `PillState`, `ModalAction`, `BannerStatus`, or `detect_homepage` result.
   - For **behavior / state-machine changes**: add a deterministic test in `tests/test_state_machine.py` using `FakeClock`, `FakeController`, and `StubVision` (never real `time.sleep` or live ADB).
   - Run `python -m pytest tests/ -v` and confirm the new test fails before writing production code.
2. **Green (Minimal Implementation):**
   - Implement the minimal, clean fix in `src/`, `config.yaml`, or `main.py` until the new test and all existing tests pass.
3. **Refactor:**
   - Remove duplication, keep functions small and single-purpose, and preserve existing comments/docstrings unrelated to your change.
4. **Verify:**
   - Run the full suite after your final edit:
     ```powershell
     python -m pytest tests/ -v
     python main.py --help
     ```
   - Never report tests as passing unless run after the final edit with all cases green.

---

## 3. Critical Domain Invariants
- **Never hijack desktop input:** All taps and swipes must go through `DeviceController` / `AdbClient`, never Win32 `SendInput`.
- **Never call `controller.back()` (`KEYCODE_BACK`) inside a live stream:** Giveaway modals (`Enter Giveaway`, `Follow Host & Enter Giveaway`, `How to Enter`) are in-stream overlays; `KEYCODE_BACK` exits to the Whatnot homepage. Skip via swipe (`HOPPING`) or dismiss via neutral center-video tap.
- **Keep ROIs and swipes normalized (`0.0–1.0`):** Standard and `$5`/`$15` gift-card giveaways shift both the top-right pill and the white modal button vertically. Never hardcode pixel coordinates.
- **Keep Sobel glyph matching isolated:** Do not match raw grayscale pixels over the full translucent pill (shifting backgrounds and changing entry counts cause misclassifications).
- **Do not filter giveaways by prize title OCR:** Sellers frequently label high-value giveaways generically (e.g., `"Givvy"` or `"Random SR"`).
- **Respect `.gitignore`:** Never commit `kb_vault/`, `__pycache__/`, `.pytest_cache/`, or `logs/`.
