# whatnot bootleg givvy script test WIP

**free stuff test**  
- stay mode - stay on one stream   
- hop mode - hops after givvy pops  

![pic](refs/readmepic.png)

### Bluestacks setup:
1. open instance (540x960) -> Settings (gear icon) -> Advanced
2. Toggle **Android debug bridge (ADB)** -> ON and save
3. verify in ps (optional):  
```powershell
   & "C:\Program Files\BlueStacks_nxt\HD-Adb.exe" connect 127.0.0.1:5555
   & "C:\Program Files\BlueStacks_nxt\HD-Adb.exe" devices
```
and `127.0.0.1:5555   device` exists

### dependencies:
make a venv, then  
```powershell
python -m pip install -r requirements.txt
```

### launch:
1. clone and cd to dir
2. copy `config.yaml.example` to `config.yaml` and customize (e.g., `blocked_hosts`, timeouts)
3. have instance open and be in stream
4. terminal (hop default):
```powershell
   python main.py 
   python main.py --debug  # to display debug window
```

### controls:
- m: toggle hop/stay
- p: pause/resume (stops captures and freezes the debug preview)
- q: quit

### Memory use during long sessions

If `HD-Player.exe` keeps growing, try **window capture**. It reads the Android display inside
BlueStacks and skips ADB screenshots, including after swipes. ADB still handles touch input
and reports the Android resolution. The default stays `--capture adb`.

Set `bluestacks.window_title` in `config.yaml` to the full, unique title of the instance
at `bluestacks.adb_serial`. Keep the window restored and close to its Android resolution.
First verify that the debug preview shows the right instance and the markers line up.

```powershell
python main.py --capture window --dry-run --debug
```

Press `q` to exit the preview. To run with input enabled, use `python main.py --capture window`.
Window capture stops on a minimized, missing, blank or wrong-aspect display. If your renderer
doesn't support it, use `--capture adb`. In ADB mode, increasing `behavior.idle_poll_interval_sec`
reduces screenshots while waiting and may delay detection of the outcome.

To compare sessions, check private memory for Python and BlueStacks separately after OCR
warms up. Run this command periodically in a second PowerShell terminal and compare the same
process IDs. The working set can shrink while private memory is growing.

```powershell
Get-Process -Name python,HD-Player | Select-Object ProcessName,Id,
    @{Name='PrivateMiB'; Expression={[math]::Round($_.PrivateMemorySize64 / 1MB)}},
    @{Name='WorkingSetMiB'; Expression={[math]::Round($_.WorkingSet64 / 1MB)}}
```

For lower Python peak memory, try `ocr_threads: 2` under `vision` in `config.yaml`.
The default of `0` lets ONNX Runtime choose the thread count. A low limit can slow OCR.
Switching capture methods won't release memory already held by a running emulator.

### possible problems?
- giveaway text in the stream itself messes up OCR?
- fast "sudden death" wheels dont give OCR + delay enough time to enter the giveaway -> find a way to optimize (?)
- more tbd
