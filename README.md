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
3. open a stream, the Whatnot Home feed, or the BlueStacks launcher with the Whatnot icon visible
4. terminal (hop default):
```powershell
   python main.py 
   python main.py --debug  # to display debug window
   python main.py --giftcard  # only enter Whatnot gift card giveaways
```

### controls:
- m: toggle hop/stay
- p: pause/resume (stops captures and freezes the debug preview)
- q: quit

### memory use during long sessions

If `HD-Player.exe` keeps growing, try **window capture**. The default stays `--capture adb`.

Set `bluestacks.window_title` in `config.yaml` to the full, unique title of the instance

```powershell
python main.py --capture window --dry-run --debug
```

If your renderer doesn't support it, use `--capture adb`. 

### possible problems?
- giveaway text in the stream itself messes up OCR?
- fast "sudden death" wheels dont give OCR + delay enough time to enter the giveaway -> find a way to optimize (?)
- more tbd
