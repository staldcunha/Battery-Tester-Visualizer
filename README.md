# Orion BMS2 Battery Dashboard

Interactive battery test dashboard built with Python + Dash.
Drop in a CSV exported from the Orion BMS2 software and get instant charts.

---

## What it shows

| Chart | Description |
|---|---|
| KPI cards | SOC range, total Ah, peak current, temperatures, pack voltage range |
| State of charge | SOC % over time |
| Amp-hours discharged | Coulomb-counted Ah integrated from pack current |
| Pack voltage | Full-pack voltage over time |
| Pack current | Charge / discharge current profile |
| Temperature | High & low temp sensor over time |
| Cell voltages over time | All monitored cells on one chart (click legend to isolate) |
| Cell voltages — end of test | Bar chart coloured by deviation from mean |
| Cell resistance — end of test | Internal resistance per cell (if present in CSV) |
| Cell voltage spread | Max−min per cell over the whole test (flags imbalance) |

---

## Running from source (development)

### 1. Install Python 3.11+
Download from https://www.python.org/downloads/ — tick "Add Python to PATH" during install.

### 2. Install dependencies
Open a terminal in this folder and run:

```
pip install -r requirements.txt
```

### 3. Run the app
```
python app.py
```

Your browser will open automatically at http://127.0.0.1:8050

---

## Building a standalone .exe (no Python needed on tester's machine)

### 1. Install PyInstaller
```
pip install pyinstaller
```

### 2. Build
```
pyinstaller battery_dashboard.spec
```

The finished executable will be at:
```
dist\BatteryDashboard.exe
```

Copy that single file to any Windows machine — no Python install required.
Double-click it, wait ~5 seconds for the browser to open, then drop in a CSV.

### Notes
- First launch takes a few seconds while the bundled Python runtime extracts itself
- Windows Defender / antivirus may flag a new unsigned .exe — you can right-click → Properties → Unblock, or sign the exe with a code-signing certificate
- The console window is hidden by default. Change `console=False` to `console=True` in the .spec file if you need to debug a crash

---

## CSV format

The app expects the standard Orion BMS2 CSV export with these columns (plus optional ones):

| Column | Required |
|---|---|
| Time | ✅ |
| State of Charge | ✅ |
| Pack Voltage | ✅ |
| Pack Current | ✅ (for Ah integration) |
| High Temperature | ✅ |
| Low Temperature | ✅ |
| Cell Voltage N | optional (as many as present) |
| Cell Resistance N | optional |
| Open Cell Voltage N | optional (ignored by dashboard) |

---

## Customising

- **Colours**: edit the palette constants at the top of `app.py`
- **Add a chart**: add a new `go.Figure` in `build_figures()` and a new `dcc.Graph` + callback output in the layout
- **Company logo / branding**: add an `html.Img` in the header row
