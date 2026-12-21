# Rokion Battery Tester Dashboard

**Version:** 1.0.0-beta  
**Author:** Stalin D'Cunha

A desktop application for analyzing battery test data exported from the **Orion BMS2** software. Upload a CSV file, select the vehicle class and pack serial number, and instantly view a full set of diagnostics, KPIs, and charts — with one-click PDF export.

---

## Features

### Data Input
- Drag-and-drop (or click-to-browse) CSV upload from Orion BMS2
- Filename displayed inside the upload card after a file is attached
- **Vehicle Class** selector (R100, R200, R300, R710, R400) and **Pack Serial Number** text field required before any results are shown
- Warning shown below the serial number field if either input is missing

### Pass / Fail Capacity Card
- Automatically calculates whether the pack meets **95% of rated capacity**
- Rated Ah by model: R100 / R200 / R300 / R710 = 280 Ah, R400 = 288 Ah
- Displays a large **PASS** (green) or **FAIL** (red) result with actual vs required Ah

### KPI Cards
All cards are equal height and displayed in a uniform grid:

| KPI | Description |
|---|---|
| Total Ah | Cumulative amp-hours discharged |
| Peak Current | Maximum pack current (A) |
| RMS Current | Time-weighted root-mean-square pack current (A) |
| Temperature | Min–Max temperature range (°C) |
| Pack Voltage | Min–Max voltage range (V) |
| Max Cell Delta | Largest cell voltage delta + which cells |
| Min Cell Delta | Smallest cell voltage delta + which cells |
| High Cell R | Highest cell internal resistance (Ω) + cell ID |
| Low Cell R | Lowest cell internal resistance (Ω) + cell ID |
| Highest Cell V | Highest individual cell voltage across the whole test (V) + cell ID, excluding faulted readings |
| Lowest Cell V | Lowest individual cell voltage across the whole test (V) + cell ID, excluding faulted readings |
| Faulted Cells | Count of cells that went outside 2.5–3.65 V |

### Advanced Pack Metrics (collapsible)
Click the **Advanced Pack Metrics** button to expand/collapse a full set of interactive charts:

1. **Cell Voltages over time (V)** — per-cell line chart with colour-coded traces and side legend
2. **Cell Voltage Delta (High – Low) over time (V)** — delta between healthiest cells
3. **Cell Resistance — Max & Min over time (Ω)** — per-cell resistance traces with Max/Min highlights
4. **Average Temperature over time (°C)** — High, Low, and Average temperature traces
5. **Amp-Hours (Ah) over time** — cumulative energy delivered
6. **Pack Voltage & SOC over time** — dual-axis chart (voltage + state of charge %)
7. **Discharge Current (A)** — current draw over time
8. **Power Output over time (W)** — V × I over time
9. **Cell Balance — per-cell voltage (beginning / middle / end)** — side-by-side heatmap columns of every cell's voltage at the start, time midpoint, and end of the test (faulted readings flagged with ⚠)
10. **Cell Resistance — end of test (Ω)** — heatmap column of every cell's resistance at test end, matching the Cell Balance style (green = lowest, red = highest; mean shown in the header)

### PDF Export
- Click **Export PDF** in the top-right of the results area
- A progress dialog appears while the export renders (do not close the window)
- Generates a **single-page landscape A4 PDF** containing:
  - Header: vehicle class, serial number, test date/time, duration, sample count
  - Pass/Fail badge with actual vs required Ah
  - Full-width KPI strip
  - 3 × 4 chart grid (all 10 graphs)
- **Desktop window (exe or `python app.py`):** PDF saved to your `Downloads` folder and opened automatically (an existing file of the same name gets a ` (1)` suffix rather than being overwritten)
- **Served to a regular browser:** PDF downloads via the browser

---

## Running from Source

### Requirements

Python **3.12** and the following packages:

```
pip install dash dash-bootstrap-components plotly pandas numpy kaleido reportlab pywebview
```

### Start the app

```bash
python app.py
```

A splash screen appears while the server starts, then the dashboard opens in a native desktop window — no browser required.

---

## Standalone Executable

A pre-built Windows executable is in:

```
dist/RokionBatteryDashboard/RokionBatteryDashboard.exe
```

- Double-click `RokionBatteryDashboard.exe` to launch
- The `_internal/` folder **must remain next to the `.exe`**
- No Python installation required on the target machine
- Requires **Windows 10/11** with the Microsoft Edge WebView2 runtime (pre-installed on Windows 11)

To rebuild after code changes:

```bash
python -m PyInstaller --noconfirm RokionDashboard.spec
```

---

## CSV Format

The dashboard expects a CSV exported from **Orion BMS2** with at least the following columns:

| Column | Description |
|---|---|
| `Time` | Timestamp — `Www Mmm DD HH:MM:SS CST YYYY` |
| `Pack Voltage` | Total pack voltage (V) |
| `Pack Current` | Pack current (A) |
| `State of Charge` | SOC (%) |
| `High Temperature` | Highest cell temperature (°C) |
| `Low Temperature` | Lowest cell temperature (°C) |
| `Cell Voltage N` | Per-cell voltage columns (one per cell) |
| `Cell Resistance N` | Per-cell resistance columns (optional) |

---

## Tech Stack

| Component | Library |
|---|---|
| UI framework | [Dash](https://dash.plotly.com/) 4.x + [dash-bootstrap-components](https://dash-bootstrap-components.opensource.faculty.ai/) (DARKLY theme) |
| Charts | [Plotly](https://plotly.com/python/) graph_objects |
| Data processing | pandas, numpy |
| PDF generation | reportlab (Canvas) + kaleido (figure PNG rendering) |
| Desktop window | [pywebview](https://pywebview.flowrl.com/) (Edge WebView2) + tkinter splash screen |
| Packaging | PyInstaller 6.x |

---

## Rated Capacity Reference

| Vehicle Class | Rated Ah | Pass Threshold (95%) |
|---|---|---|
| R100 | 280 Ah | 266.0 Ah |
| R200 | 280 Ah | 266.0 Ah |
| R300 | 280 Ah | 266.0 Ah |
| R710 | 280 Ah | 266.0 Ah |
| R400 | 288 Ah | 273.6 Ah |
