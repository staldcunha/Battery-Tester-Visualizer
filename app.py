import base64
import io
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
app.title = "Rokion Battery Dashboard"
server = app.server

# ── colours ──────────────────────────────────────────────────────
ACCENT   = "#378ADD"
SUCCESS  = "#3B6D11"
WARNING  = "#BA7517"
DANGER   = "#A32D2D"
BG_CARD  = "#1e2330"
BG_PAGE  = "#151923"
TEXT     = "#e8eaf0"
TEXT_MUT = "#8b92a5"

CELL_COLORS = [
    "#378ADD","#3B6D11","#BA7517","#993556","#0F6E56","#D85A30",
    "#534AB7","#185FA5","#639922","#A32D2D","#5DCAA5","#EF9F27",
    "#4A1B0C","#0C447C","#27500A","#633806","#4B1528","#042C53",
    "#173404","#412402","#501313","#26215C","#04342C","#711b13",
]

BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, size=11),
    margin=dict(l=50, r=20, t=35, b=40),
    xaxis=dict(gridcolor="rgba(255,255,255,0.07)", showline=False, zeroline=False),
    yaxis=dict(gridcolor="rgba(255,255,255,0.07)", showline=False, zeroline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
)

def apply_layout(fig, title, yrange=None, legend_override=None):
    fig.update_layout(**BASE_LAYOUT, title=dict(text=title, x=0.5, xanchor="center"))
    if yrange is not None:
        fig.update_yaxes(range=yrange)
    if legend_override is not None:
        fig.update_layout(legend=legend_override)
    return fig

def apply_time_xaxis(fig):
    fig.update_xaxes(nticks=8, tickangle=-35, tickformat="%H:%M:%S")
    return fig

# ── helpers ──────────────────────────────────────────────────────
def card(children, **kwargs):
    return dbc.Card(
        children,
        style={"background": BG_CARD, "border": "1px solid #2a3045", "borderRadius": "10px"},
        **kwargs,
    )

def kpi(label, value, unit="", color=ACCENT, comment=None):
    children = [
        html.P(label, style={
            "fontSize": "11px", "color": TEXT_MUT, "marginBottom": "4px",
            "textTransform": "uppercase", "letterSpacing": "0.06em",
        }),
        html.Span(value, style={"fontSize": "26px", "fontWeight": "600", "color": color}),
        html.Span(f" {unit}", style={"fontSize": "13px", "color": TEXT_MUT}),
    ]
    if comment:
        children.append(html.P(comment, style={
            "fontSize": "10px", "color": TEXT_MUT, "marginTop": "4px", "marginBottom": 0,
        }))
    return card(dbc.CardBody(children, style={"padding": "14px 16px"}))

def parse_csv(contents):
    _, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)
    df = pd.read_csv(io.StringIO(decoded.decode("utf-8")))
    df.columns = df.columns.str.strip()
    return df

def compute_ah(df):
    df = df.copy()
    df["_Time"] = pd.to_datetime(df["Time"], format="%a %b %d %H:%M:%S CST %Y", errors="coerce")
    dt_h = df["_Time"].diff().dt.total_seconds().fillna(0) / 3600.0
    df["Ah"] = (df["Pack Current"] * dt_h).cumsum()
    return df

def time_labels(df):
    return pd.to_datetime(df["Time"], format="%a %b %d %H:%M:%S CST %Y", errors="coerce")

def downsample(series, n=300):
    if len(series) <= n:
        return series
    idx = np.round(np.linspace(0, len(series) - 1, n)).astype(int)
    return series.iloc[idx]

def get_duration(df):
    try:
        t = pd.to_datetime(df["Time"], format="%a %b %d %H:%M:%S CST %Y", errors="coerce")
        delta = int((t.iloc[-1] - t.iloc[0]).total_seconds())
        m, s = divmod(delta, 60)
        h, m = divmod(m, 60)
        return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"
    except Exception:
        return "—"

# ── figure builders ───────────────────────────────────────────────
def build_figures(df):
    df = compute_ah(df)
    t    = time_labels(df)
    t_ds = downsample(t)
    idx  = t_ds.index

    cell_v_cols = [c for c in df.columns if "Cell Voltage" in c and "Open" not in c]
    cell_r_cols = [c for c in df.columns if "Cell Resistance" in c]
    last     = df.iloc[-1]
    cell_ids = [c.replace("Cell Voltage ", "C") for c in cell_v_cols]
    cell_vals = [float(last[c]) for c in cell_v_cols]

    cell_spread = df[cell_v_cols].max(axis=1) - df[cell_v_cols].min(axis=1)

    row_max = df[cell_v_cols].loc[cell_spread.idxmax()]
    max_hi = row_max.idxmax().replace("Cell Voltage ", "C")
    max_lo = row_max.idxmin().replace("Cell Voltage ", "C")

    row_min = df[cell_v_cols].loc[cell_spread.idxmin()]
    min_hi = row_min.idxmax().replace("Cell Voltage ", "C")
    min_lo = row_min.idxmin().replace("Cell Voltage ", "C")

    if cell_r_cols:
        r_df_all  = df[cell_r_cols].astype(float)
        r_max_val = float(r_df_all.max().max())
        r_min_val = float(r_df_all.min().min())
        r_max_id  = r_df_all.max().idxmax().replace("Cell Resistance ", "C")
        r_min_id  = r_df_all.min().idxmin().replace("Cell Resistance ", "C")
    else:
        r_max_val = r_min_val = 0.0
        r_max_id  = r_min_id  = "—"

    kpis = {
        "soc_range":        f"{df['State of Charge'].min():.0f}–{df['State of Charge'].max():.0f}",
        "total_ah":         f"{df['Ah'].iloc[-1]:.1f}",
        "max_cur":          f"{df['Pack Current'].max():.0f}",
        "max_temp":         f"{df['High Temperature'].max():.0f}",
        "min_temp":         f"{df['Low Temperature'].min():.0f}",
        "v_range":          f"{df['Pack Voltage'].min():.1f}–{df['Pack Voltage'].max():.1f}",
        "max_spread":       f"{cell_spread.max():.4f}",
        "max_spread_cells": f"{max_hi} vs {max_lo}",
        "min_spread":       f"{cell_spread.min():.4f}",
        "min_spread_cells": f"{min_hi} vs {min_lo}",
        "max_cell_r":       f"{r_max_val:.4f}",
        "max_cell_r_id":    r_max_id,
        "min_cell_r":       f"{r_min_val:.4f}",
        "min_cell_r_id":    r_min_id,
        "samples":          f"{len(df):,}",
        "duration":         get_duration(df),
    }

    # 1. Pack Voltage + SOC over time (dual y-axis)
    fig_pv_soc = make_subplots(specs=[[{"secondary_y": True}]])
    fig_pv_soc.add_trace(go.Scatter(
        x=t_ds, y=df["Pack Voltage"].iloc[idx], mode="lines",
        line=dict(color=SUCCESS, width=2), name="Pack Voltage",
    ), secondary_y=False)
    fig_pv_soc.add_trace(go.Scatter(
        x=t_ds, y=df["State of Charge"].iloc[idx], mode="lines",
        line=dict(color=ACCENT, width=2, dash="dot"), name="SOC",
    ), secondary_y=True)
    apply_layout(fig_pv_soc, "Pack Voltage & SOC over time")
    fig_pv_soc.update_yaxes(
        title_text="Pack Voltage (V)", title_font=dict(color=SUCCESS),
        tickfont=dict(color=TEXT), gridcolor="rgba(255,255,255,0.07)",
        showline=False, zeroline=False, secondary_y=False,
    )
    fig_pv_soc.update_yaxes(
        title_text="SOC (%)", title_font=dict(color=ACCENT),
        tickfont=dict(color=ACCENT), range=[0, 105],
        gridcolor="rgba(0,0,0,0)", showline=False, zeroline=False,
        secondary_y=True,
    )
    apply_time_xaxis(fig_pv_soc)

    # 2. Pack voltage vs SOC (discharge curve)
    fig_discharge = go.Figure()
    fig_discharge.add_trace(go.Scatter(
        x=df["State of Charge"].iloc[idx], y=df["Pack Voltage"].iloc[idx],
        mode="lines", line=dict(color=ACCENT, width=2), name="V vs SOC",
    ))
    apply_layout(fig_discharge, "Pack Voltage vs SOC (discharge curve)")
    fig_discharge.update_xaxes(title_text="SOC (%)", range=[0, 105])
    fig_discharge.update_yaxes(title_text="Pack Voltage (V)")

    # 3. Discharge current over time
    fig_cur = go.Figure()
    fig_cur.add_trace(go.Scatter(
        x=t_ds, y=df["Pack Current"].iloc[idx], mode="lines",
        line=dict(color=WARNING, width=2),
        fill="tozeroy", fillcolor="rgba(186,117,23,0.15)", name="Current",
    ))
    apply_layout(fig_cur, "Discharge Current (A)")
    apply_time_xaxis(fig_cur)

    # 5. Per-cell voltage over time (selectable via legend)
    fig_spread_t = go.Figure()
    for i, col in enumerate(cell_v_cols):
        fig_spread_t.add_trace(go.Scatter(
            x=t_ds, y=df[col].iloc[idx], mode="lines",
            line=dict(color=CELL_COLORS[i % len(CELL_COLORS)], width=1.5),
            name=col.replace("Cell Voltage ", "C"),
        ))
    apply_layout(fig_spread_t, "Cell voltages over time (V)", legend_override=dict(
        bgcolor="rgba(0,0,0,0)", font=dict(size=9),
        orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
    ))
    apply_time_xaxis(fig_spread_t)

    # 6. Per-cell voltage heatmap (end of test)
    fig_heatmap = go.Figure()
    fig_heatmap.add_trace(go.Heatmap(
        z=[cell_vals],
        x=cell_ids,
        y=["End of test"],
        zmin=min(cell_vals) - 0.005,
        zmax=max(cell_vals) + 0.005,
        colorscale=[[0, DANGER], [0.5, WARNING], [1, SUCCESS]],
        showscale=True,
        colorbar=dict(title=dict(text="V", font=dict(color=TEXT)), tickfont=dict(color=TEXT)),
        hovertemplate="%{x}: %{z:.4f} V<extra></extra>",
    ))
    apply_layout(fig_heatmap, "Cell balance — per-cell voltage (end of test)")
    fig_heatmap.update_yaxes(showticklabels=False)

    # 7. Per-cell internal resistance comparison
    fig_cell_r = go.Figure()
    apply_layout(fig_cell_r, "Cell Resistance — end of test (Ω)")
    if cell_r_cols:
        r_ids  = [c.replace("Cell Resistance ", "C") for c in cell_r_cols]
        r_vals = [float(last[c]) for c in cell_r_cols]
        mean_r = float(np.mean(r_vals))
        r_colors = [
            DANGER if v > mean_r * 1.2 else (WARNING if v > mean_r * 1.1 else ACCENT)
            for v in r_vals
        ]
        fig_cell_r.add_trace(go.Bar(x=r_ids, y=r_vals, marker_color=r_colors, name="Cell R"))
        fig_cell_r.add_hline(
            y=mean_r, line_dash="dot", line_color=TEXT_MUT,
            annotation_text=f"mean {mean_r:.4f} Ω", annotation_font_color=TEXT_MUT,
        )

    # 8. Power output over time (V × I)
    power = df["Pack Voltage"].iloc[idx] * df["Pack Current"].iloc[idx]
    fig_power = go.Figure()
    fig_power.add_trace(go.Scatter(
        x=t_ds, y=power, mode="lines",
        line=dict(color="#5DCAA5", width=2),
        fill="tozeroy", fillcolor="rgba(93,202,165,0.15)", name="Power",
    ))
    apply_layout(fig_power, "Power output over time (W)")
    apply_time_xaxis(fig_power)

    # 9. Amp-hours over time
    fig_ah = go.Figure()
    fig_ah.add_trace(go.Scatter(
        x=t_ds, y=df["Ah"].iloc[idx], mode="lines",
        line=dict(color="#5DCAA5", width=2),
        fill="tozeroy", fillcolor="rgba(93,202,165,0.15)", name="Ah",
    ))
    apply_layout(fig_ah, "Amp-Hours (Ah) over time")
    apply_time_xaxis(fig_ah)
    fig_ah.update_yaxes(title_text="Ah")

    # 10. Average temperature over time
    avg_temp = (df["High Temperature"] + df["Low Temperature"]) / 2.0
    fig_avg_temp = go.Figure()
    fig_avg_temp.add_trace(go.Scatter(
        x=t_ds, y=df["High Temperature"].iloc[idx], mode="lines",
        line=dict(color=DANGER, width=1.5, dash="dot"), name="High Temp",
    ))
    fig_avg_temp.add_trace(go.Scatter(
        x=t_ds, y=df["Low Temperature"].iloc[idx], mode="lines",
        line=dict(color=ACCENT, width=1.5, dash="dot"), name="Low Temp",
    ))
    fig_avg_temp.add_trace(go.Scatter(
        x=t_ds, y=avg_temp.iloc[idx], mode="lines",
        line=dict(color=WARNING, width=2.5), name="Avg Temp",
        fill="tozeroy", fillcolor="rgba(186,117,23,0.10)",
    ))
    apply_layout(fig_avg_temp, "Average Temperature over time (°C)")
    apply_time_xaxis(fig_avg_temp)
    fig_avg_temp.update_yaxes(title_text="Temperature (°C)")

    # 11. Cell voltage delta (high – low) over time
    fig_delta = go.Figure()
    fig_delta.add_trace(go.Scatter(
        x=t_ds, y=cell_spread.iloc[idx], mode="lines",
        line=dict(color=DANGER, width=2),
        fill="tozeroy", fillcolor="rgba(163,45,45,0.15)", name="Cell ΔV",
    ))
    apply_layout(fig_delta, "Cell Voltage Delta (High – Low) over time (V)")
    apply_time_xaxis(fig_delta)
    fig_delta.update_yaxes(title_text="ΔV (V)")

    # 12. Cell resistance max / min lines over time
    fig_r_lines = go.Figure()
    apply_layout(fig_r_lines, "Cell Resistance — Max & Min over time (Ω)")
    if cell_r_cols:
        r_df = df[cell_r_cols]
        r_max = r_df.max(axis=1)
        r_min = r_df.min(axis=1)
        r_max_cell = r_df.idxmax(axis=1).iloc[-1].replace("Cell Resistance ", "C")
        r_min_cell = r_df.idxmin(axis=1).iloc[-1].replace("Cell Resistance ", "C")
        for i, col in enumerate(cell_r_cols):
            fig_r_lines.add_trace(go.Scatter(
                x=t_ds, y=r_df[col].iloc[idx], mode="lines",
                line=dict(color=CELL_COLORS[i % len(CELL_COLORS)], width=1),
                name=col.replace("Cell Resistance ", "C"), opacity=0.5,
            ))
        fig_r_lines.add_trace(go.Scatter(
            x=t_ds, y=r_max.iloc[idx], mode="lines",
            line=dict(color=DANGER, width=2.5), name=f"Max ({r_max_cell})",
        ))
        fig_r_lines.add_trace(go.Scatter(
            x=t_ds, y=r_min.iloc[idx], mode="lines",
            line=dict(color="#5DCAA5", width=2.5), name=f"Min ({r_min_cell})",
        ))
    apply_time_xaxis(fig_r_lines)
    fig_r_lines.update_yaxes(title_text="Resistance (Ω)")
    fig_r_lines.update_layout(legend=dict(
        bgcolor="rgba(0,0,0,0)", font=dict(size=9),
        orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
    ))

    return kpis, fig_pv_soc, fig_discharge, fig_cur, fig_spread_t, fig_heatmap, fig_cell_r, fig_power, fig_ah, fig_avg_temp, fig_delta, fig_r_lines


# ── layout ───────────────────────────────────────────────────────
CHART_H = 420

app.layout = dbc.Container(fluid=True, style={"background": BG_PAGE, "minHeight": "100vh", "padding": "20px"}, children=[

    dbc.Row(dbc.Col(html.Div([
        html.H4("⚡ Rokion Battery Dashboard",
                style={"color": TEXT, "marginBottom": "2px", "fontWeight": "600"}),
        html.P("Upload a CSV exported from the Orion BMS2 software to analyze results.",
               style={"color": TEXT_MUT, "fontSize": "13px", "margin": 0}),
    ]), width=12), class_name="mb-3"),

    dbc.Row(dbc.Col(
        dcc.Upload(
            id="upload",
            children=html.Div([
                html.Span("📂 ", style={"fontSize": "20px"}),
                html.Span("Drag & drop CSV here, or ", style={"color": TEXT_MUT}),
                html.A("click to browse", style={"color": ACCENT, "cursor": "pointer"}),
            ]),
            style={
                "width": "100%", "padding": "22px", "textAlign": "center",
                "border": f"2px dashed {ACCENT}", "borderRadius": "10px",
                "background": BG_CARD, "cursor": "pointer",
            },
            multiple=False,
        ), width=12), class_name="mb-3"),

    html.Div(id="error-msg", style={"color": DANGER, "marginBottom": "10px"}),

    html.Div(id="dashboard", style={"display": "none"}, children=[

        html.Div(id="file-info", style={"color": TEXT_MUT, "fontSize": "12px", "marginBottom": "16px"}),

        dbc.Row(id="kpi-row", class_name="mb-3 g-2"),

        # Row A: Pack Voltage+SOC | Discharge curve
        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-pv-soc",    config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            dbc.Col(card(dcc.Graph(id="fig-discharge", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
        ], class_name="mb-3 g-2"),

        # Row B: Current | Power
        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-cur",   config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            dbc.Col(card(dcc.Graph(id="fig-power", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
        ], class_name="mb-3 g-2"),

        # Row C: AH over time | Cell voltage delta
        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-ah",    config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            dbc.Col(card(dcc.Graph(id="fig-delta", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
        ], class_name="mb-3 g-2"),

        # Row D: Average temperature
        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-avg-temp", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
        ], class_name="mb-3 g-2"),

        # Row E: Cell voltages over time (full width, taller for legend)
        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-spread-t", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
        ], class_name="mb-3 g-2"),

        # Row F: Heatmap | Resistance bar
        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-heatmap", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            dbc.Col(card(dcc.Graph(id="fig-cell-r",  config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
        ], class_name="mb-3 g-2"),

        # Row G: Cell resistance max/min lines (full width, taller for legend)
        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-r-lines", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
        ], class_name="mb-3 g-2"),

    ]),

    dcc.Store(id="store"),
])


# ── callbacks ────────────────────────────────────────────────────
@app.callback(
    Output("store",     "data"),
    Output("error-msg", "children"),
    Input("upload",     "contents"),
    State("upload",     "filename"),
    prevent_initial_call=True,
)
def store_data(contents, filename):
    if contents is None:
        return None, ""
    try:
        parse_csv(contents)
        return {"csv": contents, "filename": filename}, ""
    except Exception as e:
        return None, f"Error reading file: {e}"


@app.callback(
    Output("dashboard",    "style"),
    Output("file-info",    "children"),
    Output("kpi-row",      "children"),
    Output("fig-pv-soc",   "figure"),
    Output("fig-discharge","figure"),
    Output("fig-cur",      "figure"),
    Output("fig-spread-t", "figure"),
    Output("fig-heatmap",  "figure"),
    Output("fig-cell-r",   "figure"),
    Output("fig-power",    "figure"),
    Output("fig-ah",       "figure"),
    Output("fig-avg-temp", "figure"),
    Output("fig-delta",    "figure"),
    Output("fig-r-lines",  "figure"),
    Input("store",         "data"),
    prevent_initial_call=True,
)
def update_dashboard(store):
    empty = go.Figure()
    apply_layout(empty, "")
    nothing = ({"display": "none"}, "", [], empty, empty, empty, empty, empty, empty, empty, empty, empty, empty, empty)

    if store is None:
        return nothing

    try:
        df = parse_csv(store["csv"])
    except Exception:
        return nothing

    kpis, fig_pv_soc, fig_discharge, fig_cur, fig_spread_t, fig_heatmap, fig_cell_r, fig_power, fig_ah, fig_avg_temp, fig_delta, fig_r_lines = build_figures(df)

    file_info = [
        html.Span(f"📄 {store['filename']}", style={"marginRight": "20px"}),
        html.Span(f"🕐 {df['Time'].iloc[0]}  →  {df['Time'].iloc[-1]}", style={"marginRight": "20px"}),
        html.Span(f"📊 {kpis['samples']} samples  ·  {kpis['duration']}"),
    ]

    kpi_cols = [
        dbc.Col(kpi("Total Ah",         kpis["total_ah"],  "Ah",  "#5DCAA5"), md=2, sm=4),
        dbc.Col(kpi("Peak current",     kpis["max_cur"],   "A",   WARNING),   md=2, sm=4),
        dbc.Col(kpi("High Temperature", kpis["max_temp"],  "°C",  DANGER),    md=2, sm=4),
        dbc.Col(kpi("Low Temperature",  kpis["min_temp"],  "°C",  ACCENT),    md=2, sm=4),
        dbc.Col(kpi("Pack Voltage",     kpis["v_range"],    "V",   SUCCESS),   md=2, sm=4),
        dbc.Col(kpi("Max Cell Spread", kpis["max_spread"], "V", DANGER, comment=kpis["max_spread_cells"]), md=2, sm=4),
        dbc.Col(kpi("Min Cell Spread", kpis["min_spread"], "V", ACCENT, comment=kpis["min_spread_cells"]), md=2, sm=4),
        dbc.Col(kpi("High Cell R", kpis["max_cell_r"], "Ω", DANGER,  comment=kpis["max_cell_r_id"]), md=2, sm=4),
        dbc.Col(kpi("Low Cell R",  kpis["min_cell_r"], "Ω", "#5DCAA5", comment=kpis["min_cell_r_id"]), md=2, sm=4),
    ]

    return (
        {"display": "block"},
        file_info,
        kpi_cols,
        fig_pv_soc, fig_discharge, fig_cur,
        fig_spread_t, fig_heatmap, fig_cell_r, fig_power,
        fig_ah, fig_avg_temp, fig_delta, fig_r_lines,
    )


# ── run ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import webbrowser, threading, time

    def open_browser():
        time.sleep(1.2)
        webbrowser.open("http://127.0.0.1:8050")

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(debug=True, port=8050)
