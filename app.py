import base64
import io
import os
import pathlib
import sys
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
app.title = "Rokion Battery Tester Dashboard"
server = app.server

# ── metadata ─────────────────────────────────────────────────────
VERSION = "1.0.0-beta"
AUTHOR  = "Stalin D'Cunha"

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
    "#4A9EE8","#5CC840","#F5A623","#E85C8A","#40C8C8","#E87C30",
    "#A07CDF","#60C4F0","#A8D840","#E85050","#5DCAA5","#F0C040",
    "#CF5C9A","#50B0E8","#88CC40","#E8A030","#8060CF","#40D8E0",
    "#E06060","#60E0A0","#F0A060","#7070D8","#B0D860","#E07090",
]

RATED_AH = {"R100": 280, "R200": 280, "R300": 280, "R710": 280, "R400": 288}

BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, size=23),
    margin=dict(l=90, r=30, t=90, b=80),
    xaxis=dict(gridcolor="rgba(255,255,255,0.07)", showline=False, zeroline=False),
    yaxis=dict(gridcolor="rgba(255,255,255,0.07)", showline=False, zeroline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=20)),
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
        style={"background": BG_CARD, "border": "1px solid #2a3045", "borderRadius": "10px", "padding": "10px"},
        **kwargs,
    )

def kpi(label, value, unit="", color=ACCENT, comment=None):
    children = [
        html.P(label, style={
            "fontSize": "23px", "color": TEXT_MUT, "marginBottom": "4px",
            "textTransform": "uppercase", "letterSpacing": "0.06em",
        }),
        html.Span(value, style={"fontSize": "40px", "fontWeight": "600", "color": color}),
        html.Span(f" {unit}", style={"fontSize": "25px", "color": TEXT_MUT}),
    ]
    if comment:
        children.append(html.P(comment, style={
            "fontSize": "22px", "color": TEXT_MUT, "marginTop": "4px", "marginBottom": 0,
        }))
    return card(dbc.CardBody(children, style={"padding": "14px 16px"}), class_name="h-100")

def parse_csv(contents):
    _, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(io.StringIO(decoded.decode(enc)))
            df.columns = df.columns.str.strip()
            return df
        except (UnicodeDecodeError, Exception):
            continue
    raise ValueError("Could not decode CSV — unsupported file encoding.")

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

    # ── Fault detection ──────────────────────────────────────────────
    CELL_V_MIN = 2.5
    CELL_V_MAX = 3.65

    cell_v_df = df[cell_v_cols].astype(float)
    fault_mask = ~((cell_v_df >= CELL_V_MIN) & (cell_v_df <= CELL_V_MAX))
    faulted_cells = fault_mask.any(axis=0)  # which cells had at least one bad reading
    faulted_cell_names = [
        col.replace("Cell Voltage ", "C")
        for col in cell_v_cols
        if faulted_cells[col]
    ]

    # ── Clean spread (healthy cells only) ────────────────────────────
    cell_v_clean = cell_v_df.where(~fault_mask)  # NaN out the bad readings
    cell_spread = cell_v_clean.max(axis=1) - cell_v_clean.min(axis=1)

    row_max = cell_v_clean.loc[cell_spread.idxmax()]
    max_hi = row_max.idxmax().replace("Cell Voltage ", "C")
    max_lo = row_max.idxmin().replace("Cell Voltage ", "C")

    row_min = cell_v_clean.loc[cell_spread.idxmin()]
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
        "faulted_cells":    ", ".join(faulted_cell_names) if faulted_cell_names else None,
        "fault_count":      len(faulted_cell_names),
        "max_cell_v":       f"{max(cell_vals):.4f}",
        "max_cell_v_id":    cell_ids[cell_vals.index(max(cell_vals))],
        "min_cell_v":       f"{min(cell_vals):.4f}",
        "min_cell_v_id":    cell_ids[cell_vals.index(min(cell_vals))],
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
        bgcolor="rgba(30,35,48,0.75)", font=dict(size=20),
        orientation="v", xanchor="left", x=1.02, yanchor="top", y=1.0,
        bordercolor="rgba(255,255,255,0.08)", borderwidth=1,
    ))
    apply_time_xaxis(fig_spread_t)
    fig_spread_t.update_layout(margin=dict(l=90, r=160, t=90, b=80))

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
        bgcolor="rgba(30,35,48,0.75)", font=dict(size=20),
        orientation="v", xanchor="left", x=1.02, yanchor="top", y=1.0,
        bordercolor="rgba(255,255,255,0.08)", borderwidth=1,
    ), margin=dict(l=90, r=160, t=90, b=80))

    return kpis, fig_pv_soc, fig_cur, fig_spread_t, fig_heatmap, fig_cell_r, fig_power, fig_ah, fig_avg_temp, fig_delta, fig_r_lines


# ── layout ───────────────────────────────────────────────────────
CHART_H = 950

UPLOAD_DEFAULT = html.Div([
    html.Span("📂 ", style={"fontSize": "20px"}),
    html.Span("Drag & drop CSV here, or ", style={"color": TEXT_MUT, "fontSize": "20px"}),
    html.A("click to browse", style={"color": ACCENT, "cursor": "pointer", "fontSize": "20px"}),
])

app.layout = dbc.Container(fluid=True, style={"background": BG_PAGE, "minHeight": "100vh", "padding": "20px"}, children=[

    dbc.Row(dbc.Col(html.Div([
        html.H4("⚡ Rokion Battery Tester Dashboard",
                style={"color": TEXT, "marginBottom": "2px", "fontWeight": "600"}),
        html.P("Upload a CSV exported from the Orion BMS2 software to analyze results.",
               style={"color": TEXT_MUT, "fontSize": "25px", "margin": 0}),
        html.P(f"v{VERSION}  ·  {AUTHOR}",
               style={"color": TEXT_MUT, "fontSize": "11px", "margin": 0, "marginTop": "6px",
                      "letterSpacing": "0.04em"}),
    ]), width=12), class_name="mb-3"),

    dbc.Row(dbc.Col(
        dcc.Upload(
            id="upload",
            children=UPLOAD_DEFAULT,
            style={
                "width": "100%", "padding": "22px", "textAlign": "center",
                "border": f"2px dashed {ACCENT}", "borderRadius": "10px",
                "background": BG_CARD, "cursor": "pointer",
            },
            multiple=False,
        ), width=12,
    ), class_name="mb-2"),

    dbc.Row(dbc.Col([
        html.P("Vehicle Class", style={
            "fontSize": "23px", "color": TEXT_MUT, "marginTop": "24px", "marginBottom": "6px",
            "textTransform": "uppercase", "letterSpacing": "0.06em",
        }),
        dbc.Select(
            id="vehicle-class",
            options=[{"label": m, "value": m} for m in RATED_AH],
            placeholder="Select model...",
            style={"fontSize": "26px", "background": BG_CARD, "color": TEXT, "border": "1px solid #2a3045"},
        ),
        html.P("Pack Serial Number", style={
            "fontSize": "23px", "color": TEXT_MUT, "marginTop": "24px", "marginBottom": "6px",
            "textTransform": "uppercase", "letterSpacing": "0.06em",
        }),
        dbc.Input(
            id="serial-number",
            type="text",
            placeholder="Enter serial number...",
            style={"fontSize": "26px", "background": BG_CARD, "color": TEXT, "border": "1px solid #2a3045"},
        ),
        html.Div(id="upload-status", style={"marginTop": "12px", "textAlign": "center"}),
    ], md=4), justify="center", class_name="mb-3"),

    html.Div(id="error-msg", style={"color": DANGER, "marginBottom": "10px"}),

    html.Div(id="dashboard", style={"display": "none"}, children=[

        dbc.Row([
            dbc.Col(html.Div(id="file-info", style={"color": TEXT_MUT, "fontSize": "24px"}), style={"textAlign": "center"}),
            dbc.Col(
                dbc.Button("⬇ Export PDF", id="export-btn", size="sm", style={
                    "background": BG_CARD, "border": f"1px solid {ACCENT}", "color": ACCENT,
                    "fontSize": "24px", "fontWeight": "500", "float": "right",
                }),
                width="auto",
            ),
        ], class_name="mb-3 align-items-center"),

        dbc.Row(dbc.Col(html.Div(id="capacity-result"), md={"size": 4, "offset": 4}), class_name="mb-3"),

        dbc.Row(id="kpi-row", class_name="mb-3 g-2 align-items-stretch"),

        # ── Advanced Pack Metrics toggle ──────────────────────────────
        dbc.Row(dbc.Col(
            html.Button(
                id="graphs-toggle",
                n_clicks=0,
                children=html.Div([
                    html.Span("Advanced Pack Metrics", style={"fontWeight": "500", "letterSpacing": "0.04em"}),
                    html.Span("▼", id="toggle-arrow", style={"float": "right", "fontSize": "25px"}),
                ], style={"width": "100%"}),
                style={
                    "width": "100%", "padding": "10px 16px", "textAlign": "left",
                    "background": BG_CARD, "color": TEXT, "border": "1px solid #2a3045",
                    "borderRadius": "8px", "cursor": "pointer", "fontSize": "25px",
                },
            ), width=12,
        ), class_name="mb-3"),

        dbc.Collapse(id="graphs-collapse", is_open=False, children=[

            # Row A: Cell voltages over time
            dbc.Row([
                dbc.Col(card(dcc.Graph(id="fig-spread-t", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
            ], class_name="mb-3 g-2"),

            # Row B: Cell voltages delta
            dbc.Row([
                dbc.Col(card(dcc.Graph(id="fig-delta", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
            ], class_name="mb-3 g-2"),

            # Row C: Cell resistance max/min lines
            dbc.Row([
                dbc.Col(card(dcc.Graph(id="fig-r-lines", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
            ], class_name="mb-3 g-2"),

            # Row D: Average temperature
            dbc.Row([
                dbc.Col(card(dcc.Graph(id="fig-avg-temp", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
            ], class_name="mb-3 g-2"),

            # Row E: AH over time
            dbc.Row([
                dbc.Col(card(dcc.Graph(id="fig-ah", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
            ], class_name="mb-3 g-2"),

            # Row F: Pack Voltage+SOC
            dbc.Row([
                dbc.Col(card(dcc.Graph(id="fig-pv-soc", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
            ], class_name="mb-3 g-2"),

            # Row G: Current | Power
            dbc.Row([
                dbc.Col(card(dcc.Graph(id="fig-cur",   config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
                dbc.Col(card(dcc.Graph(id="fig-power", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            ], class_name="mb-3 g-2"),

            # Row H: Heatmap | Resistance bar
            dbc.Row([
                dbc.Col(card(dcc.Graph(id="fig-heatmap", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
                dbc.Col(card(dcc.Graph(id="fig-cell-r",  config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            ], class_name="mb-3 g-2"),

        ]),
    ]),
    dcc.Store(id="store"),
    dcc.Store(id="export-done"),
    dcc.Download(id="pdf-download"),
    dbc.Modal(
        dbc.ModalBody(
            html.Div([
                dbc.Spinner(size="lg", color="primary"),
                html.H5("Generating PDF Export...",
                        style={"color": TEXT, "marginTop": "20px", "fontWeight": "600"}),
                html.P("Rendering all graphs — please wait and do not close this window.",
                       style={"color": TEXT_MUT, "fontSize": "24px", "marginBottom": 0}),
            ], style={"textAlign": "center", "padding": "30px 20px"}),
            style={"background": BG_CARD},
        ),
        id="export-modal",
        is_open=False,
        centered=True,
        backdrop="static",
        keyboard=False,
    ),
])


# ── Matplotlib-based figure renderer (no kaleido / no Chromium) ──
def _render_fig_png(fig, width=600, height=240):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import numpy as np

    BG, GRID, TICK = "#1e2330", "#2a3045", "#8b92a5"
    FALLBACK = "#378ADD"

    def parse_color(c):
        if isinstance(c, str) and c.startswith("rgba("):
            r, g, b, a = [float(v) for v in c[5:-1].split(",")]
            return (r/255, g/255, b/255, a)
        return c

    def safe_arr(v, dtype=float):
        if v is None:
            return np.array([])
        return np.asarray(v, dtype=dtype)

    # Access trace objects directly — avoids Plotly's binary JSON serialisation
    traces = fig.data
    has_y2 = any(getattr(t, "yaxis", None) == "y2" for t in traces)

    dpi = 100
    mfig, ax1 = plt.subplots(figsize=(width/dpi, height/dpi), dpi=dpi)
    mfig.patch.set_facecolor(BG)
    ax2 = ax1.twinx() if has_y2 else None

    for ax in ([ax1, ax2] if ax2 else [ax1]):
        ax.set_facecolor(BG)
        ax.tick_params(colors=TICK, labelsize=6)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.grid(True, color=GRID, linewidth=0.4, alpha=0.7)

    is_datetime_x = False

    for trace in traces:
        yaxis  = getattr(trace, "yaxis", None)
        target = ax2 if (ax2 and yaxis == "y2") else ax1
        ttype  = trace.type

        if ttype == "scatter":
            x_raw = trace.x
            y_raw = trace.y
            if x_raw is None or len(x_raw) == 0:
                continue
            x = list(x_raw)
            y = safe_arr(y_raw).tolist()

            # numpy.datetime64 / pandas Timestamp → matplotlib handles both natively
            if hasattr(x[0], "year") or isinstance(x[0], np.datetime64):
                is_datetime_x = True

            line  = trace.line or {}
            color = (getattr(line, "color", None)) or FALLBACK
            dash  = getattr(line, "dash", None)
            ls    = "--" if dash else "-"
            lw    = min(float(getattr(line, "width", None) or 1.5), 2.0) / 1.5
            try:
                target.plot(x, y, color=color, linewidth=lw, linestyle=ls)
                if getattr(trace, "fill", None) == "tozeroy":
                    target.fill_between(x, y, alpha=0.15, color=parse_color(color))
            except Exception:
                pass

        elif ttype == "bar":
            x_raw  = trace.x
            y_raw  = trace.y
            x_list = list(x_raw) if x_raw is not None else []
            y_list = safe_arr(y_raw).tolist()
            marker = trace.marker
            colors = (getattr(marker, "color", None) if marker else None) or FALLBACK
            xi     = range(len(x_list))
            try:
                target.bar(xi, y_list, color=colors, width=0.7)
                step = max(1, len(x_list) // 8)
                target.set_xticks(list(xi)[::step])
                target.set_xticklabels(x_list[::step], rotation=45, ha="right", fontsize=5)
            except Exception:
                pass

        elif ttype == "heatmap":
            z_raw  = trace.z
            x_raw  = trace.x
            z      = np.asarray(z_raw) if z_raw is not None else np.array([[]])
            x_list = list(x_raw) if x_raw is not None else []
            zmin   = trace.zmin
            zmax   = trace.zmax
            try:
                target.imshow(z, aspect="auto", cmap="RdYlGn", vmin=zmin, vmax=zmax)
                target.set_yticks([])
                if x_list:
                    step = max(1, len(x_list) // 10)
                    target.set_xticks(range(0, len(x_list), step))
                    target.set_xticklabels(x_list[::step], rotation=45, ha="right", fontsize=5)
            except Exception:
                pass

    if is_datetime_x:
        try:
            ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax1.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
            plt.setp(ax1.get_xticklabels(), rotation=35, ha="right", fontsize=6)
        except Exception:
            pass

    mfig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    mfig.savefig(buf, format="png", facecolor=BG, dpi=dpi)
    plt.close(mfig)
    buf.seek(0)
    return buf.read()


# ── PDF export helper — single page summary ──────────────────────
def _build_pdf(kpis, figures, vehicle_class, serial_number, date_str,
               passed, actual_ah, threshold, rated, filename_csv, test_start, test_end):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib import colors as rc
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import ImageReader

    # ── Page setup ───────────────────────────────────────────────
    PAGE   = landscape(A4)          # 841.89 × 595.28 pt
    PW, PH = PAGE
    M      = 8                      # page margin (pt)

    # Section heights
    H_HDR  = 38                     # header strip
    H_KPI  = 36                     # KPI strip
    GAP    = 4                      # gap between sections
    H_CHRT = PH - M - H_HDR - GAP - H_KPI - GAP - M   # ~509 pt

    # Chart grid: 3 columns × 4 rows  (~2.5:1 cell ratio — matches chart proportions)
    NCOLS, NROWS = 3, 4
    CGAP         = 4                # gap between chart cells
    CW = (PW - 2*M - CGAP*(NCOLS-1)) / NCOLS   # ~273 pt per chart
    CH = (H_CHRT - CGAP*(NROWS-1)) / NROWS      # ~121 pt per chart

    # Y-baselines (reportlab: 0 = bottom)
    y_chrt_bot = M
    y_kpi_bot  = y_chrt_bot + H_CHRT + GAP
    y_hdr_bot  = y_kpi_bot  + H_KPI  + GAP

    # ── Colours ──────────────────────────────────────────────────
    C_BG   = rc.HexColor("#151923")
    C_CARD = rc.HexColor("#1e2330")
    C_BORD = rc.HexColor("#2a3045")
    C_TEXT = rc.HexColor("#e8eaf0")
    C_MUT  = rc.HexColor("#8b92a5")
    C_RES  = rc.HexColor("#4caf50") if passed else rc.HexColor("#ef5350")
    C_RESBG= rc.HexColor("#1a3a1a") if passed else rc.HexColor("#3a1a1a")

    # ── Render figure PNGs via matplotlib (no kaleido / no Chromium) ─
    fig_images = []
    for title, fig in figures.items():
        try:
            img_bytes = _render_fig_png(fig, width=600, height=240)
            fig_images.append((title, ImageReader(io.BytesIO(img_bytes))))
        except Exception:
            fig_images.append((title, None))

    # ── Canvas helpers ───────────────────────────────────────────
    buf = io.BytesIO()
    c   = Canvas(buf, pagesize=PAGE)

    def rect(x, y, w, h, fill, stroke=None, sw=0.5, r=0):
        c.saveState()
        c.setFillColor(fill)
        if r:
            c.roundRect(x, y, w, h, r, fill=1, stroke=0)
        else:
            c.rect(x, y, w, h, fill=1, stroke=0)
        if stroke:
            c.setStrokeColor(stroke)
            c.setLineWidth(sw)
            if r:
                c.roundRect(x, y, w, h, r, fill=0, stroke=1)
            else:
                c.rect(x, y, w, h, fill=0, stroke=1)
        c.restoreState()

    def txt(x, y, s, size, color, bold=False, align="left"):
        c.saveState()
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        if align == "center":
            c.drawCentredString(x, y, str(s))
        elif align == "right":
            c.drawRightString(x, y, str(s))
        else:
            c.drawString(x, y, str(s))
        c.restoreState()

    # ── Draw page ────────────────────────────────────────────────
    # Background
    rect(0, 0, PW, PH, C_BG)

    # Header card
    rect(M, y_hdr_bot, PW - 2*M, H_HDR, C_CARD, C_BORD, r=4)

    # Pass/Fail badge (right side of header)
    BW, BH = 108, H_HDR - 8
    BX = PW - M - 8 - BW
    BY = y_hdr_bot + 4
    rect(BX, BY, BW, BH, C_RESBG, C_RES, sw=1.5, r=3)
    txt(BX + BW/2, BY + BH*0.55, "PASS" if passed else "FAIL", 14, C_RES, bold=True, align="center")
    txt(BX + BW/2, BY + BH*0.18, f"{actual_ah:.1f} / {threshold:.1f} Ah", 6.5, C_MUT, align="center")

    # Header text
    txt(M+10, y_hdr_bot + H_HDR*0.60, "Rokion Battery Tester Dashboard Report", 11, C_TEXT, bold=True)
    info_line = (f"{vehicle_class}  ·  S/N: {serial_number}  ·  "
                 f"{date_str}  ·  {test_start} → {test_end}  ·  "
                 f"Duration: {kpis['duration']}  ·  {kpis['samples']} samples")
    txt(M+10, y_hdr_bot + H_HDR*0.22, info_line, 7.5, C_MUT)

    # KPI strip
    rect(M, y_kpi_bot, PW - 2*M, H_KPI, C_CARD, C_BORD, r=4)
    kpi_items = [
        ("TOTAL AH",       kpis["total_ah"],        "Ah"),
        ("PEAK CURRENT",   kpis["max_cur"],          "A"),
        ("HIGH TEMP",      kpis["max_temp"],         "°C"),
        ("LOW TEMP",       kpis["min_temp"],         "°C"),
        ("PACK VOLTAGE",   kpis["v_range"],          "V"),
        ("MAX SPREAD",     kpis["max_spread"],       "V"),
        ("MIN SPREAD",     kpis["min_spread"],       "V"),
        ("HIGH CELL R",    kpis["max_cell_r"],       "Ω"),
        ("LOW CELL R",     kpis["min_cell_r"],       "Ω"),
        ("HIGHEST CELL V", kpis["max_cell_v"],       "V"),
        ("LOWEST CELL V",  kpis["min_cell_v"],       "V"),
        ("FAULTED CELLS",  str(kpis["fault_count"]), ""),
    ]
    n_kpi  = len(kpi_items)
    kpi_cw = (PW - 2*M) / n_kpi
    for i, (lbl, val, unit) in enumerate(kpi_items):
        kx = M + i*kpi_cw + kpi_cw/2
        txt(kx, y_kpi_bot + H_KPI*0.64, lbl, 5, C_MUT, align="center")
        txt(kx, y_kpi_bot + H_KPI*0.22, f"{val} {unit}".strip(), 8.5, C_TEXT, bold=True, align="center")
        if i > 0:
            c.saveState()
            c.setStrokeColor(C_BORD)
            c.setLineWidth(0.3)
            c.line(M + i*kpi_cw, y_kpi_bot+4, M + i*kpi_cw, y_kpi_bot+H_KPI-4)
            c.restoreState()

    # Chart grid
    for i, (title, img) in enumerate(fig_images):
        col = i % NCOLS
        row = i // NCOLS
        cx  = M + col*(CW + CGAP)
        cy  = y_chrt_bot + (NROWS-1-row)*(CH + CGAP)

        rect(cx, cy, CW, CH, C_CARD, C_BORD, sw=0.3, r=3)
        txt(cx+5, cy + CH - 10, title, 5.5, C_MUT)
        if img:
            c.drawImage(img, cx+1, cy+1, width=CW-2, height=CH-13,
                        preserveAspectRatio=False, mask="auto")

    c.save()
    return buf.getvalue()


# ── callbacks ────────────────────────────────────────────────────
@app.callback(
    Output("upload",        "children"),
    Output("upload-status", "children"),
    Input("store",          "data"),
    Input("vehicle-class",  "value"),
    Input("serial-number",  "value"),
)
def update_upload_status(store, vehicle_class, serial_number):
    if store is None:
        return UPLOAD_DEFAULT, None
    filename = store.get("filename", "file")
    upload_label = html.Div([
        html.Span("✅ ", style={"fontSize": "30px"}),
        html.Span(filename, style={"color": TEXT, "fontWeight": "500", "fontSize": "25px"}),
        html.Br(),
        html.Span("Click to replace", style={"color": TEXT_MUT, "fontSize": "23px"}),
    ])
    missing = []
    if not vehicle_class:
        missing.append("Vehicle Class")
    if not serial_number or not serial_number.strip():
        missing.append("Pack Serial Number")
    if missing:
        warning = html.Span(
            f"⚠ Please enter the {' and '.join(missing)} to view results.",
            style={"fontSize": "24px", "color": WARNING, "fontWeight": "500"},
        )
    else:
        warning = None
    return upload_label, warning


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
    Output("dashboard",        "style"),
    Output("file-info",        "children"),
    Output("capacity-result",  "children"),
    Output("kpi-row",          "children"),
    Output("fig-pv-soc",       "figure"),
    Output("fig-cur",          "figure"),
    Output("fig-spread-t",     "figure"),
    Output("fig-heatmap",      "figure"),
    Output("fig-cell-r",       "figure"),
    Output("fig-power",        "figure"),
    Output("fig-ah",           "figure"),
    Output("fig-avg-temp",     "figure"),
    Output("fig-delta",        "figure"),
    Output("fig-r-lines",      "figure"),
    Input("store",             "data"),
    Input("vehicle-class",     "value"),
    Input("serial-number",     "value"),
    prevent_initial_call=True,
)
def update_dashboard(store, vehicle_class, serial_number):
    empty = go.Figure()
    apply_layout(empty, "")
    nothing = ({"display": "none"}, "", None, [], empty, empty, empty, empty, empty, empty, empty, empty, empty, empty)

    if store is None or not vehicle_class or not serial_number or not serial_number.strip():
        return nothing

    try:
        df = parse_csv(store["csv"])
    except Exception:
        return nothing

    kpis, fig_pv_soc, fig_cur, fig_spread_t, fig_heatmap, fig_cell_r, fig_power, fig_ah, fig_avg_temp, fig_delta, fig_r_lines = build_figures(df)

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
        dbc.Col(kpi("Highest Cell V", kpis["max_cell_v"], "V", DANGER,    comment=kpis["max_cell_v_id"]), md=2, sm=4),
        dbc.Col(kpi("Lowest Cell V",  kpis["min_cell_v"], "V", "#5DCAA5", comment=kpis["min_cell_v_id"]), md=2, sm=4),
        dbc.Col(kpi("Faulted Cells",str(kpis["fault_count"]),"",DANGER if kpis["fault_count"] > 0 else SUCCESS,comment=kpis["faulted_cells"] or "All cells nominal",), md=2, sm=4),
    ]

    # ── Capacity pass/fail card ───────────────────────────────────────
    if vehicle_class and vehicle_class in RATED_AH:
        rated      = RATED_AH[vehicle_class]
        threshold  = rated * 0.95
        actual     = float(kpis["total_ah"])
        passed     = actual >= threshold
        result_color  = "#2e7d32" if passed else "#b71c1c"
        result_border = "#4caf50" if passed else "#ef5350"
        result_label  = "PASS" if passed else "FAIL"
        capacity_card = dbc.Card(dbc.CardBody([
            html.P(f"{vehicle_class} — Capacity Test", style={
                "fontSize": "23px", "color": TEXT_MUT, "marginBottom": "6px",
                "textTransform": "uppercase", "letterSpacing": "0.06em", "textAlign": "center",
            }),
            html.Div(result_label, style={
                "fontSize": "58px", "fontWeight": "700", "color": result_color,
                "textAlign": "center", "letterSpacing": "0.05em",
            }),
            html.P(
                f"{actual:.1f} Ah  ·  ≥ {threshold:.1f} Ah required  (95% of {rated} Ah)",
                style={"fontSize": "23px", "color": TEXT_MUT, "textAlign": "center", "marginTop": "4px", "marginBottom": 0},
            ),
        ], style={"padding": "16px 20px"}),
        style={"background": BG_CARD, "border": f"2px solid {result_border}", "borderRadius": "10px"})
    else:
        capacity_card = None

    return (
        {"display": "block"},
        file_info,
        capacity_card,
        kpi_cols,
        fig_pv_soc, fig_cur,
        fig_spread_t, fig_heatmap, fig_cell_r, fig_power,
        fig_ah, fig_avg_temp, fig_delta, fig_r_lines,
    )


@app.callback(
    Output("graphs-collapse", "is_open"),
    Output("toggle-arrow",    "children"),
    Input("graphs-toggle",    "n_clicks"),
    State("graphs-collapse",  "is_open"),
    prevent_initial_call=True,
)
def toggle_graphs(_, is_open):
    opened = not is_open
    return opened, "▲" if opened else "▼"


# Opens modal instantly in the browser on button click (no server round-trip)
app.clientside_callback(
    "function(n) { return n ? true : false; }",
    Output("export-modal", "is_open"),
    Input("export-btn",    "n_clicks"),
    prevent_initial_call=True,
)

# Closes modal once server signals done — different input means different allow_duplicate fingerprint
@app.callback(
    Output("export-modal", "is_open", allow_duplicate=True),
    Input("export-done",   "data"),
    prevent_initial_call=True,
)
def close_export_modal(_):
    return False


@app.callback(
    Output("pdf-download",  "data"),
    Output("export-done",   "data"),
    Input("export-btn",     "n_clicks"),
    State("store",          "data"),
    State("vehicle-class",  "value"),
    State("serial-number",  "value"),
    prevent_initial_call=True,
)
def export_pdf(_, store, vehicle_class, serial_number):
    if store is None or not vehicle_class or not serial_number:
        return None, dash.no_update

    df = parse_csv(store["csv"])
    kpis, fig_pv_soc, fig_cur, fig_spread_t, fig_heatmap, fig_cell_r, \
        fig_power, fig_ah, fig_avg_temp, fig_delta, fig_r_lines = build_figures(df)

    t0 = pd.to_datetime(df["Time"].iloc[0], format="%a %b %d %H:%M:%S CST %Y", errors="coerce")
    t1 = pd.to_datetime(df["Time"].iloc[-1], format="%a %b %d %H:%M:%S CST %Y", errors="coerce")
    date_str   = t0.strftime("%Y-%m-%d") if not pd.isna(t0) else "unknown"
    test_start = t0.strftime("%H:%M:%S")  if not pd.isna(t0) else "—"
    test_end   = t1.strftime("%H:%M:%S")  if not pd.isna(t1) else "—"

    rated     = RATED_AH[vehicle_class]
    threshold = rated * 0.95
    actual_ah = float(kpis["total_ah"])
    passed    = actual_ah >= threshold

    figures = {
        "Cell Voltages Over Time (V)":             fig_spread_t,
        "Cell Voltage Delta — High vs Low (V)":    fig_delta,
        "Cell Resistance — Max & Min Over Time (Ω)": fig_r_lines,
        "Average Temperature Over Time (°C)":      fig_avg_temp,
        "Amp-Hours (Ah) Over Time":                fig_ah,
        "Pack Voltage & SOC Over Time":            fig_pv_soc,
        "Discharge Current (A)":                   fig_cur,
        "Power Output Over Time (W)":              fig_power,
        "Cell Balance — Per-Cell Voltage (End of Test)": fig_heatmap,
        "Cell Resistance — End of Test (Ω)":       fig_cell_r,
    }

    pdf_bytes = _build_pdf(
        kpis=kpis, figures=figures,
        vehicle_class=vehicle_class, serial_number=serial_number.strip(),
        date_str=date_str, passed=passed, actual_ah=actual_ah,
        threshold=threshold, rated=rated,
        filename_csv=store.get("filename", ""),
        test_start=test_start, test_end=test_end,
    )

    filename = f"{vehicle_class}_{serial_number.strip()}_{date_str}.pdf"

    if getattr(sys, "frozen", False):
        # Running as a PyInstaller exe — pywebview can't handle browser downloads,
        # so save directly to the user's Downloads folder and open it.
        out_path = pathlib.Path.home() / "Downloads" / filename
        out_path.write_bytes(pdf_bytes)
        os.startfile(str(out_path))
        return dash.no_update, True
    else:
        return dcc.send_bytes(pdf_bytes, filename), True


# ── run ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import threading
    import tkinter as tk
    import urllib.request
    import webview

    PORT = 8050

    def run_server():
        app.run(port=PORT, debug=False, use_reloader=False)

    threading.Thread(target=run_server, daemon=True).start()

    # ── Splash screen (runs entirely on main thread via after()) ──
    splash = tk.Tk()
    splash.title("Rokion Battery Tester")
    splash.configure(bg="#151923")
    splash.resizable(False, False)
    sw, sh = splash.winfo_screenwidth(), splash.winfo_screenheight()
    splash.geometry(f"360x160+{(sw-360)//2}+{(sh-160)//2}")
    splash.overrideredirect(True)
    tk.Label(splash, text="⚡ Rokion Battery Tester", fg="#e8eaf0", bg="#151923",
             font=("Segoe UI", 16, "bold")).pack(expand=True, pady=(30, 6))
    tk.Label(splash, text="Starting application…", fg="#8b92a5", bg="#151923",
             font=("Segoe UI", 11)).pack()
    progress = tk.Label(splash, text="●", fg="#378ADD", bg="#151923",
                        font=("Segoe UI", 10))
    progress.pack(pady=(6, 0))

    dot_count = [0]
    def tick():
        dot_count[0] = (dot_count[0] % 4) + 1
        progress.config(text="●" * dot_count[0])
        splash.after(350, tick)
    tick()

    def poll_server():
        """Check if Dash is up yet; when ready, close splash (main thread safe)."""
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}", timeout=0.3)
            splash.destroy()   # ends mainloop — main thread continues below
        except Exception:
            splash.after(300, poll_server)

    splash.after(500, poll_server)
    splash.mainloop()

    # ── Main thread reaches here only after splash.destroy() ──────
    # webview.start() MUST be on the main thread — this is correct.
    webview.create_window(
        title="Rokion Battery Tester Dashboard",
        url=f"http://127.0.0.1:{PORT}",
        width=1400,
        height=900,
        resizable=True,
        min_size=(1024, 700),
    )
    webview.start()
