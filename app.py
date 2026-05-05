import base64
import io
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
app.title = "Orion BMS2 Battery Dashboard"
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

# Base layout applied to every figure — NO legend/yaxis keys here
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
    """Apply BASE_LAYOUT to a figure then optionally override yrange / legend."""
    fig.update_layout(**BASE_LAYOUT, title=title)
    if yrange is not None:
        fig.update_yaxes(range=yrange)
    if legend_override is not None:
        fig.update_layout(legend=legend_override)
    return fig

# ── helpers ──────────────────────────────────────────────────────
def card(children, **kwargs):
    return dbc.Card(
        children,
        style={"background": BG_CARD, "border": "1px solid #2a3045", "borderRadius": "10px"},
        **kwargs,
    )

def kpi(label, value, unit="", color=ACCENT):
    return card(dbc.CardBody([
        html.P(label, style={
            "fontSize": "11px", "color": TEXT_MUT, "marginBottom": "4px",
            "textTransform": "uppercase", "letterSpacing": "0.06em",
        }),
        html.Span(value, style={"fontSize": "26px", "fontWeight": "600", "color": color}),
        html.Span(f" {unit}", style={"fontSize": "13px", "color": TEXT_MUT}),
    ], style={"padding": "14px 16px"}))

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
    t = pd.to_datetime(df["Time"], format="%a %b %d %H:%M:%S CST %Y", errors="coerce")
    return t.dt.strftime("%H:%M:%S")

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

    # KPIs
    kpis = {
        "soc_range": f"{df['State of Charge'].min():.0f}–{df['State of Charge'].max():.0f}",
        "total_ah":  f"{df['Ah'].iloc[-1]:.1f}",
        "max_cur":   f"{df['Pack Current'].max():.0f}",
        "max_temp":  f"{df['High Temperature'].max():.0f}",
        "min_temp":  f"{df['Low Temperature'].min():.0f}",
        "v_range":   f"{df['Pack Voltage'].min():.1f}–{df['Pack Voltage'].max():.1f}",
        "samples":   f"{len(df):,}",
        "duration":  get_duration(df),
    }

    def line_fig(y, color, fill_color):
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=t_ds, y=df[y].iloc[idx], mode="lines",
            line=dict(color=color, width=2),
            fill="tozeroy", fillcolor=fill_color, name=y,
        ))
        return fig

    # SOC
    fig_soc = line_fig("State of Charge", ACCENT, "rgba(55,138,221,0.15)")
    apply_layout(fig_soc, "State of charge (%)", yrange=[0, 105])

    # Ah
    fig_ah = go.Figure()
    fig_ah.add_trace(go.Scatter(
        x=t_ds, y=df["Ah"].iloc[idx], mode="lines",
        line=dict(color="#5DCAA5", width=2),
        fill="tozeroy", fillcolor="rgba(93,202,165,0.15)", name="Ah",
    ))
    apply_layout(fig_ah, "Amp-hours discharged")

    # Pack voltage
    fig_pv = line_fig("Pack Voltage", SUCCESS, "rgba(59,109,17,0.15)")
    apply_layout(fig_pv, "Pack voltage (V)")

    # Current
    fig_cur = line_fig("Pack Current", WARNING, "rgba(186,117,23,0.15)")
    apply_layout(fig_cur, "Pack current (A)")

    # Temperature
    fig_temp = go.Figure()
    fig_temp.add_trace(go.Scatter(
        x=t_ds, y=df["High Temperature"].iloc[idx], mode="lines",
        line=dict(color=DANGER, width=2), name="High temp",
    ))
    fig_temp.add_trace(go.Scatter(
        x=t_ds, y=df["Low Temperature"].iloc[idx], mode="lines",
        line=dict(color=ACCENT, width=2, dash="dot"), name="Low temp",
    ))
    apply_layout(fig_temp, "Temperature (°C)")

    # Cell voltages over time
    fig_cell_t = go.Figure()
    for i, col in enumerate(cell_v_cols):
        fig_cell_t.add_trace(go.Scatter(
            x=t_ds, y=df[col].iloc[idx], mode="lines",
            line=dict(color=CELL_COLORS[i % len(CELL_COLORS)], width=1),
            name=col.replace("Cell Voltage ", "C"),
        ))
    apply_layout(fig_cell_t, "Cell voltages over time (V)", legend_override=dict(
        bgcolor="rgba(0,0,0,0)", font=dict(size=9),
        orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
    ))

    # Cell voltage bar — end of test
    last      = df.iloc[-1]
    cell_ids  = [c.replace("Cell Voltage ", "C") for c in cell_v_cols]
    cell_vals = [float(last[c]) for c in cell_v_cols]
    mean_v    = float(np.mean(cell_vals))
    bar_colors = [
        DANGER if v < mean_v - 0.01 else (WARNING if v < mean_v else SUCCESS)
        for v in cell_vals
    ]
    fig_cell_bar = go.Figure()
    fig_cell_bar.add_trace(go.Bar(x=cell_ids, y=cell_vals, marker_color=bar_colors, name="Cell V"))
    fig_cell_bar.add_hline(
        y=mean_v, line_dash="dot", line_color=TEXT_MUT,
        annotation_text=f"mean {mean_v:.4f} V", annotation_font_color=TEXT_MUT,
    )
    apply_layout(
        fig_cell_bar, "Cell voltages — end of test (V)",
        yrange=[min(cell_vals) * 0.9995, max(cell_vals) * 1.0005],
    )

    # Cell voltage spread
    spread = df[cell_v_cols].max() - df[cell_v_cols].min()
    spread_colors = [
        DANGER if v > 0.02 else (WARNING if v > 0.01 else SUCCESS)
        for v in spread.values
    ]
    fig_spread = go.Figure()
    fig_spread.add_trace(go.Bar(
        x=cell_ids, y=spread.values, marker_color=spread_colors, name="Spread",
    ))
    apply_layout(fig_spread, "Cell voltage spread — max−min over test (V)")

    # Cell resistance bar — end of test (optional)
    fig_cell_r = go.Figure()
    apply_layout(fig_cell_r, "Cell resistance — end of test (Ω)")   # empty placeholder
    if cell_r_cols:
        r_ids   = [c.replace("Cell Resistance ", "C") for c in cell_r_cols]
        r_vals  = [float(last[c]) for c in cell_r_cols]
        mean_r  = float(np.mean(r_vals))
        r_colors = [
            DANGER if v > mean_r * 1.2 else (WARNING if v > mean_r * 1.1 else ACCENT)
            for v in r_vals
        ]
        fig_cell_r.add_trace(go.Bar(x=r_ids, y=r_vals, marker_color=r_colors, name="Cell R"))
        fig_cell_r.add_hline(
            y=mean_r, line_dash="dot", line_color=TEXT_MUT,
            annotation_text=f"mean {mean_r:.4f} Ω", annotation_font_color=TEXT_MUT,
        )

    return kpis, fig_soc, fig_ah, fig_pv, fig_cur, fig_temp, fig_cell_t, fig_cell_bar, fig_cell_r, fig_spread


# ── layout ───────────────────────────────────────────────────────
CHART_H = 280

app.layout = dbc.Container(fluid=True, style={"background": BG_PAGE, "minHeight": "100vh", "padding": "20px"}, children=[

    dbc.Row(dbc.Col(html.Div([
        html.H4("⚡ Orion BMS2 Battery Dashboard",
                style={"color": TEXT, "marginBottom": "2px", "fontWeight": "600"}),
        html.P("Upload a CSV exported from the Orion BMS2 software to analyse results.",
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

        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-soc",  config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            dbc.Col(card(dcc.Graph(id="fig-ah",   config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
        ], class_name="mb-3 g-2"),

        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-pv",   config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            dbc.Col(card(dcc.Graph(id="fig-cur",  config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
        ], class_name="mb-3 g-2"),

        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-temp", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
        ], class_name="mb-3 g-2"),

        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-cell-t", config={"displayModeBar": False}, style={"height": "320px"})), md=12),
        ], class_name="mb-3 g-2"),

        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-cell-bar", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
            dbc.Col(card(dcc.Graph(id="fig-spread",   config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=6),
        ], class_name="mb-3 g-2"),

        dbc.Row([
            dbc.Col(card(dcc.Graph(id="fig-cell-r", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})), md=12),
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
        parse_csv(contents)   # validate only
        return {"csv": contents, "filename": filename}, ""
    except Exception as e:
        return None, f"Error reading file: {e}"


@app.callback(
    Output("dashboard",    "style"),
    Output("file-info",    "children"),
    Output("kpi-row",      "children"),
    Output("fig-soc",      "figure"),
    Output("fig-ah",       "figure"),
    Output("fig-pv",       "figure"),
    Output("fig-cur",      "figure"),
    Output("fig-temp",     "figure"),
    Output("fig-cell-t",   "figure"),
    Output("fig-cell-bar", "figure"),
    Output("fig-cell-r",   "figure"),
    Output("fig-spread",   "figure"),
    Input("store",         "data"),
    prevent_initial_call=True,
)
def update_dashboard(store):
    empty = go.Figure()
    apply_layout(empty, "")
    nothing = ({"display": "none"}, "", [], empty, empty, empty, empty, empty, empty, empty, empty, empty)

    if store is None:
        return nothing

    try:
        df = parse_csv(store["csv"])
    except Exception as e:
        return nothing

    kpis, fig_soc, fig_ah, fig_pv, fig_cur, fig_temp, fig_cell_t, fig_cell_bar, fig_cell_r, fig_spread = build_figures(df)

    file_info = [
        html.Span(f"📄 {store['filename']}", style={"marginRight": "20px"}),
        html.Span(f"🕐 {df['Time'].iloc[0]}  →  {df['Time'].iloc[-1]}", style={"marginRight": "20px"}),
        html.Span(f"📊 {kpis['samples']} samples  ·  {kpis['duration']}"),
    ]

    kpi_cols = [
        dbc.Col(kpi("SOC",          kpis["soc_range"], "%",   ACCENT),    md=2, sm=4),
        dbc.Col(kpi("Total Ah",     kpis["total_ah"],  "Ah",  "#5DCAA5"), md=2, sm=4),
        dbc.Col(kpi("Peak current", kpis["max_cur"],   "A",   WARNING),   md=2, sm=4),
        dbc.Col(kpi("Max temp",     kpis["max_temp"],  "°C",  DANGER),    md=2, sm=4),
        dbc.Col(kpi("Min temp",     kpis["min_temp"],  "°C",  ACCENT),    md=2, sm=4),
        dbc.Col(kpi("Pack voltage", kpis["v_range"],   "V",   SUCCESS),   md=2, sm=4),
    ]

    return (
        {"display": "block"},
        file_info,
        kpi_cols,
        fig_soc, fig_ah, fig_pv, fig_cur, fig_temp,
        fig_cell_t, fig_cell_bar, fig_cell_r, fig_spread,
    )


# ── run ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import webbrowser, threading, time

    def open_browser():
        time.sleep(1.2)
        webbrowser.open("http://127.0.0.1:8050")

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(debug=False, port=8050)