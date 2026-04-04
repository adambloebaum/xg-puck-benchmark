from __future__ import annotations

from pathlib import Path
import json

from dash import Dash, Input, Output, State, dcc, html, dash_table, callback_context
from flask import jsonify
import pandas as pd
import plotly.graph_objects as go
import numpy as np

from xg_benchmark.config import ProjectConfig


def _title_case_shot(s: str) -> str:
    """SLAP -> Slap, WRIST -> Wrist, etc."""
    if not isinstance(s, str):
        return s
    if s.lower() == "defl":
        return "Deflect"
    return s.capitalize()


# ── Display name mappings ──
MODEL_DISPLAY = {
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "moneypuck_benchmark": "MoneyPuck (Benchmark)",
    "neural_net": "Neural Net",
    "logistic_regression": "Logistic Regression",
    "gam": "GAM",
    "random_forest": "Random Forest",
}

METRIC_COL_DISPLAY = {
    "model": "Model",
    "validation_log_loss": "Val Log Loss",
    "validation_roc_auc": "Val ROC AUC",
    "validation_brier_score": "Val Brier",
    "test_log_loss": "Test Log Loss",
    "test_roc_auc": "Test ROC AUC",
    "test_brier_score": "Test Brier",
}

SKATER_COL_DISPLAY = {
    "season_start": "Season",
    "player_name": "Player",
    "shots": "Shots",
    "goals": "Goals",
    "expected_goals": "xG",
    "shooting_talent": "GAX",
    "shooting_talent_per_100": "GAX/100",
}

GOALIE_COL_DISPLAY = {
    "season_start": "Season",
    "goalie_name": "Goalie",
    "shots_faced": "Shots Faced",
    "goals_against": "GA",
    "expected_goals_against": "xGA",
    "gsax": "GSAx",
    "gsax_per_100": "GSAx / 100",
}


def _load_artifacts(config: ProjectConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    app_dir = config.paths.artifacts_dir / "app"
    shots = pd.read_parquet(app_dir / "shots.parquet")
    surfaces = pd.read_parquet(app_dir / "surfaces.parquet")
    skaters = pd.read_parquet(app_dir / "skaters.parquet")
    goalies = pd.read_parquet(app_dir / "goalies.parquet")
    metrics = pd.DataFrame(json.loads((app_dir / "metrics.json").read_text()))
    return shots, surfaces, skaters, goalies, metrics


def _prepare_benchmark_table(metrics: pd.DataFrame) -> tuple[list[dict], list[dict], int, int]:
    """Format the benchmark table. Returns (records, columns, winner_row_idx, benchmark_row_idx)."""
    display_cols = ["model", "test_log_loss", "test_roc_auc", "test_brier_score",
                    "validation_log_loss", "validation_roc_auc", "validation_brier_score"]
    df = metrics[display_cols].copy()
    df["_is_winner"] = metrics["winner"].fillna(False)
    df["_is_benchmark"] = metrics["model"].str.contains("benchmark", case=False, na=False)
    df["model"] = df["model"].map(MODEL_DISPLAY).fillna(df["model"])

    # Round numeric columns to 3 decimal places
    numeric_cols = [c for c in display_cols if c != "model"]
    df[numeric_cols] = df[numeric_cols].round(3)

    # Sort: winner first, then by test_log_loss
    df["_sort"] = (~df["_is_winner"]).astype(int) * 1000 + df["test_log_loss"]
    df = df.sort_values("_sort").reset_index(drop=True)

    winner_idx = int(df.index[df["_is_winner"]].tolist()[0]) if df["_is_winner"].any() else -1
    bench_idx = int(df.index[df["_is_benchmark"]].tolist()[0]) if df["_is_benchmark"].any() else -1

    df = df.drop(columns=["_sort", "_is_winner", "_is_benchmark"])
    records = df.to_dict("records")
    columns = [{"name": METRIC_COL_DISPLAY.get(c, c), "id": c} for c in display_cols]
    return records, columns, winner_idx, bench_idx


def _prepare_skater_table(skaters: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    cols = list(SKATER_COL_DISPLAY.keys())
    df = skaters.sort_values("shooting_talent", ascending=False).head(15).copy()
    for c in ["expected_goals", "shooting_talent", "shooting_talent_per_100"]:
        if c in df.columns:
            df[c] = df[c].astype(float).round(2)
    # Force clean float formatting by converting via string
    records = []
    for _, row in df[cols].iterrows():
        r = {}
        for c in cols:
            v = row[c]
            if c in ("expected_goals", "shooting_talent", "shooting_talent_per_100"):
                r[c] = round(float(v), 2)
            else:
                r[c] = int(v) if isinstance(v, (int, np.integer)) else v
        records.append(r)
    columns = [{"name": SKATER_COL_DISPLAY[c], "id": c} for c in cols]
    return records, columns


def _prepare_goalie_table(goalies: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    cols = list(GOALIE_COL_DISPLAY.keys())
    df = goalies.sort_values("gsax", ascending=False).head(15).copy()
    records = []
    for _, row in df[cols].iterrows():
        r = {}
        for c in cols:
            v = row[c]
            if c in ("expected_goals_against", "gsax", "gsax_per_100"):
                r[c] = round(float(v), 2)
            else:
                r[c] = int(v) if isinstance(v, (int, np.integer)) else v
        records.append(r)
    columns = [{"name": GOALIE_COL_DISPLAY[c], "id": c} for c in cols]
    return records, columns


def _exp_scale(vals: pd.Series, gamma: float = 0.4) -> pd.Series:
    """Apply power-law scaling: gamma < 1 stretches low values UP toward warm colors.

    This makes more of the rink show red/orange/yellow instead of being mostly dark blue.
    """
    v = vals.clip(lower=0)
    vmax = v.max()
    if vmax <= 0:
        return v
    return (v / vmax) ** gamma * vmax


def _rink_figure(shots: pd.DataFrame, surface: pd.DataFrame) -> go.Figure:
    """2D rink rotated 90 degrees (goal at top) with exponential xG color scaling."""
    pivot = surface.pivot_table(index="y", columns="x", values="predicted_xg").sort_index()

    # Apply power-law scaling (gamma < 1) to push low xG values UP toward warm colors
    z_raw = pivot.to_numpy()
    z_max = np.nanmax(z_raw)
    gamma = 0.4
    z_scaled = np.where(z_max > 0, (np.clip(z_raw, 0, None) / z_max) ** gamma * z_max, z_raw)

    fig = go.Figure()

    # Rotated 90deg: swap x↔y so goal (x=89) is at the top of the chart
    # Heatmap: original x becomes plot-y, original y becomes plot-x
    fig.add_trace(
        go.Heatmap(
            x=pivot.index.to_list(),       # original y → plot x
            y=pivot.columns.to_list(),      # original x → plot y
            z=z_scaled.T,                   # transpose to match
            colorscale=[
                [0.0,  "rgba(3,11,20,0.95)"],
                [0.08, "rgba(8,24,48,0.9)"],
                [0.20, "rgba(15,50,100,0.8)"],
                [0.40, "rgba(50,140,230,0.55)"],
                [0.60, "rgba(240,200,40,0.6)"],
                [0.80, "rgba(240,120,20,0.75)"],
                [1.0,  "rgba(220,40,25,0.9)"],
            ],
            opacity=0.8,
            colorbar=dict(
                title=dict(text="xG", font=dict(color="#e8f2fa", family="DM Sans", size=12)),
                thickness=10, len=0.5,
                tickfont=dict(color="#4d6e85", family="DM Sans", size=10),
                outlinewidth=0,
            ),
            hoverinfo="skip",
        )
    )

    # Shots — also rotated: plot-x = original y, plot-y = original x
    is_goal = shots["is_goal"] == 1
    shot_xg_scaled = _exp_scale(shots["predicted_xg"], 0.4)
    for mask, symbol, size, name in [
        (~is_goal, "circle", 5, "Shots"),
        (is_goal, "star", 10, "Goals"),
    ]:
        subset = shots[mask]
        scaled = shot_xg_scaled[mask]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scattergl(
                x=subset["y"],     # rotated
                y=subset["x"],     # rotated
                mode="markers",
                name=name,
                marker={
                    "size": size,
                    "color": scaled,
                    "colorscale": "Turbo",
                    "opacity": 0.55 if name == "Shots" else 0.9,
                    "symbol": symbol,
                    "line": {"width": 0.5, "color": "rgba(255,255,255,0.35)"} if name == "Goals" else {},
                },
                customdata=subset[["player_name", "goalie_name", "shot_type", "predicted_xg", "season_start", "is_goal"]].to_numpy(),
                hovertemplate="<b>%{customdata[0]}</b><br>Goalie: %{customdata[1]}<br>Shot: %{customdata[2]}<br>xG: %{customdata[3]:.3f}<br>Season: %{customdata[4]}<extra></extra>",
            )
        )

    # Rink markings — rotated (swap x↔y in all shape coords)
    hw = 42.5
    shapes = [
        # Goal line (was vertical at x=89, now horizontal at y=89)
        dict(type="line", x0=-hw, y0=89, x1=hw, y1=89,
             line=dict(color="rgba(200,50,40,0.6)", width=1.5)),
        # Blue line
        dict(type="line", x0=-hw, y0=25, x1=hw, y1=25,
             line=dict(color="rgba(20,70,170,0.5)", width=2)),
        # Goal crease
        dict(type="circle", x0=-6, y0=89-6, x1=6, y1=89+6,
             line=dict(color="rgba(200,50,40,0.4)", width=1),
             fillcolor="rgba(70,130,200,0.12)"),
        # Goal frame
        dict(type="rect", x0=-3, y0=89, x1=3, y1=91,
             line=dict(color="#dd3333", width=2),
             fillcolor="rgba(220,50,50,0.12)"),
    ]
    # Faceoff circles (offensive zone)
    for fx in [22, -22]:
        shapes.append(dict(type="circle", x0=fx-15, y0=69-15, x1=fx+15, y1=69+15,
                           line=dict(color="rgba(200,50,40,0.25)", width=1)))
        shapes.append(dict(type="circle", x0=fx-0.8, y0=69-0.8, x1=fx+0.8, y1=69+0.8,
                           fillcolor="rgba(200,50,40,0.5)", line=dict(width=0)))

    fig.update_layout(
        shapes=shapes,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(3,11,20,0.5)",
        xaxis=dict(range=[-hw-3, hw+3], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[-2, 100], showgrid=False, zeroline=False, showticklabels=False,
                   scaleanchor="x", scaleratio=1),
        showlegend=False,
        height=620,
    )
    return fig


def build_dash_app(config: ProjectConfig) -> Dash:
    shots, surfaces, skaters, goalies, metrics = _load_artifacts(config)

    # Format shot_type everywhere: SLAP -> Slap
    shots["shot_type"] = shots["shot_type"].apply(_title_case_shot)

    app = Dash(
        __name__,
        title="NHL XGoals Explorer",
        assets_folder=str(Path(__file__).with_name("assets")),
    )

    seasons = sorted(shots["season_start"].unique().tolist())
    teams = sorted(shots["team"].dropna().unique().tolist())
    shot_types = sorted(shots["shot_type"].dropna().unique().tolist())

    # Prepare table data
    bench_records, bench_columns, winner_row_idx, bench_row_idx = _prepare_benchmark_table(metrics)
    skater_records, skater_columns = _prepare_skater_table(skaters)
    goalie_records, goalie_columns = _prepare_goalie_table(goalies)

    # Row-index based conditional styling (avoids filter_query issues with special chars)
    bench_style_conditions = []
    if winner_row_idx >= 0:
        bench_style_conditions.append({
            "if": {"row_index": winner_row_idx},
            "backgroundColor": "rgba(52,211,153,0.07)",
            "color": "#e8f2fa",
            "fontWeight": "500",
            "borderLeft": "3px solid #34d399",
        })
    if bench_row_idx >= 0:
        bench_style_conditions.append({
            "if": {"row_index": bench_row_idx},
            "backgroundColor": "rgba(251,191,36,0.08)",
            "color": "#e8d5a0",
            "fontWeight": "500",
            "borderLeft": "3px solid #fbbf24",
        })

    # ── Flask routes for 3D rink data ──
    @app.server.route("/api/rink-data")
    def rink_data_api():
        sample = shots.sample(min(5000, len(shots)), random_state=7406)
        shot_records = sample[["x", "y", "predicted_xg", "player_name", "goalie_name",
                               "shot_type", "strength_state", "season_start", "is_goal"]].to_dict("records")
        surface_records = surfaces[["x", "y", "predicted_xg"]].to_dict("records")
        return jsonify({"shots": shot_records, "surfaces": surface_records})

    @app.server.route("/api/rink-data-filtered", methods=["POST"])
    def rink_data_filtered():
        from flask import request
        params = request.get_json() or {}
        filtered = shots.copy()
        if params.get("seasons"):
            filtered = filtered[filtered["season_start"].isin(params["seasons"])]
        if params.get("team"):
            filtered = filtered[filtered["team"] == params["team"]]
        if params.get("shot_type"):
            filtered = filtered[filtered["shot_type"] == params["shot_type"]]
        sample = filtered.sample(min(5000, len(filtered)), random_state=7406) if len(filtered) > 5000 else filtered
        shot_records = sample[["x", "y", "predicted_xg", "player_name", "goalie_name",
                               "shot_type", "strength_state", "season_start", "is_goal"]].to_dict("records")
        return jsonify({"shots": shot_records})

    # ── Layout ──
    TABLE_CELL_STYLE = {
        "backgroundColor": "transparent", "color": "#7a9bb5", "border": "none",
        "fontFamily": "'DM Sans', system-ui, sans-serif", "padding": "9px 12px", "fontSize": "0.88rem",
    }
    TABLE_HEADER_STYLE = {
        "backgroundColor": "rgba(6,16,28,0.6)", "fontWeight": "600", "color": "#4d6e85",
        "borderBottom": "1px solid rgba(100,180,240,0.08)", "fontSize": "0.72rem",
        "letterSpacing": "0.08em", "textTransform": "uppercase",
    }

    app.layout = html.Div(
        className="page",
        children=[
            # ── Hero ──
            html.Div(
                className="hero",
                children=[
                    html.Div(
                        className="hero-copy",
                        children=[
                            html.H1([
                                "NHL ",
                                html.Span("XGoals", className="title-accent"),
                                " Explorer",
                            ], className="title"),
                            html.P(
                                "A rink-first view of where danger lives: compare shot origins, model surfaces, and downstream finishing and goaltending outcomes.",
                                className="lede",
                            ),
                        ],
                    ),
                    html.Div(
                        className="hero-metrics",
                        children=[
                            html.Div([html.Span("Shots", className="metric-label"), html.Strong(f"{len(shots):,}", className="metric-value")], className="metric-card"),
                            html.Div([html.Span("Seasons", className="metric-label"), html.Strong(str(len(seasons)), className="metric-value")], className="metric-card"),
                        ],
                    ),
                ],
            ),

            # ── View toggle + Filters ──
            html.Div(
                className="controls-bar",
                children=[
                    html.Div(
                        className="view-toggle",
                        children=[
                            html.Button("3D Arena", id="btn-3d", className="toggle-btn active", n_clicks=0),
                            html.Button("2D Heatmap", id="btn-2d", className="toggle-btn", n_clicks=0),
                        ],
                    ),
                    html.Div(
                        className="filters",
                        children=[
                            html.Div(
                                [
                                    html.Span("Season", className="filter-label"),
                                    dcc.Dropdown(
                                        seasons,
                                        seasons,
                                        multi=True,
                                        id="season-filter",
                                        placeholder="Choose seasons",
                                    ),
                                ],
                                className="filter-wrap filter-z3",
                            ),
                            html.Div(
                                [
                                    html.Span("Team", className="filter-label"),
                                    dcc.Dropdown(
                                        teams,
                                        placeholder="All teams",
                                        id="team-filter",
                                    ),
                                ],
                                className="filter-wrap filter-z2",
                            ),
                            html.Div(
                                [
                                    html.Span("Shot Type", className="filter-label"),
                                    dcc.Dropdown(
                                        shot_types,
                                        placeholder="All shot types",
                                        id="shot-type-filter",
                                    ),
                                ],
                                className="filter-wrap filter-z1",
                            ),
                        ],
                    ),
                ],
            ),

            # ── Rink (full width) ──
            html.Div(
                className="panel rink-panel",
                children=[
                    html.Iframe(
                        id="rink-3d",
                        src="/assets/rink3d.html",
                        style={"width": "100%", "height": "560px", "border": "none", "borderRadius": "16px"},
                    ),
                    html.Div(
                        id="rink-2d-wrapper",
                        style={"display": "none"},
                        children=[
                            dcc.Loading(
                                type="circle",
                                color="#4db8ff",
                                children=[dcc.Graph(id="rink-chart", config={"displayModeBar": False})],
                            ),
                        ],
                    ),
                ],
            ),

            # ── Benchmark table (full width, below rink) ──
            html.Div(
                className="panel benchmark-panel",
                children=[
                    html.H2("Model Benchmark"),
                    dash_table.DataTable(
                        id="benchmark-table",
                        data=bench_records,
                        columns=bench_columns,
                        style_table={"overflowX": "auto"},
                        style_cell=TABLE_CELL_STYLE,
                        style_header=TABLE_HEADER_STYLE,
                        style_data_conditional=bench_style_conditions,
                        style_cell_conditional=[
                            {"if": {"column_id": "model"}, "fontWeight": "600", "textAlign": "left", "color": "#e8f2fa"},
                        ],
                    ),
                    html.Div(
                        className="legend-row",
                        children=[
                            html.Span(className="legend-dot legend-green"),
                            html.Span("Best Model", className="legend-label"),
                            html.Span(className="legend-dot legend-yellow"),
                            html.Span("External Benchmark", className="legend-label"),
                        ],
                    ),
                ],
            ),

            # ── Skater / Goalie tables ──
            html.Div(
                className="secondary-grid",
                children=[
                    html.Div(
                        className="panel",
                        children=[
                            html.H2("Skater Talent"),
                            dash_table.DataTable(
                                data=skater_records,
                                columns=skater_columns,
                                style_table={"overflowX": "auto"},
                                style_cell=TABLE_CELL_STYLE,
                                style_header=TABLE_HEADER_STYLE,
                            ),
                        ],
                    ),
                    html.Div(
                        className="panel",
                        children=[
                            html.H2("Goalie Talent"),
                            dash_table.DataTable(
                                data=goalie_records,
                                columns=goalie_columns,
                                style_table={"overflowX": "auto"},
                                style_cell=TABLE_CELL_STYLE,
                                style_header=TABLE_HEADER_STYLE,
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )

    # ── Callbacks ──
    @app.callback(
        Output("rink-3d", "style"),
        Output("rink-2d-wrapper", "style"),
        Output("btn-3d", "className"),
        Output("btn-2d", "className"),
        Input("btn-3d", "n_clicks"),
        Input("btn-2d", "n_clicks"),
    )
    def toggle_view(n3d: int, n2d: int) -> tuple:
        ctx = callback_context
        if not ctx.triggered or ctx.triggered[0]["prop_id"] == "btn-3d.n_clicks":
            return (
                {"width": "100%", "height": "560px", "border": "none", "borderRadius": "16px"},
                {"display": "none"},
                "toggle-btn active",
                "toggle-btn",
            )
        return (
            {"display": "none"},
            {"display": "block"},
            "toggle-btn",
            "toggle-btn active",
        )

    @app.callback(
        Output("rink-chart", "figure"),
        Input("season-filter", "value"),
        Input("team-filter", "value"),
        Input("shot-type-filter", "value"),
    )
    def update_rink(selected_seasons: list[int], selected_team: str | None, selected_shot_type: str | None) -> go.Figure:
        filtered = shots.copy()
        if selected_seasons:
            filtered = filtered[filtered["season_start"].isin(selected_seasons)]
        if selected_team:
            filtered = filtered[filtered["team"] == selected_team]
        if selected_shot_type:
            filtered = filtered[filtered["shot_type"] == selected_shot_type]
        sample = filtered.sample(min(7000, len(filtered)), random_state=7406) if len(filtered) else filtered
        return _rink_figure(sample, surfaces)

    return app


def serve_app(config: ProjectConfig) -> None:
    build_dash_app(config).run(host=config.app.host, port=config.app.port, debug=config.app.debug)
