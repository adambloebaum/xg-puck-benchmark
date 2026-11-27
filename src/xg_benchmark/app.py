from __future__ import annotations

from pathlib import Path
import json

from dash import Dash, Input, Output, State, dcc, html, dash_table, callback_context
from flask import jsonify, request
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from xg_benchmark.config import ProjectConfig


def _title_case_shot(s: str) -> str:
    """SLAP -> Slap, WRIST -> Wrist, DEFL -> Deflect."""
    if not isinstance(s, str):
        return s
    if s.lower() == "defl":
        return "Deflect"
    return s.capitalize()


def _raw_shot_code(display_label: str | None) -> str:
    if not display_label:
        return "ALL"
    if display_label.lower() == "deflect":
        return "DEFL"
    return display_label.upper()


# ── Display name mappings ──
MODEL_DISPLAY = {
    "gbdt_ensemble": "GBDT Ensemble (XGB + LGBM)",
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
    "test_log_loss": "Test Log Loss",
    "test_roc_auc": "Test ROC AUC",
    "test_brier_score": "Test Brier",
    "validation_log_loss": "Val Log Loss",
    "validation_roc_auc": "Val ROC AUC",
    "validation_brier_score": "Val Brier",
}

SKATER_COL_DISPLAY = {
    "season_start": "Season",
    "player_name": "Player",
    "team": "Team",
    "shots": "Shots",
    "goals": "Goals",
    "expected_goals": "xG",
    "shooting_talent": "GAX",
    "shooting_talent_per_100": "GAX/100",
}

GOALIE_COL_DISPLAY = {
    "season_start": "Season",
    "goalie_name": "Goalie",
    "team": "Team",
    "shots_faced": "Shots",
    "goals_against": "GA",
    "expected_goals_against": "xGA",
    "gsax": "GSAx",
    "gsax_per_100": "GSAx/100",
}

WINNER_ICON = "👑"
BENCHMARK_ICON = "💰"


def _load_artifacts(
    config: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    app_dir = config.paths.artifacts_dir / "app"
    shots = pd.read_parquet(app_dir / "shots.parquet")
    surfaces = pd.read_parquet(app_dir / "surfaces.parquet")
    skaters = pd.read_parquet(app_dir / "skaters.parquet")
    goalies = pd.read_parquet(app_dir / "goalies.parquet")
    metrics = pd.DataFrame(json.loads((app_dir / "metrics.json").read_text()))
    diag_path = app_dir / "diagnostics.json"
    diagnostics = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    return shots, surfaces, skaters, goalies, metrics, diagnostics


def _select_surface(surfaces: pd.DataFrame, shot_type_display: str | None) -> pd.DataFrame:
    if "shot_type" not in surfaces.columns:
        return surfaces
    code = _raw_shot_code(shot_type_display)
    sub = surfaces[surfaces["shot_type"] == code]
    if sub.empty:
        sub = surfaces[surfaces["shot_type"] == "ALL"]
    return sub if not sub.empty else surfaces


def _filter_shots_df(
    shots: pd.DataFrame,
    seasons: list[int] | None = None,
    team: str | None = None,
    shot_type: str | None = None,
    player: str | None = None,
    goalie: str | None = None,
) -> pd.DataFrame:
    mask = pd.Series(True, index=shots.index)
    if seasons:
        mask &= shots["season_start"].isin(seasons)
    if team:
        if goalie:
            mask &= shots["opponent"] == team
        else:
            mask &= shots["team"] == team
    if shot_type:
        mask &= shots["shot_type"] == shot_type
    if player:
        mask &= shots["player_name"] == player
    if goalie:
        mask &= shots["goalie_name"] == goalie
    return shots.loc[mask]


def _prepare_benchmark_table(metrics: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    display_cols = [
        "model",
        "test_log_loss",
        "test_roc_auc",
        "test_brier_score",
        "validation_log_loss",
        "validation_roc_auc",
        "validation_brier_score",
    ]
    df = metrics[display_cols].copy()
    df["_is_winner"] = metrics["winner"].fillna(False).astype(bool)
    df["_is_benchmark"] = metrics["model"].str.contains("benchmark", case=False, na=False).astype(bool)
    df["model"] = df["model"].map(MODEL_DISPLAY).fillna(df["model"])

    numeric_cols = [c for c in display_cols if c != "model"]
    df["_sort"] = (~df["_is_winner"]).astype(int) * 1000 + df["test_log_loss"].fillna(0)
    df = df.sort_values("_sort").reset_index(drop=True)

    df.loc[df["_is_winner"], "model"] = WINNER_ICON + "  " + df.loc[df["_is_winner"], "model"].astype(str)
    df.loc[df["_is_benchmark"], "model"] = BENCHMARK_ICON + "  " + df.loc[df["_is_benchmark"], "model"].astype(str)

    for c in numeric_cols:
        df[c] = df[c].map(lambda v: f"{float(v):.4f}" if pd.notna(v) else "—")

    df = df.drop(columns=["_sort", "_is_winner", "_is_benchmark"])
    columns = [{"name": METRIC_COL_DISPLAY.get(c, c), "id": c} for c in display_cols]
    return df.to_dict("records"), columns


def _prepare_skater_table(
    skaters: pd.DataFrame,
    seasons: list[int] | None = None,
    team: str | None = None,
    min_shots: int = 75,
) -> tuple[list[dict], list[dict]]:
    cols = [c for c in SKATER_COL_DISPLAY if c in skaters.columns]
    df = skaters.copy()
    if seasons:
        df = df[df["season_start"].isin(seasons)]
    if team and "team" in df.columns:
        df = df[df["team"] == team]
    if min_shots > 0:
        df = df[df["shots"] >= min_shots]
    df = df.sort_values("shooting_talent", ascending=False).head(150)

    records = []
    for _, row in df[cols].iterrows():
        rec = {}
        for c in cols:
            v = row[c]
            if c in ("expected_goals", "shooting_talent", "shooting_talent_per_100"):
                rec[c] = round(float(v), 2)
            elif isinstance(v, (int, np.integer)):
                rec[c] = int(v)
            else:
                rec[c] = v
        records.append(rec)
    columns = [{"name": SKATER_COL_DISPLAY[c], "id": c} for c in cols]
    return records, columns


def _prepare_goalie_table(
    goalies: pd.DataFrame,
    seasons: list[int] | None = None,
    team: str | None = None,
    min_shots: int = 400,
) -> tuple[list[dict], list[dict]]:
    cols = [c for c in GOALIE_COL_DISPLAY if c in goalies.columns]
    df = goalies.copy()
    if seasons:
        df = df[df["season_start"].isin(seasons)]
    if team and "team" in df.columns:
        df = df[df["team"] == team]
    if min_shots > 0:
        df = df[df["shots_faced"] >= min_shots]
    df = df.sort_values("gsax", ascending=False).head(150)

    records = []
    for _, row in df[cols].iterrows():
        rec = {}
        for c in cols:
            v = row[c]
            if c in ("expected_goals_against", "gsax", "gsax_per_100"):
                rec[c] = round(float(v), 2)
            elif isinstance(v, (int, np.integer)):
                rec[c] = int(v)
            else:
                rec[c] = v
        records.append(rec)
    columns = [{"name": GOALIE_COL_DISPLAY[c], "id": c} for c in cols]
    return records, columns


def _exp_scale(vals: pd.Series, vmax: float, gamma: float = 0.4) -> pd.Series:
    v = vals.clip(lower=0.0)
    if vmax <= 0:
        return v
    return (v.clip(upper=vmax) / vmax) ** gamma * vmax


def _rink_figure(shots: pd.DataFrame, surface: pd.DataFrame) -> go.Figure:
    """2D rink rotated 90 degrees (goal at top) with true-value power-law colorbar ticks."""
    pivot = surface.pivot_table(index="y", columns="x", values="predicted_xg").sort_index()
    z_raw = pivot.to_numpy()
    z_max = float(max(np.nanmax(z_raw), 0.35)) if z_raw.size else 0.35
    gamma = 0.4
    z_scaled = (np.clip(z_raw, 0.0, z_max) / z_max) ** gamma * z_max

    raw_ticks = [0.01, 0.03, 0.07, 0.15, 0.25, round(z_max, 2)]
    tick_vals = [((t / z_max) ** gamma) * z_max for t in raw_ticks if t <= z_max + 1e-6]
    tick_text = [f"{t:.2f}" for t in raw_ticks if t <= z_max + 1e-6]

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=pivot.index.to_list(),
            y=pivot.columns.to_list(),
            z=z_scaled.T,
            zmin=0.0,
            zmax=z_max,
            colorscale=[
                [0.0, "rgba(3,11,20,0.95)"],
                [0.10, "rgba(8,24,48,0.9)"],
                [0.25, "rgba(15,50,100,0.82)"],
                [0.45, "rgba(50,140,230,0.62)"],
                [0.65, "rgba(240,200,40,0.68)"],
                [0.82, "rgba(240,120,20,0.78)"],
                [1.0, "rgba(220,40,25,0.92)"],
            ],
            opacity=0.82,
            colorbar=dict(
                title=dict(text="xG", font=dict(color="#e8f2fa", family="DM Sans", size=12)),
                thickness=10,
                len=0.55,
                tickmode="array",
                tickvals=tick_vals,
                ticktext=tick_text,
                tickfont=dict(color="#7a9bb5", family="DM Sans", size=10),
                outlinewidth=0,
            ),
            hoverinfo="skip",
        )
    )

    if not shots.empty:
        is_goal = shots["is_goal"] == 1
        shot_xg_scaled = _exp_scale(shots["predicted_xg"], z_max, gamma)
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
                    x=subset["y"],
                    y=subset["x"],
                    mode="markers",
                    name=name,
                    marker={
                        "size": size,
                        "color": scaled if name == "Shots" else "#fbbf24",
                        "cmin": 0.0,
                        "cmax": z_max,
                        "colorscale": "Turbo",
                        "opacity": 0.55 if name == "Shots" else 0.92,
                        "symbol": symbol,
                        "line": {"width": 0.6, "color": "rgba(255,255,255,0.45)"} if name == "Goals" else {},
                    },
                    customdata=subset[["player_name", "goalie_name", "shot_type", "predicted_xg", "season_start", "team"]].to_numpy(),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (%{customdata[5]})<br>"
                        "Goalie: %{customdata[1]}<br>"
                        "Shot: %{customdata[2]}<br>"
                        "xG: %{customdata[3]:.3f}<br>"
                        "Season: %{customdata[4]}<extra></extra>"
                    ),
                )
            )

    hw = 42.5
    shapes = [
        dict(type="line", x0=-hw, y0=89, x1=hw, y1=89, line=dict(color="rgba(200,50,40,0.65)", width=1.6)),
        dict(type="line", x0=-hw, y0=25, x1=hw, y1=25, line=dict(color="rgba(20,70,170,0.55)", width=2)),
        dict(type="circle", x0=-6, y0=83, x1=6, y1=95, line=dict(color="rgba(200,50,40,0.45)", width=1), fillcolor="rgba(70,130,200,0.14)"),
        dict(type="rect", x0=-3, y0=89, x1=3, y1=91.5, line=dict(color="#dd3333", width=2), fillcolor="rgba(220,50,50,0.15)"),
    ]
    for fx in (22, -22):
        shapes.append(dict(type="circle", x0=fx - 15, y0=54, x1=fx + 15, y1=84, line=dict(color="rgba(200,50,40,0.28)", width=1)))
        shapes.append(dict(type="circle", x0=fx - 0.8, y0=68.2, x1=fx + 0.8, y1=69.8, fillcolor="rgba(200,50,40,0.55)", line=dict(width=0)))

    fig.update_layout(
        shapes=shapes,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(3,11,20,0.55)",
        xaxis=dict(range=[-hw - 3, hw + 3], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[-2, 100], showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", yanchor="top", y=0.99, xanchor="left", x=0.01, font=dict(color="#e8f2fa", size=11), bgcolor="rgba(6,16,28,0.65)"),
        height=600,
    )
    return fig


def _diagnostic_figure(tab: str, diagnostics: dict[str, object]) -> go.Figure:
    base_layout = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6,16,28,0.45)",
        font=dict(family="DM Sans, system-ui, sans-serif", color="#9bb8ce", size=12),
        margin=dict(l=52, r=24, t=42, b=46),
        height=380,
    )

    if tab == "calibration":
        cal = diagnostics.get("calibration", {})
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 0.35], y=[0, 0.35], mode="lines", name="Perfect", line=dict(dash="dash", color="#4d6e85", width=1.5)))
        model_pts = cal.get("model", [])
        if model_pts:
            fig.add_trace(
                go.Scatter(
                    x=[p["prob_pred"] for p in model_pts],
                    y=[p["prob_true"] for p in model_pts],
                    mode="lines+markers",
                    name="Winning Model",
                    line=dict(color="#4db8ff", width=2.8),
                    marker=dict(size=7),
                )
            )
        mp_pts = cal.get("moneypuck", [])
        if mp_pts:
            fig.add_trace(
                go.Scatter(
                    x=[p["prob_pred"] for p in mp_pts],
                    y=[p["prob_true"] for p in mp_pts],
                    mode="lines+markers",
                    name="MoneyPuck",
                    line=dict(color="#fbbf24", width=2.2),
                    marker=dict(size=6, symbol="square"),
                )
            )
        season = cal.get("season", "Test")
        fig.update_layout(
            **base_layout,
            title=dict(text=f"Held-Out Reliability Curve ({season} Season, 12 Quantile Bins)", font=dict(color="#e8f2fa", size=14)),
            xaxis=dict(title="Mean Predicted xG", gridcolor="rgba(100,180,240,0.08)", zeroline=False),
            yaxis=dict(title="Observed Goal Rate", gridcolor="rgba(100,180,240,0.08)", zeroline=False),
            legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
        )
        return fig

    if tab == "shap":
        shap_rows = list(reversed(diagnostics.get("shap", [])))
        fig = go.Figure()
        if shap_rows:
            labels = [r["feature"].replace("_", " ") for r in shap_rows]
            vals = [r["importance"] for r in shap_rows]
            fig.add_trace(
                go.Bar(
                    x=vals,
                    y=labels,
                    orientation="h",
                    marker=dict(color="#4db8ff", line=dict(width=0)),
                    hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
                )
            )
        fig.update_layout(
            **{**base_layout, "margin": dict(l=190, r=24, t=42, b=44)},
            title=dict(text="Top 15 Feature Drivers (Grouped Mean |SHAP| on Log-Odds)", font=dict(color="#e8f2fa", size=14)),
            xaxis=dict(title="Mean |SHAP value|", gridcolor="rgba(100,180,240,0.08)", zeroline=False),
            yaxis=dict(gridcolor="rgba(100,180,240,0.04)"),
        )
        return fig

    # Stability tab
    stab = diagnostics.get("stability", {})
    sk = stab.get("skaters", {})
    gk = stab.get("goalies", {})
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Skater GAX/100 YoY (r = {sk.get('r', 0):.2f}, n = {sk.get('n_pairs', 0)})",
            f"Goalie GSAx/100 YoY (r = {gk.get('r', 0):.2f}, n = {gk.get('n_pairs', 0)})",
        ),
        horizontal_spacing=0.10,
    )
    for col_idx, payload, color in [(1, sk, "#4db8ff"), (2, gk, "#34d399")]:
        pts = payload.get("points", [])
        if pts:
            xs = [p["x"] for p in pts]
            ys = [p["y"] for p in pts]
            fig.add_trace(
                go.Scattergl(
                    x=xs,
                    y=ys,
                    mode="markers",
                    marker=dict(size=5, color=color, opacity=0.45),
                    customdata=[[p["name"], p["season"]] for p in pts],
                    hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]}→next)<br>Season t: %{x:.2f}<br>Season t+1: %{y:.2f}<extra></extra>",
                    showlegend=False,
                ),
                row=1,
                col=col_idx,
            )
            if len(xs) >= 2:
                slope, intercept = np.polyfit(xs, ys, 1)
                x_line = np.linspace(min(xs), max(xs), 20)
                fig.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=slope * x_line + intercept,
                        mode="lines",
                        line=dict(color="#ef4444", width=2),
                        showlegend=False,
                    ),
                    row=1,
                    col=col_idx,
                )
    fig.update_layout(**base_layout)
    for c in (1, 2):
        fig.update_xaxes(title_text="Season t", gridcolor="rgba(100,180,240,0.08)", zerolinecolor="rgba(100,180,240,0.18)", row=1, col=c)
        fig.update_yaxes(title_text="Season t + 1", gridcolor="rgba(100,180,240,0.08)", zerolinecolor="rgba(100,180,240,0.18)", row=1, col=c)
    return fig


def build_dash_app(config: ProjectConfig) -> Dash:
    shots, surfaces, skaters, goalies, metrics, diagnostics = _load_artifacts(config)
    shots["shot_type"] = shots["shot_type"].apply(_title_case_shot)

    app = Dash(
        __name__,
        title="NHL XGoals Explorer",
        assets_folder=str(Path(__file__).with_name("assets")),
    )

    seasons = sorted(int(s) for s in shots["season_start"].unique().tolist())
    teams = sorted(shots["team"].dropna().unique().tolist())
    shot_types = sorted(shots["shot_type"].dropna().unique().tolist())

    bench_records, bench_columns = _prepare_benchmark_table(metrics)
    skater_records, skater_columns = _prepare_skater_table(skaters, seasons=seasons, min_shots=75)
    goalie_records, goalie_columns = _prepare_goalie_table(goalies, seasons=seasons, min_shots=400)

    def _serialize_rink_response(filtered: pd.DataFrame, shot_type_display: str | None) -> dict[str, object]:
        sample = filtered.sample(min(5000, len(filtered)), random_state=7406) if len(filtered) > 5000 else filtered
        cols = ["x", "y", "predicted_xg", "player_name", "goalie_name", "shot_type", "strength_state", "season_start", "is_goal", "team"]
        shot_records = sample[[c for c in cols if c in sample.columns]].to_dict("records")
        surf = _select_surface(surfaces, shot_type_display)
        surface_records = surf[["x", "y", "predicted_xg"]].to_dict("records")
        summary = {
            "total_count": int(len(filtered)),
            "goal_count": int(filtered["is_goal"].sum()) if len(filtered) else 0,
            "avg_xg": float(filtered["predicted_xg"].mean()) if len(filtered) else 0.0,
        }
        return {"shots": shot_records, "surfaces": surface_records, "summary": summary}

    @app.server.route("/api/rink-data")
    def rink_data_api():
        return jsonify(_serialize_rink_response(shots, None))

    @app.server.route("/api/rink-data-filtered", methods=["POST"])
    def rink_data_filtered():
        params = request.get_json(silent=True) or {}
        filtered = _filter_shots_df(
            shots,
            seasons=params.get("seasons"),
            team=params.get("team"),
            shot_type=params.get("shot_type"),
            player=params.get("player"),
            goalie=params.get("goalie"),
        )
        return jsonify(_serialize_rink_response(filtered, params.get("shot_type")))

    TABLE_CELL_STYLE = {
        "backgroundColor": "transparent",
        "color": "#7a9bb5",
        "border": "none",
        "fontFamily": "'DM Sans', system-ui, sans-serif",
        "padding": "9px 12px",
        "fontSize": "0.86rem",
    }
    TABLE_HEADER_STYLE = {
        "backgroundColor": "rgba(6,16,28,0.6)",
        "fontWeight": "600",
        "color": "#4d6e85",
        "borderBottom": "1px solid rgba(100,180,240,0.08)",
        "fontSize": "0.72rem",
        "letterSpacing": "0.08em",
        "textTransform": "uppercase",
    }

    app.layout = html.Div(
        className="page",
        children=[
            dcc.Store(id="entity-filter-store", data={"player": None, "goalie": None}),
            html.Div(id="rink-3d-bridge-dummy", style={"display": "none"}),

            # ── Hero ──
            html.Div(
                className="hero",
                children=[
                    html.Div(
                        className="hero-copy",
                        children=[
                            html.H1(
                                ["NHL ", html.Span("XGoals", className="title-accent"), " Explorer"],
                                className="title",
                            ),
                            html.P(
                                "A rink-first view of where danger lives: compare shot origins, context-aware model surfaces, held-out diagnostics, and skater/goalie talent.",
                                className="lede",
                            ),
                        ],
                    ),
                    html.Div(
                        className="hero-metrics",
                        children=[
                            html.Div([html.Span("Shots", className="metric-label"), html.Strong(f"{len(shots):,}", className="metric-value")], className="metric-card"),
                            html.Div([html.Span("Seasons", className="metric-label"), html.Strong(str(len(seasons)), className="metric-value")], className="metric-card"),
                            html.Div([html.Span("Goal Rate", className="metric-label"), html.Strong(f"{100 * shots['is_goal'].mean():.2f}%", className="metric-value")], className="metric-card"),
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
                                    dcc.Dropdown(seasons, seasons, multi=True, id="season-filter", placeholder="Choose seasons"),
                                ],
                                className="filter-wrap filter-z3",
                            ),
                            html.Div(
                                [
                                    html.Span("Team", className="filter-label"),
                                    dcc.Dropdown(teams, placeholder="All teams", id="team-filter"),
                                ],
                                className="filter-wrap filter-z2",
                            ),
                            html.Div(
                                [
                                    html.Span("Shot Type", className="filter-label"),
                                    dcc.Dropdown(shot_types, placeholder="All shot types", id="shot-type-filter"),
                                ],
                                className="filter-wrap filter-z1",
                            ),
                        ],
                    ),
                ],
            ),

            # ── Active filter summary strip ──
            html.Div(
                className="summary-strip",
                children=[
                    html.Div(id="filtered-summary-text", className="summary-metrics"),
                    html.Div(
                        id="entity-chip-wrap",
                        className="entity-chip-wrap",
                        style={"display": "none"},
                        children=[
                            html.Span(id="entity-chip-label", className="entity-chip-label"),
                            html.Button("Clear", id="btn-clear-entity", className="entity-clear-btn", n_clicks=0),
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
                        style={"width": "100%", "height": "580px", "border": "none", "borderRadius": "14px"},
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

            # ── Benchmark table ──
            html.Div(
                className="panel benchmark-panel",
                children=[
                    html.H2("Model Benchmark (Strict Temporal Split: Train 2018–22 · Val 2023 · Test 2024)"),
                    dash_table.DataTable(
                        id="benchmark-table",
                        data=bench_records,
                        columns=bench_columns,
                        style_table={"overflowX": "auto"},
                        style_cell=TABLE_CELL_STYLE,
                        style_header=TABLE_HEADER_STYLE,
                        style_cell_conditional=[
                            {"if": {"column_id": "model"}, "fontWeight": "600", "textAlign": "left", "color": "#e8f2fa"},
                        ],
                    ),
                    html.Div(
                        className="legend-row",
                        children=[
                            html.Span(WINNER_ICON, className="legend-icon"),
                            html.Span("Best Trainable Model (by Val Log-Loss)", className="legend-label"),
                            html.Span(BENCHMARK_ICON, className="legend-icon"),
                            html.Span("External Reference (MoneyPuck)", className="legend-label"),
                        ],
                    ),
                ],
            ),

            # ── Diagnostics tabs (Calibration / SHAP / Stability) ──
            html.Div(
                className="panel diagnostics-panel",
                style={} if diagnostics else {"display": "none"},
                children=[
                    html.Div(
                        className="panel-head-row",
                        children=[
                            html.H2("Model Diagnostics"),
                            html.Div(
                                className="view-toggle",
                                children=[
                                    html.Button("Calibration", id="diag-btn-cal", className="toggle-btn active", n_clicks=0),
                                    html.Button("SHAP Drivers", id="diag-btn-shap", className="toggle-btn", n_clicks=0),
                                    html.Button("YoY Stability", id="diag-btn-stab", className="toggle-btn", n_clicks=0),
                                ],
                            ),
                        ],
                    ),
                    dcc.Graph(
                        id="diagnostics-chart",
                        figure=_diagnostic_figure("calibration", diagnostics) if diagnostics else go.Figure(),
                        config={"displayModeBar": False},
                    ),
                ],
            ),

            # ── Skater / Goalie interactive leaderboards ──
            html.Div(
                className="secondary-grid",
                children=[
                    html.Div(
                        className="panel",
                        children=[
                            html.Div(
                                className="panel-head-row",
                                children=[
                                    html.Div([
                                        html.H2("Skater Talent (GAX)"),
                                        html.Span("Click a row to filter rink to skater", className="panel-hint"),
                                    ]),
                                    dcc.Dropdown(
                                        options=[
                                            {"label": "Min 75 shots", "value": 75},
                                            {"label": "Min 150 shots", "value": 150},
                                            {"label": "Min 250 shots", "value": 250},
                                            {"label": "All skaters", "value": 0},
                                        ],
                                        value=75,
                                        clearable=False,
                                        id="skater-min-shots",
                                        className="mini-dropdown",
                                    ),
                                ],
                            ),
                            dash_table.DataTable(
                                id="skater-table",
                                data=skater_records,
                                columns=skater_columns,
                                sort_action="native",
                                page_size=15,
                                row_selectable="single",
                                selected_rows=[],
                                style_table={"overflowX": "auto"},
                                style_cell=TABLE_CELL_STYLE,
                                style_header=TABLE_HEADER_STYLE,
                                style_cell_conditional=[
                                    {"if": {"column_id": "player_name"}, "textAlign": "left", "color": "#e8f2fa", "fontWeight": "500"},
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className="panel",
                        children=[
                            html.Div(
                                className="panel-head-row",
                                children=[
                                    html.Div([
                                        html.H2("Goalie Talent (GSAx)"),
                                        html.Span("Click a row to filter rink to shots faced", className="panel-hint"),
                                    ]),
                                    dcc.Dropdown(
                                        options=[
                                            {"label": "Min 400 shots", "value": 400},
                                            {"label": "Min 800 shots", "value": 800},
                                            {"label": "Min 1200 shots", "value": 1200},
                                            {"label": "All goalies", "value": 0},
                                        ],
                                        value=400,
                                        clearable=False,
                                        id="goalie-min-shots",
                                        className="mini-dropdown",
                                    ),
                                ],
                            ),
                            dash_table.DataTable(
                                id="goalie-table",
                                data=goalie_records,
                                columns=goalie_columns,
                                sort_action="native",
                                page_size=15,
                                row_selectable="single",
                                selected_rows=[],
                                style_table={"overflowX": "auto"},
                                style_cell=TABLE_CELL_STYLE,
                                style_header=TABLE_HEADER_STYLE,
                                style_cell_conditional=[
                                    {"if": {"column_id": "goalie_name"}, "textAlign": "left", "color": "#e8f2fa", "fontWeight": "500"},
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )

    # ── Toggle 3D / 2D rink view ──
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
                {"width": "100%", "height": "580px", "border": "none", "borderRadius": "14px"},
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

    # ── Diagnostics tab switcher ──
    @app.callback(
        Output("diagnostics-chart", "figure"),
        Output("diag-btn-cal", "className"),
        Output("diag-btn-shap", "className"),
        Output("diag-btn-stab", "className"),
        Input("diag-btn-cal", "n_clicks"),
        Input("diag-btn-shap", "n_clicks"),
        Input("diag-btn-stab", "n_clicks"),
    )
    def switch_diagnostics(n_cal: int, n_shap: int, n_stab: int) -> tuple:
        ctx = callback_context
        prop = ctx.triggered[0]["prop_id"] if ctx.triggered else "diag-btn-cal.n_clicks"
        if prop == "diag-btn-shap.n_clicks":
            return _diagnostic_figure("shap", diagnostics), "toggle-btn", "toggle-btn active", "toggle-btn"
        if prop == "diag-btn-stab.n_clicks":
            return _diagnostic_figure("stability", diagnostics), "toggle-btn", "toggle-btn", "toggle-btn active"
        return _diagnostic_figure("calibration", diagnostics), "toggle-btn active", "toggle-btn", "toggle-btn"

    # ── Reactive leaderboards ──
    @app.callback(
        Output("skater-table", "data"),
        Output("skater-table", "selected_rows"),
        Input("season-filter", "value"),
        Input("team-filter", "value"),
        Input("skater-min-shots", "value"),
    )
    def update_skaters(selected_seasons: list[int] | None, selected_team: str | None, min_shots: int) -> tuple:
        rows, _ = _prepare_skater_table(skaters, seasons=selected_seasons, team=selected_team, min_shots=min_shots or 0)
        return rows, []

    @app.callback(
        Output("goalie-table", "data"),
        Output("goalie-table", "selected_rows"),
        Input("season-filter", "value"),
        Input("team-filter", "value"),
        Input("goalie-min-shots", "value"),
    )
    def update_goalies(selected_seasons: list[int] | None, selected_team: str | None, min_shots: int) -> tuple:
        rows, _ = _prepare_goalie_table(goalies, seasons=selected_seasons, team=selected_team, min_shots=min_shots or 0)
        return rows, []

    # ── Track click-to-filter skater/goalie selection ──
    @app.callback(
        Output("entity-filter-store", "data"),
        Output("entity-chip-wrap", "style"),
        Output("entity-chip-label", "children"),
        Input("skater-table", "selected_rows"),
        Input("goalie-table", "selected_rows"),
        Input("btn-clear-entity", "n_clicks"),
        State("skater-table", "data"),
        State("goalie-table", "data"),
    )
    def update_entity_filter(
        sk_sel: list[int] | None,
        gk_sel: list[int] | None,
        n_clear: int,
        sk_data: list[dict],
        gk_data: list[dict],
    ) -> tuple:
        ctx = callback_context
        trigger = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
        if trigger == "btn-clear-entity.n_clicks":
            return {"player": None, "goalie": None}, {"display": "none"}, ""
        if trigger == "skater-table.selected_rows" and sk_sel and sk_data and sk_sel[0] < len(sk_data):
            name = sk_data[sk_sel[0]]["player_name"]
            return {"player": name, "goalie": None}, {"display": "inline-flex"}, f"Skater: {name}"
        if trigger == "goalie-table.selected_rows" and gk_sel and gk_data and gk_sel[0] < len(gk_data):
            name = gk_data[gk_sel[0]]["goalie_name"]
            return {"player": None, "goalie": name}, {"display": "inline-flex"}, f"Goalie: {name}"
        return {"player": None, "goalie": None}, {"display": "none"}, ""

    # ── Update 2D rink + summary strip ──
    @app.callback(
        Output("rink-chart", "figure"),
        Output("filtered-summary-text", "children"),
        Input("season-filter", "value"),
        Input("team-filter", "value"),
        Input("shot-type-filter", "value"),
        Input("entity-filter-store", "data"),
    )
    def update_rink_and_summary(
        selected_seasons: list[int] | None,
        selected_team: str | None,
        selected_shot_type: str | None,
        entity_filter: dict | None,
    ) -> tuple:
        ef = entity_filter or {}
        filtered = _filter_shots_df(
            shots,
            seasons=selected_seasons,
            team=selected_team,
            shot_type=selected_shot_type,
            player=ef.get("player"),
            goalie=ef.get("goalie"),
        )
        sample = filtered.sample(min(7000, len(filtered)), random_state=7406) if len(filtered) > 7000 else filtered
        surf = _select_surface(surfaces, selected_shot_type)
        fig = _rink_figure(sample, surf)

        n = len(filtered)
        goals = int(filtered["is_goal"].sum()) if n else 0
        total_xg = float(filtered["predicted_xg"].sum()) if n else 0.0
        rate = 100.0 * goals / n if n else 0.0
        avg_xg = total_xg / n if n else 0.0
        summary = [
            html.Span([html.Strong(f"{n:,}"), " shots"]),
            html.Span("·", className="summary-sep"),
            html.Span([html.Strong(f"{goals:,}"), f" goals ({rate:.2f}%)"]),
            html.Span("·", className="summary-sep"),
            html.Span([html.Strong(f"{total_xg:,.1f}"), f" total xG (avg {avg_xg:.3f})"]),
        ]
        return fig, summary

    # ── Push filters to 3D Three.js iframe via postMessage ──
    app.clientside_callback(
        """
        function(seasons, team, shotType, entity) {
            const iframe = document.getElementById('rink-3d');
            if (iframe && iframe.contentWindow) {
                const ef = entity || {};
                iframe.contentWindow.postMessage({
                    type: 'xg-filter',
                    filters: {
                        seasons: seasons || [],
                        team: team || null,
                        shot_type: shotType || null,
                        player: ef.player || null,
                        goalie: ef.goalie || null
                    }
                }, '*');
            }
            return '';
        }
        """,
        Output("rink-3d-bridge-dummy", "children"),
        Input("season-filter", "value"),
        Input("team-filter", "value"),
        Input("shot-type-filter", "value"),
        Input("entity-filter-store", "data"),
    )

    return app


def serve_app(config: ProjectConfig) -> None:
    build_dash_app(config).run(host=config.app.host, port=config.app.port, debug=config.app.debug)
