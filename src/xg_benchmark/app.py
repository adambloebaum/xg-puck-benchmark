from __future__ import annotations

from pathlib import Path
import json

from dash import Dash, Input, Output, dcc, html, dash_table
import pandas as pd
import plotly.graph_objects as go

from xg_benchmark.config import ProjectConfig


def _load_artifacts(config: ProjectConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    app_dir = config.paths.artifacts_dir / "app"
    shots = pd.read_parquet(app_dir / "shots.parquet")
    surfaces = pd.read_parquet(app_dir / "surfaces.parquet")
    skaters = pd.read_parquet(app_dir / "skaters.parquet")
    goalies = pd.read_parquet(app_dir / "goalies.parquet")
    metrics = pd.DataFrame(json.loads((app_dir / "metrics.json").read_text()))
    return shots, surfaces, skaters, goalies, metrics


def _rink_figure(shots: pd.DataFrame, surface: pd.DataFrame) -> go.Figure:
    pivot = surface.pivot_table(index="y", columns="x", values="predicted_xg").sort_index()
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=pivot.columns.to_list(),
            y=pivot.index.to_list(),
            z=pivot.to_numpy(),
            colorscale="IceFire",
            opacity=0.72,
            colorbar={"title": "xG"},
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=shots["x"],
            y=shots["y"],
            mode="markers",
            marker={"size": 7, "color": shots["predicted_xg"], "colorscale": "Turbo", "opacity": 0.55},
            customdata=shots[["player_name", "goalie_name", "shot_type", "predicted_xg", "season_start"]].to_numpy(),
            hovertemplate="<b>%{customdata[0]}</b><br>Goalie: %{customdata[1]}<br>Shot: %{customdata[2]}<br>xG: %{customdata[3]:.3f}<br>Season: %{customdata[4]}<extra></extra>",
        )
    )
    fig.update_layout(
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        paper_bgcolor="#08141f",
        plot_bgcolor="#eff8ff",
        title="Shot Origins and Learned Danger Surface",
        xaxis={"range": [0, 89], "showgrid": False, "zeroline": False, "title": ""},
        yaxis={"range": [-42.5, 42.5], "showgrid": False, "zeroline": False, "title": "", "scaleanchor": "x", "scaleratio": 1},
    )
    fig.add_shape(type="rect", x0=86, y0=-3, x1=89, y1=3, line={"color": "#d9483b", "width": 3})
    fig.add_shape(type="line", x0=25, y0=-42.5, x1=25, y1=42.5, line={"color": "#c6302c", "width": 2})
    fig.add_shape(type="line", x0=89, y0=-42.5, x1=89, y1=42.5, line={"color": "#0f5ea8", "width": 5})
    return fig


def build_dash_app(config: ProjectConfig) -> Dash:
    shots, surfaces, skaters, goalies, metrics = _load_artifacts(config)
    app = Dash(
        __name__,
        title="NHL xG Spatial Explorer",
        assets_folder=str(Path(__file__).with_name("assets")),
        external_stylesheets=["https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@400;600;700&family=Fraunces:wght@500;700&display=swap"],
    )

    seasons = sorted(shots["season_start"].unique().tolist())
    teams = sorted(shots["team"].dropna().unique().tolist())
    shot_types = sorted(shots["shot_type"].dropna().unique().tolist())

    app.layout = html.Div(
        className="page",
        children=[
            html.Div(
                className="hero",
                children=[
                    html.Div(
                        className="hero-copy",
                        children=[
                            html.P("NHL Expected Goals", className="eyebrow"),
                            html.H1("Spatial Explorer", className="title"),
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
                            html.Div([html.Span("Models", className="metric-label"), html.Strong(str(len(metrics)), className="metric-value")], className="metric-card"),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="filters",
                children=[
                    dcc.Dropdown(seasons, seasons, multi=True, id="season-filter", className="filter"),
                    dcc.Dropdown(teams, placeholder="Team", id="team-filter", className="filter"),
                    dcc.Dropdown(shot_types, placeholder="Shot type", id="shot-type-filter", className="filter"),
                ],
            ),
            html.Div(
                className="main-grid",
                children=[
                    html.Div(dcc.Graph(id="rink-chart", config={"displayModeBar": False}), className="panel rink-panel"),
                    html.Div(
                        className="panel side-panel",
                        children=[
                            html.H2("Benchmark"),
                            dash_table.DataTable(
                                data=metrics.round(4).to_dict("records"),
                                columns=[{"name": col, "id": col} for col in metrics.columns],
                                style_table={"overflowX": "auto"},
                                style_cell={"backgroundColor": "#0e2234", "color": "#f7fbff", "border": "none", "fontFamily": "Barlow Condensed"},
                                style_header={"backgroundColor": "#16344b", "fontWeight": "700"},
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="secondary-grid",
                children=[
                    html.Div(
                        className="panel",
                        children=[
                            html.H2("Skater finishing above expected"),
                            dash_table.DataTable(
                                data=skaters.sort_values("shooting_talent", ascending=False).head(12).round(3).to_dict("records"),
                                columns=[{"name": col, "id": col} for col in ["season_start", "player_name", "shots", "goals", "expected_goals", "shooting_talent", "shooting_talent_per_100"]],
                                style_table={"overflowX": "auto"},
                                style_cell={"backgroundColor": "#0e2234", "color": "#f7fbff", "border": "none", "fontFamily": "Barlow Condensed"},
                                style_header={"backgroundColor": "#16344b", "fontWeight": "700"},
                            ),
                        ],
                    ),
                    html.Div(
                        className="panel",
                        children=[
                            html.H2("Goalies by GSAx"),
                            dash_table.DataTable(
                                data=goalies.sort_values("gsax", ascending=False).head(12).round(3).to_dict("records"),
                                columns=[{"name": col, "id": col} for col in ["season_start", "goalie_name", "shots_faced", "goals_against", "expected_goals_against", "gsax", "gsax_per_100"]],
                                style_table={"overflowX": "auto"},
                                style_cell={"backgroundColor": "#0e2234", "color": "#f7fbff", "border": "none", "fontFamily": "Barlow Condensed"},
                                style_header={"backgroundColor": "#16344b", "fontWeight": "700"},
                            ),
                        ],
                    ),
                ],
            ),
        ],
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
