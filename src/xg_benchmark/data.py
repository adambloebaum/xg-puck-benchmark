from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import Iterable
from zipfile import ZipFile

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests

from xg_benchmark.config import ProjectConfig


CANONICAL_ALIASES = {
    "season": ["season", "seasonid"],
    "season_type": ["seasontype", "season_type", "gametype", "type"],
    "is_goal": ["isgoal", "goal", "goalflag"],
    "is_empty_net": ["isemptynet", "empty_net", "emptyNet"],
    "period": ["period"],
    "shot_type": ["shottype", "shot_type", "event"],
    "strength_state": ["strengthstate", "manpower", "situation", "strength"],
    "is_rebound": ["isrebound", "rebound"],
    "is_rush": ["isrush", "rushattempt"],
    "is_faceoff_play": ["isfaceoffplay", "shotoffrush", "shotofffaceoff", "offfaceoff"],
    "score_diff": ["scoredifferential", "score_diff", "goaldiff"],
    "x": ["xcoordadjusted", "xcordadjusted", "xcoord", "x"],
    "y": ["ycoordadjusted", "ycordadjusted", "ycoord", "y"],
    "distance": ["shotdistance", "distancefromnet", "distance"],
    "angle": ["shotangle", "angle"],
    "player_name": ["shootername", "playername", "shooter", "shootingplayername"],
    "goalie_name": ["goaliename", "goalie"],
    "team": ["team", "offensiveteam", "shooterteam"],
    "opponent": ["defensiveteam", "opponent"],
    "game_id": ["gameid", "game_id"],
    "game_date": ["gamedate", "date", "game_date"],
    "benchmark_xg": ["xgoal", "xg", "xgvalue", "moneypuckxg"],
}


@dataclass(slots=True)
class PreparedData:
    shots: pd.DataFrame
    metadata: dict[str, object]


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    normalized = {col: re.sub(r"[^a-z0-9]", "", col.lower()) for col in frame.columns}
    for canonical, aliases in CANONICAL_ALIASES.items():
        for source_col, normalized_name in normalized.items():
            if normalized_name in {re.sub(r"[^a-z0-9]", "", alias.lower()) for alias in aliases}:
                renamed[source_col] = canonical
                break
    return frame.rename(columns=renamed)


def _season_from_path(path: Path) -> int | None:
    match = re.search(r"(20\d{2})[-_]?20\d{2}", path.name)
    if match:
        return int(match.group(1))
    match = re.search(r"(20\d{2})", path.name)
    return int(match.group(1)) if match else None


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    lowered = series.astype(str).str.strip().str.lower()
    return lowered.isin({"1", "true", "yes", "y", "goal"})


def _coerce_false(series: pd.Series, false_values: set[str]) -> pd.Series:
    if series.dtype == bool:
        return ~series.fillna(False)
    lowered = series.astype(str).str.strip().str.lower()
    return lowered.isin(false_values)


def _compute_distance_angle(frame: pd.DataFrame) -> pd.DataFrame:
    if "distance" not in frame:
        frame["distance"] = np.sqrt((89 - frame["x"]) ** 2 + frame["y"].pow(2))
    if "angle" not in frame:
        frame["angle"] = np.degrees(np.arctan2(frame["y"].abs(), 89 - frame["x"]).replace([np.inf, -np.inf], 0))
    return frame


def _standardize_rink(frame: pd.DataFrame) -> pd.DataFrame:
    signs = np.where(frame["x"] < 0, -1, 1)
    frame["x"] = frame["x"].abs()
    frame["y"] = frame["y"] * signs
    return frame


def discover_shot_assets(catalog_url: str, season_starts: Iterable[int]) -> tuple[dict[int, str], dict[str, str]]:
    response = requests.get(catalog_url, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    links: dict[int, str] = {}
    bundles: dict[str, str] = {}
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        text = anchor.get_text(" ", strip=True).lower()
        href_lower = href.lower()
        if ".csv" not in href_lower and ".zip" not in href_lower:
            continue
        if "shot" not in href_lower and "shot" not in text:
            continue
        season = _season_from_path(Path(href))
        if season in season_starts:
            links[season] = requests.compat.urljoin(catalog_url, href)
        if ".zip" in href_lower:
            key = "recent_bundle" if "recent" in text else "all_bundle"
            bundles[key] = requests.compat.urljoin(catalog_url, href)
    return links, bundles


def _extract_matching_csvs(content: bytes, raw_dir: Path, seasons: set[int]) -> list[Path]:
    extracted: list[Path] = []
    with ZipFile(BytesIO(content)) as archive:
        for member in archive.namelist():
            if not member.lower().endswith(".csv"):
                continue
            season = _season_from_path(Path(member))
            if season not in seasons:
                continue
            destination = raw_dir / Path(member).name
            if destination.exists():
                extracted.append(destination)
                continue
            destination.write_bytes(archive.read(member))
            extracted.append(destination)
    return extracted


def download_season_csvs(config: ProjectConfig) -> list[Path]:
    config.paths.raw_dir.mkdir(parents=True, exist_ok=True)
    seasons = set(config.data.season_starts)
    discovered, bundles = discover_shot_assets(config.catalog_url, config.data.season_starts)
    downloaded: list[Path] = []
    missing: list[int] = []
    for season in seasons:
        url = discovered.get(season)
        if not url:
            missing.append(season)
            continue
        destination = config.paths.raw_dir / Path(url).name
        if destination.exists():
            downloaded.append(destination)
            continue
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        if destination.suffix.lower() == ".zip":
            downloaded.extend(_extract_matching_csvs(response.content, config.paths.raw_dir, {season}))
        else:
            destination.write_bytes(response.content)
            downloaded.append(destination)
    if missing:
        bundle_url = bundles.get("recent_bundle") or bundles.get("all_bundle")
        if bundle_url:
            response = requests.get(bundle_url, timeout=240)
            response.raise_for_status()
            downloaded.extend(_extract_matching_csvs(response.content, config.paths.raw_dir, set(missing)))
    return downloaded


def load_raw_shots(raw_dir: Path, season_starts: Iterable[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(raw_dir.glob("*.csv")):
        season = _season_from_path(csv_path)
        if season not in set(season_starts):
            continue
        frame = pd.read_csv(csv_path)
        frame = _normalize_columns(frame)
        frame["source_file"] = csv_path.name
        if "season" not in frame.columns:
            frame["season"] = season
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No shot CSVs found in {raw_dir}")
    return pd.concat(frames, ignore_index=True)


def prepare_shots(config: ProjectConfig) -> PreparedData:
    raw = load_raw_shots(config.paths.raw_dir, config.data.season_starts)

    required = {"season", "is_goal", "x", "y"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns after normalization: {sorted(missing)}")

    frame = raw.copy()
    frame["season_start"] = frame["season"].astype(str).str.extract(r"(20\d{2})").astype(float).fillna(0).astype(int)
    if "season_type" in frame.columns:
        allowed = config.data.regular_season_values
        frame = frame[frame["season_type"].astype(str).str.strip().str.lower().isin(allowed)]
    if "is_empty_net" in frame.columns:
        frame = frame[_coerce_false(frame["is_empty_net"], config.data.empty_net_false_values)]

    frame = frame.dropna(subset=["x", "y", "is_goal"])
    frame["is_goal"] = _coerce_bool(frame["is_goal"]).astype(int)
    frame["x"] = pd.to_numeric(frame["x"], errors="coerce")
    frame["y"] = pd.to_numeric(frame["y"], errors="coerce")
    frame = frame.dropna(subset=["x", "y"])
    frame = _standardize_rink(frame)
    frame = _compute_distance_angle(frame)
    frame["angle"] = frame["angle"].clip(lower=0, upper=180)
    period_series = frame["period"] if "period" in frame.columns else pd.Series(0, index=frame.index)
    score_diff_series = frame["score_diff"] if "score_diff" in frame.columns else pd.Series(0, index=frame.index)
    frame["period"] = pd.to_numeric(period_series, errors="coerce").fillna(0).astype(int)
    frame["score_diff"] = pd.to_numeric(score_diff_series, errors="coerce").fillna(0)
    for col in ["is_rebound", "is_rush", "is_faceoff_play"]:
        if col in frame.columns:
            frame[col] = _coerce_bool(frame[col]).astype(int)
        else:
            frame[col] = 0
    for col in ["shot_type", "strength_state", "player_name", "goalie_name", "team", "opponent", "game_id", "game_date"]:
        if col not in frame.columns:
            frame[col] = "Unknown"
        frame[col] = frame[col].fillna("Unknown")

    keep = [
        "season_start",
        "game_id",
        "game_date",
        "team",
        "opponent",
        "player_name",
        "goalie_name",
        "shot_type",
        "strength_state",
        "period",
        "score_diff",
        "is_rebound",
        "is_rush",
        "is_faceoff_play",
        "x",
        "y",
        "distance",
        "angle",
        "is_goal",
        "source_file",
    ]
    if "benchmark_xg" in frame.columns:
        frame["benchmark_xg"] = pd.to_numeric(frame["benchmark_xg"], errors="coerce")
        keep.append("benchmark_xg")
    shots = frame[keep].reset_index(drop=True)
    metadata = {
        "rows": int(len(shots)),
        "seasons": sorted(shots["season_start"].unique().tolist()),
        "goal_rate": float(shots["is_goal"].mean()),
    }
    return PreparedData(shots=shots, metadata=metadata)


def save_prepared_data(prepared: PreparedData, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "shots.parquet"
    prepared.shots.to_parquet(path, index=False)
    pd.Series(prepared.metadata).to_json(output_dir / "shots_metadata.json", indent=2)
    return path
