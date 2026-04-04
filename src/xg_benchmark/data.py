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
    "shot_type": ["shottype", "shot_type"],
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


def _safe_numeric(frame: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in frame.columns:
        return pd.to_numeric(frame[col], errors="coerce").fillna(default)
    return pd.Series(default, index=frame.index)


def _safe_str(frame: pd.DataFrame, col: str, default: str = "Unknown") -> pd.Series:
    if col in frame.columns:
        return frame[col].fillna(default).astype(str)
    return pd.Series(default, index=frame.index)


def prepare_shots(config: ProjectConfig) -> PreparedData:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(config.paths.raw_dir.glob("*.csv")):
        season = _season_from_path(csv_path)
        if season not in set(config.data.season_starts):
            continue
        raw = pd.read_csv(csv_path, low_memory=False)

        # ── Filter: regular season, non-empty-net ──
        if "isPlayoffGame" in raw.columns:
            raw = raw[raw["isPlayoffGame"] == 0]
        if "shotOnEmptyNet" in raw.columns:
            raw = raw[raw["shotOnEmptyNet"] == 0]
        elif "homeEmptyNet" in raw.columns and "awayEmptyNet" in raw.columns:
            raw = raw[(raw["homeEmptyNet"] == 0) & (raw["awayEmptyNet"] == 0)]

        raw = raw.dropna(subset=["xCordAdjusted", "yCordAdjusted", "goal"])

        # ── Core spatial features ──
        x = pd.to_numeric(raw["arenaAdjustedXCordABS"], errors="coerce").fillna(
            pd.to_numeric(raw["xCordAdjusted"], errors="coerce").abs()
        )
        y_raw = pd.to_numeric(raw["arenaAdjustedYCord"], errors="coerce").fillna(
            pd.to_numeric(raw["yCordAdjusted"], errors="coerce")
        )
        # Standardize: flip y when x was negative so all shots face right
        x_orig = pd.to_numeric(raw["xCordAdjusted"], errors="coerce")
        signs = np.where(x_orig < 0, -1.0, 1.0)
        y = y_raw * signs

        distance = np.sqrt((89 - x) ** 2 + y ** 2)
        angle = np.degrees(np.arctan2(y.abs(), (89 - x).clip(lower=0.5)))

        # ── Target ──
        is_goal = raw["goal"].astype(int)

        # ── Team codes (actual team abbreviations, not HOME/AWAY) ──
        team_code = _safe_str(raw, "teamCode")
        is_home = _safe_numeric(raw, "isHomeTeam", 0.0)
        home_code = _safe_str(raw, "homeTeamCode")
        away_code = _safe_str(raw, "awayTeamCode")
        opponent = np.where(is_home == 1, away_code, home_code)

        # ── Strength state from skater counts ──
        off_skaters = np.where(
            is_home == 1,
            _safe_numeric(raw, "homeSkatersOnIce", 5),
            _safe_numeric(raw, "awaySkatersOnIce", 5),
        )
        def_skaters = np.where(
            is_home == 1,
            _safe_numeric(raw, "awaySkatersOnIce", 5),
            _safe_numeric(raw, "homeSkatersOnIce", 5),
        )
        strength_state = pd.Series(
            np.where(off_skaters > def_skaters, "PP",
                     np.where(off_skaters < def_skaters, "SH", "EV")),
            index=raw.index,
        )

        # ── Shot type (actual mechanic, NOT event outcome) ──
        shot_type = _safe_str(raw, "shotType", "Unknown")

        # ── Rich pre-shot context features ──
        out = pd.DataFrame({
            "season_start": season,
            "game_id": _safe_str(raw, "game_id"),
            "game_date": _safe_str(raw, "game_date", ""),
            "team": team_code,
            "opponent": pd.Series(opponent, index=raw.index),
            "player_name": _safe_str(raw, "shooterName"),
            "goalie_name": _safe_str(raw, "goalieNameForShot"),
            "shot_type": shot_type,
            "strength_state": strength_state,
            "period": _safe_numeric(raw, "period", 1).astype(int),
            "score_diff": _safe_numeric(raw, "scoreDifferential", 0),
            "x": x,
            "y": y,
            "distance": distance,
            "angle": angle,
            "is_goal": is_goal,
            # Boolean context
            "is_rebound": _safe_numeric(raw, "shotRebound", 0).astype(int),
            "is_rush": _safe_numeric(raw, "shotRush", 0).astype(int),
            # Pre-shot event context
            "distance_from_last_event": _safe_numeric(raw, "distanceFromLastEvent", 0),
            "time_since_last_event": _safe_numeric(raw, "timeSinceLastEvent", 0),
            "speed_from_last_event": _safe_numeric(raw, "speedFromLastEvent", 0),
            "last_event_category": _safe_str(raw, "lastEventCategory", "Unknown"),
            "last_event_team": _safe_str(raw, "lastEventTeam", "Unknown"),
            # Rebound quality
            "shot_angle_plus_rebound": _safe_numeric(raw, "shotAnglePlusRebound", 0),
            "shot_angle_rebound_royal_road": _safe_numeric(raw, "shotAngleReboundRoyalRoad", 0),
            # Shooter context
            "off_wing": _safe_numeric(raw, "offWing", 0).astype(int),
            "player_position": _safe_str(raw, "playerPositionThatDidEvent", "Unknown"),
            "shooter_time_on_ice": _safe_numeric(raw, "shooterTimeOnIce", 0),
            "time_since_faceoff": _safe_numeric(raw, "timeSinceFaceoff", 0),
            # Manpower detail
            "off_skaters": pd.Series(off_skaters, index=raw.index, dtype=int),
            "def_skaters": pd.Series(def_skaters, index=raw.index, dtype=int),
            # On-ice fatigue
            "shooting_team_avg_toi": _safe_numeric(raw, "shootingTeamAverageTimeOnIce", 0),
            "defending_team_avg_toi": _safe_numeric(raw, "defendingTeamAverageTimeOnIce", 0),
            # Rebound speed (pre-shot, measures quality of preceding rebound)
            "shot_angle_rebound_speed": _safe_numeric(raw, "shotAnglePlusReboundSpeed", 0),
            # Handedness
            "shooter_left_right": _safe_str(raw, "shooterLeftRight", "Unknown"),
            # Previous event spatial context
            "last_event_x": _safe_numeric(raw, "lastEventxCord_adjusted", 0),
            "last_event_y": _safe_numeric(raw, "lastEventyCord_adjusted", 0),
            "last_event_shot_angle": _safe_numeric(raw, "lastEventShotAngle", 0),
            "last_event_shot_distance": _safe_numeric(raw, "lastEventShotDistance", 0),
            # Game clock and fatigue
            "time_since_change": _safe_numeric(raw, "timeDifferenceSinceChange", 0),
            "average_rest_difference": _safe_numeric(raw, "averageRestDifference", 0),
            "shooter_time_on_ice_since_faceoff": _safe_numeric(raw, "shooterTimeOnIceSinceFaceoff", 0),
            # On-ice personnel detail
            "shooting_team_forwards": _safe_numeric(raw, "shootingTeamForwardsOnIce", 3).astype(int),
            "defending_team_forwards": _safe_numeric(raw, "defendingTeamForwardsOnIce", 3).astype(int),
            "is_home": is_home.astype(int),
            # Benchmark
            "benchmark_xg": _safe_numeric(raw, "xGoal", np.nan),
            "source_file": csv_path.name,
        })
        frames.append(out)

    if not frames:
        raise FileNotFoundError(f"No shot CSVs found in {config.paths.raw_dir}")

    shots = pd.concat(frames, ignore_index=True)

    # Drop rows with bad coordinates
    shots = shots.dropna(subset=["x", "y", "is_goal"]).reset_index(drop=True)

    metadata = {
        "rows": int(len(shots)),
        "seasons": sorted(int(s) for s in shots["season_start"].unique()),
        "goal_rate": float(shots["is_goal"].mean()),
    }
    return PreparedData(shots=shots, metadata=metadata)


def save_prepared_data(prepared: PreparedData, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "shots.parquet"
    prepared.shots.to_parquet(path, index=False)
    pd.Series(prepared.metadata).to_json(output_dir / "shots_metadata.json", indent=2)
    return path
