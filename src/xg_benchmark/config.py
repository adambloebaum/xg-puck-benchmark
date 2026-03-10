from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(slots=True)
class PathsConfig:
    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    figures_dir: Path


@dataclass(slots=True)
class DataConfig:
    season_starts: list[int]
    include_current_season_for_app: bool
    regular_season_values: set[str]
    empty_net_false_values: set[str]


@dataclass(slots=True)
class SplitsConfig:
    train_start: int
    train_end: int
    validation: int
    test: int


@dataclass(slots=True)
class ModelingConfig:
    random_seed: int
    surface_grid_step: float


@dataclass(slots=True)
class AppConfig:
    host: str
    port: int
    debug: bool


@dataclass(slots=True)
class ProjectConfig:
    name: str
    catalog_url: str
    paths: PathsConfig
    data: DataConfig
    splits: SplitsConfig
    modeling: ModelingConfig
    app: AppConfig
    root: Path


def load_config(path: str | Path) -> ProjectConfig:
    config_path = Path(path).resolve()
    raw = tomllib.loads(config_path.read_text())
    root = config_path.parent.parent

    paths = PathsConfig(
        raw_dir=(root / raw["paths"]["raw_dir"]).resolve(),
        processed_dir=(root / raw["paths"]["processed_dir"]).resolve(),
        artifacts_dir=(root / raw["paths"]["artifacts_dir"]).resolve(),
        figures_dir=(root / raw["paths"]["figures_dir"]).resolve(),
    )
    return ProjectConfig(
        name=raw["project"]["name"],
        catalog_url=raw["project"]["catalog_url"],
        paths=paths,
        data=DataConfig(
            season_starts=list(raw["data"]["season_starts"]),
            include_current_season_for_app=bool(raw["data"]["include_current_season_for_app"]),
            regular_season_values={str(v).strip().lower() for v in raw["data"]["regular_season_values"]},
            empty_net_false_values={str(v).strip().lower() for v in raw["data"]["empty_net_false_values"]},
        ),
        splits=SplitsConfig(**raw["splits"]),
        modeling=ModelingConfig(**raw["modeling"]),
        app=AppConfig(**raw["app"]),
        root=root,
    )
