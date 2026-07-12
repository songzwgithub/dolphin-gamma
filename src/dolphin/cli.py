import os
from pathlib import Path
from typing import Literal


def _collect_geocode_targets(cfg) -> list[Path]:
    files_to_geocode: list[Path] = []
    ts_dir = cfg.timeseries_options._directory
    velocity_file = cfg.timeseries_options._velocity_file
    if cfg.geocode_options.velocity_only:
        if velocity_file.exists():
            files_to_geocode = [velocity_file]
    else:
        if ts_dir.exists():
            files_to_geocode.extend(sorted(ts_dir.glob("[0-9]*_[0-9]*.tif")))
        if velocity_file.exists():
            files_to_geocode.append(velocity_file)

    date_range_file = cfg.timeseries_options.velocity_date_range_file
    if date_range_file is not None and date_range_file.exists():
        files_to_geocode.append(date_range_file)

    return sorted(set(files_to_geocode), key=str)


def main() -> int:
    """Top-level command line interface to the workflows."""
    import sys

    from dolphin import __version__

    # TODO: Is there any way to slot this into tyro's argparse
    # Only found this hacky way
    # https://github.com/brentyi/tyro/issues/132#issuecomment-1978319762
    if len(sys.argv) > 1 and sys.argv[1] == "--version":
        print(__version__)
        raise SystemExit(os.EX_OK)

    import tyro

    from dolphin.filtering import filter_rasters
    from dolphin.geocode import run as run_geocode
    from dolphin.timeseries import run as run_timeseries
    from dolphin.unwrap import run as run_unwrap
    from dolphin.workflows._cli_config import ConfigCli

    tyro.extras.subcommand_cli_from_dict(
        {
            "run": run_cli,
            "config": ConfigCli,
            "unwrap": run_unwrap,
            "timeseries": run_timeseries,
            "filter": filter_rasters,
            "geocode": run_geocode,
        },
        prog=__package__,
    )

    return os.EX_OK


def run_cli(
    config_file: str,
    /,
    debug: bool = False,
    dostep: Literal["all", "geocode"] = "all",
) -> None:
    """Run the displacement workflow.

    Parameters
    ----------
    config_file : str
        YAML file containing the workflow options.
    debug : bool, optional
        Enable debug logging, by default False.
    dostep : {"all", "geocode"}, optional
        Run full workflow or geocode-only.

    """
    from .geocode import run as run_geocode
    from .workflows import displacement
    from .workflows.config import DisplacementWorkflow

    cfg = DisplacementWorkflow.from_yaml(config_file)
    if dostep == "all":
        displacement.run(cfg, debug=debug)
        return

    files_to_geocode = _collect_geocode_targets(cfg)

    if not files_to_geocode:
        msg = (
            "No files found for geocode step. Run inversion/velocity first or"
            " set geocode_options.velocity_only accordingly."
        )
        raise FileNotFoundError(msg)

    run_geocode(
        input_files=files_to_geocode,
        geometry_dir=cfg.geocode_options.geometry_dir,
        config=Path(config_file),
        mask=cfg.mask_file,
        max_workers=cfg.geocode_options.max_workers,
    )
