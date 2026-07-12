#!/usr/bin/env python
from __future__ import annotations

import logging
import os
import re
import shutil
from datetime import datetime
from time import perf_counter

# import contextlib
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from opera_utils import get_dates, group_by_burst
from rasterio.transform import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.interpolate import RegularGridInterpolator
from tqdm.auto import tqdm

from dolphin import __version__, timeseries, utils
from dolphin._log import log_runtime, setup_logging
from dolphin.timeseries import ReferencePoint

from . import stitching_bursts, unwrapping, wrapped_phase
from ._utils import _create_burst_cfg, _remove_dir_if_empty
from .config import DisplacementWorkflow
from ..geocode import _read_gamma_dem_par, run as run_geocode

logger = logging.getLogger("dolphin")


def _read_wavelength_from_gamma_par(par_file: Path) -> float | None:
    if not par_file.exists():
        return None
    radar_wavelength: float | None = None
    radar_frequency: float | None = None
    with par_file.open() as f:
        for line in f:
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            key = key.strip().lower()
            value_text = rest.strip().split()[0] if rest.strip() else ""
            try:
                value = float(value_text)
            except ValueError:
                continue
            if key == "radar_wavelength":
                radar_wavelength = value
            elif key == "radar_frequency":
                radar_frequency = value
    if radar_wavelength is not None and radar_wavelength > 0:
        return radar_wavelength
    if radar_frequency is not None and radar_frequency > 0:
        return 299792458.0 / radar_frequency
    return None


def _resolve_wavelength(cfg: DisplacementWorkflow) -> float | None:
    if cfg.cslc_file_list:
        first_cslc = Path(cfg.cslc_file_list[0])
        candidates: list[Path] = []
        if first_cslc.suffix.lower() == ".vrt":
            candidates.append(Path(str(first_cslc)[:-4] + ".par"))
        candidates.append(first_cslc.with_suffix(first_cslc.suffix + ".par"))
        candidates.append(first_cslc.with_suffix(".par"))
        for par_file in candidates:
            wl = _read_wavelength_from_gamma_par(par_file)
            if wl is not None:
                return wl
    return cfg.input_options.wavelength


def _write_connectivity_report(
    *,
    ifg_paths: Sequence[Path],
    components: Sequence[Sequence[str]],
    output_file: Path,
    date_fmt: str = "%Y%m%d",
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    date_to_component: dict[str, int] = {}
    for idx, comp in enumerate(components):
        for d in comp:
            date_to_component[d] = idx

    component_ifgs: list[list[str]] = [[] for _ in components]
    for p in ifg_paths:
        dates = _extract_ifg_dates(p, date_fmt=date_fmt)
        if dates is None:
            continue
        d1 = dates[0].strftime("%Y%m%d")
        d2 = dates[1].strftime("%Y%m%d")
        c1 = date_to_component.get(d1)
        c2 = date_to_component.get(d2)
        if c1 is not None and c2 is not None and c1 == c2:
            component_ifgs[c1].append(p.name)

    lines: list[str] = [
        "Disconnected temporal network report",
        f"components={len(components)}",
        "",
    ]
    for idx, comp in enumerate(components, start=1):
        lines.append(f"[component_{idx}] dates={','.join(comp)}")
        lines.extend(component_ifgs[idx - 1])
        lines.append("")

    output_file.write_text("\n".join(lines) + "\n")


def _write_temporal_baseline_table(
    *,
    ifg_paths: Sequence[Path],
    output_file: Path,
    date_fmt: str = "%Y%m%d",
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    lines = ["pair,ref_date,sec_date,dt_days"]
    for p in ifg_paths:
        dates = _extract_ifg_dates(p, date_fmt=date_fmt)
        if dates is None:
            continue
        d1, d2 = dates
        lines.append(
            f"{p.name},{d1.strftime('%Y%m%d')},{d2.strftime('%Y%m%d')},{(d2 - d1).days}"
        )
    output_file.write_text("\n".join(lines) + "\n")


def _prompt_yes_no(question: str, *, default: bool = False) -> bool:
    """Prompt user for yes/no with optional env override for non-interactive runs."""
    env_override = os.environ.get("DOLPHIN_MANUAL_CONFIRM", "").strip().lower()
    if env_override in {"yes", "y", "true", "1"}:
        logger.info("Manual prompt auto-confirmed by DOLPHIN_MANUAL_CONFIRM=%s", env_override)
        return True
    if env_override in {"no", "n", "false", "0"}:
        logger.info("Manual prompt auto-rejected by DOLPHIN_MANUAL_CONFIRM=%s", env_override)
        return False

    suffix = "[Y/n]" if default else "[y/N]"
    try:
        reply = input(f"{question} {suffix}: ").strip().lower()
    except EOFError:
        logger.warning("No interactive stdin available; using default=%s for manual prompt", default)
        return default
    if reply == "":
        return default
    return reply in {"y", "yes", "true", "1"}


def _extract_ifg_dates(path: Path, date_fmt: str = "%Y%m%d") -> tuple[datetime, datetime] | None:
    try:
        d1, d2 = get_dates(path, fmt=date_fmt)[:2]
        return d1, d2
    except Exception:
        return None


def _check_temporal_connectivity(
    ifg_paths: Sequence[Path],
    *,
    date_fmt: str = "%Y%m%d",
) -> tuple[bool, list[list[str]]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for p in ifg_paths:
        dates = _extract_ifg_dates(p, date_fmt=date_fmt)
        if dates is None:
            continue
        a = dates[0].strftime("%Y%m%d")
        b = dates[1].strftime("%Y%m%d")
        adjacency[a].add(b)
        adjacency[b].add(a)

    if not adjacency:
        return False, []

    seen: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(adjacency):
        if node in seen:
            continue
        stack = [node]
        comp: list[str] = []
        seen.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adjacency[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        components.append(sorted(comp))

    return len(components) == 1, components


def _plot_spatiotemporal_baseline(
    *,
    ifg_paths: Sequence[Path],
    output_png: Path,
    date_fmt: str = "%Y%m%d",
) -> None:
    if not ifg_paths:
        return
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        pairs: list[tuple[datetime, datetime]] = []
        valid_paths: list[Path] = []
        for p in ifg_paths:
            d = _extract_ifg_dates(p, date_fmt=date_fmt)
            if d is None:
                continue
            pairs.append(d)
            valid_paths.append(p)
        if not pairs:
            return

        all_dates = sorted({d for pair in pairs for d in pair})
        date_to_idx = {d: i for i, d in enumerate(all_dates)}
        t0 = min(all_dates)
        date_baseline = np.array([(d - t0).days for d in all_dates], dtype=np.float64)

        fig, ax = plt.subplots(1, 1, figsize=(10, 6), facecolor="white")
        for (d1, d2) in pairs:
            y1 = date_baseline[date_to_idx[d1]]
            y2 = date_baseline[date_to_idx[d2]]
            ax.plot([d1, d2], [y1, y2], color="tab:blue", alpha=0.35, linewidth=1.0)
        ax.scatter(all_dates, date_baseline, color="tab:red", s=18, zorder=3)
        ax.set_title("Timeseries Baseline Graph")
        ax.set_xlabel("Acquisition Date")
        ax.set_ylabel("Temporal Baseline (days)")
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_png, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning("Failed baseline graph plotting to %s: %s", output_png, exc)


def _select_gacos_improved_ifgs(
    *,
    cfg: DisplacementWorkflow,
    original_unwrapped_paths: Sequence[Path],
    corrected_unwrapped_paths: Sequence[Path],
    conncomp_paths: Sequence[Path] | None,
    corr_paths: Sequence[Path] | None,
    std_improvement_threshold: float,
) -> tuple[list[Path], list[Path] | None, list[Path] | None]:
    """Keep only corrected IFGs with improved std and copy selected outputs to a folder."""
    selected_dir = cfg.work_directory / "unwrapped_gacos_selected"
    selected_plot_dir = selected_dir / "plots"

    if selected_dir.exists():
        selected_unw = sorted(selected_dir.glob("*.unw.tif"))
        logger.info(
            "Reusing existing selected IFGs in %s (count=%d); skip re-selection",
            selected_dir,
            len(selected_unw),
        )
        if conncomp_paths is not None:
            conn_map = {p.name.replace(".unw.conncomp.tif", ".unw.tif"): p for p in conncomp_paths}
            selected_conn = [conn_map[p.name] for p in selected_unw if p.name in conn_map]
        else:
            selected_conn = None
        if corr_paths is not None:
            corr_map = {p.name.replace(".cor.tif", ".unw.tif"): p for p in corr_paths}
            selected_corr = [corr_map[p.name] for p in selected_unw if p.name in corr_map]
        else:
            selected_corr = None
        return selected_unw, selected_conn, selected_corr

    selected_dir.mkdir(parents=True, exist_ok=True)
    selected_plot_dir.mkdir(parents=True, exist_ok=True)

    report_file = selected_dir / "std_improvement_report.csv"
    selected_unw: list[Path] = []
    selected_conncomp: list[Path] = []
    selected_corr: list[Path] = []

    lines = ["pair,orig_std,corr_std,improvement,selected"]
    for idx, (orig_path, corr_path) in enumerate(
        zip(original_unwrapped_paths, corrected_unwrapped_paths, strict=False)
    ):
        if not corr_path.exists():
            lines.append(f"{orig_path.stem},nan,nan,nan,False")
            continue
        with rasterio.open(orig_path) as ds_orig, rasterio.open(corr_path) as ds_corr:
            orig = ds_orig.read(1).astype(np.float32)
            corr = ds_corr.read(1).astype(np.float32)
            nodata_orig = ds_orig.nodata
            nodata_corr = ds_corr.nodata

        valid = np.isfinite(orig) & np.isfinite(corr)
        if nodata_orig is not None and np.isfinite(float(nodata_orig)):
            valid &= orig != np.float32(nodata_orig)
        if nodata_corr is not None and np.isfinite(float(nodata_corr)):
            valid &= corr != np.float32(nodata_corr)
        if conncomp_paths is not None and idx < len(conncomp_paths):
            with rasterio.open(conncomp_paths[idx]) as ds_cc:
                cc = ds_cc.read(1)
            valid &= np.isfinite(cc) & (cc > 0)

        if np.count_nonzero(valid) < 100:
            orig_std = np.nan
            corr_std = np.nan
            improvement = np.nan
            keep = False
        else:
            orig_std = float(np.nanstd(orig[valid]))
            corr_std = float(np.nanstd(corr[valid]))
            improvement = orig_std - corr_std
            keep = np.isfinite(improvement) and (improvement >= std_improvement_threshold)

        pair_name = orig_path.name.replace(".unw.tif", "")
        lines.append(
            f"{pair_name},{orig_std:.6f},{corr_std:.6f},{improvement:.6f},{keep}"
            if np.isfinite(orig_std) and np.isfinite(corr_std) and np.isfinite(improvement)
            else f"{pair_name},nan,nan,nan,{keep}"
        )

        if keep:
            target_unw = selected_dir / corr_path.name
            if target_unw.resolve() != corr_path.resolve():
                shutil.copy2(corr_path, target_unw)
            selected_unw.append(target_unw)
            if conncomp_paths is not None and idx < len(conncomp_paths):
                selected_conncomp.append(conncomp_paths[idx])
            if corr_paths is not None and idx < len(corr_paths):
                selected_corr.append(corr_paths[idx])

            plot_src = cfg.work_directory / "unwrapped_gacos_corr" / "gacos_diff" / "plots" / f"gacos_correction_{pair_name}.png"
            if plot_src.exists():
                shutil.copy2(plot_src, selected_plot_dir / plot_src.name)

    report_file.write_text("\n".join(lines) + "\n")
    logger.info(
        "GACOS STD selection kept %d/%d interferograms (threshold=%.4f). Report: %s",
        len(selected_unw),
        len(corrected_unwrapped_paths),
        std_improvement_threshold,
        report_file,
    )

    out_conn = selected_conncomp if conncomp_paths is not None else None
    out_cor = selected_corr if corr_paths is not None else None
    return selected_unw, out_conn, out_cor


def _load_aligned_raster(
    src_path: Path,
    like_profile: dict,
    like_shape: tuple[int, int],
    *,
    resampling: Resampling = Resampling.bilinear,
    band_index: int = 1,
) -> tuple[np.ndarray, float | None]:
    with rasterio.open(src_path) as src:
        read_idx = min(max(1, int(band_index)), src.count)
        arr = src.read(read_idx).astype(np.float32)
        src_nodata = src.nodata
        same_shape = arr.shape == like_shape
        same_crs = src.crs == like_profile.get("crs")
        same_transform = src.transform == like_profile.get("transform")
        if same_shape and same_crs and same_transform:
            return arr, src_nodata
        if src.crs is None or like_profile.get("crs") is None:
            arr_resampled = src.read(
                read_idx,
                out_shape=like_shape,
                resampling=resampling,
            ).astype(np.float32)
            return arr_resampled, src_nodata
        dst = np.full(like_shape, np.nan, dtype=np.float32)
        reproject(
            source=arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src_nodata,
            dst_transform=like_profile.get("transform"),
            dst_crs=like_profile.get("crs"),
            dst_nodata=np.nan,
            resampling=resampling,
        )
        return dst, np.nan


def _robust_limits(arr: np.ndarray, low: float = 2.0, high: float = 98.0) -> tuple[float, float]:
    finite = np.isfinite(arr)
    if np.count_nonzero(finite) < 10:
        return -1.0, 1.0
    vals = arr[finite]
    vmin = float(np.nanpercentile(vals, low))
    vmax = float(np.nanpercentile(vals, high))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmax = float(np.nanmax(np.abs(vals))) if vals.size else 1.0
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0
        vmin = -vmax
    return vmin, vmax


def _write_gacos_summary_plot(
    *,
    original_phase: np.ndarray,
    corrected_phase: np.ndarray,
    dztd_zenith_m: np.ndarray,
    dztd_los_m: np.ndarray,
    dztd_phase_rad: np.ndarray,
    out_png: Path,
    pair_name: str,
    transform: Affine | None = None,
    row_looks: int = 1,
    col_looks: int = 1,
    x_shrink: float = 10.0,
    y_shrink: float = 2.0,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        if x_shrink <= 0:
            x_shrink = 10.0
        if y_shrink <= 0:
            y_shrink = 2.0

        fig, axes = plt.subplots(2, 3, figsize=(20, 12), facecolor="white")
        fig.suptitle(
            f"GACOS Atmospheric Correction - {pair_name}",
            fontsize=16,
            fontweight="bold",
            y=0.95,
        )

        phase_vmin, phase_vmax = _robust_limits(
            np.concatenate([original_phase.ravel(), corrected_phase.ravel()])
        )
        ztd_vmin, ztd_vmax = _robust_limits(dztd_zenith_m)
        los_vmin, los_vmax = _robust_limits(dztd_los_m)
        applied = original_phase - corrected_phase
        nrows, ncols = original_phase.shape
        scaled_extent = (0.0, float(ncols) / x_shrink, float(nrows) / y_shrink, 0.0)
        imshow_kwargs: dict[str, object] = dict(
            interpolation="nearest",
            aspect="auto",
            extent=scaled_extent,
            origin="upper",
        )
        x_label = f"Range (/ {x_shrink:g})"
        y_label = f"Azimuth (/ {y_shrink:g})"

        orig_has_data = np.count_nonzero(np.isfinite(original_phase)) >= 10
        corr_has_data = np.count_nonzero(np.isfinite(corrected_phase)) >= 10
        zenith_has_data = np.count_nonzero(np.isfinite(dztd_zenith_m)) >= 10
        los_has_data = np.count_nonzero(np.isfinite(dztd_los_m)) >= 10
        if not (orig_has_data and corr_has_data and zenith_has_data and los_has_data):
            logger.warning(
                "GACOS plot %s has sparse valid pixels (orig=%s corr=%s zenith=%s los=%s);"
                " likely correction failure or sparse valid mask",
                pair_name,
                orig_has_data,
                corr_has_data,
                zenith_has_data,
                los_has_data,
            )

        def _display_arr(arr: np.ndarray) -> np.ndarray:
            if np.count_nonzero(np.isfinite(arr)) < 10:
                return np.zeros_like(arr, dtype=np.float32)
            return arr

        ax1 = axes[0, 0]
        im1 = ax1.imshow(
            _display_arr(original_phase),
            cmap="hsv",
            vmin=phase_vmin,
            vmax=phase_vmax,
            **imshow_kwargs,
        )
        ax1.set_title("Original Interferogram", fontsize=12, fontweight="bold")
        ax1.set_xlabel(x_label)
        ax1.set_ylabel(y_label)
        c1 = fig.colorbar(im1, ax=ax1, shrink=0.8, pad=0.02)
        c1.set_label("Phase (rad)")

        ax2 = axes[0, 1]
        im2 = ax2.imshow(
            _display_arr(dztd_zenith_m),
            cmap="RdBu_r",
            vmin=ztd_vmin,
            vmax=ztd_vmax,
            **imshow_kwargs,
        )
        ax2.set_title("GACOS Time-Diff ZTD\n(sec-ref, zenith)", fontsize=12, fontweight="bold")
        ax2.set_xlabel(x_label)
        ax2.set_ylabel(y_label)
        c2 = fig.colorbar(im2, ax=ax2, shrink=0.8, pad=0.02)
        c2.set_label("Delay (m)")

        ax3 = axes[0, 2]
        im3 = ax3.imshow(
            _display_arr(dztd_los_m),
            cmap="RdBu_r",
            vmin=los_vmin,
            vmax=los_vmax,
            **imshow_kwargs,
        )
        ax3.set_title(
            "GACOS LOS Delay\n(direct LOS projection)",
            fontsize=12,
            fontweight="bold",
        )
        ax3.set_xlabel(x_label)
        ax3.set_ylabel(y_label)
        c3 = fig.colorbar(im3, ax=ax3, shrink=0.8, pad=0.02)
        c3.set_label("Delay (m)")

        ax4 = axes[1, 0]
        im4 = ax4.imshow(
            _display_arr(corrected_phase),
            cmap="hsv",
            vmin=phase_vmin,
            vmax=phase_vmax,
            **imshow_kwargs,
        )
        ax4.set_title("GACOS Corrected Interferogram", fontsize=12, fontweight="bold")
        ax4.set_xlabel(x_label)
        ax4.set_ylabel(y_label)
        c4 = fig.colorbar(im4, ax=ax4, shrink=0.8, pad=0.02)
        c4.set_label("Phase (rad)")

        ax5 = axes[1, 1]
        im5 = ax5.imshow(
            _display_arr(applied),
            cmap="hsv",
            vmin=phase_vmin,
            vmax=phase_vmax,
            **imshow_kwargs,
        )
        ax5.set_title("Correction Applied\n(Original - Corrected)", fontsize=12, fontweight="bold")
        ax5.set_xlabel(x_label)
        ax5.set_ylabel(y_label)
        c5 = fig.colorbar(im5, ax=ax5, shrink=0.8, pad=0.02)
        c5.set_label("Correction (rad)")

        ax6 = axes[1, 2]
        orig_valid = original_phase[np.isfinite(original_phase)]
        corr_valid = corrected_phase[np.isfinite(corrected_phase)]
        gacos_valid = dztd_phase_rad[np.isfinite(dztd_phase_rad)]

        lines = ["GACOS Correction Statistics:", ""]
        if orig_valid.size:
            orig_std = float(np.std(orig_valid))
            orig_rms = float(np.sqrt(np.mean(orig_valid**2)))
            lines += [
                "Original Interferogram:",
                f"  Std: {orig_std:.4f} rad",
                f"  RMS: {orig_rms:.4f} rad",
                f"  Range: [{float(np.min(orig_valid)):.3f}, {float(np.max(orig_valid)):.3f}]",
                "",
            ]
        else:
            orig_std = np.nan
            orig_rms = np.nan

        if corr_valid.size:
            corr_std = float(np.std(corr_valid))
            corr_rms = float(np.sqrt(np.mean(corr_valid**2)))
            lines += [
                "Corrected Interferogram:",
                f"  Std: {corr_std:.4f} rad",
                f"  RMS: {corr_rms:.4f} rad",
                f"  Range: [{float(np.min(corr_valid)):.3f}, {float(np.max(corr_valid)):.3f}]",
                "",
            ]
            if np.isfinite(orig_std) and orig_std > 0 and np.isfinite(orig_rms) and orig_rms > 0:
                std_reduction = 100.0 * (orig_std - corr_std) / orig_std
                rms_reduction = 100.0 * (orig_rms - corr_rms) / orig_rms
                lines += [
                    "Improvement:",
                    f"  Std reduction: {std_reduction:.1f}%",
                    f"  RMS reduction: {rms_reduction:.1f}%",
                    "",
                ]

        if gacos_valid.size:
            lines += [
                "GACOS Delay (phase):",
                f"  Mean: {float(np.mean(gacos_valid)):.4f} rad",
                f"  Std: {float(np.std(gacos_valid)):.4f} rad",
                f"  Range: [{float(np.min(gacos_valid)):.3f}, {float(np.max(gacos_valid)):.3f}]",
                "",
            ]

        lines += [
            "Processing Info:",
            f"  Pair: {pair_name}",
            f"  Grid: {original_phase.shape}",
            f"  Valid original: {int(orig_valid.size)}",
            f"  Valid corrected: {int(corr_valid.size)}",
            f"  Valid GACOS: {int(gacos_valid.size)}",
            f"  Plot scale: x/{x_shrink:g}, y/{y_shrink:g}",
            f"  Looks(row,col): ({row_looks},{col_looks})",
            "",
            "Coordinate handling:",
            "  GACOS geo-grid -> GAMMA lookup -> radar grid",
            "  then sec-ref, LOS projection, reference-point differencing, radian conversion",
        ]
        ax6.text(
            0.05,
            0.95,
            "\n".join(lines),
            transform=ax6.transAxes,
            verticalalignment="top",
            fontfamily="monospace",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8),
        )
        ax6.set_xlim(0, 1)
        ax6.set_ylim(0, 1)
        ax6.axis("off")

        fig.subplots_adjust(left=0.04, right=0.99, top=0.90, bottom=0.06, wspace=0.22, hspace=0.24)
        fig.savefig(out_png)
        plt.close(fig)

        try:
            img = plt.imread(out_png)
            if img.ndim == 3:
                if img.shape[2] >= 3:
                    gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
                else:
                    gray = img[..., 0]
            else:
                gray = img
            mean_val = float(np.nanmean(gray))
            std_val = float(np.nanstd(gray))
            if mean_val < 0.02 and std_val < 0.01:
                logger.warning(
                    "Detected black/blank plot for %s (mean=%.5f std=%.5f); writing diagnostic fallback",
                    pair_name,
                    mean_val,
                    std_val,
                )
                fig2, ax2 = plt.subplots(1, 1, figsize=(10, 6), facecolor="white")
                ax2.set_facecolor("white")
                ax2.text(
                    0.02,
                    0.95,
                    "GACOS plot fallback (original figure detected blank)",
                    fontsize=14,
                    va="top",
                    transform=ax2.transAxes,
                )
                ax2.text(
                    0.02,
                    0.82,
                    f"pair={pair_name}\nvalid_original={np.count_nonzero(np.isfinite(original_phase))}\n"
                    f"valid_corrected={np.count_nonzero(np.isfinite(corrected_phase))}\n"
                    f"valid_zenith={np.count_nonzero(np.isfinite(dztd_zenith_m))}\n"
                    f"valid_los={np.count_nonzero(np.isfinite(dztd_los_m))}\n"
                    f"x_shrink={x_shrink:g}, y_shrink={y_shrink:g}",
                    fontsize=11,
                    va="top",
                    family="monospace",
                    transform=ax2.transAxes,
                )
                ax2.axis("off")
                fig2.tight_layout()
                fig2.savefig(out_png)
                plt.close(fig2)
        except Exception as exc:
            logger.warning("Could not validate output plot %s: %s", out_png, exc)
    except Exception as exc:
        logger.warning("Failed to write GACOS summary plot %s: %s", out_png, exc)


def _find_gacos_file(gacos_dir: Path, date_str: str) -> Path | None:
    for suffix in (".ztd.tif", ".ztd"):
        cand = gacos_dir / f"{date_str}{suffix}"
        if cand.exists():
            return cand
    return None


def _sanitize_phase(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    valid = np.isfinite(out) & (np.abs(out) < 100.0)
    out[~valid] = np.nan
    return out


def _sanitize_ztd(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    valid = np.isfinite(out) & (np.abs(out) < 20.0)
    out[~valid] = np.nan
    return out


def _sanitize_incidence(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    valid = np.isfinite(out) & (np.abs(out) < 1e4)
    out[~valid] = np.nan
    finite = np.isfinite(out)
    if np.count_nonzero(finite) < 10:
        return np.full_like(out, np.deg2rad(34.0), dtype=np.float32)
    vals = out[finite]
    deg_mask = (vals > 1.0) & (vals < 89.0)
    rad_mask = (vals > 0.02) & (vals < 1.55)
    if np.count_nonzero(deg_mask) >= np.count_nonzero(rad_mask):
        valid_inc = np.isfinite(out) & (out > 1.0) & (out < 89.0)
        out[~valid_inc] = np.nan
        out = np.deg2rad(out)
    else:
        valid_inc = np.isfinite(out) & (out > 0.02) & (out < 1.55)
        out[~valid_inc] = np.nan
    return out.astype(np.float32)


def _clean_geocoded_sentinel_values(path: Path, *, abs_limit: float = 1e20) -> None:
    """Replace geocode sentinel outliers with nodata for stable downstream usage."""
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata

    invalid = ~np.isfinite(arr) | (np.abs(arr) > abs_limit)
    if not np.any(invalid):
        return

    if nodata is None:
        nodata = np.nan
        profile.update(nodata=np.nan)

    arr_clean = np.where(invalid, np.float32(nodata), arr).astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr_clean, 1)


def _make_geo_output_path(geo_dir: Path, input_path: Path) -> Path:
    name = input_path.name
    if name.startswith("geo_"):
        return geo_dir / name
    return geo_dir / f"geo_{name}"


def _apply_binary_mask_to_geocoded_raster(output_path: Path, mask_path: Path) -> None:
    with rasterio.open(mask_path) as mask_ds:
        mask = mask_ds.read(1) != 0

    with rasterio.open(output_path, "r+") as out_ds:
        if out_ds.width != mask.shape[1] or out_ds.height != mask.shape[0]:
            raise ValueError(
                "Mask shape does not match output raster shape: "
                f"{mask.shape} vs {(out_ds.height, out_ds.width)}"
            )
        for band_index in range(1, out_ds.count + 1):
            arr = out_ds.read(band_index)
            nodata = out_ds.nodata
            if np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float32, copy=False)
                arr[~mask] = np.nan
                out_ds.update_tags(mask_applied=str(mask_path.name))
                out_ds.write(arr, band_index)
            else:
                if nodata is None:
                    nodata = 0
                    out_ds.nodata = nodata
                arr[~mask] = nodata
                out_ds.update_tags(mask_applied=str(mask_path.name))
                out_ds.write(arr, band_index)


def _build_geocoded_temporal_coherence_mask(
    *,
    temporal_coherence_file: Path,
    geo_dir: Path,
    geometry_dir: Path,
    threshold: float,
) -> Path:
    geo_temp_coh_path = _make_geo_output_path(geo_dir, temporal_coherence_file)
    run_geocode(
        input_files=[temporal_coherence_file],
        output=geo_dir,
        geometry_dir=geometry_dir,
        resampling_method="near",
        max_workers=1,
    )

    # Normalize geocode sentinel values (e.g. -3.39966e+38) before thresholding.
    _clean_geocoded_sentinel_values(geo_temp_coh_path)

    mask_path = geo_dir / "geo_temporal_coherence_mask.tif"
    with rasterio.open(geo_temp_coh_path) as ds:
        temp_coh = ds.read(1).astype(np.float32)
        nodata = ds.nodata
        valid = np.isfinite(temp_coh)
        if nodata is not None and np.isfinite(float(nodata)):
            valid &= temp_coh != np.float32(nodata)
        # Temporal coherence is physically bounded in [0, 1].
        valid &= (temp_coh >= 0.0) & (temp_coh <= 1.0)
        mask = np.where(valid & (temp_coh >= threshold), 1, 0).astype(np.uint8)
        profile = ds.profile.copy()
        profile.update(dtype="uint8", count=1, nodata=0)

    with rasterio.open(mask_path, "w", **profile) as out_ds:
        out_ds.write(mask, 1)

    logger.info(
        "Created geocoded temporal coherence mask %s using threshold %.3f",
        mask_path,
        threshold,
    )
    return mask_path


def _apply_gacos_correction_to_unwrapped(
    cfg: DisplacementWorkflow,
    unwrapped_paths: list[Path],
    conncomp_paths: list[Path] | None,
    corr_paths: list[Path] | None,
) -> tuple[list[Path], list[Path] | None, list[Path] | None]:
    gacos_opts = cfg.timeseries_options.gacos_correction
    gacos_cache_version = "v8_endian_decode_fixed"
    plot_x_shrink = float(max(1, int(cfg.output_options.strides.x)))
    plot_y_shrink = float(max(1, int(cfg.output_options.strides.y)))
    if not gacos_opts.enabled or not unwrapped_paths:
        return unwrapped_paths, conncomp_paths, corr_paths

    gacos_dir = gacos_opts.gacos_dir
    if gacos_dir is None or not gacos_dir.exists():
        logger.warning("GACOS correction enabled but gacos_dir not found: %s", gacos_dir)
        return unwrapped_paths, conncomp_paths, corr_paths

    skip_existing_fast = os.environ.get("DOLPHIN_GACOS_SKIP_EXISTING", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    skip_untagged = os.environ.get("DOLPHIN_GACOS_SKIP_UNTAGGED", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if skip_existing_fast:
        corrected_dir_fast = cfg.work_directory / "unwrapped_gacos_corr"

        def _is_pair_output_current_fast(pair_path: Path, source_unw: Path) -> bool:
            if not pair_path.exists():
                return False
            try:
                with rasterio.open(pair_path) as src_out, rasterio.open(source_unw) as src_in:
                    tags = src_out.tags()
                out_ver = tags.get("gacos_version", "")
                if out_ver == gacos_cache_version:
                    return True
                if skip_untagged and out_ver == "":
                    return (
                        src_out.width == src_in.width
                        and src_out.height == src_in.height
                        and src_out.count >= 1
                    )
                return False
            except Exception:
                return False

        fast_paths = [corrected_dir_fast / p.name for p in unwrapped_paths]
        if fast_paths and all(
            _is_pair_output_current_fast(out_p, src_p)
            for src_p, out_p in zip(unwrapped_paths, fast_paths, strict=False)
        ):
            logger.info(
                "All interferograms already corrected for gacos_version=%s (fast skip)",
                gacos_cache_version,
            )
            return fast_paths, conncomp_paths, corr_paths

    geometry_dir = cfg.geocode_options.geometry_dir
    if geometry_dir is None:
        logger.warning("GACOS correction requires geocode_options.geometry_dir")
        return unwrapped_paths, conncomp_paths, corr_paths

    wavelength = _resolve_wavelength(cfg)
    if wavelength is None or wavelength <= 0:
        logger.warning("No valid wavelength; skip GACOS correction")
        return unwrapped_paths, conncomp_paths, corr_paths

    geometry_dir = Path(geometry_dir)
    dem_par_candidates = sorted(geometry_dir.glob("N*.dem_par")) + sorted(geometry_dir.glob("*.dem_par"))
    if not dem_par_candidates:
        logger.warning("No DEM par file found in %s", geometry_dir)
        return unwrapped_paths, conncomp_paths, corr_paths
    dem_par_file = dem_par_candidates[0]
    dem_meta = _read_gamma_dem_par(dem_par_file)
    dem_width = int(dem_meta["width"])
    dem_lines = int(dem_meta["nlines"])
    dem_lats = dem_meta["corner_lat"] + np.arange(dem_lines, dtype=np.float64) * dem_meta["post_lat"]
    dem_lons = dem_meta["corner_lon"] + np.arange(dem_width, dtype=np.float64) * dem_meta["post_lon"]
    dem_lon_grid, dem_lat_grid = np.meshgrid(dem_lons, dem_lats)
    dem_points = np.stack((dem_lat_grid.ravel(), dem_lon_grid.ravel()), axis=-1)

    lt_candidates = sorted(geometry_dir.glob("N*.lt_fine")) + sorted(geometry_dir.glob("*.lt_fine"))
    if not lt_candidates:
        logger.warning("No lt_fine file found in %s", geometry_dir)
        return unwrapped_paths, conncomp_paths, corr_paths
    lt_file = lt_candidates[0]

    with rasterio.open(unwrapped_paths[0]) as src0:
        radar_height = src0.height
        radar_width = src0.width
    expected_dem_count = dem_lines * dem_width
    lt_raw_be = np.fromfile(lt_file, dtype=">c8")
    lt_raw_le = np.fromfile(lt_file, dtype="<c8")
    if lt_raw_be.size != expected_dem_count:
        logger.warning(
            "lt_fine size mismatch for %s: got %d expected %d, skip GACOS correction",
            lt_file,
            lt_raw_be.size,
            expected_dem_count,
        )
        return unwrapped_paths, conncomp_paths, corr_paths

    def _decode_lookup(arr: np.ndarray, *, swap_components: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        real_part = arr.real
        imag_part = arr.imag
        if swap_components:
            x_raw = imag_part
            y_raw = real_part
        else:
            x_raw = real_part
            y_raw = imag_part

        x = np.full((dem_lines, dem_width), np.nan, dtype=np.float32)
        y = np.full((dem_lines, dem_width), np.nan, dtype=np.float32)
        finite_x = np.isfinite(x_raw)
        finite_y = np.isfinite(y_raw)
        x[finite_x] = x_raw[finite_x] - np.float32(1.0)
        y[finite_y] = y_raw[finite_y] - np.float32(1.0)
        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= 0)
            & (y >= 0)
            & (x <= radar_width - 1)
            & (y <= radar_height - 1)
        )
        return x, y, valid

    lt_arr_be = lt_raw_be.reshape((dem_lines, dem_width))
    lt_arr_le = lt_raw_le.reshape((dem_lines, dem_width))

    best_choice: tuple[np.ndarray, np.ndarray, np.ndarray, str, bool, int, float] | None = None
    for endian_tag, lt_arr in (("be", lt_arr_be), ("le", lt_arr_le)):
        for swap in (False, True):
            x, y, valid = _decode_lookup(lt_arr, swap_components=swap)
            valid_count = int(np.count_nonzero(valid))
            if valid_count < 100:
                continue
            x_clip = np.clip(x, -1e6, 1e6)
            y_clip = np.clip(y, -1e6, 1e6)
            dx = np.abs(np.diff(x_clip, axis=1))
            dy = np.abs(np.diff(y_clip, axis=0))
            finite_jump = np.isfinite(dx) & (dx < 1e6)
            finite_jump2 = np.isfinite(dy) & (dy < 1e6)
            jump99_x = float(np.nanpercentile(dx[finite_jump], 99)) if np.any(finite_jump) else 1e9
            jump99_y = float(np.nanpercentile(dy[finite_jump2], 99)) if np.any(finite_jump2) else 1e9
            jump99 = max(jump99_x, jump99_y)
            if best_choice is None:
                best_choice = (x, y, valid, endian_tag, swap, valid_count, jump99)
            else:
                _, _, _, _, _, best_count, best_jump = best_choice
                if (valid_count > best_count) or (valid_count == best_count and jump99 < best_jump):
                    best_choice = (x, y, valid, endian_tag, swap, valid_count, jump99)

    if best_choice is None:
        logger.warning("Valid lt_fine mappings are too few; skip GACOS correction")
        return unwrapped_paths, conncomp_paths, corr_paths

    radar_x, radar_y, valid_lt, lt_endian, lt_swapped, lt_valid_count, lt_jump99 = best_choice
    logger.info(
        "Selected lt_fine decode: endian=%s, swap_components=%s, valid=%d (%.3f), jump99=%.3f",
        lt_endian,
        lt_swapped,
        lt_valid_count,
        lt_valid_count / float(expected_dem_count),
        lt_jump99,
    )
    if np.count_nonzero(valid_lt) < 100:
        logger.warning("Valid lt_fine mappings are too few; skip GACOS correction")
        return unwrapped_paths, conncomp_paths, corr_paths

    lt_name_dates = re.findall(r"\d{8}", lt_file.name)
    lt_ref_date = lt_name_dates[-1] if lt_name_dates else None

    inc_candidates: list[Path] = []
    if lt_ref_date is not None:
        inc_candidates.extend(sorted(geometry_dir.glob(f"*.{lt_ref_date}.inc")))
    inc_candidates.extend(sorted(geometry_dir.glob("N*.inc")))
    inc_candidates.append(geometry_dir / "inc")
    dedup_inc: list[Path] = []
    seen_inc: set[Path] = set()
    for cand in inc_candidates:
        if cand in seen_inc:
            continue
        seen_inc.add(cand)
        dedup_inc.append(cand)

    los_scale_dem = None
    inc_file = next((p for p in dedup_inc if p.exists()), None)
    if inc_file is not None:
        inc_arr = np.fromfile(inc_file, dtype=np.float32)
        if inc_arr.size != expected_dem_count:
            logger.warning(
                "Incidence file size mismatch for %s: got %d expected %d",
                inc_file,
                inc_arr.size,
                expected_dem_count,
            )
        inc_dem_le = _sanitize_incidence(inc_arr.reshape((dem_lines, dem_width))) if inc_arr.size == expected_dem_count else np.full((dem_lines, dem_width), np.nan, dtype=np.float32)
        le_valid_ratio = float(np.count_nonzero(np.isfinite(inc_dem_le))) / float(inc_dem_le.size)

        use_be = le_valid_ratio < 0.5
        if use_be:
            inc_arr_be = np.fromfile(inc_file, dtype=">f4")
            if inc_arr_be.size == expected_dem_count:
                inc_dem_be = _sanitize_incidence(inc_arr_be.reshape((dem_lines, dem_width)))
                be_valid_ratio = float(np.count_nonzero(np.isfinite(inc_dem_be))) / float(inc_dem_be.size)
                if be_valid_ratio > le_valid_ratio:
                    logger.info("Using big-endian read for incidence: %s", inc_file)
                    inc_dem = inc_dem_be
                else:
                    inc_dem = inc_dem_le
            else:
                inc_dem = inc_dem_le
        else:
            inc_dem = inc_dem_le

        logger.info("Using incidence angle file for GACOS LOS projection: %s", inc_file)

        cos_inc_dem = np.cos(inc_dem)
        safe = np.isfinite(cos_inc_dem) & (np.abs(cos_inc_dem) > 1e-4)
        los_scale_dem = np.full_like(cos_inc_dem, np.nan, dtype=np.float32)
        los_scale_dem[safe] = 1.0 / cos_inc_dem[safe]

    if los_scale_dem is None:
        lv_theta_candidates = sorted(geometry_dir.glob("*.lv_theta"))
        lv_file = next((p for p in lv_theta_candidates if p.exists()), None)
        if lv_file is None:
            logger.warning("No valid incidence (*.inc) or .lv_theta file found in %s", geometry_dir)
            return unwrapped_paths, conncomp_paths, corr_paths

        lv_raw = np.fromfile(lv_file, dtype=">f4")
        if lv_raw.size != expected_dem_count:
            logger.warning(
                "lv_theta size mismatch for %s: got %d expected %d",
                lv_file,
                lv_raw.size,
                expected_dem_count,
            )
            return unwrapped_paths, conncomp_paths, corr_paths
        lv_arr = lv_raw.reshape((dem_lines, dem_width))
        valid_lv = np.isfinite(lv_arr) & (lv_arr > 0.0) & (lv_arr < 1.55)
        lv_arr[~valid_lv] = np.nan
        logger.info(
            "Using elevation angle (.lv_theta) fallback for GACOS LOS projection: %s",
            lv_file,
        )
        sin_lv = np.sin(lv_arr)
        safe = np.isfinite(sin_lv) & (np.abs(sin_lv) > 1e-4)
        los_scale_dem = np.full_like(sin_lv, np.nan, dtype=np.float32)
        los_scale_dem[safe] = 1.0 / sin_lv[safe]

    corrected_dir = cfg.work_directory / "unwrapped_gacos_corr"
    diff_dir = corrected_dir / "gacos_diff"
    plot_dir = diff_dir / "plots"
    cache_dir = corrected_dir / "cache"
    write_gacos_plots = os.environ.get("DOLPHIN_GACOS_PLOTS", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    for d in (corrected_dir, diff_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    if write_gacos_plots:
        plot_dir.mkdir(parents=True, exist_ok=True)

    pair_records: list[tuple[Path, str | None, str | None]] = []
    for p in unwrapped_paths:
        m = re.search(r"(\d{8})_(\d{8})\.unw\.tif$", p.name)
        if m is None:
            pair_records.append((p, None, None))
        else:
            pair_records.append((p, m.group(1), m.group(2)))

    total_pairs = len(pair_records)
    x_valid = radar_x[valid_lt]
    y_valid = radar_y[valid_lt]
    lin_valid = np.flatnonzero(valid_lt.ravel())

    x0 = np.floor(x_valid).astype(np.int64)
    y0 = np.floor(y_valid).astype(np.int64)
    fx = x_valid - x0
    fy = y_valid - y0

    neighbors = [
        (x0, y0, (1.0 - fx) * (1.0 - fy)),
        (x0 + 1, y0, fx * (1.0 - fy)),
        (x0, y0 + 1, (1.0 - fx) * fy),
        (x0 + 1, y0 + 1, fx * fy),
    ]

    dest_flat_all: list[np.ndarray] = []
    src_lin_all: list[np.ndarray] = []
    w_all: list[np.ndarray] = []
    for nx, ny, nw in neighbors:
        ok = (nx >= 0) & (nx < radar_width) & (ny >= 0) & (ny < radar_height) & (nw > 0)
        if not np.any(ok):
            continue
        dest_flat_all.append((ny[ok] * radar_width + nx[ok]).astype(np.int64))
        src_lin_all.append(lin_valid[ok])
        w_all.append(nw[ok].astype(np.float32))

    if not dest_flat_all:
        logger.warning("No valid lt_fine mappings after bilinear expansion; skip GACOS correction")
        return unwrapped_paths, conncomp_paths, corr_paths

    dest_flat = np.concatenate(dest_flat_all)
    src_lin = np.concatenate(src_lin_all)
    weights = np.concatenate(w_all)

    have_map = np.zeros((radar_height, radar_width), dtype=bool)
    have_map.ravel()[np.unique(dest_flat)] = True
    if np.count_nonzero(have_map) < 100:
        logger.warning("Too few radar pixels mapped from lt_fine; skip GACOS correction")
        return unwrapped_paths, conncomp_paths, corr_paths

    nearest_dist, nearest_idx = distance_transform_edt(
        ~have_map,
        return_distances=True,
        return_indices=True,
    )
    nearest_flat = (
        nearest_idx[0].astype(np.int64) * np.int64(radar_width) + nearest_idx[1].astype(np.int64)
    ).ravel()
    # Align with GMTSAR nearest_grid(..., 300): do not fill arbitrarily far gaps.
    max_nearest_fill_px = 300.0
    nearest_fill_allowed = nearest_dist.ravel() <= max_nearest_fill_px
    direct_cov = float(np.count_nonzero(have_map)) / float(have_map.size)
    fillable_cov = float(np.count_nonzero(nearest_fill_allowed)) / float(nearest_fill_allowed.size)
    logger.info(
        "lt_fine mapping coverage: direct=%.3f, fill<=%.0fpx=%.3f",
        direct_cov,
        max_nearest_fill_px,
        fillable_cov,
    )

    def _map_dem_to_radar(values_dem: np.ndarray) -> np.ndarray:
        vals_flat = values_dem.ravel()
        sample_vals = vals_flat[src_lin].astype(np.float32)
        valid_samp = np.isfinite(sample_vals) & np.isfinite(weights)

        out_flat = np.full(radar_height * radar_width, np.nan, dtype=np.float32)
        if np.any(valid_samp):
            dest_v = dest_flat[valid_samp]
            w_v = weights[valid_samp]
            vals_v = sample_vals[valid_samp]
            weighted_sum = np.bincount(
                dest_v,
                weights=vals_v.astype(np.float64) * w_v.astype(np.float64),
                minlength=radar_height * radar_width,
            )
            weight_sum = np.bincount(
                dest_v,
                weights=w_v.astype(np.float64),
                minlength=radar_height * radar_width,
            )
            good = weight_sum > 0
            out_flat[good] = (weighted_sum[good] / weight_sum[good]).astype(np.float32)

        missing = ~np.isfinite(out_flat)
        if np.any(missing):
            fillable = missing & nearest_fill_allowed
            if np.any(fillable):
                out_flat[fillable] = out_flat[nearest_flat[fillable]]
        finite_flat = np.isfinite(out_flat)
        if np.any(~finite_flat) and np.any(finite_flat):
            finite_img = finite_flat.reshape((radar_height, radar_width))
            nearest_finite_idx = distance_transform_edt(
                ~finite_img,
                return_distances=False,
                return_indices=True,
            )
            nearest_finite_flat = (
                nearest_finite_idx[0].astype(np.int64) * np.int64(radar_width)
                + nearest_finite_idx[1].astype(np.int64)
            ).ravel()
            bad = ~finite_flat
            out_flat[bad] = out_flat[nearest_finite_flat[bad]]
        return out_flat.reshape((radar_height, radar_width))

    ref_x, ref_y = 1923, 3166
    ref_file = cfg.work_directory / "timeseries" / "reference_point.txt"
    if ref_file.exists():
        try:
            tokens = [int(t) for t in re.split(r"[\s,]+", ref_file.read_text().strip()) if t]
            if len(tokens) >= 2:
                ref_x, ref_y = tokens[0], tokens[1]
        except Exception:
            logger.warning("Failed parsing reference_point.txt, fallback to default (%d,%d)", ref_x, ref_y)

    if not (0 <= ref_x < radar_width and 0 <= ref_y < radar_height):
        logger.warning(
            "Reference point (x=%d, y=%d) is out of range for radar shape (%d, %d); skip GACOS correction",
            ref_x,
            ref_y,
            radar_width,
            radar_height,
        )
        return unwrapped_paths, conncomp_paths, corr_paths

    logger.info(
        "GACOS radar-space workflow: interpolate ZTD to DEM -> LOS phase -> lt_fine map to radar -> reference align -> subtract"
    )
    logger.info("Using reference point from radar coordinates x=%d, y=%d", ref_x, ref_y)

    gacos_template_shape: tuple[int, int] | None = None
    gacos_template_transform = None
    row_coords_dem: np.ndarray | None = None
    col_coords_dem: np.ndarray | None = None
    valid_dem_sampling: np.ndarray | None = None
    for p in unwrapped_paths:
        m = re.search(r"(\d{8})_(\d{8})\.unw\.tif$", p.name)
        if m is None:
            continue
        r0, s0 = m.group(1), m.group(2)
        rf0 = _find_gacos_file(gacos_dir, r0)
        sf0 = _find_gacos_file(gacos_dir, s0)
        tpl = rf0 if rf0 is not None else sf0
        if tpl is None:
            continue
        with rasterio.open(tpl) as ds_tpl:
            gacos_template_shape = (ds_tpl.height, ds_tpl.width)
            gacos_template_transform = ds_tpl.transform
        break

    if gacos_template_shape is not None and gacos_template_transform is not None:
        gt = gacos_template_transform
        col_coords_dem = ((dem_lon_grid - gt.c) / gt.a - 0.5).astype(np.float32)
        row_coords_dem = ((dem_lat_grid - gt.f) / gt.e - 0.5).astype(np.float32)
        valid_dem_sampling = (
            np.isfinite(row_coords_dem)
            & np.isfinite(col_coords_dem)
            & (row_coords_dem >= 0)
            & (row_coords_dem <= gacos_template_shape[0] - 1)
            & (col_coords_dem >= 0)
            & (col_coords_dem <= gacos_template_shape[1] - 1)
        )

    def _interp_ztd_to_dem(ztd_arr: np.ndarray, ztd_transform) -> np.ndarray:
        if (
            gacos_template_shape is not None
            and gacos_template_transform is not None
            and row_coords_dem is not None
            and col_coords_dem is not None
            and valid_dem_sampling is not None
            and ztd_arr.shape == gacos_template_shape
            and ztd_transform == gacos_template_transform
        ):
            out = np.full((dem_lines, dem_width), np.nan, dtype=np.float32)
            sampled = map_coordinates(
                ztd_arr,
                [row_coords_dem[valid_dem_sampling], col_coords_dem[valid_dem_sampling]],
                order=1,
                mode="nearest",
            ).astype(np.float32)
            out[valid_dem_sampling] = sampled
            return out

        ztd_lons = ztd_transform.c + (np.arange(ztd_arr.shape[1], dtype=np.float64) + 0.5) * ztd_transform.a
        ztd_lats = ztd_transform.f + (np.arange(ztd_arr.shape[0], dtype=np.float64) + 0.5) * ztd_transform.e
        lat_idx = np.argsort(ztd_lats)
        lon_idx = np.argsort(ztd_lons)
        sorted_lats = ztd_lats[lat_idx]
        sorted_lons = ztd_lons[lon_idx]
        sorted_arr = ztd_arr[np.ix_(lat_idx, lon_idx)]
        interp = RegularGridInterpolator(
            (sorted_lats, sorted_lons),
            sorted_arr,
            bounds_error=False,
            fill_value=np.nan,
        )
        return interp(dem_points).reshape(dem_lines, dem_width).astype(np.float32)

    date_phase_radar_cache: dict[str, np.ndarray] = {}

    row_looks, col_looks = cfg.phase_linking.half_window.to_looks()

    def _is_pair_output_current(pair_path: Path, source_unw: Path) -> bool:
        if not pair_path.exists():
            return False
        try:
            with rasterio.open(pair_path) as src_out, rasterio.open(source_unw) as src_in:
                tags = src_out.tags()
            out_ver = tags.get("gacos_version", "")
            if out_ver == gacos_cache_version:
                return True
            if skip_untagged and out_ver == "":
                return (
                    src_out.width == src_in.width
                    and src_out.height == src_in.height
                    and src_out.count >= 1
                )
            return False
        except Exception:
            return False

    def _load_or_build_date_phase_radar(date_str: str) -> np.ndarray | None:
        cached = date_phase_radar_cache.get(date_str)
        if cached is not None:
            return cached

        cache_path = cache_dir / f"gacos_phase_radar_{gacos_cache_version}_{date_str}.npy"
        if not cache_path.exists():
            gacos_file = _find_gacos_file(gacos_dir, date_str)
            if gacos_file is None:
                logger.warning("Missing GACOS date file for %s", date_str)
                return None

            t0 = perf_counter()
            with rasterio.open(gacos_file) as ds_gacos:
                ztd = ds_gacos.read(1).astype(np.float32)
                ztd_transform = ds_gacos.transform
            ztd = _sanitize_ztd(ztd)

            ztd_zenith_dem = _interp_ztd_to_dem(ztd, ztd_transform)
            ztd_los_dem = np.full_like(ztd_zenith_dem, np.nan, dtype=np.float32)
            safe = np.isfinite(los_scale_dem)
            ztd_los_dem[safe] = ztd_zenith_dem[safe] * los_scale_dem[safe]
            ztd_phase_dem = ztd_los_dem * np.float32(4.0 * np.pi / wavelength)
            ztd_phase_radar = _map_dem_to_radar(ztd_phase_dem).astype(np.float32)

            tmp_path = cache_path.with_suffix(".tmp.npy")
            np.save(tmp_path, ztd_phase_radar)
            tmp_path.replace(cache_path)
            logger.info(
                "Built GACOS date cache %s in %.1fs",
                date_str,
                perf_counter() - t0,
            )

        loaded = np.load(cache_path, mmap_mode="r")
        if loaded.shape != (radar_height, radar_width):
            logger.warning(
                "GACOS date cache shape mismatch for %s (got %s expected %s); rebuilding",
                date_str,
                loaded.shape,
                (radar_height, radar_width),
            )
            try:
                cache_path.unlink(missing_ok=True)
            except Exception:
                pass
            return _load_or_build_date_phase_radar(date_str)

        date_phase_radar_cache[date_str] = loaded
        return loaded

    skip_existing = os.environ.get("DOLPHIN_GACOS_SKIP_EXISTING", "1").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    corrected_paths: list[Path] = [Path()] * total_pairs
    jobs: list[tuple[int, Path, str | None, str | None, Path]] = []
    skipped_pairs = 0
    for idx0, (radar_unw, ref_date, sec_date) in enumerate(pair_records):
        out_path = corrected_dir / radar_unw.name
        if skip_existing and _is_pair_output_current(out_path, radar_unw):
            corrected_paths[idx0] = out_path
            skipped_pairs += 1
        else:
            jobs.append((idx0, radar_unw, ref_date, sec_date, out_path))

    if skipped_pairs > 0:
        logger.info(
            "Skipping %d already-corrected interferograms (matching gacos_version=%s)",
            skipped_pairs,
            gacos_cache_version,
        )

    needed_dates = sorted({d for _, _, r, s, _ in jobs for d in (r, s) if d is not None})
    if needed_dates:
        logger.info("Preparing GACOS date cache for %d dates", len(needed_dates))
        for i, d in enumerate(needed_dates, start=1):
            _ = _load_or_build_date_phase_radar(d)
            if i == 1 or i % 20 == 0 or i == len(needed_dates):
                logger.info("Prepared GACOS date cache %d/%d", i, len(needed_dates))

    use_parallel = bool(gacos_opts.parallel_enabled and gacos_opts.num_parallel > 1)
    gacos_workers = min(max(1, int(gacos_opts.num_parallel)), max(1, len(jobs)))
    if use_parallel:
        logger.info("GACOS parallel enabled: workers=%d", gacos_workers)
    else:
        logger.info("GACOS parallel disabled; processing sequentially")

    out_conncomp_paths: list[Path] | None = conncomp_paths
    out_corr_paths: list[Path] | None = corr_paths

    if not write_gacos_plots:
        logger.info(
            "Per-pair plot writing is disabled (set DOLPHIN_GACOS_PLOTS=1 to enable)."
        )

    logger.info(
        "Applying GACOS correction pair-by-pair on %d interferograms (to_process=%d, skipped=%d)",
        total_pairs,
        len(jobs),
        skipped_pairs,
    )

    def _process_one(
        pair_idx: int,
        total_to_process: int,
        radar_unw: Path,
        ref_date: str | None,
        sec_date: str | None,
        out_path: Path,
    ) -> Path:
        pair_t0 = perf_counter()
        if pair_idx == 1 or pair_idx % 20 == 0 or pair_idx == total_to_process:
            logger.info("Pair %d/%d correction: %s", pair_idx, total_to_process, radar_unw.name)

        if ref_date is None or sec_date is None:
            return radar_unw

        with rasterio.open(radar_unw) as src:
            phase_raw = src.read(1).astype(np.float32)
            profile = src.profile.copy()
            nodata = src.nodata
            transform = src.transform

        phase_raw = _sanitize_phase(phase_raw)
        valid = np.isfinite(phase_raw)
        if nodata is not None:
            valid &= phase_raw != nodata
        if conncomp_paths is not None and pair_idx - 1 < len(conncomp_paths):
            with rasterio.open(conncomp_paths[pair_idx - 1]) as src_cc:
                cc = src_cc.read(1)
            valid &= np.isfinite(cc) & (cc > 0)
        phase = np.where(valid, phase_raw, np.nan).astype(np.float32)

        t_interp0 = perf_counter()
        ref_phase_radar = _load_or_build_date_phase_radar(ref_date)
        sec_phase_radar = _load_or_build_date_phase_radar(sec_date)
        if ref_phase_radar is None or sec_phase_radar is None:
            logger.warning("Missing GACOS cache date for pair %s_%s", ref_date, sec_date)
            return radar_unw
        dztd_phase_radar = (sec_phase_radar - ref_phase_radar).astype(np.float32)
        t_interp1 = perf_counter()
        t_map = t_interp1

        phase_ref = phase_raw[ref_y, ref_x]
        delay_ref_raw = dztd_phase_radar[ref_y, ref_x]
        if not np.isfinite(phase_ref) or not np.isfinite(delay_ref_raw):
            logger.warning(
                "Reference point invalid for pair %s_%s (phase_raw=%s, delay_raw=%s); likely bad reference point / mapping mismatch, keep original",
                ref_date,
                sec_date,
                phase_ref,
                delay_ref_raw,
            )
            return radar_unw

        phase_aligned = phase - np.float32(phase_ref)
        delay_aligned = dztd_phase_radar - np.float32(delay_ref_raw)
        valid_corr = valid & np.isfinite(dztd_phase_radar)
        corrected = phase_aligned.copy()
        corrected[valid_corr] = phase_aligned[valid_corr] - delay_aligned[valid_corr]
        corrected[~valid] = np.nan
        corrected = corrected.astype(np.float32)

        out_arr = corrected
        if nodata is not None:
            out_arr = np.where(np.isfinite(out_arr), out_arr, np.float32(nodata))
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(out_arr.astype(np.float32), 1)
            dst.update_tags(
                gacos_version=gacos_cache_version,
                gacos_ref_date=ref_date,
                gacos_sec_date=sec_date,
                gacos_ref_x=str(ref_x),
                gacos_ref_y=str(ref_y),
            )

        diff_profile = profile.copy()
        diff_profile.update(dtype="float32", count=1, nodata=np.nan)
        with rasterio.open(diff_dir / f"gacos_diff_raw_{ref_date}_{sec_date}.tif", "w", **diff_profile) as dst:
            dst.write(dztd_phase_radar.astype(np.float32), 1)
        with rasterio.open(diff_dir / f"gacos_diff_{ref_date}_{sec_date}.tif", "w", **diff_profile) as dst:
            dst.write(delay_aligned.astype(np.float32), 1)

        if write_gacos_plots:
            ref_file = _find_gacos_file(gacos_dir, ref_date)
            sec_file = _find_gacos_file(gacos_dir, sec_date)
            if ref_file is None or sec_file is None:
                logger.warning("Missing GACOS date for plot %s_%s", ref_date, sec_date)
                return out_path
            with rasterio.open(ref_file) as ds_ref, rasterio.open(sec_file) as ds_sec:
                ztd_ref = ds_ref.read(1).astype(np.float32)
                ztd_sec = ds_sec.read(1).astype(np.float32)
                ztd_transform = ds_ref.transform
            diff_ztd = (ztd_sec - ztd_ref).astype(np.float32)
            dztd_zenith_dem = _interp_ztd_to_dem(diff_ztd, ztd_transform)
            dztd_los_dem = np.full_like(dztd_zenith_dem, np.nan, dtype=np.float32)
            safe = np.isfinite(los_scale_dem)
            dztd_los_dem[safe] = dztd_zenith_dem[safe] * los_scale_dem[safe]
            dztd_zenith_radar = _map_dem_to_radar(dztd_zenith_dem)
            dztd_los_radar = _map_dem_to_radar(dztd_los_dem)
            dztd_los_radar = np.where(valid, dztd_los_radar, np.nan).astype(np.float32)
            dztd_zenith_radar = np.where(valid, dztd_zenith_radar, np.nan).astype(np.float32)
            _write_gacos_summary_plot(
                original_phase=phase_aligned.astype(np.float32),
                corrected_phase=corrected.astype(np.float32),
                dztd_zenith_m=dztd_zenith_radar,
                dztd_los_m=dztd_los_radar,
                dztd_phase_rad=delay_aligned.astype(np.float32),
                out_png=plot_dir / f"gacos_correction_{ref_date}_{sec_date}.png",
                pair_name=f"{ref_date}_{sec_date}",
                transform=transform,
                row_looks=row_looks,
                col_looks=col_looks,
                x_shrink=plot_x_shrink,
                y_shrink=plot_y_shrink,
            )

        if pair_idx == 1 or pair_idx % 20 == 0 or pair_idx == total_to_process:
            logger.info(
                "Pair %d/%d finished in %.1fs (interp %.1fs, map %.1fs)",
                pair_idx,
                total_to_process,
                perf_counter() - pair_t0,
                t_interp1 - t_interp0,
                t_map - t_interp1,
            )

        return out_path

    if not jobs:
        logger.info("All interferograms already corrected for gacos_version=%s", gacos_cache_version)
        return corrected_paths, out_conncomp_paths, out_corr_paths

    if use_parallel:
        completed = 0
        with ThreadPoolExecutor(max_workers=gacos_workers) as ex:
            fut_to_idx = {
                ex.submit(
                    _process_one,
                    i + 1,
                    len(jobs),
                    radar_unw,
                    ref_date,
                    sec_date,
                    out_path,
                ): idx0
                for i, (idx0, radar_unw, ref_date, sec_date, out_path) in enumerate(jobs)
            }
            for fut in as_completed(fut_to_idx):
                idx0 = fut_to_idx[fut]
                corrected_paths[idx0] = fut.result()
                completed += 1
                if completed == 1 or completed % 20 == 0 or completed == len(jobs):
                    logger.info("GACOS completed %d/%d pairs", completed, len(jobs))
    else:
        for i, (idx0, radar_unw, ref_date, sec_date, out_path) in enumerate(jobs, start=1):
            corrected_paths[idx0] = _process_one(
                i,
                len(jobs),
                radar_unw,
                ref_date,
                sec_date,
                out_path,
            )

    logger.info("Applied radar-space GACOS correction to %d interferograms", len(corrected_paths))
    return corrected_paths, out_conncomp_paths, out_corr_paths


@dataclass
class OutputPaths:
    """Output files of the `DisplacementWorkflow`."""

    comp_slc_dict: dict[str, list[Path]]
    stitched_ifg_paths: list[Path]
    stitched_cor_paths: list[Path]
    stitched_temp_coh_files: list[Path]
    stitched_shp_count_files: list[Path]
    stitched_similarity_files: list[Path]
    stitched_crlb_files: list[Path]
    stitched_closure_phase_files: list[Path]
    stitched_ps_file: Path
    stitched_amp_dispersion_file: Path
    unwrapped_paths: list[Path] | None
    conncomp_paths: list[Path] | None
    timeseries_paths: list[Path] | None
    timeseries_residual_paths: list[Path] | None
    reference_point: ReferencePoint | None

    @property
    def stitched_temp_coh_file(self) -> Path:
        """Backward compatibility: return the last temporal coherence file."""
        return self.stitched_temp_coh_files[-1]

    @property
    def stitched_shp_count_file(self) -> Path:
        """Backward compatibility: return the last SHP count file."""
        return self.stitched_shp_count_files[-1]

    @property
    def stitched_similarity_file(self) -> Path:
        """Backward compatibility: return the last similarity file."""
        return self.stitched_similarity_files[-1]


@log_runtime
def run(
    cfg: DisplacementWorkflow,
    debug: bool = False,
) -> OutputPaths:
    """Run the displacement workflow on a stack of SLCs.

    Parameters
    ----------
    cfg : DisplacementWorkflow
        [`DisplacementWorkflow`][dolphin.workflows.config.DisplacementWorkflow] object
        for controlling the workflow.
    debug : bool, optional
        Enable debug logging, by default False.

    """
    if cfg.log_file is None:
        cfg.log_file = cfg.work_directory / "dolphin.log"
    # Set the logging level for all `dolphin.` modules
    setup_logging(logger_name="dolphin", debug=debug, filename=cfg.log_file)
    # TODO: need to pass the cfg filename for the logger
    logger.debug(cfg.model_dump())

    if not cfg.worker_settings.gpu_enabled:
        utils.disable_gpu()
    utils.set_num_threads(cfg.worker_settings.threads_per_worker)

    try:
        grouped_slc_files = group_by_burst(cfg.cslc_file_list)
    except ValueError as e:
        # Make sure it's not some other ValueError
        if "Could not parse burst id" not in str(e):
            raise
        # Otherwise, we have SLC files which are not OPERA burst files
        grouped_slc_files = {"phase_linking": cfg.cslc_file_list}

    if cfg.amplitude_dispersion_files:
        grouped_amp_dispersion_files = group_by_burst(cfg.amplitude_dispersion_files)
    else:
        grouped_amp_dispersion_files = defaultdict(list)
    if cfg.amplitude_mean_files:
        grouped_amp_mean_files = group_by_burst(cfg.amplitude_mean_files)
    else:
        grouped_amp_mean_files = defaultdict(list)
    if cfg.layover_shadow_mask_files:
        grouped_layover_shadow_mask_files = group_by_burst(
            cfg.layover_shadow_mask_files
        )
    else:
        grouped_layover_shadow_mask_files = defaultdict(list)

    # ######################################
    # 1. Burst-wise Wrapped phase estimation
    # ######################################
    logger.info(f"Found SLC files from {len(grouped_slc_files)} bursts")
    wrapped_phase_cfgs = [
        (
            burst,  # Include the burst for logging purposes
            _create_burst_cfg(
                cfg,
                burst,
                grouped_slc_files,
                grouped_amp_mean_files,
                grouped_amp_dispersion_files,
                grouped_layover_shadow_mask_files,
            ),
        )
        for burst in grouped_slc_files
    ]
    for _, burst_cfg in wrapped_phase_cfgs:
        burst_cfg.create_dir_tree()
        # Remove the mid-level directories which will be empty due to re-grouping
        _remove_dir_if_empty(burst_cfg.timeseries_options._directory)
        _remove_dir_if_empty(burst_cfg.unwrap_options._directory)

    ifg_file_list: list[Path] = []
    crlb_files: list[Path] = []
    closure_phase_files: list[Path] = []
    temp_coh_file_list: list[Path] = []
    ps_file_list: list[Path] = []
    amp_dispersion_file_list: list[Path] = []
    shp_count_file_list: list[Path] = []
    similarity_file_list: list[Path] = []
    # The comp_slc tracking object is a dict, since we'll need to organize
    # multiple comp slcs by burst (they'll have the same filename)
    comp_slc_dict: dict[str, list[Path]] = {}
    # Now for each burst, run the wrapped phase estimation
    # Try running several bursts in parallel...
    # Use the Dummy one if not going parallel, as debugging is much simpler
    num_workers = cfg.worker_settings.n_parallel_bursts
    num_parallel = min(num_workers, len(grouped_slc_files))
    Executor = (
        ProcessPoolExecutor if num_parallel > 1 else utils.DummyProcessPoolExecutor
    )
    workers_per_burst = num_workers // num_parallel
    ctx = mp.get_context("spawn")
    tqdm.set_lock(ctx.RLock())
    with Executor(
        max_workers=num_workers,
        mp_context=ctx,
        initializer=tqdm.set_lock,
        initargs=(tqdm.get_lock(),),
    ) as exc:
        fut_to_burst = {
            exc.submit(
                wrapped_phase.run,
                burst_cfg,
                debug=debug,
                max_workers=workers_per_burst,
                tqdm_kwargs={
                    "position": i,
                },
            ): burst
            for i, (burst, burst_cfg) in enumerate(wrapped_phase_cfgs)
        }
        for fut, burst in fut_to_burst.items():
            wrapped_phase_output = fut.result()
            (
                cur_ifg_list,
                cur_crlb_files,
                cur_closure_phase_files,
                comp_slcs,
                temp_coh_files,
                ps_file,
                amp_disp_file,
                shp_count_files,
                similarity_files,
            ) = wrapped_phase_output
            ifg_file_list.extend(cur_ifg_list)
            crlb_files.extend(cur_crlb_files)
            closure_phase_files.extend(cur_closure_phase_files)
            comp_slc_dict[burst] = comp_slcs
            temp_coh_file_list.extend(temp_coh_files)
            ps_file_list.append(ps_file)
            amp_dispersion_file_list.append(amp_disp_file)
            shp_count_file_list.extend(shp_count_files)
            similarity_file_list.extend(similarity_files)

    # ###################################
    # 2. Stitch burst-wise interferograms
    # ###################################

    # TODO: figure out how best to pick the corr size
    # Is there one best size? dependent on `half_window` or resolution?
    # For now, just pick a reasonable size
    corr_window_size = (11, 11)
    stitched_paths = stitching_bursts.run(
        ifg_file_list=ifg_file_list,
        temp_coh_file_list=temp_coh_file_list,
        ps_file_list=ps_file_list,
        crlb_file_list=crlb_files,
        amp_dispersion_list=amp_dispersion_file_list,
        shp_count_file_list=shp_count_file_list,
        similarity_file_list=similarity_file_list,
        closure_phase_file_list=closure_phase_files,
        stitched_ifg_dir=cfg.interferogram_network._directory,
        output_options=cfg.output_options,
        file_date_fmt=cfg.input_options.cslc_date_fmt,
        corr_window_size=corr_window_size,
    )

    # ###################################
    # 3. Unwrap stitched interferograms
    # ###################################
    if not cfg.unwrap_options.run_unwrap:
        logger.info("Skipping unwrap step")
        _print_summary(cfg)
        return OutputPaths(
            comp_slc_dict=comp_slc_dict,
            stitched_ifg_paths=stitched_paths.ifg_paths,
            stitched_cor_paths=stitched_paths.interferometric_corr_paths,
            stitched_temp_coh_files=stitched_paths.temp_coh_files,
            stitched_ps_file=stitched_paths.ps_file,
            stitched_amp_dispersion_file=stitched_paths.amp_dispersion_file,
            stitched_shp_count_files=stitched_paths.shp_count_files,
            stitched_similarity_files=stitched_paths.similarity_files,
            stitched_crlb_files=stitched_paths.crlb_paths,
            stitched_closure_phase_files=stitched_paths.closure_phase_files,
            unwrapped_paths=None,
            conncomp_paths=None,
            timeseries_paths=None,
            timeseries_residual_paths=None,
            reference_point=None,
        )

    row_looks, col_looks = cfg.phase_linking.half_window.to_looks()
    nlooks = row_looks * col_looks

    # TODO: Not sure if i'll ever want more than one quality file
    # Dividing per-ministack in here would probably be complicated.
    # It'll probably be better to make an entirely different workflow
    # for that.
    avg_temp_coh_file = stitched_paths.temp_coh_files[-1]
    full_similarity_file = stitched_paths.similarity_files[-1]
    unwrapped_paths, conncomp_paths = unwrapping.run(
        ifg_file_list=stitched_paths.ifg_paths,
        cor_file_list=stitched_paths.interferometric_corr_paths,
        temporal_coherence_filename=avg_temp_coh_file,
        similarity_filename=full_similarity_file,
        nlooks=nlooks,
        unwrap_options=cfg.unwrap_options,
        mask_file=cfg.mask_file,
    )

    unwrapped_paths_for_ts, conncomp_paths_for_ts, corr_paths_for_ts = _apply_gacos_correction_to_unwrapped(
        cfg,
        unwrapped_paths,
        conncomp_paths,
        stitched_paths.interferometric_corr_paths,
    )

    gacos_opts = cfg.timeseries_options.gacos_correction
    selected_dir = cfg.work_directory / "unwrapped_gacos_selected"
    existing_selected_unw = (
        sorted(selected_dir.glob("*.unw.tif"))
        if selected_dir.exists() and selected_dir.is_dir()
        else []
    )
    if gacos_opts.enabled and existing_selected_unw:
        unwrapped_paths_for_ts = existing_selected_unw
        if conncomp_paths_for_ts is not None:
            conn_map = {
                p.name.replace(".unw.conncomp.tif", ".unw.tif"): p
                for p in conncomp_paths_for_ts
            }
            conncomp_paths_for_ts = [
                conn_map[p.name] for p in existing_selected_unw if p.name in conn_map
            ]
        if corr_paths_for_ts is not None:
            corr_map = {
                p.name.replace(".cor.tif", ".unw.tif"): p for p in corr_paths_for_ts
            }
            corr_paths_for_ts = [
                corr_map[p.name] for p in existing_selected_unw if p.name in corr_map
            ]
        logger.info(
            "Detected existing selected IFGs in %s (count=%d); skip IFG selection and continue to baseline validation",
            selected_dir,
            len(unwrapped_paths_for_ts),
        )
    elif gacos_opts.enabled and gacos_opts.select_std_improved_only:
        t_select0 = perf_counter()
        unwrapped_paths_for_ts, conncomp_paths_for_ts, corr_paths_for_ts = _select_gacos_improved_ifgs(
            cfg=cfg,
            original_unwrapped_paths=unwrapped_paths,
            corrected_unwrapped_paths=unwrapped_paths_for_ts,
            conncomp_paths=conncomp_paths_for_ts,
            corr_paths=corr_paths_for_ts,
            std_improvement_threshold=float(gacos_opts.std_improvement_threshold),
        )
        logger.info(
            "Timeseries with GACOS will use selected corrected unwrapped IFGs from %s (count=%d)",
            cfg.work_directory / "unwrapped_gacos_selected",
            len(unwrapped_paths_for_ts),
        )
        logger.info("GACOS IFG selection stage elapsed: %.2fs", perf_counter() - t_select0)

    # ##############################################
    # 4. If a network was unwrapped, invert it
    # ##############################################

    ts_opts = cfg.timeseries_options
    ts_output_dir = ts_opts._directory
    ts_velocity_file = ts_opts._velocity_file
    # Skip if we didn't ask for inversion/velocity
    if ts_opts.run_inversion or ts_opts.run_velocity:
        if not unwrapped_paths_for_ts:
            logger.warning("No unwrapped interferograms available for timeseries after GACOS selection; skipping inversion")
            timeseries_paths = None
            timeseries_residual_paths = None
            reference_point = None
            _print_summary(cfg)
            return OutputPaths(
                comp_slc_dict=comp_slc_dict,
                stitched_ifg_paths=stitched_paths.ifg_paths,
                stitched_cor_paths=stitched_paths.interferometric_corr_paths,
                stitched_temp_coh_files=stitched_paths.temp_coh_files,
                stitched_crlb_files=stitched_paths.crlb_paths,
                stitched_closure_phase_files=stitched_paths.closure_phase_files,
                stitched_ps_file=stitched_paths.ps_file,
                stitched_amp_dispersion_file=stitched_paths.amp_dispersion_file,
                stitched_shp_count_files=stitched_paths.shp_count_files,
                stitched_similarity_files=stitched_paths.similarity_files,
                unwrapped_paths=unwrapped_paths,
                conncomp_paths=conncomp_paths,
                timeseries_paths=None,
                timeseries_residual_paths=None,
                reference_point=None,
            )

        baseline_dir = cfg.work_directory / "baselines"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        baseline_csv_file = baseline_dir / "ifg_temporal_baselines.csv"
        baseline_plot_file = baseline_dir / "spatiotemporal_baseline.png"
        _write_temporal_baseline_table(
            ifg_paths=unwrapped_paths_for_ts,
            output_file=baseline_csv_file,
            date_fmt=cfg.input_options.cslc_date_fmt,
        )
        t_baseline0 = perf_counter()
        _plot_spatiotemporal_baseline(
            ifg_paths=unwrapped_paths_for_ts,
            output_png=baseline_plot_file,
            date_fmt=cfg.input_options.cslc_date_fmt,
        )
        logger.info(
            "Baseline plotting elapsed: %.2fs (%s), baseline table=%s",
            perf_counter() - t_baseline0,
            baseline_plot_file,
            baseline_csv_file,
        )

        t_conn0 = perf_counter()
        is_connected, components = _check_temporal_connectivity(
            unwrapped_paths_for_ts,
            date_fmt=cfg.input_options.cslc_date_fmt,
        )
        logger.info("Temporal connectivity check elapsed: %.2fs", perf_counter() - t_conn0)

        run_ts = True
        if not is_connected:
            disconnect_report = baseline_dir / "disconnected_components.txt"
            _write_connectivity_report(
                ifg_paths=unwrapped_paths_for_ts,
                components=components,
                output_file=disconnect_report,
                date_fmt=cfg.input_options.cslc_date_fmt,
            )
            logger.warning(
                "Temporal network disconnected before timeseries: components=%s ; details=%s",
                components,
                disconnect_report,
            )
            if gacos_opts.enabled and gacos_opts.manual_confirm_on_disconnect:
                conn_map = (
                    {p.name.replace(".unw.conncomp.tif", ".unw.tif"): p for p in conncomp_paths_for_ts}
                    if conncomp_paths_for_ts is not None
                    else {}
                )
                corr_map = (
                    {p.name.replace(".cor.tif", ".unw.tif"): p for p in corr_paths_for_ts}
                    if corr_paths_for_ts is not None
                    else {}
                )
                selected_dir = cfg.work_directory / "unwrapped_gacos_selected"
                while not is_connected:
                    comp_summary = " | ".join("-".join(c) for c in components)
                    proceed = _prompt_yes_no(
                        f"Temporal baseline graph is disconnected ({comp_summary}). After manual edits in unwrapped_gacos_selected, type yes to re-check",
                        default=False,
                    )
                    if not proceed:
                        logger.warning("User declined to proceed with disconnected network; skipping timeseries")
                        timeseries_paths = None
                        timeseries_residual_paths = None
                        reference_point = None
                        run_ts = False
                        break

                    reloaded = sorted(selected_dir.glob("*.unw.tif"))
                    if reloaded:
                        unwrapped_paths_for_ts = reloaded
                        conncomp_paths_for_ts = [conn_map[p.name] for p in reloaded if p.name in conn_map] if conncomp_paths_for_ts is not None else None
                        corr_paths_for_ts = [corr_map[p.name] for p in reloaded if p.name in corr_map] if corr_paths_for_ts is not None else None

                    t_recheck_plot0 = perf_counter()
                    _plot_spatiotemporal_baseline(
                        ifg_paths=unwrapped_paths_for_ts,
                        output_png=baseline_plot_file,
                        date_fmt=cfg.input_options.cslc_date_fmt,
                    )
                    logger.info("Baseline re-plot elapsed: %.2fs", perf_counter() - t_recheck_plot0)
                    t_recheck_conn0 = perf_counter()
                    is_connected, components = _check_temporal_connectivity(
                        unwrapped_paths_for_ts,
                        date_fmt=cfg.input_options.cslc_date_fmt,
                    )
                    logger.info("Connectivity re-check elapsed: %.2fs", perf_counter() - t_recheck_conn0)
                    if not is_connected:
                        _write_connectivity_report(
                            ifg_paths=unwrapped_paths_for_ts,
                            components=components,
                            output_file=disconnect_report,
                            date_fmt=cfg.input_options.cslc_date_fmt,
                        )
            else:
                logger.warning(
                    "Disconnected temporal network and manual re-check disabled (or GACOS disabled); skipping timeseries"
                )
                timeseries_paths = None
                timeseries_residual_paths = None
                reference_point = None
                run_ts = False

        if (
            run_ts
            and (ts_opts.run_inversion or ts_opts.run_velocity)
            and gacos_opts.enabled
            and gacos_opts.manual_confirm_timeseries
            and unwrapped_paths_for_ts
        ):
            ok = _prompt_yes_no(
                f"Proceed to timeseries with {len(unwrapped_paths_for_ts)} GACOS-selected IFGs?",
                default=False,
            )
            if not ok:
                logger.warning("User declined entering timeseries processing")
                timeseries_paths = None
                timeseries_residual_paths = None
                reference_point = None
                _print_summary(cfg)
                return OutputPaths(
                    comp_slc_dict=comp_slc_dict,
                    stitched_ifg_paths=stitched_paths.ifg_paths,
                    stitched_cor_paths=stitched_paths.interferometric_corr_paths,
                    stitched_temp_coh_files=stitched_paths.temp_coh_files,
                    stitched_crlb_files=stitched_paths.crlb_paths,
                    stitched_closure_phase_files=stitched_paths.closure_phase_files,
                    stitched_ps_file=stitched_paths.ps_file,
                    stitched_amp_dispersion_file=stitched_paths.amp_dispersion_file,
                    stitched_shp_count_files=stitched_paths.shp_count_files,
                    stitched_similarity_files=stitched_paths.similarity_files,
                    unwrapped_paths=unwrapped_paths,
                    conncomp_paths=conncomp_paths,
                    timeseries_paths=None,
                    timeseries_residual_paths=None,
                    reference_point=None,
                )

        # the output of run_timeseries is not currently used so pre-commit removes it
        # let's add back if we need it
        if run_ts:
            timeseries_paths, timeseries_residual_paths, reference_point = timeseries.run(
                unwrapped_paths=unwrapped_paths_for_ts,
                conncomp_paths=conncomp_paths_for_ts,
                corr_paths=corr_paths_for_ts,
                # TODO: Right now we don't have the option to pick a different candidate
                # or quality file. Figure out if this is worth exposing
                reference_point=cfg.timeseries_options.reference_point,
                quality_file=avg_temp_coh_file,
                reference_candidate_threshold=0.95,
                output_dir=ts_output_dir,
                method=timeseries.InversionMethod(ts_opts.method),
                run_velocity=ts_opts.run_velocity and not ts_opts.velocity_date_range_only,
                velocity_file=ts_velocity_file,
                mask_path=cfg.mask_file if ts_opts.apply_mask_to_timeseries else None,
                correlation_threshold=ts_opts.correlation_threshold,
                num_threads=ts_opts.num_parallel_blocks,
                # TODO: do i care to configure block shape, or num threads from somewhere?
                # num_threads=cfg.worker_settings....?
                wavelength=cfg.input_options.wavelength,
                add_overviews=cfg.output_options.add_overviews,
                extra_reference_date=cfg.output_options.extra_reference_date,
            )
        else:
            timeseries_paths = None
            timeseries_residual_paths = None
            reference_point = None

        has_velocity_date_range = (
            ts_opts.velocity_start_date is not None
            and ts_opts.velocity_end_date is not None
            and timeseries_paths is not None
        )
        if ts_opts.run_velocity and has_velocity_date_range:
            date_fmt = "%Y%m%d"
            start_date = datetime.strptime(ts_opts.velocity_start_date, date_fmt)
            end_date = datetime.strptime(ts_opts.velocity_end_date, date_fmt)

            selected_pairs = [
                (p, get_dates(p, fmt=date_fmt)[1])
                for p in sorted(timeseries_paths)
                if start_date <= get_dates(p, fmt=date_fmt)[1] <= end_date
            ]
            if len(selected_pairs) < 2:
                msg = (
                    "Need at least two timeseries epochs inside requested velocity "
                    f"date range [{ts_opts.velocity_start_date}, {ts_opts.velocity_end_date}], "
                    f"found {len(selected_pairs)}."
                )
                raise ValueError(msg)

            range_output = ts_opts.velocity_date_range_file
            if range_output is None:
                range_output = (
                    ts_output_dir
                    / f"velocity_{ts_opts.velocity_start_date}_{ts_opts.velocity_end_date}.tif"
                )

            range_unw_files, range_dates = zip(*selected_pairs, strict=True)
            logger.info(
                "Estimating date-range velocity for %s to %s",
                ts_opts.velocity_start_date,
                ts_opts.velocity_end_date,
            )
            timeseries.create_velocity(
                unw_file_list=range_unw_files,
                output_file=range_output,
                reference=reference_point,
                date_list=range_dates,
                cor_file_list=None,
                cor_threshold=ts_opts.correlation_threshold,
                block_shape=ts_opts.block_shape,
                num_threads=ts_opts.num_parallel_blocks,
                add_overviews=cfg.output_options.add_overviews,
            )

    else:
        timeseries_paths = None
        timeseries_residual_paths = None
        reference_point = None

    if cfg.geocode_options.run_geocode:
        geometry_dir = cfg.geocode_options.geometry_dir
        if geometry_dir is None:
            logger.warning("Skipping geocode: geocode_options.geometry_dir is not set")
        else:
            geo_dir = (
                cfg.work_directory / "geo_timeseries_gacos"
                if cfg.timeseries_options.gacos_correction.enabled
                else cfg.work_directory / "geo"
            )
            geo_dir.mkdir(parents=True, exist_ok=True)

            geo_mask_path: Path | None = None
            if cfg.geocode_options.apply_temporal_coherence_mask:
                geo_mask_path = _build_geocoded_temporal_coherence_mask(
                    temporal_coherence_file=avg_temp_coh_file,
                    geo_dir=geo_dir,
                    geometry_dir=Path(geometry_dir),
                    threshold=cfg.geocode_options.temporal_coherence_threshold,
                )

            geocode_inputs: list[Path] = []
            if not cfg.geocode_options.velocity_only and timeseries_paths is not None:
                geocode_inputs.extend(sorted(timeseries_paths))
            if ts_opts.run_velocity:
                vel_path = Path(ts_velocity_file)
                if vel_path.exists():
                    geocode_inputs.append(vel_path)

            if not geocode_inputs:
                logger.info("No outputs selected for geocoding")
            else:
                logger.info(
                    "Geocoding %d output rasters to %s using canonical geocode workflow",
                    len(geocode_inputs),
                    geo_dir,
                )
                out_files = run_geocode(
                    input_files=sorted(set(Path(p) for p in geocode_inputs), key=str),
                    output=geo_dir,
                    geometry_dir=Path(geometry_dir),
                    mask=geo_mask_path,
                    resampling_method="near",
                    max_workers=cfg.geocode_options.max_workers,
                )
                for output_path in out_files:
                    _clean_geocoded_sentinel_values(Path(output_path))

    # Print the maximum memory usage for each worker
    _print_summary(cfg)
    return OutputPaths(
        comp_slc_dict=comp_slc_dict,
        stitched_ifg_paths=stitched_paths.ifg_paths,
        stitched_cor_paths=stitched_paths.interferometric_corr_paths,
        stitched_temp_coh_files=stitched_paths.temp_coh_files,
        stitched_crlb_files=stitched_paths.crlb_paths,
        stitched_closure_phase_files=stitched_paths.closure_phase_files,
        stitched_ps_file=stitched_paths.ps_file,
        stitched_amp_dispersion_file=stitched_paths.amp_dispersion_file,
        stitched_shp_count_files=stitched_paths.shp_count_files,
        stitched_similarity_files=stitched_paths.similarity_files,
        unwrapped_paths=unwrapped_paths,
        # TODO: Let's keep the unwrapped_paths since all the outputs are
        # corresponding to those and if we have a network unwrapping, the
        # inversion would create different single-reference network and we need
        # to update other products like conncomp
        # unwrapped_paths=inverted_phase_paths,
        conncomp_paths=conncomp_paths,
        timeseries_paths=timeseries_paths,
        timeseries_residual_paths=timeseries_residual_paths,
        reference_point=reference_point,
    )


def _print_summary(cfg):
    """Print the maximum memory usage and version info."""
    max_mem = utils.get_max_memory_usage(units="GB")
    logger.info(f"Maximum memory usage: {max_mem:.2f} GB")
    logger.info(f"Config file dolphin version: {cfg._dolphin_version}")
    logger.info(f"Current running dolphin version: {__version__}")
