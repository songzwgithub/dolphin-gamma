"""Multilooked GAMMA phase simulation with height sensitivity."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)

    return h.hexdigest()


def read_par(path):
    values = {}

    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            values[k.strip()] = v.strip()

    return values


def dimensions(path):
    p = read_par(path)

    return (
        int(p["range_samples"].split()[0]),
        int(p["azimuth_lines"].split()[0]),
    )


def phase_cycles(log):
    m = re.search(
        r"multiples of 2PI:\s*([-+]?\d+)",
        Path(log).read_text(errors="replace"),
        re.I,
    )

    if not m:
        raise RuntimeError(f"Missing phase constant: {log}")

    return int(m.group(1))


def atomic_copy(src, dst):
    partial = dst.with_name(dst.name + ".partial")

    shutil.copyfile(src, partial)

    if partial.stat().st_size != src.stat().st_size:
        raise RuntimeError(f"Incomplete copy: {dst}")

    os.replace(partial, dst)


def run_gamma(cmd, cwd, env, log):

    with log.open("w") as f:

        f.write("[CMD] " + " ".join(map(str, cmd)) + "\n")
        f.flush()

        subprocess.run(
            list(map(str, cmd)),
            cwd=cwd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )

    content = log.read_text(errors="replace")

    if re.search(
        r"^\s*ERROR\s*:|Segmentation fault",
        content,
        re.I | re.M,
    ):
        raise RuntimeError(f"GAMMA failed: {log}")


def generate(
    reference_par,
    reference_date,
    dem_file,
    slc_dir,
    dates,
    output_dir,
    scratch_dir,
    looks=(10, 2),
    origin=(0.0, 1.0),
    dh=10.0,
    workers=3,
    threads=8,
):

    reference_par = Path(reference_par).resolve()
    dem_file = Path(dem_file).resolve()
    slc_dir = Path(slc_dir).resolve()
    output_dir = Path(output_dir).resolve()
    scratch_dir = Path(scratch_dir).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    rx, ry = looks

    assert rx > 0 and ry > 0
    assert dh != 0
    assert workers > 0 and threads > 0

    w, h = dimensions(reference_par)

    wm, hm = w // rx, h // ry

    expected = wm * hm * 4

    if dem_file.stat().st_size != expected:
        raise ValueError(
            f"DEM size mismatch: {dem_file}, "
            f"expected {expected}"
        )

    dates = sorted(dates)

    assert dates
    assert len(dates) == len(set(dates))

    for date in dates:

        assert re.fullmatch(r"\d{8}", date)

        par = slc_dir / f"{date}.rslc.par"

        if dimensions(par) != (w, h):
            raise RuntimeError(
                f"RSLC dimensions mismatch: {date}"
            )

    tools = {
        name: shutil.which(name)
        for name in ["create_offset", "phase_sim_orb"]
    }

    if not all(tools.values()):
        raise RuntimeError("GAMMA executable not found")

    env = os.environ.copy()

    env.update({
        "OMP_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })

    shared = {
        "schema": 1,
        "method": "multilook_height_corrected",
        "reference_date": reference_date,
        "reference_sha256": sha256(reference_par),
        "dem_sha256": sha256(dem_file),
        "full_shape": [h, w],
        "low_shape": [hm, wm],
        "looks_xy": [rx, ry],
        "origin_xy": list(origin),
        "height_step_m": dh,
        "dtype": ">f4",
        "phase_sign": 1,
        "int_mode": 1,
        "ph_mode": 1,
    }

    publish_lock = threading.Lock()
    start_all = time.monotonic()

    print("=" * 90)
    print("GAMMA MULTILOOK HEIGHT-CORRECTED PHASE")
    print("=" * 90)
    print(json.dumps(shared, indent=2))
    print("DATES:", len(dates))
    print("WORKERS:", workers)
    print("THREADS:", threads)

    with tempfile.TemporaryDirectory(
        prefix="gamma_height_",
        dir=scratch_dir,
    ) as temp:

        work = Path(temp)

        ref = work / "reference.rslc.par"
        dem = work / "dem.hgt"
        dem_pert = work / "dem_perturbed.hgt"

        shutil.copyfile(reference_par, ref)
        shutil.copyfile(dem_file, dem)

        heights = np.fromfile(
            dem, dtype=">f4"
        ).astype(np.float32)

        if not np.all(np.isfinite(heights)):
            raise RuntimeError("DEM contains nonfinite values")

        (heights + dh).astype(">f4").tofile(dem_pert)

        del heights

        def process(date):

            start = time.monotonic()

            prefix = f"{reference_date}_{date}"

            src_par = slc_dir / f"{date}.rslc.par"

            metadata = {
                **shared,
                "date": date,
                "secondary_sha256": sha256(src_par),
            }

            final_phase = output_dir / f"{prefix}.phase"
            final_kh = output_dir / f"{prefix}.kh"
            final_meta = output_dir / f"{prefix}.json"

            if final_meta.is_file():

                old = json.loads(final_meta.read_text())

                same = all(
                    old.get(k) == v
                    for k, v in metadata.items()
                )

                if (
                    same
                    and final_phase.is_file()
                    and final_kh.is_file()
                    and final_phase.stat().st_size == expected
                    and final_kh.stat().st_size == expected
                ):
                    print("[SKIP]", date, flush=True)
                    return

                raise RuntimeError(
                    f"Incompatible cache: {date}"
                )

            local = work / date
            local.mkdir()

            par = local / f"{date}.rslc.par"
            off = local / f"{prefix}.off"

            p0 = local / f"{prefix}.phase"
            p1 = local / f"{prefix}.perturbed"
            kh = local / f"{prefix}.kh"

            log0 = output_dir / f"{prefix}.phase.log"
            log1 = output_dir / f"{prefix}.perturbed.log"

            shutil.copyfile(src_par, par)

            run_gamma(
                [
                    tools["create_offset"],
                    ref, par, off,
                    1, rx, ry, 0,
                ],
                local, env,
                output_dir / f"{prefix}.offset.log",
            )

            for dem_path, phase_path, log in [
                (dem, p0, log0),
                (dem_pert, p1, log1),
            ]:

                run_gamma(
                    [
                        tools["phase_sim_orb"],
                        ref, par, off,
                        dem_path, phase_path,
                        ref, "-", "-", 1, 1,
                    ],
                    local, env, log,
                )

                if phase_path.stat().st_size != expected:
                    raise RuntimeError(
                        f"Phase size mismatch: {phase_path}"
                    )

            c0 = phase_cycles(log0)
            c1 = phase_cycles(log1)

            # Restore integer-cycle constants before differentiation.
            dc = 2 * np.pi * (c1 - c0)

            a = np.memmap(
                p0, mode="r", dtype=">f4",
                shape=(hm, wm),
            )

            b = np.memmap(
                p1, mode="r", dtype=">f4",
                shape=(hm, wm),
            )

            out = np.memmap(
                kh, mode="w+", dtype=">f4",
                shape=(hm, wm),
            )

            # Block streaming: bounded RAM usage.
            for y in range(0, hm, 256):

                sl = slice(y, min(y+256, hm))

                k = (
                    b[sl].astype(np.float64)
                    - a[sl].astype(np.float64)
                    + dc
                ) / dh

                if not np.all(np.isfinite(k)):
                    raise RuntimeError(
                        f"Invalid sensitivity: {date}"
                    )

                out[sl] = k

            out.flush()

            sample = np.array(
                out[::16, ::16],
                dtype=np.float64,
            )

            q = np.percentile(sample, [5, 50, 95])

            del a, b, out

            metadata.update({
                "phase_cycles": c0,
                "perturbed_phase_cycles": c1,
                "kh_p05": float(q[0]),
                "kh_p50": float(q[1]),
                "kh_p95": float(q[2]),
            })

            # Serialize writes to the external disk.
            with publish_lock:

                atomic_copy(p0, final_phase)
                atomic_copy(kh, final_kh)

                partial_meta = final_meta.with_suffix(
                    ".json.partial"
                )

                partial_meta.write_text(
                    json.dumps(metadata, indent=2)
                )

                os.replace(partial_meta, final_meta)

            shutil.rmtree(local)

            print(
                f"[PASS] {date} "
                f"Kh={q[1]:+.6f} rad/m "
                f"elapsed={time.monotonic()-start:.1f}s",
                flush=True,
            )

        with ThreadPoolExecutor(
            max_workers=workers
        ) as executor:

            jobs = [
                executor.submit(process, d)
                for d in dates
            ]

            for future in as_completed(jobs):
                future.result()

    print("=" * 90)
    print("COMPLETED:", len(dates))
    print(
        "ELAPSED MIN:",
        round((time.monotonic()-start_all)/60, 2)
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--reference-par", required=True)
    ap.add_argument("--reference-date", required=True)
    ap.add_argument("--dem", required=True)
    ap.add_argument("--slc-dir", required=True)
    ap.add_argument("--dates", type=Path, required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--scratch-dir", required=True)

    ap.add_argument(
        "--looks", nargs=2, type=int,
        default=(10, 2),
    )

    ap.add_argument(
        "--origin", nargs=2, type=float,
        default=(0.0, 1.0),
    )

    ap.add_argument("--dh", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)

    a = ap.parse_args()

    generate(
        reference_par=a.reference_par,
        reference_date=a.reference_date,
        dem_file=a.dem,
        slc_dir=a.slc_dir,
        dates=a.dates.read_text().split(),
        output_dir=a.output_dir,
        scratch_dir=a.scratch_dir,
        looks=tuple(a.looks),
        origin=tuple(a.origin),
        dh=a.dh,
        workers=a.workers,
        threads=a.threads,
    )


if __name__ == "__main__":
    main()
