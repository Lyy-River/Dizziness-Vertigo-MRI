from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import MODS as MODALITIES, cli, inventory, require, separate, sha256 as sha256_file

MRI_TYPES = {"T1w": "T1", "T2w": "T2", "FLAIR": "FLAIR"}
PIPELINE_ID = "joint-t1w-t2w-flair-public-1"


def nii_stem(path: Path) -> str:
    if path.name.lower().endswith(".nii.gz"):
        return path.name[:-7]
    if path.name.lower().endswith(".nii"):
        return path.name[:-4]
    raise ValueError(f"Unsupported NIfTI filename: {path.name}")


def decompress_to_nii(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.name.lower().endswith(".nii.gz"):
        with gzip.open(source, "rb") as src, dest.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
    elif source.name.lower().endswith(".nii"):
        shutil.copyfile(source, dest)
    else:
        raise RuntimeError(f"Not a NIfTI: {source}")


def partial_path(target: Path) -> Path:
    stem = nii_stem(target)
    suffix = ".nii.gz" if target.name.lower().endswith(".nii.gz") else ".nii"
    return target.with_name(f"{stem}.partial{suffix}")


def copy_nifti_output(source_nii: Path, destination: Path) -> None:
    dest_name = destination.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if dest_name.lower().endswith(".nii.gz"):
        with source_nii.open("rb") as src, destination.open("wb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0
            ) as gz:
                shutil.copyfileobj(src, gz, length=1024 * 1024)
    elif dest_name.lower().endswith(".nii"):
        shutil.copyfile(source_nii, destination)
    else:
        raise RuntimeError(f"Invalid output filename: {destination}")


def geometry_check(source: Path, result: Path) -> dict:
    import nibabel as nib
    import numpy as np

    a = nib.load(str(source))
    b = nib.load(str(result))
    matching = {
        "shape_match": a.shape == b.shape,
        "affine_match": bool(np.allclose(a.affine, b.affine, atol=1e-4, rtol=0)),
        "zooms_match": bool(np.allclose(
            a.header.get_zooms()[:len(a.shape)],
            b.header.get_zooms()[:len(b.shape)],
            atol=1e-6, rtol=0,
        )),
        "source_dtype": str(a.get_data_dtype()),
        "refaced_dtype": str(b.get_data_dtype()),
    }
    matching["geometry_pass"] = all(
        matching[key] for key in ("shape_match", "affine_match", "zooms_match")
    )
    return matching


def parse_version(text: str) -> str:
    match = re.search(r"Running mri_reface,\s*version\s+([0-9.]+)", text, re.I)
    return match.group(1) if match else ""


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def receipt_path(audit: Path, pid: str) -> Path:
    return audit / "receipts" / f"{pid}.json"


def assert_runner_paths(paths: list[Path]) -> None:
    for path in paths:
        if not re.fullmatch(r"[a-zA-Z0-9_./+-]+", str(path)):
            raise RuntimeError(
                "Use plain Linux paths without spaces or shell metacharacters."
            )


def make_runner_command(
    runner: Path, input_niis: dict[str, Path], output_dir: Path,
    threads_per_subject: int = 1,
) -> list[str]:
    ordered_inputs = [input_niis[modality] for modality in MODALITIES]
    assert_runner_paths([runner, *ordered_inputs, output_dir])
    return [
        "bash", str(runner), ",".join(map(str, ordered_inputs)), str(output_dir),
        "-imType", ",".join(MRI_TYPES[modality] for modality in MODALITIES),
        "-saveQCRenders", "1", "-threads", str(threads_per_subject),
    ]


def process_subject(
    pid: str,
    images: dict[str, Path],
    source_root: Path,
    output_root: Path,
    audit_root: Path,
    runner: Path,
    expected_version: str,
    job_env: dict[str, str],
    keep_work: bool,
    threads_per_subject: int = 1,
) -> tuple[dict, float, str, Path]:
    work = audit_root / "work" / pid
    work.mkdir(parents=True, exist_ok=False)
    inputs = work / "input"
    outputs = work / "mri_reface_output"
    cache = audit_root / "mcr_cache" / f"worker-{threading.get_ident()}"
    inputs.mkdir(parents=True)
    outputs.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)
    subject_env = job_env.copy()
    subject_env["MCR_CACHE_ROOT"] = str(cache)
    log_path = audit_root / "logs" / f"{pid}.log"
    input_niis = {}
    elapsed = 0.0
    version = ""

    try:
        for modality in MODALITIES:
            source = images[modality]
            in_nii = inputs / (nii_stem(source) + ".nii")
            decompress_to_nii(source, in_nii)
            input_niis[modality] = in_nii

        command = make_runner_command(runner, input_niis, outputs, threads_per_subject)
        started = time.monotonic()
        with log_path.open("w", encoding="utf-8", errors="replace") as log_stream:
            proc = subprocess.run(
                command, stdout=log_stream, stderr=subprocess.STDOUT,
                env=subject_env, cwd=work, check=False,
            )
        elapsed = time.monotonic() - started
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        version = parse_version(log_text)
        if proc.returncode != 0:
            raise RuntimeError(f"MRI ReFace returned exit code {proc.returncode}")
        if expected_version and version != expected_version:
            raise RuntimeError(
                f"MRI ReFace version {version!r} does not match {expected_version!r}"
            )

        expected_outputs = {
            modality: outputs / f"{nii_stem(images[modality])}_deFaced.nii"
            for modality in MODALITIES
        }
        unexpected = set(outputs.glob("*_deFaced.nii")) - set(expected_outputs.values())
        if unexpected:
            raise RuntimeError("Unexpected defaced output files.")

        staged: dict[str, dict] = {}
        for modality in MODALITIES:
            source = images[modality]
            rel = source.relative_to(source_root)
            result = expected_outputs[modality]
            stem = nii_stem(source)
            before = outputs / f"{stem}.png"
            after = outputs / f"{stem}_deFaced.png"
            for mandatory in (result, before, after):
                if not mandatory.is_file() or mandatory.stat().st_size == 0:
                    raise RuntimeError(f"Missing or empty {modality} output/QC: {mandatory}")
            geometry = geometry_check(source, result)
            if not geometry["geometry_pass"]:
                raise RuntimeError(f"{modality} output geometry does not match source")
            staged[modality] = {
                "source_relpath": rel.as_posix(), "output_relpath": rel.as_posix(),
                "source_sha256": sha256_file(source), **geometry,
            }

        for modality in MODALITIES:
            source = images[modality]
            stem = nii_stem(source)
            qcd = audit_root / "qc_renders" / pid / modality
            qcd.mkdir(parents=True, exist_ok=True)
            before_dst = qcd / f"{pid}_{modality}_BEFORE.png"
            after_dst = qcd / f"{pid}_{modality}_AFTER.png"
            shutil.copyfile(outputs / f"{stem}.png", before_dst)
            shutil.copyfile(outputs / f"{stem}_deFaced.png", after_dst)
            staged[modality].update({
                "before_render": before_dst.relative_to(audit_root).as_posix(),
                "after_render": after_dst.relative_to(audit_root).as_posix(),
                "before_render_sha256": sha256_file(before_dst),
                "after_render_sha256": sha256_file(after_dst),
            })
        reg_dir = audit_root / "registrations" / pid
        for reg_file in outputs.glob("*.txt"):
            reg_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(reg_file, reg_dir / reg_file.name)

        for modality in MODALITIES:
            source = images[modality]
            target = output_root / source.relative_to(source_root)
            temporary = partial_path(target)
            copy_nifti_output(expected_outputs[modality], temporary)
            if not geometry_check(source, temporary)["geometry_pass"]:
                raise RuntimeError(f"{modality} staged public output failed geometry")

        for modality in MODALITIES:
            source = images[modality]
            target = output_root / source.relative_to(source_root)
            partial_path(target).replace(target)
            staged[modality]["output_sha256"] = sha256_file(target)

        receipt = {
            "pipeline_id": PIPELINE_ID,
            "participant_id": pid,
            "registration_anchor": "T1w",
            "modalities": list(MODALITIES),
            "mri_reface_version": version,
            "elapsed_seconds": round(elapsed, 2),
            "log": log_path.relative_to(audit_root).as_posix(),
            "images": staged,
        }
        write_json_atomic(receipt_path(audit_root, pid), receipt)
        if not keep_work:
            shutil.rmtree(work)
        return receipt, elapsed, version, log_path

    except Exception:
        receipt_path(audit_root, pid).unlink(missing_ok=True)
        for modality in MODALITIES:
            target = output_root / images[modality].relative_to(source_root)
            target.unlink(missing_ok=True)
            partial_path(target).unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    for key in ("source-bids-root", "output-bids-root", "audit-dir", "runner"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--expected-subjects", type=int, default=477)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads-per-subject", type=int, default=1)
    args = parser.parse_args()
    require(sys.platform.startswith("linux"), "The external ReFace launcher requires Linux.")
    require(args.workers > 0 and args.threads_per_subject > 0, "Invalid concurrency.")
    try:
        import nibabel
        import numpy
    except ImportError:
        raise SystemExit("Install the imaging dependencies first.") from None
    src = args.source_bids_root.resolve()
    dst = separate(args.output_bids_root, src)
    audit = separate(args.audit_dir, src, dst)
    runner = args.runner.resolve()
    assert_runner_paths([runner, src, dst, audit])
    require(runner.is_file() and os.access(runner.parent / "mri_reface", os.X_OK),
            "Check the MRI ReFace launcher and binary.")
    runtime = os.environ.get("MCRROOT")
    require(runtime and (Path(runtime) / "runtime/glnxa64").is_dir(), "Check MCRROOT.")
    for command in ("bash", "ANTS", "antsApplyTransforms", "reg_aladin"):
        require(shutil.which(command), f"Missing dependency: {command}")
    data, files = inventory(src)
    subjects = list(data[Path("participants.tsv")][1])
    require(len(subjects) == args.expected_subjects, "Unexpected subject count.")
    audit.mkdir(parents=True)
    (audit / "logs").mkdir()
    dst.mkdir(parents=True)
    images = {pid: {} for pid in subjects}
    for rel in files:
        if rel.name.endswith((".nii.gz", ".nii")):
            images[rel.parts[0]][nii_stem(rel).split("_")[-1]] = src / rel
        else:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / rel, dst / rel)
    env = os.environ.copy()
    for key in ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(args.threads_per_subject)

    def run_one(pid):
        try:
            process_subject(pid, images[pid], src, dst, audit, runner, "0.3.5",
                            env, False, args.threads_per_subject)
        except Exception as exc:
            raise SystemExit(f"Refacing failed ({type(exc).__name__}).") from None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(run_one, subjects), 1):
            print(f"Completed {i}/{len(subjects)}")
    inventory(dst)


if __name__ == "__main__":
    cli(main)
