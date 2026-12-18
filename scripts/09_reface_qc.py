from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

from common import MODS as MODALITIES, cli, inventory, no_links, require, separate, sha256 as hash_file

try:
    import numpy as np
    from scipy.ndimage import binary_dilation
    import nibabel as nib
except ImportError:
    nib = None


IMAGE_FIELDS = [
    "participant_id", "modality", "source_relpath", "refaced_relpath", "status",
    "error", "shape_match", "affine_match", "zooms_match", "qform_match",
    "sform_match", "geometry_pass", "source_dtype", "refaced_dtype",
    "total_voxels", "changed_voxels", "changed_pct", "mean_abs_difference",
    "max_abs_difference", "nonfinite_mismatch_voxels", "brain_mask_status",
    "brain_mask_path", "brain_mask_voxels", "brain_changed_voxels",
    "brain_changed_pct", "brain_mae", "brain_dilated_changed_voxels",
    "brain_dilated_changed_pct", "render",
    "source_sha256", "refaced_sha256",
]
SUBJECT_FIELDS = [
    "participant_id", "status", "modalities_checked", "modalities_with_brain_masks",
    "total_changed_voxels", "elapsed_seconds", "error",
]
REVIEW_FIELDS = [
    "participant_id", "modality", "source_relpath", "refaced_relpath", "render",
    "automated_status", "review_face_replacement", "review_brain_preservation",
    "review_overall", "reviewer", "review_date", "review_notes",
]


def nii_stem(p: Path) -> str:
    return p.name[:-7] if p.name.endswith(".nii.gz") else p.name[:-4]


def write_csv_atomic(path: Path, fields: list[str], rows: list[dict]) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def matrices_equal(a: np.ndarray, b: np.ndarray, atol: float = 1e-4) -> bool:
    return bool(np.allclose(a, b, atol=atol, rtol=0, equal_nan=False))


def geometry_stats(a: nib.spatialimages.SpatialImage, b: nib.spatialimages.SpatialImage) -> dict:
    shape_match = a.shape == b.shape
    affine_match = matrices_equal(a.affine, b.affine)
    zooms_match = len(a.shape) == len(b.shape) and bool(np.allclose(
        a.header.get_zooms()[:3], b.header.get_zooms()[:3], atol=1e-6, rtol=0
    ))
    aq, aqcode = a.get_qform(coded=True)
    bq, bqcode = b.get_qform(coded=True)
    az, azcode = a.get_sform(coded=True)
    bz, bzcode = b.get_sform(coded=True)
    qform_match = aqcode == bqcode and (aq is None and bq is None or
                    aq is not None and bq is not None and matrices_equal(aq, bq))
    sform_match = azcode == bzcode and (az is None and bz is None or
                    az is not None and bz is not None and matrices_equal(az, bz))
    return {
        "shape_match": bool(shape_match), "affine_match": bool(affine_match),
        "zooms_match": bool(zooms_match), "qform_match": bool(qform_match),
        "sform_match": bool(sform_match),
        "geometry_pass": bool(shape_match and affine_match and zooms_match and qform_match and sform_match),
        "source_dtype": str(a.get_data_dtype()), "refaced_dtype": str(b.get_data_dtype()),
    }


def mask_candidates(mask_root: Path, rel: Path, modality: str) -> list[Path]:
    stem = nii_stem(rel)
    name_prefix = stem.rsplit("_" + modality, 1)[0]
    folder = mask_root / rel.parent
    candidates = [
        folder / f"{stem}_brainmask.nii.gz",
        folder / f"{stem}_brainmask.nii",
        folder / f"{stem}_mask.nii.gz",
        folder / f"{stem}_mask.nii",
        folder / f"{name_prefix}_desc-brain_mask.nii.gz",
        folder / f"{name_prefix}_desc-brain_mask.nii",
    ]
    return list(dict.fromkeys(candidates))


def find_mask(mask_root: Path | None, rel: Path, modality: str,
              source_img: nib.spatialimages.SpatialImage) -> tuple[np.ndarray | None, str, str]:
    if mask_root is None:
        return None, "NOT_ASSESSED_NO_MASK_ROOT", ""
    found = [p for p in mask_candidates(mask_root, rel, modality) if p.is_file()]
    if not found:
        return None, "NOT_ASSESSED_MASK_MISSING", ""
    chosen = found[0]
    try:
        img = nib.load(str(chosen))
        if img.shape != source_img.shape or not matrices_equal(img.affine, source_img.affine):
            return None, "INVALID_MASK_GRID", str(chosen)
        data = np.asanyarray(img.dataobj)
        if not np.all(np.isfinite(data)):
            return None, "INVALID_MASK_NONFINITE", str(chosen)
        boolean_mask = data > 0
        if not bool(np.any(boolean_mask)) or bool(np.all(boolean_mask)):
            return None, "INVALID_MASK_EMPTY_OR_FULL", str(chosen)
        return boolean_mask, "ASSESSED", str(chosen)
    except Exception:
        return None, "INVALID_MASK_UNREADABLE", str(chosen)


def dilation_structure(zooms: tuple[float, float, float], mm: float) -> np.ndarray:
    extent = [max(0, int(np.ceil(mm / z))) for z in zooms]
    axes = [np.arange(-e, e + 1) * z for e, z in zip(extent, zooms)]
    dx, dy, dz = np.meshgrid(*axes, indexing="ij")
    return (dx * dx + dy * dy + dz * dz) <= (mm * mm + 1e-9)


def _canonical_display_image(data: np.ndarray, affine: np.ndarray) -> nib.spatialimages.SpatialImage:
    img = nib.Nifti1Image(np.asarray(data), affine)
    return nib.as_closest_canonical(img)


def _display_plane(data: np.ndarray, plane: str) -> np.ndarray:
    if plane == "sagittal":
        return data[data.shape[0] // 2, :, :].T
    if plane == "coronal":
        return data[:, data.shape[1] // 2, :].T
    if plane == "axial":
        return data[:, :, data.shape[2] // 2].T
    raise ValueError(f"Unknown display plane: {plane}")


def _display_extent(shape: tuple[int, ...], zooms: tuple[float, float, float],
                    plane: str) -> tuple[float, float, float, float]:
    nx, ny, nz = shape[:3]
    dx, dy, dz = zooms
    if plane == "sagittal":
        return (0.0, ny * dy, 0.0, nz * dz)
    if plane == "coronal":
        return (0.0, nx * dx, 0.0, nz * dz)
    if plane == "axial":
        return (0.0, nx * dx, 0.0, ny * dy)
    raise ValueError(f"Unknown display plane: {plane}")


def render_report(orig_img: nib.spatialimages.SpatialImage,
                  ref_img: nib.spatialimages.SpatialImage,
                  original: np.ndarray, processed: np.ndarray, changed: np.ndarray,
                  save_path: Path, pid: str, modality: str,
                  brain_mask: np.ndarray | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    orig_c_img = _canonical_display_image(original, orig_img.affine)
    ref_c_img = _canonical_display_image(processed, ref_img.affine)
    changed_c_img = _canonical_display_image(changed.astype(np.uint8), orig_img.affine)

    orig_c = np.asarray(orig_c_img.dataobj, dtype=np.float32)
    ref_c = np.asarray(ref_c_img.dataobj, dtype=np.float32)
    changed_c = np.asarray(changed_c_img.dataobj, dtype=bool)

    if orig_c.shape != ref_c.shape or orig_c.shape != changed_c.shape:
        raise ValueError("Canonical display copies have inconsistent shapes")

    mask_c = None
    if brain_mask is not None:
        mask_c_img = _canonical_display_image(brain_mask.astype(np.uint8), orig_img.affine)
        mask_c = np.asarray(mask_c_img.dataobj, dtype=bool)
        if mask_c.shape != orig_c.shape:
            raise ValueError("Canonical brain mask shape differs from display image")

    zooms = tuple(float(x) for x in orig_c_img.header.get_zooms()[:3])
    native_axcodes = "".join(str(x) for x in nib.aff2axcodes(orig_img.affine))

    finite = orig_c[np.isfinite(orig_c)]
    nonzero = finite[finite != 0]
    sample = nonzero if nonzero.size else finite
    if sample.size:
        vmin, vmax = np.percentile(sample, [1, 99])
        if vmin >= vmax:
            vmax = float(vmin) + 1.0
    else:
        vmin, vmax = 0.0, 1.0

    abs_diff = np.abs(orig_c.astype(np.float32) - ref_c.astype(np.float32))
    abs_diff[~np.isfinite(abs_diff)] = np.nan
    diffs = abs_diff[changed_c & np.isfinite(abs_diff)]
    diff_max = float(np.percentile(diffs, 99)) if diffs.size else 1.0
    if diff_max <= 0:
        diff_max = 1.0

    planes = ("sagittal", "coronal", "axial")
    row_labels = ("SAGITTAL", "CORONAL", "AXIAL")
    fig, axes = plt.subplots(3, 3, figsize=(12, 9.5), layout="constrained")

    for row, (plane, row_label) in enumerate(zip(planes, row_labels)):
        extent = _display_extent(orig_c.shape, zooms, plane)
        views = (
            (_display_plane(orig_c, plane), "gray", vmin, vmax),
            (_display_plane(ref_c, plane), "gray", vmin, vmax),
            (_display_plane(abs_diff, plane), "inferno", 0.0, diff_max),
        )

        for col, (image, cmap, minimum, maximum) in enumerate(views):
            axes[row, col].imshow(
                image, cmap=cmap, vmin=minimum, vmax=maximum,
                origin="lower", interpolation="nearest", extent=extent, aspect="equal"
            )
            axes[row, col].axis("off")

        if mask_c is not None:
            sliced = _display_plane(mask_c.astype(np.uint8), plane)
            if sliced.any() and not sliced.all():
                x0, x1, y0, y1 = extent
                xs = np.linspace(x0, x1, sliced.shape[1], endpoint=False)
                ys = np.linspace(y0, y1, sliced.shape[0], endpoint=False)
                axes[row, 2].contour(
                    xs, ys, sliced, levels=[0.5], colors=["cyan"], linewidths=0.65
                )

        axes[row, 0].text(
            -0.03, 0.5, row_label, transform=axes[row, 0].transAxes,
            rotation=90, va="center", ha="right", fontsize=9, fontweight="bold"
        )

    for col, title in enumerate(("ORIGINAL", "REFACED", "ABSOLUTE DIFFERENCE")):
        axes[0, col].set_title(title, fontsize=11)

    zoom_text = " × ".join(f"{z:.3g}" for z in zooms)
    fig.suptitle(
        f"{pid} | {modality} | display: closest-canonical RAS | "
        f"native {native_axcodes} | voxels {zoom_text} mm",
        fontsize=11,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    temp = save_path.with_name(save_path.stem + ".tmp.png")
    fig.savefig(temp, dpi=125)
    plt.close(fig)
    os.replace(temp, save_path)


def voxel_metrics(original, processed, brain_mask, zooms, abs_tol=1e-5, rel_tol=1e-6,
                  margin_mm=3.0):
    require(original.shape == processed.shape and original.size > 0, "Inconsistent voxel grids.")
    if brain_mask is not None:
        require(brain_mask.shape == original.shape and brain_mask.dtype == np.bool_
                and brain_mask.any() and not brain_mask.all(), "Invalid mask.")
    row = {}
    finite_pair = np.isfinite(original) & np.isfinite(processed)
    identical_nonfinite = ((np.isnan(original) & np.isnan(processed)) |
                           (np.isposinf(original) & np.isposinf(processed)) |
                           (np.isneginf(original) & np.isneginf(processed)))
    mismatch_nonfinite = ~finite_pair & ~identical_nonfinite
    with np.errstate(invalid="ignore"):
        delta = np.abs(original - processed)
    changed = np.where(finite_pair,
                       delta > (abs_tol + rel_tol * np.abs(original)),
                       mismatch_nonfinite)
    n_total = int(changed.size)
    n_changed = int(np.count_nonzero(changed))
    row.update(total_voxels=n_total, changed_voxels=n_changed,
               changed_pct=round(100 * n_changed / n_total, 8),
               nonfinite_mismatch_voxels=int(np.count_nonzero(mismatch_nonfinite)))
    if np.any(finite_pair):
        valid_diff = delta[finite_pair]
        row["mean_abs_difference"] = float(np.mean(valid_diff, dtype=np.float64))
        row["max_abs_difference"] = float(np.max(valid_diff))
    if brain_mask is not None:
        mask_size = int(np.count_nonzero(brain_mask))
        brain_diff = int(np.count_nonzero(changed & brain_mask))
        row["brain_mask_voxels"] = mask_size
        row["brain_changed_voxels"] = brain_diff
        row["brain_changed_pct"] = round(100 * brain_diff / mask_size, 8)
        valid_mask = brain_mask & finite_pair
        row["brain_mae"] = float(np.mean(delta[valid_mask], dtype=np.float64)) if np.any(valid_mask) else ""
        if margin_mm > 0:
            structure = dilation_structure(zooms, margin_mm)
            expanded = binary_dilation(brain_mask, structure=structure)
        else:
            expanded = brain_mask
        expanded_size = int(np.count_nonzero(expanded))
        expanded_diff = int(np.count_nonzero(changed & expanded))
        row["brain_dilated_changed_voxels"] = expanded_diff
        row["brain_dilated_changed_pct"] = round(100 * expanded_diff / expanded_size, 8)

    return row, changed


def eval_modality(pid: str, modality: str, source: Path, original_root: Path,
                  refaced_root: Path, mask_root: Path | None, reports_root: Path,
                  abs_tol: float, rel_tol: float, margin_mm: float, write_png: bool) -> dict:
    rel = source.relative_to(original_root)
    dst = refaced_root / rel
    row = {field: "" for field in IMAGE_FIELDS}
    row.update(participant_id=pid, modality=modality, source_relpath=rel.as_posix(),
               refaced_relpath=rel.as_posix(), status="BLOCKER", brain_mask_status="NOT_ASSESSED")
    try:
        if not dst.is_file():
            raise FileNotFoundError(f"Missing refaced NIfTI: {dst}")
        orig_img = nib.load(str(source))
        ref_img = nib.load(str(dst))
        if len(orig_img.shape) != 3 or len(ref_img.shape) != 3:
            raise ValueError("Only 3D T1w, T2w and FLAIR images are supported")
        geom = geometry_stats(orig_img, ref_img)
        row.update(geom)
        row["source_sha256"] = hash_file(source)
        row["refaced_sha256"] = hash_file(dst)
        if not geom["shape_match"]:
            raise ValueError("Source and refaced shapes differ; voxelwise subtraction is unsafe")
        if not geom["geometry_pass"]:
            raise ValueError("NIfTI spatial geometry/qform/sform mismatch; no voxelwise QC performed")

        brain_mask, mask_status, mask_path = find_mask(mask_root, rel, modality, orig_img)
        row["brain_mask_status"] = mask_status
        row["brain_mask_path"] = (Path(mask_path).relative_to(mask_root).as_posix()
                                          if mask_path and mask_root else "")
        original = np.asarray(orig_img.dataobj, dtype=np.float32)
        processed = np.asarray(ref_img.dataobj, dtype=np.float32)
        metrics, changed = voxel_metrics(original, processed, brain_mask,
                                         tuple(orig_img.header.get_zooms()[:3]),
                                         abs_tol, rel_tol, margin_mm)
        row.update(metrics)
        n_changed = metrics["changed_voxels"]
        if write_png:
            report_file = reports_root / pid / f"{pid}_{modality}_difference.png"
            render_report(orig_img, ref_img, original, processed, changed,
                          report_file, pid, modality, brain_mask)
            row["render"] = report_file.relative_to(reports_root.parent).as_posix()
        if n_changed == 0:
            row["status"] = "REVIEW_NO_CHANGED_VOXELS"
        elif int(row["nonfinite_mismatch_voxels"]) > 0:
            row["status"] = "REVIEW_NONFINITE_CHANGES"
        elif brain_mask is None:
            row["status"] = "REVIEW_BRAIN_NOT_ASSESSED"
        elif int(row["brain_changed_voxels"]) > 0:
            row["status"] = "REVIEW_BRAIN_CHANGED"
        elif margin_mm > 0 and int(row["brain_dilated_changed_voxels"]) > 0:
            row["status"] = "REVIEW_NEAR_BRAIN_CHANGED"
        else:
            row["status"] = "MEASURED_MANUAL_QC_PENDING"
        if mask_status.startswith("INVALID"):
            row["status"] = "REVIEW_INVALID_BRAIN_MASK"
        return row
    except Exception as exc:
        row["status"] = "BLOCKER"
        row["error"] = type(exc).__name__
        return row


def evaluate_subject(pid: str, source_images: dict[str, Path], original_root: Path,
                     refaced_root: Path, mask_root: Path | None, reports_root: Path,
                     abs_tol: float, rel_tol: float, margin_mm: float, write_png: bool) -> dict:
    start = time.monotonic()
    images = [eval_modality(pid, modality, source_images[modality], original_root,
                            refaced_root, mask_root, reports_root, abs_tol,
                            rel_tol, margin_mm, write_png) for modality in MODALITIES]
    statuses = [r["status"] for r in images]
    status = ("BLOCKER" if "BLOCKER" in statuses else
              "REVIEW_REQUIRED" if any(s.startswith("REVIEW") for s in statuses) else
              "MEASURED_MANUAL_QC_PENDING")
    record = dict(participant_id=pid, status=status,
                  modalities_checked=sum(s != "BLOCKER" for s in statuses),
                  modalities_with_brain_masks=sum(r["brain_mask_status"] == "ASSESSED" for r in images),
                  total_changed_voxels=sum(int(r["changed_voxels"] or 0) for r in images),
                  elapsed_seconds=round(time.monotonic() - start, 2),
                  error=" | ".join(r["error"] for r in images if r["error"]))
    return {"subject": record, "images": images}


def review_rows(image_rows: list[dict], previous: dict[tuple[str, str], dict]) -> list[dict]:
    rows = []
    for r in image_rows:
        prev = previous.get((r["participant_id"], r["modality"]), {})
        item = {field: prev.get(field, "") for field in REVIEW_FIELDS}
        for key in ("participant_id", "modality", "source_relpath", "refaced_relpath"):
            item[key] = r[key]
        item["automated_status"] = r["status"]
        item["render"] = r["render"]
        for key in ("review_face_replacement", "review_brain_preservation", "review_overall"):
            item[key] = item[key] or "PENDING"
        rows.append(item)
    return rows


def main():
    parser = argparse.ArgumentParser()
    for key in ("source-bids-root", "refaced-bids-root", "qc-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--brain-mask-root", type=Path)
    parser.add_argument("--expected-subjects", type=int, default=477)
    parser.add_argument("--write-png", action="store_true", help="Save comparison images.")
    args = parser.parse_args()
    require(nib is not None, "Install the imaging dependencies first.")
    try:
        if args.write_png:
            import matplotlib
    except ImportError:
        raise SystemExit("Install the imaging dependencies first.") from None
    src, dst, masks = args.source_bids_root, args.refaced_bids_root, args.brain_mask_root
    require(src.resolve() != dst.resolve(), "Use distinct original and refaced trees.")
    if masks:
        no_links(masks)
    qc = separate(args.qc_dir, src, dst, *([masks] if masks else []))
    data, files = inventory(src)
    subjects = list(data[Path("participants.tsv")][1])
    require(len(subjects) == args.expected_subjects, "Unexpected subject count.")
    _, targets = inventory(dst)
    require(files == targets, "Input inventories differ.")
    images = {pid: {} for pid in subjects}
    for rel in files:
        if rel.name.endswith((".nii", ".nii.gz")):
            images[rel.parts[0]][nii_stem(rel).split("_")[-1]] = src / rel
        else:
            require(hash_file(src / rel) == hash_file(dst / rel), "Metadata differ after refacing.")
    qc.mkdir(parents=True)
    results = [evaluate_subject(pid, images[pid], src, dst, masks, qc / "renders",
                                1e-5, 1e-6, 3.0, args.write_png) for pid in subjects]
    rows = [r for result in results for r in result["images"]]
    summaries = [result["subject"] for result in results]
    write_csv_atomic(qc / "images.csv", IMAGE_FIELDS, rows)
    write_csv_atomic(qc / "subjects.csv", SUBJECT_FIELDS, summaries)
    write_csv_atomic(qc / "review.csv", REVIEW_FIELDS, review_rows(rows, {}))
    blockers = sum(r["status"] == "BLOCKER" for r in summaries)
    reviews = sum(r["status"] == "REVIEW_REQUIRED" for r in summaries)
    print("Subjects blocked:", blockers, "Flagged for review:", reviews)
    if blockers:
        raise SystemExit(2)


if __name__ == "__main__":
    cli(main)
