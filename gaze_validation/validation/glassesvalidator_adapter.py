"""Thin wrapper around the public, non-GUI workflow of GlassesValidator 3.2."""

import random
import shutil

import numpy as np
import pandas as pd
from glassesTools import importing
from glassesTools.eyetracker import EyeTracker
from glassesTools.validation import DataQualityType
from glassesValidator import process, utils

from .data_converter import convert
from .poster import build_poster

XY = ["gazePosPlane2D_vidPos_ray_" + axis for axis in "xy"]
RAYS = XY + ["gazePosCam_vidPos_ray_" + axis for axis in "xyz"]
KEYS = ["timestamp", "frame_idx"]


def table(path):
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t")


def project(session, out, cfg):
    out.mkdir()
    poster, generic, work = out / "poster", out / "generic", out / "recording"
    targets = build_poster(poster, cfg["poster"])
    samples, intervals, timing = convert(session, generic)
    importing.do_import(
        work, generic, device=EyeTracker.Generic, device_name=timing["source"], copy_scene_video=False
    )
    utils.get_recording_status(work, create_if_missing=True)
    utils.update_recording_status(work, utils.Task.Imported, utils.Status.Finished)
    windows = [iv for iv in intervals.values() if iv]
    if windows:
        utils.writeMarkerIntervalsFile(work / "markerInterval.tsv", windows)
        utils.update_recording_status(work, utils.Task.Coded, utils.Status.Finished)
        process.detect_markers(work, poster)
        if not table(work / "pose.tsv").empty and samples.usable.any():
            process.gaze_to_plane(work, poster)
    plane = table(work / "gazePlane.tsv")
    # GV omits missing rays. Preserve all observation times for missingness and jitter.
    if plane.empty:
        samples[RAYS] = np.nan
    else:
        plane.timestamp = plane.timestamp.round(3)
        samples = samples.merge(plane[KEYS + RAYS], on=KEYS, how="left", validate="1:1")
        if plane[KEYS].merge(samples[KEYS], on=KEYS).empty:
            raise ValueError("Không ghép được timestamp của GlassesValidator với raw.")
    samples["mapped"] = samples.usable & np.isfinite(samples[RAYS]).all(axis=1)
    samples.loc[~samples.mapped, RAYS] = np.nan
    return samples, intervals, targets, timing


def classify(out, rid, interval, data, opts):
    folder = out / f"round_{rid:02}"
    folder.mkdir()
    poster = out / "poster"
    original = out / "recording/gazePlane.tsv"
    schema = pd.read_csv(original, sep="\t", nrows=0).columns if original.exists() else KEYS + RAYS
    data[KEYS + RAYS].reindex(columns=schema).to_csv(
        folder / "gazePlane.tsv", sep="\t", index=False, na_rep="nan"
    )
    if not interval or data.mapped.sum() < 2 or data.timestamp.max() - data.timestamp.min() < 200:
        return "insufficient_mapping"
    utils.writeMarkerIntervalsFile(folder / "markerInterval.tsv", [interval])
    shutil.copyfile(out / "recording/pose.tsv", folder / "pose.tsv")
    random.seed(opts["seed"] + rid)
    np.random.seed(opts["seed"] + rid)
    try:
        process.classify_fixations(folder, poster)
    except (ValueError, IndexError, FloatingPointError) as exc:
        # Sparse/degenerate windows can prevent I2MC convergence. Keep the round in
        # the denominator, retain the evidence and never silently substitute labels.
        import traceback

        (folder / "classification_error.txt").write_text(traceback.format_exc(), encoding="utf8")
        print(f"CẢNH BÁO: I2MC thất bại ở vòng {rid} — {exc}")
        return "classification_error"
    fixes = table(folder / "fixations_interval_01.tsv")
    if fixes.empty:
        return "no_fixations"
    process.assign_fixations(
        folder,
        poster,
        do_global_shift=opts["assignment_global_shift"],
        max_dist_fac=opts["assignment_max_distance_factor"],
    )
    if table(folder / "fixationAssignment.tsv").empty:
        return "no_assignments"
    process.calculate_data_quality(
        folder, poster, dq_types=[DataQualityType.pose_vidpos_ray], include_data_loss=True
    )
    return "processed"


def collect(out, samples, targets, intervals, opts):
    from ..analysis.error_metrics import fixation, sample_counts

    errors, audit, residuals, statuses = [], [], [], {}
    for rid, interval in intervals.items():
        data = samples[samples.round_id == rid]
        statuses[rid] = classify(out, rid, interval, data, opts)
        folder = out / f"round_{rid:02}"
        fixes = (
            pd.DataFrame()
            if statuses[rid] == "classification_error"
            else table(folder / "fixations_interval_01.tsv")
        )
        assignments = table(folder / "fixationAssignment.tsv")
        quality = table(folder / "dataQuality.tsv")
        assignment = {
            (r.start_timestamp, r.end_timestamp): int(r.target) for r in assignments.itertuples()
        }
        dq = {int(r.target): r for r in quality.itertuples()}
        matches = {}
        for f in fixes.itertuples():
            target = assignment.get((f.startT, f.endT))
            audit.append(dict(round_id=rid, target=target, **f._asdict()))
            if target is not None:
                matches[target] = f
        if len(matches) != len(assignments) or set(matches) != set(dq):
            raise ValueError(f"Vòng {rid} có assignment và dataQuality không khớp.")
        for tid, target in targets.items():
            part = data.iloc[:0]
            row = {
                "round_id": rid,
                "target": tid,
                "target_x_mm": target[0],
                "target_y_mm": target[1],
                "assigned": tid in matches,
                "start_ms": None,
                "end_ms": None,
                "gv_acc_x_deg": None,
                "gv_acc_y_deg": None,
                "gv_acc_deg": None,
                "gv_rms_deg": None,
            }
            if tid in matches:
                f, q = matches[tid], dq[tid]
                # I2MC indices are inclusive. endT is often the NEXT sample's timestamp.
                part = data.iloc[int(f.start) : int(f.end) + 1]
                if part.empty or abs(part.timestamp.iloc[0] - f.startT) > 0.00051:
                    raise ValueError("I2MC timestamps lệch khỏi sample gốc.")
                row.update(
                    start_ms=f.startT,
                    end_ms=f.endT,
                    gv_acc_x_deg=q.acc_x,
                    gv_acc_y_deg=q.acc_y,
                    gv_acc_deg=q.acc,
                    gv_rms_deg=q.rms,
                )
            row.update(sample_counts(part))
            row.update(fixation(part[XY], part.seq, target))
            errors.append(row)
            if len(part):
                residuals.append(
                    part[["round_id", "seq", "timestamp", "mapped"]].assign(
                        target=tid,
                        residual_x_mm=part[XY[0]] - row["gaze_x_mm"],
                        residual_y_mm=part[XY[1]] - row["gaze_y_mm"],
                    )
                )
    fixes = pd.DataFrame(audit) if audit else pd.DataFrame(columns=["round_id", "target"])
    jitter = (
        pd.concat(residuals)
        if residuals
        else pd.DataFrame(
            columns=["round_id", "seq", "timestamp", "mapped", "target", "residual_x_mm", "residual_y_mm"]
        )
    )
    return pd.DataFrame(errors), fixes, jitter, statuses
