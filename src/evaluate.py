"""Pha 6: program vs. manual labels of one session → evaluate.txt, confusion.csv.

    python -m src.evaluate <session_folder>          # needs raw.csv, events.csv, gt.csv

- Per sample (raw.csv times that fall inside a gt segment): Cohen's kappa and the confusion matrix
  over the dishes + annotate.none_label. Program labels tray/none count as none_label; unknown and
  invalid count as none_label too, or are left out with evaluate.exclude_invalid: true.
- Per dwell: a manual dwell on a dish is matched by a program dwell (fixation or glance) on the same
  dish overlapping it by at least evaluate.min_overlap of the manual dwell's duration (one-to-one,
  largest overlap first). Unmatched manual dwells = missing, unmatched program dwells = extra.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .aoi import LABEL_INVALID, LABEL_UNKNOWN, dish_names
from .annotate import read_gt
from .config import ConfigError, apply_runtime, load_config
from .events import read_events, read_rows


def cohen_kappa(a, b, labels) -> float:
    idx = {l: i for i, l in enumerate(labels)}
    n = len(a)
    if n == 0:
        return float("nan")
    m = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    po = np.trace(m) / n
    pe = float(np.sum(m.sum(axis=1) * m.sum(axis=0))) / (n * n)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def confusion(gt, prog, labels) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for x, y in zip(gt, prog):
        m[idx[x], idx[y]] += 1
    return m


def gt_label_at(segments, t):
    for s, e, lab in segments:
        if s <= t < e:
            return lab
    return None


def program_label(aoi: str, dishes, none_label: str, exclude_invalid: bool):
    if aoi in dishes:
        return aoi
    if aoi in (LABEL_UNKNOWN, LABEL_INVALID) and exclude_invalid:
        return None
    return none_label


def match_dwells(gt_dwells, prog_dwells, min_overlap: float):
    """One-to-one matching by largest overlap. Returns (pairs [(g, p, overlap)], missing, extra)."""
    cands = []
    for gi, (gs, ge, gl) in enumerate(gt_dwells):
        for pi, ev in enumerate(prog_dwells):
            if ev.aoi_or_from != gl:
                continue
            ov = min(ge, ev.end) - max(gs, ev.start)
            if ov > 0 and ov >= min_overlap * (ge - gs):
                cands.append((ov, gi, pi))
    used_g, used_p, pairs = set(), set(), []
    for ov, gi, pi in sorted(cands, reverse=True):
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        pairs.append((gt_dwells[gi], prog_dwells[pi], ov))
    missing = [g for i, g in enumerate(gt_dwells) if i not in used_g]
    extra = [p for i, p in enumerate(prog_dwells) if i not in used_p]
    return sorted(pairs, key=lambda x: x[0][0]), missing, extra


def evaluate(folder, cfg: dict) -> dict:
    folder = Path(folder)
    for name in ("raw.csv", "events.csv", "gt.csv"):
        if not (folder / name).exists():
            raise ConfigError(f"{folder} thiếu {name}" + (" (chạy python -m src.annotate trước)" if name == "gt.csv" else ""))
    ec, ac = cfg["evaluate"], cfg["annotate"]
    dishes = dish_names(cfg)
    none_label = str(ac["none_label"])
    labels = dishes + [none_label]
    segments = read_gt(folder / "gt.csv")
    bad = sorted({lab for _, _, lab in segments} - set(labels))
    if bad:
        raise ConfigError(f"gt.csv có nhãn {bad} không thuộc {labels}")
    gt, prog = [], []
    for r in read_rows(folder / "raw.csv"):
        g = gt_label_at(segments, float(r["t"]))
        if g is None:
            continue
        p = program_label(r["aoi"], dishes, none_label, bool(ec["exclude_invalid"]))
        if p is None:
            continue
        gt.append(g)
        prog.append(p)
    kappa = cohen_kappa(gt, prog, labels)
    cm = confusion(gt, prog, labels)
    gt_dwells = [s for s in segments if s[2] in dishes]
    events = read_events(folder / "events.csv")
    prog_dwells = sorted((e for e in events if e.is_dwell and e.aoi_or_from in dishes), key=lambda e: e.start)
    pairs, missing, extra = match_dwells(gt_dwells, prog_dwells, float(ec["min_overlap"]))
    return {"labels": labels, "n": len(gt), "agreement": float(np.mean(np.array(gt) == np.array(prog))) if gt else float("nan"),
            "kappa": kappa, "confusion": cm, "pairs": pairs, "missing": missing, "extra": extra,
            "n_gt_dwells": len(gt_dwells), "n_prog_dwells": len(prog_dwells)}


def format_result(res: dict) -> str:
    L = [f"Mẫu so sánh: {res['n']} | trùng nhãn {100 * res['agreement']:.1f}% | Cohen's kappa = {res['kappa']:.3f}", "",
         "Ma trận nhầm lẫn (hàng = gán tay, cột = chương trình):"]
    labs = res["labels"]
    L.append("        " + "".join(f"{l:>8s}" for l in labs))
    for l, row in zip(labs, res["confusion"]):
        L.append(f"{l:>8s}" + "".join(f"{v:8d}" for v in row))
    L.append("")
    L.append(f"Dwell trên đĩa: gán tay {res['n_gt_dwells']}, chương trình {res['n_prog_dwells']} | "
             f"khớp {len(res['pairs'])}, thiếu {len(res['missing'])}, thừa {len(res['extra'])}")
    if res["pairs"]:
        ds = np.array([p.start - g[0] for g, p, _ in res["pairs"]])
        de = np.array([p.end - g[1] for g, p, _ in res["pairs"]])
        L.append(f"  lệch bắt đầu (chương trình − tay): trung vị {np.median(ds):+.3f} s, |lệch| TB {np.mean(np.abs(ds)):.3f} s")
        L.append(f"  lệch kết thúc: trung vị {np.median(de):+.3f} s, |lệch| TB {np.mean(np.abs(de)):.3f} s")
    for g in res["missing"]:
        L.append(f"  THIẾU: đĩa {g[2]} {g[0]:.2f}–{g[1]:.2f} s")
    for p in res["extra"]:
        L.append(f"  THỪA : {p.type} đĩa {p.aoi_or_from} {p.start:.2f}–{p.end:.2f} s")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 6: so chương trình với nhãn tay (kappa, confusion, dwell)")
    ap.add_argument("session")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        res = evaluate(args.session, cfg)
    except ConfigError as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    text = format_result(res)
    folder = Path(args.session)
    (folder / "evaluate.txt").write_text(text, encoding="utf-8")
    with open(folder / "confusion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt \\ program"] + res["labels"])
        for l, row in zip(res["labels"], res["confusion"]):
            w.writerow([l] + list(map(int, row)))
    print(text)
    print(f"→ {folder / 'evaluate.txt'}, {folder / 'confusion.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
