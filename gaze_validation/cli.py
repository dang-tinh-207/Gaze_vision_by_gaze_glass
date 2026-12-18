import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from .common import (
    DEFAULT,
    OUTPUT,
    environment,
    experiment_id,
    hashes,
    read_config,
    write_json,
)


def analyze(session, override=None):
    from .analysis.bias_correction import evaluate
    from .analysis.error_metrics import summarize
    from .analysis.report import report
    from .validation.glassesvalidator_adapter import collect, project
    from .visualization.plots import plot_all

    session = session.resolve()
    if not session.is_relative_to(OUTPUT.resolve()):
        raise ValueError(f"Session cần nằm trong {OUTPUT}")
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf8"))
    if hashes(session) != manifest:
        raise ValueError("Raw hoặc metadata đã thay đổi so với manifest.")
    cfg = read_config(session / "metadata/config.yaml")
    if override:
        cfg["analysis"] = read_config(override)["analysis"]
    run = session / "runs" / experiment_id()
    run.mkdir(parents=True)
    print("Analysis", run)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf8")
    write_json(run / "environment.json", environment())
    gv, stats = run / "glassesvalidator", run / "analysis"
    stats.mkdir()
    samples, intervals, targets, timing = project(session, gv, cfg)
    rows, audit, jitter, statuses = collect(gv, samples, targets, intervals, cfg["analysis"])
    total, rounds, by_target = summarize(rows, samples, audit, statuses)
    model, result = evaluate(rows, cfg["analysis"]["train_rounds"])
    for name, df in [
        ("fixation_errors", rows),
        ("all_fixations", audit),
        ("sample_mapping", samples),
        ("within_fixation_residuals", jitter),
        ("per_target_metrics", by_target),
        ("per_round_metrics", rounds),
    ]:
        df.to_csv(stats / f"{name}.csv", index=False)
    write_json(stats / "summary.json", dict(source=timing["source"], nominal=timing["nominal"], **total))
    write_json(stats / "gaussian_parameters.json", model)
    write_json(stats / "bias_correction_results.json", result)
    plot_all(run / "figures", rows, model, result)
    report(run, cfg, timing, total, rounds, model, result)
    print(f"{timing['source']} · {total['assigned']}/{total['expected']} target ·", run / "report.md")
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description="JEO + GlassesValidator (CPU)")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("poster", help="Xuất PDF chính thức")
    for name in ["check", "record", "run", "analyze"]:
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, help="YAML thí nghiệm, với analyze chỉ đọc analysis")
        if name == "analyze":
            p.add_argument("--session", type=Path, required=True)
        else:
            p.add_argument("--pipeline", help="YAML của pipeline gốc")
            p.add_argument("--width-mm", type=float, help="Bề rộng lưới marker đo được")
    args = parser.parse_args(argv)
    OUTPUT.mkdir(exist_ok=True)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT / ".matplotlib"))
    try:
        if args.action == "poster":
            from .validation.poster import export_pdf

            export_pdf(OUTPUT / "poster.pdf")
            print(OUTPUT / "poster.pdf")
        elif args.action == "analyze":
            analyze(args.session, args.config)
        else:
            from .acquisition.recorder import acquire
            from .validation import glassesvalidator_adapter  # noqa: F401 - verify imports before capture

            cfg = read_config(args.config or DEFAULT)
            if args.pipeline:
                cfg["pipeline"] = args.pipeline
            if args.width_mm is not None:
                cfg["poster"]["grid_width_mm"] = args.width_mm
            session = acquire(cfg, args.action == "check")
            if args.action == "run":
                analyze(session)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__} — {exc}", file=sys.stderr)
        if os.getenv("GV_DEBUG"):
            raise
        return 1
    return 0
