"""Pha 5: dwell / transition rules. One incremental state machine, used both live and offline.

Rules (parameters in config.yaml → events):
- Invalid samples (pupil lost; also 'unknown' if unknown_is_gap) form gaps. A gap shorter than
  BLINK_MAX with the same aoi before and after does not cut the dwell; otherwise the dwell ends
  at its last sample before the gap.
- Debounce: the aoi changes only after consecutive samples on the new aoi span >= T_MIN.
  A → B (shorter than T_MIN) → A stays one dwell on A.
- A new dwell starts at the FIRST sample on its aoi, not at the moment it is confirmed.
- Dwell: start, end (= its last sample), duration; duration >= T1 → fixation, else glance.
- Transition between two consecutive dwells on two different dishes:
  transition_time = start(next) − end(previous); < T2 → saccade, else gaze_shift; 'via' lists
  the labels seen in between (e.g. tray>none, gap = pupil lost).

    python -m src.events raw.csv [-o events.csv]      # offline on a raw.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

from .aoi import LABEL_UNKNOWN, dish_names
from .config import ConfigError, apply_runtime, load_config, require

EVENT_COLUMNS = ["start", "end", "type", "aoi_or_from", "to", "duration", "via", "n_samples", "n_on_aoi"]
GAP_LABEL = "gap"


@dataclass
class Event:
    start: float
    end: float
    type: str              # fixation | glance | saccade | gaze_shift
    aoi_or_from: str
    to: str = ""
    duration: float = 0.0
    via: str = ""
    n_samples: int = 0     # dwell: pupil samples from start to end (blinks and short blips included)
    n_on_aoi: int = 0      # dwell: of those, samples labelled with the dwell's aoi

    @property
    def is_dwell(self) -> bool:
        return self.type in ("fixation", "glance")

    def row(self) -> dict:
        d = asdict(self)
        for k in ("start", "end", "duration"):
            d[k] = f"{d[k]:.4f}"
        return d


class _Run:
    __slots__ = ("aoi", "start", "last_t", "n_total", "n_on", "pending")

    def __init__(self, aoi, t):
        self.aoi, self.start, self.last_t = aoi, t, t
        self.n_total, self.n_on, self.pending = 1, 1, 0

    def take(self, t):
        """A sample on this run's aoi: everything pending since its last sample becomes part of it."""
        self.n_total += self.pending + 1
        self.n_on += 1
        self.pending = 0
        self.last_t = t


class EventDetector:
    def __init__(self, ev_cfg: dict, dishes):
        self.t_min = float(require(ev_cfg, "T_MIN", "events"))
        self.t1 = float(require(ev_cfg, "T1", "events"))
        self.t2 = float(require(ev_cfg, "T2", "events"))
        self.blink_max = float(require(ev_cfg, "BLINK_MAX", "events"))
        self.unknown_is_gap = bool(ev_cfg.get("unknown_is_gap", True))
        self.dwell_aois = ev_cfg.get("dwell_aois", "all")
        if self.dwell_aois not in ("all", "dishes"):
            raise ConfigError("events.dwell_aois phải là all hoặc dishes")
        self.dishes = set(dishes)
        self.dwell: _Run | None = None
        self.cand: _Run | None = None
        self.gap_open_t: float | None = None     # last valid sample time before the current gap
        self.last_valid_t: float | None = None
        self.last_dish: tuple | None = None      # (aoi, end) of the last finished dish dwell
        self.runs: list = []                     # [label, t_first, t_last, n] since the last dish-dwell sample
        self.last_event: Event | None = None

    # ---- public ----------------------------------------------------------
    def push(self, t: float, label) -> list:
        """One sample. label: aoi string, or None when the sample is invalid. Returns finished events."""
        out: list = []
        if label == LABEL_UNKNOWN and self.unknown_is_gap:
            label = None
        if label is None:
            self._gap_sample(t, out)
        else:
            self._valid_sample(t, str(label), out)
        return out

    def flush(self) -> list:
        out: list = []
        if self.dwell is not None:
            self._end_dwell(out)
        self.cand = None
        return out

    def current(self):
        """(aoi, start) of the dwell in progress, or None."""
        return (self.dwell.aoi, self.dwell.start) if self.dwell else None

    # ---- internals -------------------------------------------------------
    def _add_run(self, label, t):
        if self.runs and self.runs[-1][0] == label:
            self.runs[-1][2] = t
            self.runs[-1][3] += 1
        else:
            self.runs.append([label, t, t, 1])

    def _gap_sample(self, t, out):
        if self.gap_open_t is None:
            self.gap_open_t = self.last_valid_t if self.last_valid_t is not None else t
        self._add_run(GAP_LABEL, t)
        if self.dwell is not None:
            self.dwell.pending += 1
        if self.cand is not None:
            self.cand.pending += 1
        if t - self.gap_open_t >= self.blink_max:    # already too long: end now (no need to wait for the eye)
            if self.dwell is not None:
                self._end_dwell(out)
            self.cand = None

    def _valid_sample(self, t, label, out):
        if self.gap_open_t is not None:
            short = (t - self.gap_open_t) < self.blink_max
            self.gap_open_t = None
            if self.dwell is not None:
                if short and label == self.dwell.aoi:
                    self.cand = None                       # bridged: same aoi before and after the blink
                elif short and self.cand is not None and label == self.cand.aoi:
                    pass                                   # an unconfirmed run continues across the blink
                else:
                    self._end_dwell(out)
                    self.cand = None
            elif self.cand is not None and not (short and label == self.cand.aoi):
                self.cand = None
        self.last_valid_t = t
        self._add_run(label, t)

        if self.dwell is not None and label == self.dwell.aoi:
            self.dwell.take(t)                             # also absorbs short blips (A → B short → A)
            self.cand = None
            if self.dwell.aoi in self.dishes:
                self.runs.clear()
            return
        if self.dwell is not None:
            self.dwell.pending += 1
        if self.cand is not None and self.cand.aoi == label:
            self.cand.take(t)
        else:
            self.cand = _Run(label, t)
        if self.cand.last_t - self.cand.start >= self.t_min:
            self._confirm(out)

    def _confirm(self, out):
        c, self.cand = self.cand, None
        if self.dwell is not None:
            self._end_dwell(out)
        c.pending = 0
        self.dwell = c                                     # starts at the candidate's FIRST sample
        if c.aoi in self.dishes:
            if self.last_dish is not None and self.last_dish[0] != c.aoi:
                self._emit_transition(c, out)
            self.runs.clear()

    def _end_dwell(self, out):
        d, self.dwell = self.dwell, None
        dur = d.last_t - d.start
        if self.dwell_aois == "all" or d.aoi in self.dishes:
            self._emit(out, Event(d.start, d.last_t, "fixation" if dur >= self.t1 else "glance", d.aoi,
                                  duration=dur, n_samples=d.n_total, n_on_aoi=d.n_on))
        if d.aoi in self.dishes:
            self.last_dish = (d.aoi, d.last_t)

    def _emit_transition(self, new: _Run, out):
        prev_aoi, prev_end = self.last_dish
        between = [r for r in self.runs if r[2] > prev_end and r[1] < new.start]
        labels = []
        for r in between:
            if not labels or labels[-1] != r[0]:
                labels.append(r[0])
        dur = new.start - prev_end
        self._emit(out, Event(prev_end, new.start, "saccade" if dur < self.t2 else "gaze_shift", prev_aoi, new.aoi,
                              duration=dur, via=">".join(labels), n_samples=sum(r[3] for r in between)))

    def _emit(self, out, ev: Event):
        out.append(ev)
        self.last_event = ev


def label_of(row: dict):
    """Event-detector label of a raw.csv row: None for invalid samples."""
    return row["aoi"] if str(row["valid"]) in ("1", "True", "true") else None


def detect_events(rows, cfg: dict) -> list:
    det = EventDetector(cfg["events"], dish_names(cfg))
    events = []
    for r in rows:
        events += det.push(float(r["t"]), label_of(r))
    events += det.flush()
    return events


def write_events(path, events) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS)
        w.writeheader()
        for ev in events:
            w.writerow(ev.row())


def read_events(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [Event(float(r["start"]), float(r["end"]), r["type"], r["aoi_or_from"], r["to"], float(r["duration"]),
                      r["via"], int(r["n_samples"]), int(r["n_on_aoi"])) for r in csv.DictReader(f)]


def read_rows(path) -> list:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 5: dwell/transition từ raw.csv (offline)")
    ap.add_argument("raw", help="raw.csv")
    ap.add_argument("-o", "--out", help="events.csv (mặc định: cùng thư mục với raw.csv)")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        events = detect_events(read_rows(args.raw), cfg)
    except ConfigError as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    out = Path(args.out) if args.out else Path(args.raw).with_name("events.csv")
    write_events(out, events)
    print(f"{len(events)} event → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
