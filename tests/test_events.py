"""Pha 5 rules, one case each (parameters fixed here so the tests do not depend on config.yaml)."""
from __future__ import annotations

import unittest

from src.events import EventDetector

DT = 1 / 120
CFG = {"T_MIN": 0.08, "T1": 0.20, "T2": 0.15, "BLINK_MAX": 0.30, "unknown_is_gap": True, "dwell_aois": "all"}
DISHES = ["A", "B", "C"]


def run(seq, cfg=None):
    """seq: [(label or None, seconds)] at 120 Hz → (events, sample times of each segment)."""
    det = EventDetector(dict(CFG, **(cfg or {})), DISHES)
    events, t, spans = [], 0.0, []
    for label, dur in seq:
        n = int(round(dur / DT))
        ts = [t + i * DT for i in range(n)]
        spans.append(ts)
        for x in ts:
            events += det.push(x, label)
        t += n * DT
    events += det.flush()
    return events, spans


def dwells(events, dishes_only=True):
    return [e for e in events if e.is_dwell and (not dishes_only or e.aoi_or_from in DISHES)]


def transitions(events):
    return [e for e in events if not e.is_dwell]


class Rules(unittest.TestCase):
    def test_single_fixation(self):
        ev, sp = run([("A", 0.5)])
        (d,) = dwells(ev)
        self.assertEqual((d.type, d.aoi_or_from), ("fixation", "A"))
        self.assertAlmostEqual(d.start, sp[0][0])
        self.assertAlmostEqual(d.end, sp[0][-1])
        self.assertEqual(d.n_samples, len(sp[0]))

    def test_glance_below_T1(self):
        ev, _ = run([("B", 0.5), ("A", 0.15), ("C", 0.5)])
        self.assertEqual([(d.aoi_or_from, d.type) for d in dwells(ev)],
                         [("B", "fixation"), ("A", "glance"), ("C", "fixation")])

    def test_debounce_short_blip_is_absorbed(self):
        """A → B (shorter than T_MIN) → A stays one dwell on A."""
        ev, sp = run([("A", 0.5), ("B", 0.05), ("A", 0.5)])
        (d,) = dwells(ev)
        self.assertEqual(d.aoi_or_from, "A")
        self.assertEqual(d.n_samples, sum(len(s) for s in sp))
        self.assertEqual(d.n_on_aoi, len(sp[0]) + len(sp[2]))
        self.assertEqual(transitions(ev), [])

    def test_new_dwell_starts_at_its_first_sample(self):
        ev, sp = run([("A", 0.5), ("B", 0.5)])
        a, b = dwells(ev)
        self.assertAlmostEqual(b.start, sp[1][0])           # not the moment it was confirmed (T_MIN later)
        self.assertAlmostEqual(a.end, sp[0][-1])

    def test_saccade_between_adjacent_dishes(self):
        ev, sp = run([("A", 0.5), ("B", 0.5)])
        (tr,) = transitions(ev)
        self.assertEqual((tr.aoi_or_from, tr.to, tr.type), ("A", "B", "saccade"))
        self.assertAlmostEqual(tr.duration, sp[1][0] - sp[0][-1])
        self.assertEqual(tr.via, "")

    def test_gaze_shift_via_tray(self):
        ev, sp = run([("A", 0.5), ("tray", 0.3), ("B", 0.5)])
        (tr,) = transitions(ev)
        self.assertEqual((tr.type, tr.via), ("gaze_shift", "tray"))
        self.assertAlmostEqual(tr.duration, sp[2][0] - sp[0][-1])
        self.assertEqual([d.aoi_or_from for d in dwells(ev, dishes_only=False)], ["A", "tray", "B"])

    def test_short_pass_over_another_dish_is_listed_in_via(self):
        ev, _ = run([("A", 0.5), ("tray", 0.02), ("B", 0.04), ("tray", 0.02), ("C", 0.5)])
        (tr,) = transitions(ev)
        self.assertEqual((tr.aoi_or_from, tr.to), ("A", "C"))
        self.assertEqual(tr.via, "tray>B>tray")
        self.assertEqual(len(dwells(ev)), 2)

    def test_blink_shorter_than_BLINK_MAX_is_bridged(self):
        ev, sp = run([("A", 0.3), (None, 0.2), ("A", 0.3)])
        (d,) = dwells(ev)
        self.assertAlmostEqual(d.start, sp[0][0])
        self.assertAlmostEqual(d.end, sp[2][-1])
        self.assertEqual(d.n_samples, sum(len(s) for s in sp))
        self.assertEqual(d.n_on_aoi, len(sp[0]) + len(sp[2]))

    def test_long_gap_cuts_the_dwell(self):
        ev, sp = run([("A", 0.3), (None, 0.4), ("A", 0.3)])
        a1, a2 = dwells(ev)
        self.assertAlmostEqual(a1.end, sp[0][-1])
        self.assertAlmostEqual(a2.start, sp[2][0])
        self.assertEqual(transitions(ev), [])                # same dish: no transition

    def test_short_gap_with_another_dish_after_it(self):
        ev, sp = run([("A", 0.3), (None, 0.1), ("B", 0.3)])
        a, b = dwells(ev)
        self.assertAlmostEqual(a.end, sp[0][-1])
        self.assertAlmostEqual(b.start, sp[2][0])
        (tr,) = transitions(ev)
        self.assertEqual((tr.type, tr.via), ("saccade", "gap"))

    def test_unknown_counts_as_gap(self):
        ev, _ = run([("A", 0.3), ("unknown", 0.2), ("A", 0.3)])
        self.assertEqual(len(dwells(ev)), 1)
        ev, _ = run([("A", 0.3), ("unknown", 0.2), ("A", 0.3)], {"unknown_is_gap": False})
        self.assertEqual([d.aoi_or_from for d in dwells(ev, dishes_only=False)], ["A", "unknown", "A"])

    def test_candidate_continues_across_a_blink(self):
        """A run on B cut by a short blink still becomes a dwell starting at its first sample."""
        ev, sp = run([("A", 0.5), ("B", 0.04), (None, 0.1), ("B", 0.5)])
        a, b = dwells(ev)
        self.assertAlmostEqual(b.start, sp[1][0])

    def test_dwell_aois_dishes_only(self):
        ev, _ = run([("tray", 0.4), ("A", 0.5), ("none", 0.4)], {"dwell_aois": "dishes"})
        self.assertEqual([d.aoi_or_from for d in dwells(ev, dishes_only=False)], ["A"])

    def test_current_dwell(self):
        det = EventDetector(CFG, DISHES)
        for i in range(30):
            det.push(i * DT, "C")
        self.assertEqual(det.current(), ("C", 0.0))


if __name__ == "__main__":
    unittest.main()
