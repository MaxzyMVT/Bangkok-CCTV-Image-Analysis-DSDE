import unittest

import pandas as pd

from DataAnalysis.rain.onset_bus import class_effect, onset_hours, rain_onset

CLS = ["total", "car", "motorcycle"]


def row(cam, ts, ratio, rain, base=10.0, bus=2.0, weekend=False):
    ts = pd.Timestamp(ts)
    r = {"camera_id": cam, "hour_ts": ts, "hod": ts.hour, "weekend": weekend, "rain_mm": rain, "wet": rain >= 1.0,
         "bus": bus, "truck": 1.0}
    for c in CLS:
        r[c], r[c + "_base"] = base * ratio, base
    return r


class ClassEffectTest(unittest.TestCase):
    def test_bus_and_truck_get_a_matched_baseline(self):
        rows = []
        for cam in range(1, 11):
            rows += [row(cam, "2026-08-25 16:00", 0.8, 3.0, bus=3.0), row(cam, "2026-08-26 16:00", 1.0, 0.0, bus=2.0)]
        t = class_effect(pd.DataFrame(rows)).set_index("cls")
        self.assertAlmostEqual(t.loc["motorcycle", "effect_pct"], -20, delta=0.5)
        self.assertAlmostEqual(t.loc["bus", "effect_pct"], 50, delta=0.5)      # 3 buses vs a dry baseline of 2
        self.assertAlmostEqual(t.loc["truck", "effect_pct"], 0, delta=0.5)
        self.assertEqual(t.loc["bus", "n_wet_hours"], 10)
        self.assertEqual(set(t.index), {"motorcycle", "car", "bus", "truck", "total"})


class RainOnsetTest(unittest.TestCase):
    def setUp(self):
        rows = []
        for cam in range(1, 11):
            rows += [row(cam, "2026-08-25 14:00", 1.0, 0.0), row(cam, "2026-08-25 15:00", 0.9, 0.0),
                     row(cam, "2026-08-25 16:00", 0.7, 4.0), row(cam, "2026-08-25 17:00", 0.6, 2.0)]
        self.ch = pd.DataFrame(rows)

    def test_only_the_first_wet_hour_is_an_onset(self):
        on = onset_hours(self.ch)
        self.assertEqual(len(on), 10)
        self.assertTrue((on["hour_ts"] == pd.Timestamp("2026-08-25 16:00")).all())

    def test_offsets_read_the_hours_before_and_at_onset(self):
        t = rain_onset(self.ch).set_index(["offset_h", "cls"])
        self.assertAlmostEqual(t.loc[(-2, "motorcycle"), "effect_pct"], 0, delta=0.5)
        self.assertAlmostEqual(t.loc[(-1, "motorcycle"), "effect_pct"], -10, delta=0.5)
        self.assertAlmostEqual(t.loc[(0, "motorcycle"), "effect_pct"], -30, delta=0.5)
        self.assertEqual(t.loc[(0, "car"), "n_hours"], 10)

    def test_a_wet_hour_before_onset_is_left_out(self):
        ch = self.ch.copy()
        early = (ch["hour_ts"] == pd.Timestamp("2026-08-25 14:00")) & (ch["camera_id"] <= 3)
        ch.loc[early, ["rain_mm", "wet"]] = [2.0, True]           # cameras 1-3 had an earlier shower at 14:00
        t = rain_onset(ch).set_index(["offset_h", "cls"])
        self.assertEqual(t.loc[(-2, "motorcycle"), "n_hours"], 7)


if __name__ == "__main__":
    unittest.main()
