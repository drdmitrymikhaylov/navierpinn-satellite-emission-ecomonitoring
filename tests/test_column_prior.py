"""Pin the README section "The column as one more reading" to
results/column_prior_check.json, and check that file against
results/misspecification_check.json (the rows without a column must reproduce
the stored 2026-10-23 rows trial for trial) and against the stored per-trial
arrays (every summary recomputed).

Run:  python3 -m pytest tests/
Print the README table rows:  python3 tests/test_column_prior.py
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = " ".join((ROOT / "README.md").read_text().split())
COL = json.loads((ROOT / "results" / "column_prior_check.json").read_text())
MIS = json.loads((ROOT / "results" / "misspecification_check.json").read_text())

KEYS = ["none", "0.5", "0.3", "0.2", "0.1"]
LABELS = {"none": "none (the rows above)", "0.5": "± 50 %", "0.3": "± 30 %", "0.2": "± 20 %", "0.1": "± 10 %"}


def r0(v):
    """Round half up to an integer (Python's round() is half-to-even)."""
    return int(math.floor(v + 0.5))


def pct(v):
    p = v * 100.0
    return f"{p:.1f}" if abs(p - r0(p)) > 0.01 else f"{r0(p)}"


def interval(lo, hi):
    return f"[{lo:.2f}-{hi:.2f}]"


def rate(r):
    return f"{r['detected_rate_ratio_median']:.2f} {interval(r['detected_rate_ratio_p10'], r['detected_rate_ratio_p90'])}"


def cell(spacing):
    hits = [c for c in COL["cells"] if c["spacing_m"] == spacing]
    assert len(hits) == 1
    return hits[0]


def mis_cell(spacing):
    hits = [c for c in MIS["cells"] if c["spacing_m"] == spacing]
    assert len(hits) == 1
    return hits[0]


def row(c, key):
    rw = c["rows"][key]
    k, f = rw["known_class"], rw["fitted_class"]
    alone = "-" if key == "none" else interval(rw["column_alone_rate_ratio_p10"], rw["column_alone_rate_ratio_p90"])
    return (f"| {LABELS[key]} | {alone} | {r0(k['pos_err_median_m'])} m | {r0(k['pos_err_p90_m'])} m | {rate(k)} | "
            f"{f['class_chosen_counts']['D']} of 200 | {r0(f['pos_err_median_m'])} m | {r0(f['pos_err_p90_m'])} m | {rate(f)} |")


def median(a):
    s = sorted(a)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def percentile(a, p):
    """numpy's default (linear) percentile."""
    s = sorted(a)
    h = (len(s) - 1) * p / 100.0
    lo = math.floor(h)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def test_rows_without_a_column_reproduce_the_stored_rows():
    for spacing in (1000.0, 2000.0):
        c, m = cell(spacing), mis_cell(spacing)
        assert c["n_detected"] == m["n_detected"] and c["undetected_frac"] == m["undetected_frac"]
        for est, mkey in (("known_class", "D 3.0"), ("fitted_class", "fit class")):
            r, s = c["rows"]["none"][est], m["rows"][mkey]
            for field in ("pos_err_median_m", "pos_err_p90_m", "pos_err_within_100m_frac", "pos_err_within_500m_frac",
                          "detected_pos_err_median_m", "detected_rate_ratio_median", "detected_rate_ratio_p10",
                          "detected_rate_ratio_p90"):
                assert r[field] == s[field], (spacing, est, field, r[field], s[field])
        assert c["rows"]["none"]["fitted_class"]["class_chosen_counts"] == m["rows"]["fit class"]["class_chosen_counts"]
        pv = c["rows"]["none"]["fitted_class"]["paired_vs_known_class_no_column"]
        assert pv["worse_by_more_than_1m_frac"] == m["rows"]["fit class"]["paired_vs_correct"]["worse_by_more_than_1m_frac"]


def test_summaries_match_the_stored_trials():
    for spacing in (1000.0, 2000.0):
        c = cell(spacing)
        det = c["detected"]
        assert sum(det) == c["n_detected"] and len(det) == 200
        z = c["column_z"]
        for key in KEYS:
            rw = c["rows"][key]
            if key != "none":
                eps = rw["column_rel_error"]
                alone = [math.exp(eps * v) for v in z]
                assert round(percentile(alone, 10), 3) == rw["column_alone_rate_ratio_p10"]
                assert round(percentile(alone, 90), 3) == rw["column_alone_rate_ratio_p90"]
            for est in ("known_class", "fitted_class"):
                r = rw[est]
                p, rr = r["pos_err_m"], r["rate_ratio"]
                assert len(p) == 200 and len(rr) == 200
                assert abs(median(p) - r["pos_err_median_m"]) <= 0.1
                assert abs(percentile(p, 90) - r["pos_err_p90_m"]) <= 0.1
                assert round(sum(v <= 100.0 for v in p) / 200, 3) == r["pos_err_within_100m_frac"]
                rd = [v for v, d in zip(rr, det) if d]
                assert abs(median(rd) - r["detected_rate_ratio_median"]) <= 1.5e-3
                assert abs(percentile(rd, 10) - r["detected_rate_ratio_p10"]) <= 1.5e-3
                assert abs(percentile(rd, 90) - r["detected_rate_ratio_p90"]) <= 1.5e-3
                if est == "fitted_class":
                    cc = r["class_chosen"]
                    assert len(cc) == 200
                    assert r["class_chosen_counts"] == {k: cc.count(k) for k in "ABCDEF"}
                    assert sum(r["class_chosen_counts"].values()) == 200


def test_the_column_narrows_the_rate_and_the_class_at_2_km():
    c = cell(2000.0)
    counts = [c["rows"][k]["fitted_class"]["class_chosen_counts"]["D"] for k in KEYS]
    assert counts == sorted(counts) and counts[0] == 80 and counts[-1] == 180
    widths = [c["rows"][k]["fitted_class"]["detected_rate_ratio_p90"] - c["rows"][k]["fitted_class"]["detected_rate_ratio_p10"]
              for k in KEYS]
    assert widths == sorted(widths, reverse=True)
    # the combined rate is never wider than the column alone, and its 90th percentile sits below the column's
    for k in KEYS[1:]:
        rw = c["rows"][k]
        for est in ("known_class", "fitted_class"):
            r = rw[est]
            assert r["detected_rate_ratio_p90"] - r["detected_rate_ratio_p10"] <= (
                rw["column_alone_rate_ratio_p90"] - rw["column_alone_rate_ratio_p10"]) + 1e-9
            assert r["detected_rate_ratio_p90"] <= rw["column_alone_rate_ratio_p90"]
    # with the class fitted the lower end stays within 0.04 of the column's; the upper end is pulled down
    for k in KEYS[1:]:
        rw = c["rows"][k]
        f = rw["fitted_class"]
        assert abs(f["detected_rate_ratio_p10"] - rw["column_alone_rate_ratio_p10"]) <= 0.04, k
        if k != "0.1":
            assert rw["column_alone_rate_ratio_p90"] - f["detected_rate_ratio_p90"] >= 0.07, k
    assert "stays within 0.04 of the column's" in README
    # with the class known both ends move at +- 50 %
    k50 = c["rows"]["0.5"]["known_class"]
    assert k50["detected_rate_ratio_p10"] - c["rows"]["0.5"]["column_alone_rate_ratio_p10"] >= 0.15


def test_readme_tables_match_the_json():
    for spacing in (1000.0, 2000.0):
        c = cell(spacing)
        for key in KEYS:
            assert " ".join(row(c, key).split()) in README, (spacing, key, row(c, key))


def test_readme_prose_numbers():
    c1, c2 = cell(1000.0), cell(2000.0)
    # 2 km, class fitted: the true class and the rate interval, error by error
    f = {k: c2["rows"][k]["fitted_class"] for k in KEYS}
    assert [f[k]["class_chosen_counts"]["D"] for k in ("0.5", "0.3", "0.2", "0.1")] == [128, 155, 166, 180]
    assert "80 to 128, 155, 166 and 180 of 200" in README
    assert interval(f["0.5"]["detected_rate_ratio_p10"], f["0.5"]["detected_rate_ratio_p90"]) == "[0.45-1.28]"
    assert interval(f["0.1"]["detected_rate_ratio_p10"], f["0.1"]["detected_rate_ratio_p90"]) == "[0.87-1.12]"
    assert "[0.40-3.90] to [0.45-1.28]" in README
    assert f["0.5"]["class_chosen_counts"]["E"] == 51 and f["0.5"]["class_chosen_counts"]["C"] == 13
    assert "51 trials pick E and 13 pick C" in README
    assert f["0.1"]["class_chosen_counts"]["D"] == 180 and "wrong in 20 of 200" in README
    # 2 km, class known: the column moves the position too
    k = {key: c2["rows"][key]["known_class"] for key in KEYS}
    assert r0(k["none"]["pos_err_median_m"]) == 719 and r0(k["0.1"]["pos_err_median_m"]) == 527
    assert "719 m to 527 m" in README
    assert r0(k["none"]["pos_err_p90_m"]) == 1936 and r0(k["0.1"]["pos_err_p90_m"]) == 1508 and "1936 to 1508 m" in README
    assert pct(k["none"]["pos_err_within_500m_frac"]) == "40" and pct(k["0.1"]["pos_err_within_500m_frac"]) == "49.5"
    assert "40 % to 49.5 %" in README
    better = [pct(k[key]["paired_vs_known_class_no_column"]["better_by_more_than_1m_frac"]) for key in KEYS[1:]]
    worse = [pct(k[key]["paired_vs_known_class_no_column"]["worse_by_more_than_1m_frac"]) for key in KEYS[1:]]
    assert better == ["49", "57.5", "60", "61"] and worse == ["33.5", "29", "32", "33"]
    assert "better on 49-61 % of the trials and worse on 29-33.5 %" in README
    # 2 km: the towers' own rate reading is worth about a 20-30 % column
    assert interval(k["none"]["detected_rate_ratio_p10"], k["none"]["detected_rate_ratio_p90"]) == "[0.71-1.27]"
    assert interval(k["0.1"]["detected_rate_ratio_p10"], k["0.1"]["detected_rate_ratio_p90"]) == "[0.87-1.11]"
    assert interval(c2["rows"]["0.1"]["column_alone_rate_ratio_p10"], c2["rows"]["0.1"]["column_alone_rate_ratio_p90"]) == "[0.86-1.12]"
    assert "[0.87-1.11] with the class known and [0.87-1.12] with it fitted, against [0.86-1.12]" in README
    assert interval(c2["rows"]["0.5"]["column_alone_rate_ratio_p10"], c2["rows"]["0.5"]["column_alone_rate_ratio_p90"]) == "[0.48-1.78]"
    assert interval(k["0.5"]["detected_rate_ratio_p10"], k["0.5"]["detected_rate_ratio_p90"]) == "[0.67-1.21]"
    assert "[0.48-1.78] to [0.67-1.21]" in README
    # the 21 undetected trials at 2 km
    assert c2["n_trials"] - c2["n_detected"] == 21 and "21 trials" in README
    u = lambda r: interval(r["undetected_rate_ratio_p10"], r["undetected_rate_ratio_p90"])  # noqa: E731
    assert u(k["none"]) == "[0.74-1.92]" and u(f["none"]) == "[0.31-5.00]"
    assert u(f["0.5"]) == "[0.50-1.47]" and u(f["0.1"]) == "[0.88-1.14]"
    assert "[0.74-1.92] with the class known and [0.31-5.00] with it fitted" in README
    assert "[0.50-1.47] at ± 50 % and [0.88-1.14] at ± 10 %" in README
    # 1 km: the class fit no longer needs the column; a 10 % column still moves the position
    g = {key: c1["rows"][key]["fitted_class"] for key in KEYS}
    assert [g[key]["class_chosen_counts"]["D"] for key in KEYS] == [177, 182, 192, 196, 200]
    assert "177 to 182, 192, 196 and 200 of 200" in README
    assert interval(g["none"]["detected_rate_ratio_p10"], g["none"]["detected_rate_ratio_p90"]) == "[0.90-1.15]"
    assert interval(g["0.1"]["detected_rate_ratio_p10"], g["0.1"]["detected_rate_ratio_p90"]) == "[0.92-1.07]"
    assert "[0.90-1.15] to [0.92-1.07]" in README
    h = {key: c1["rows"][key]["known_class"] for key in KEYS}
    assert r0(h["none"]["pos_err_median_m"]) == 113 and r0(h["0.1"]["pos_err_median_m"]) == 107 and "113 to 107 m" in README
    meds = [r0(h[key]["pos_err_median_m"]) for key in ("0.5", "0.3", "0.2")]
    assert meds == [118, 115, 119] and "118, 115 and 119 m" in README
    assert interval(h["none"]["detected_rate_ratio_p10"], h["none"]["detected_rate_ratio_p90"]) == "[0.90-1.09]"
    assert interval(c1["rows"]["0.1"]["column_alone_rate_ratio_p10"], c1["rows"]["0.1"]["column_alone_rate_ratio_p90"]) == "[0.89-1.14]"
    assert "[0.89-1.14]" in README


if __name__ == "__main__":
    for spacing in (1000.0, 2000.0):
        print(f"\n{spacing:.0f} m spacing")
        for key in KEYS:
            print(row(cell(spacing), key))
    c2 = cell(2000.0)
    print("\n2 km undetected-trial rate intervals:")
    for key in KEYS:
        rw = c2["rows"][key]
        print(key, "known", interval(rw["known_class"]["undetected_rate_ratio_p10"], rw["known_class"]["undetected_rate_ratio_p90"]),
              "fitted", interval(rw["fitted_class"]["undetected_rate_ratio_p10"], rw["fitted_class"]["undetected_rate_ratio_p90"]),
              "E/C", rw["fitted_class"]["class_chosen_counts"]["E"], rw["fitted_class"]["class_chosen_counts"]["C"])
    for spacing in (1000.0, 2000.0):
        c = cell(spacing)
        print(f"\n{spacing:.0f} m known class, paired vs no column: better / worse / within 500 m")
        for key in KEYS:
            k = c["rows"][key]["known_class"]
            pv = k["paired_vs_known_class_no_column"]
            print(key, pct(pv["better_by_more_than_1m_frac"]), pct(pv["worse_by_more_than_1m_frac"]), pct(k["pos_err_within_500m_frac"]))
