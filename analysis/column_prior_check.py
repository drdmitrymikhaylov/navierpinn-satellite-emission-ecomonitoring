"""The column as one more reading: what a measured total buys the tower grid.

The 2026-10-23 check (misspecification_check.py) found that at 2 km tower
spacing the readings do not tell the stability class (true class picked in 80
of 200 trials) and so do not tell the rate within a factor of three either way
(10th-90th percentile 0.40-3.90), and said that number "has to come from a met
measurement or from the satellite column". This script prices the second
option. A column instrument sees the vertically integrated plume; integrated
across the wind it reads Q/u whatever the stability class, because every class
spreads the same mass. With the wind speed known (as everywhere on the page)
that is a reading of the rate with the instrument's relative error. The script
re-runs the 1 km and 2 km cells (sigma = 1 ug/m3, class D, 3 m/s, 10 kg/h, 200
trials) with the same seeds as before - the rows without a column reproduce
the stored 2026-10-23 rows trial for trial - and hands the estimator, besides
the tower readings, one reading of the total with a lognormal relative error
of 50, 30, 20 or 10 %. The estimator is the same maximum-likelihood grid
search, with the column entering as a Gaussian prior on the rate (sd = error x
reading), so the rate at every candidate position is a ridge estimate in
closed form and the objective is SS / sigma^2 + ((q - q_col) / s_col)^2. Two
estimators per row: the class known (what the column buys when the weather is
known) and the class fitted from A-F by the smallest penalised objective (what
it buys when it is not). The column noise is drawn from a separate stream, one
standard normal per trial scaled by the error, so the rows are paired across
errors as well as across estimators.

Writes results/column_prior_check.json.
Run:  python3 analysis/column_prior_check.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from plume_localisation import plume_unit, rotate, sensor_grid  # noqa: E402

OUT = ROOT / "results" / "column_prior_check.json"

TRUE_CLS, TRUE_U, Q_TRUE, SIGMA_N, N_TRIALS = "D", 3.0, 10.0, 1.0, 200
CELLS = [(1000.0, 0), (2000.0, 3)]  # (spacing, seed) as in plume_localisation.main()
FIT_CLASSES = ["A", "B", "C", "D", "E", "F"]
COLUMN_ERRORS = [None, 0.5, 0.3, 0.2, 0.1]  # None = no column reading (the 2026-10-23 rows)
COLUMN_SEED_OFFSET = 1000


def _ml_prior_on_grid(readings, sx, sy_, theta, u, cls, cx, cy, q_col, s_col):
    """Penalised ML over candidate positions; rate in closed form (ridge) at every candidate.

    objective = SS / sigma_n^2 + ((q - q_col) / s_col)^2.  With s_col None the prior term is
    absent and this is plume_localisation._ml_on_grid exactly (sigma_n = 1).
    """
    inv_n2 = 1.0 / SIGMA_N ** 2
    inv_s2 = 0.0 if s_col is None else 1.0 / s_col ** 2
    q_col = 0.0 if s_col is None else q_col
    best = (np.inf, 0.0, 0.0, 0.0)
    chunk = 2000
    for i in range(0, cx.size, chunk):
        ccx = cx[i : i + chunk][:, None]
        ccy = cy[i : i + chunk][:, None]
        dx, dy = rotate(sx[None, :] - ccx, sy_[None, :] - ccy, theta)
        m = plume_unit(dx, dy, u, cls)  # (ncand, nsens), per kg/h
        mm = np.sum(m * m, axis=1)
        mc = np.sum(m * readings[None, :], axis=1)
        num = mc * inv_n2 + q_col * inv_s2
        den = mm * inv_n2 + inv_s2
        qhat = np.where(den > 0, np.maximum(num, 0.0) / np.maximum(den, 1e-30), 0.0)
        obj = np.sum((readings[None, :] - qhat[:, None] * m) ** 2, axis=1) * inv_n2 + (qhat - q_col) ** 2 * inv_s2
        j = int(np.argmin(obj))
        if obj[j] < best[0]:
            best = (float(obj[j]), float(ccx[j, 0]), float(ccy[j, 0]), float(qhat[j]))
    return best


def localise_prior(readings, sx, sy_, theta, u, cls, spacing, coarse_res, fine_res, q_col, s_col):
    """Same coarse-to-fine grids as plume_localisation.localise; returns (objective, x, y, q)."""
    lim = spacing
    g = np.arange(-lim, lim + coarse_res / 2, coarse_res)
    cx, cy = np.meshgrid(g, g, indexing="ij")
    _, x1, y1, _ = _ml_prior_on_grid(readings, sx, sy_, theta, u, cls, cx.ravel(), cy.ravel(), q_col, s_col)
    w = 2 * coarse_res
    gx = np.arange(x1 - w, x1 + w + fine_res / 2, fine_res)
    gy = np.arange(y1 - w, y1 + w + fine_res / 2, fine_res)
    fx, fy = np.meshgrid(gx, gy, indexing="ij")
    return _ml_prior_on_grid(readings, sx, sy_, theta, u, cls, fx.ravel(), fy.ravel(), q_col, s_col)


def q(a, p):
    return round(float(np.percentile(a, p)), 3)


def err_key(eps):
    return "none" if eps is None else f"{eps:.1f}"


def summarise(pos, rate, det, base_pos, base_rate, cls=None):
    p, r, d = np.array(pos), np.array(rate), np.array(pos) - base_pos
    row = {
        "pos_err_median_m": round(float(np.median(p)), 1),
        "pos_err_p90_m": round(float(np.percentile(p, 90)), 1),
        "pos_err_within_100m_frac": round(float(np.mean(p <= 100.0)), 3),
        "pos_err_within_500m_frac": round(float(np.mean(p <= 500.0)), 3),
        "detected_pos_err_median_m": round(float(np.median(p[det])), 1),
        "detected_rate_ratio_median": q(r[det], 50),
        "detected_rate_ratio_p10": q(r[det], 10),
        "detected_rate_ratio_p90": q(r[det], 90),
        "all_rate_ratio_p10": q(r, 10),
        "all_rate_ratio_p90": q(r, 90),
        "undetected_rate_ratio_p10": q(r[~det], 10) if (~det).any() else None,
        "undetected_rate_ratio_p90": q(r[~det], 90) if (~det).any() else None,
        "paired_vs_known_class_no_column": {
            "worse_by_more_than_1m_frac": round(float(np.mean(d > 1.0)), 3),
            "better_by_more_than_1m_frac": round(float(np.mean(d < -1.0)), 3),
            "identical_within_1m_frac": round(float(np.mean(np.abs(d) <= 1.0)), 3),
            "max_abs_pos_diff_m": round(float(np.max(np.abs(d))), 3),
            "rate_over_known_median": q(r[det] / base_rate[det], 50),
        },
        "pos_err_m": [round(float(v), 1) for v in p],
        "rate_ratio": [round(float(v), 4) for v in r],
    }
    if cls is not None:
        c = np.array(cls)
        row["class_chosen_counts"] = {k: int(np.sum(c == k)) for k in FIT_CLASSES}
        row["class_chosen_counts_detected"] = {k: int(np.sum(c[det] == k)) for k in FIT_CLASSES}
        row["correct_class_frac"] = round(float(np.mean(c == TRUE_CLS)), 3)
        row["class_chosen"] = list(c)
    return row


def run_cell(spacing: float, seed: int, t0: float) -> dict:
    rng = np.random.default_rng(seed)
    rng_col = np.random.default_rng(COLUMN_SEED_OFFSET + seed)
    sx, sy_ = sensor_grid(spacing, 12000.0)
    coarse_res = spacing / 20.0
    fine_res = max(5.0, spacing / 200.0)
    keys = [err_key(e) for e in COLUMN_ERRORS]
    known = {k: {"pos": [], "rate": []} for k in keys}
    fitted = {k: {"pos": [], "rate": [], "cls": []} for k in keys}
    detected, z_col = [], []
    for t in range(N_TRIALS):
        x0 = rng.uniform(-spacing / 2, spacing / 2)
        y0 = rng.uniform(-spacing / 2, spacing / 2)
        theta = rng.uniform(0, 2 * np.pi)
        dx, dy = rotate(sx - x0, sy_ - y0, theta)
        clean = Q_TRUE * plume_unit(dx, dy, TRUE_U, TRUE_CLS)
        readings = clean + rng.normal(0.0, SIGMA_N, size=clean.shape)
        detected.append(bool(clean.max() >= 3.0 * SIGMA_N))
        z = float(rng_col.normal())  # one standard normal per trial, scaled by the column error
        z_col.append(z)
        for eps, k in zip(COLUMN_ERRORS, keys):
            if eps is None:
                q_col, s_col = None, None
            else:
                q_col = Q_TRUE * float(np.exp(eps * z))  # lognormal relative error
                s_col = eps * q_col
            _, xh, yh, qh = localise_prior(readings, sx, sy_, theta, TRUE_U, TRUE_CLS, spacing, coarse_res, fine_res, q_col, s_col)
            known[k]["pos"].append(float(np.hypot(xh - x0, yh - y0)))
            known[k]["rate"].append(float(qh / Q_TRUE))
            best = (np.inf, None, None, None, None)
            for cls_est in FIT_CLASSES:
                obj, xh, yh, qh = localise_prior(readings, sx, sy_, theta, TRUE_U, cls_est, spacing, coarse_res, fine_res, q_col, s_col)
                if obj < best[0]:
                    best = (obj, cls_est, xh, yh, qh)
            fitted[k]["cls"].append(best[1])
            fitted[k]["pos"].append(float(np.hypot(best[2] - x0, best[3] - y0)))
            fitted[k]["rate"].append(float(best[4] / Q_TRUE))
        if (t + 1) % 25 == 0:
            print(f"d={spacing:5.0f} trial {t + 1}/{N_TRIALS} ({time.time() - t0:.0f}s)", flush=True)
    det = np.array(detected)
    base_pos = np.array(known["none"]["pos"])
    base_rate = np.array(known["none"]["rate"])
    z = np.array(z_col)
    rows = {}
    for eps, k in zip(COLUMN_ERRORS, keys):
        rows[k] = {
            "column_rel_error": eps,
            "column_alone_rate_ratio_p10": None if eps is None else q(np.exp(eps * z), 10),
            "column_alone_rate_ratio_p90": None if eps is None else q(np.exp(eps * z), 90),
            "known_class": summarise(known[k]["pos"], known[k]["rate"], det, base_pos, base_rate),
            "fitted_class": summarise(fitted[k]["pos"], fitted[k]["rate"], det, base_pos, base_rate, fitted[k]["cls"]),
        }
    return {
        "spacing_m": spacing,
        "seed": seed,
        "n_sensors": int(sx.size),
        "n_trials": N_TRIALS,
        "n_detected": int(det.sum()),
        "undetected_frac": round(1.0 - float(det.mean()), 3),
        "detected": [bool(v) for v in det],
        "column_z": [round(float(v), 6) for v in z],
        "rows": rows,
    }


def main() -> None:
    t0 = time.time()
    out = {
        "truth": {"stability": TRUE_CLS, "u_m_s": TRUE_U, "q_true_kg_h": Q_TRUE, "sigma_n_ug_m3": SIGMA_N,
                  "n_trials": N_TRIALS,
                  "note": "same seeds as plume_localisation.py / misspecification_check.py for these cells; "
                          "column reading q_col = Q exp(eps z), z ~ N(0,1) from default_rng(1000 + seed), "
                          "prior sd = eps q_col; rows paired across errors and estimators"},
        "column_errors": [e for e in COLUMN_ERRORS if e is not None],
        "cells": [],
    }
    for spacing, seed in CELLS:
        cell = run_cell(spacing, seed, t0)
        out["cells"].append(cell)
        for k, row in cell["rows"].items():
            for est in ("known_class", "fitted_class"):
                r = row[est]
                extra = f"  D {r['class_chosen_counts']['D']:3d}/200" if est == "fitted_class" else "          "
                print(f"d={spacing:5.0f} col {k:>4} {est:12s}: med {r['pos_err_median_m']:7.1f} m  p90 {r['pos_err_p90_m']:7.1f}"
                      f"  <100m {r['pos_err_within_100m_frac']:.3f}  rate {r['detected_rate_ratio_median']:.3f}"
                      f" [{r['detected_rate_ratio_p10']:.3f},{r['detected_rate_ratio_p90']:.3f}]"
                      f"  all [{r['all_rate_ratio_p10']:.3f},{r['all_rate_ratio_p90']:.3f}]{extra}"
                      f"  worse {r['paired_vs_known_class_no_column']['worse_by_more_than_1m_frac']:.3f}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
