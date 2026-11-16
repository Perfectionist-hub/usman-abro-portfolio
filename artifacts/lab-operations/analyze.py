#!/usr/bin/env python3
"""Synthetic clinical-lab operations table and a short statistical summary.

This is not a UI Health extract, not an Epic report, and not a measurement
Muhammad Usman Abro produced in the laboratory. Every row is drawn here.

Generator (numpy Generator, seed 20261116, n = 2,400):
  test type    probability   base turnaround (minutes)
  CBC          0.34          45
  BMP          0.28          55
  Urinalysis   0.16          40
  Blood culture 0.10         180
  Coagulation  0.12          70
  shift        probability   P(labeling discrepancy)
  Day          0.46          0.028
  Evening      0.32          0.041
  Night        0.22          0.086

Turnaround minutes = round(base * exp(Normal(0, 0.18))), clipped to at least 10.
Those bases are generator settings so the table has a shape a lab director
would recognize. They are not turnaround targets from any hospital.

The comparison is a Pearson chi-square test of labeling discrepancy by shift
(scipy.stats.chi2_contingency on the 3 x 2 table).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

SEED = 20261116
N = 2400
TEST_TYPES = ["CBC", "BMP", "Urinalysis", "Blood culture", "Coagulation"]
TEST_P = [0.34, 0.28, 0.16, 0.10, 0.12]
TAT_BASE = {
    "CBC": 45,
    "BMP": 55,
    "Urinalysis": 40,
    "Blood culture": 180,
    "Coagulation": 70,
}
SHIFTS = ["Day", "Evening", "Night"]
SHIFT_P = [0.46, 0.32, 0.22]
DISC_P = {"Day": 0.028, "Evening": 0.041, "Night": 0.086}

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "artifacts" / "lab-operations"
SRC_OUT = ROOT / "src" / "generated" / "labOperations.ts"
INK = "#06141b"
TEAL = "#1c8f88"
BONE = "#f4efe6"
PAPER = "#fbf7f0"
AMBER = "#e0a100"


def build_frame(rng: np.random.Generator) -> pd.DataFrame:
    test_type = rng.choice(TEST_TYPES, size=N, p=TEST_P)
    shift = rng.choice(SHIFTS, size=N, p=SHIFT_P)
    noise = rng.normal(0.0, 0.18, size=N)
    base = np.array([TAT_BASE[t] for t in test_type], dtype=float)
    turnaround = np.maximum(10, np.rint(base * np.exp(noise))).astype(int)
    discrepancy = np.array(
        [int(rng.random() < DISC_P[s]) for s in shift],
        dtype=int,
    )
    return pd.DataFrame(
        {
            "specimen_id": [f"SYN-{i:04d}" for i in range(1, N + 1)],
            "test_type": test_type,
            "shift": shift,
            "turnaround_minutes": turnaround,
            "labeling_discrepancy": discrepancy,
        }
    )


def rate_row(group: pd.DataFrame) -> dict:
    n = int(len(group))
    k = int(group["labeling_discrepancy"].sum())
    return {
        "n": n,
        "discrepancies": k,
        "rate": k / n,
        "rateLabel": f"{100 * k / n:.1f}%",
    }


def style_ax(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, color=INK, loc="left", fontsize=12, pad=10)
    ax.set_ylabel(ylabel, color=INK)
    ax.tick_params(colors=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.set_facecolor(PAPER)
    ax.yaxis.grid(True, color="#d4cbb8", linewidth=0.6)
    ax.set_axisbelow(True)


def save_bars(path: Path, labels, values, title: str, ylabel: str, color: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=140)
    fig.patch.set_facecolor(BONE)
    bars = ax.bar(labels, values, color=color, edgecolor=INK, linewidth=0.6, width=0.72)
    style_ax(ax, title, ylabel)
    ymax = max(values) if len(values) else 1
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.03,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=9,
        )
    ax.set_ylim(0, ymax * 1.18)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(SEED)
    frame = build_frame(rng)
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "specimens.csv"
    frame.to_csv(csv_path, index=False)
    shutil.copyfile(Path(__file__), OUT / "analyze.py")

    by_shift = []
    for shift in SHIFTS:
        row = rate_row(frame.loc[frame["shift"] == shift])
        row["shift"] = shift
        by_shift.append(row)

    by_test = []
    for test in TEST_TYPES:
        part = frame.loc[frame["test_type"] == test, "turnaround_minutes"]
        median = float(part.median())
        q1 = float(part.quantile(0.25))
        q3 = float(part.quantile(0.75))
        by_test.append(
            {
                "testType": test,
                "n": int(part.shape[0]),
                "median": median,
                "q1": q1,
                "q3": q3,
                "medianLabel": f"{median:.0f}",
                "iqrLabel": f"{q1:.0f}–{q3:.0f}",
            }
        )

    counts = (
        frame.groupby(["shift", "labeling_discrepancy"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=SHIFTS, columns=[0, 1], fill_value=0)
    )
    chi2, p_value, dof, _expected = chi2_contingency(counts.values)
    total_disc = int(frame["labeling_discrepancy"].sum())
    night = next(row for row in by_shift if row["shift"] == "Night")
    day = next(row for row in by_shift if row["shift"] == "Day")
    comparison = (
        f"Night-shift labeling discrepancies were {night['discrepancies']} of {night['n']} "
        f"specimens ({night['rateLabel']}), against {day['discrepancies']} of {day['n']} "
        f"on the day shift ({day['rateLabel']}). Pearson chi-square test of "
        f"labeling discrepancy by shift: chi-square = {chi2:.2f}, df = {int(dof)}, "
        f"p = {p_value:.4g}."
    )

    discrepancy_png = OUT / "discrepancy-by-shift.png"
    tat_png = OUT / "tat-by-test.png"
    save_bars(
        discrepancy_png,
        [row["shift"] for row in by_shift],
        [100 * row["rate"] for row in by_shift],
        "Labeling discrepancies by shift",
        "Discrepancy rate (%)",
        TEAL,
    )
    save_bars(
        tat_png,
        [row["testType"] for row in by_test],
        [row["median"] for row in by_test],
        "Median turnaround by test type",
        "Median minutes",
        AMBER,
    )

    payload = {
        "dataLabel": "Synthetic. Generated in analyze.py. Not UI Health records.",
        "seed": SEED,
        "n": N,
        "discrepancies": total_disc,
        "discrepancyRateLabel": f"{100 * total_disc / N:.1f}%",
        "byShift": by_shift,
        "byTest": by_test,
        "chiSquare": round(float(chi2), 2),
        "degreesOfFreedom": int(dof),
        "pValueLabel": f"{p_value:.4g}",
        "testName": "Pearson chi-square test of labeling discrepancy by shift",
        "comparison": comparison,
        "charts": {
            "discrepancy": "/artifacts/lab-operations/discrepancy-by-shift.png",
            "tat": "/artifacts/lab-operations/tat-by-test.png",
        },
        "files": {
            "csv": "/artifacts/lab-operations/specimens.csv",
            "script": "/artifacts/lab-operations/analyze.py",
        },
    }

    SRC_OUT.parent.mkdir(parents=True, exist_ok=True)
    SRC_OUT.write_text(
        "// Generated by artifacts/lab-operations/analyze.py. Do not edit by hand.\n"
        "export const labOperations = "
        + json.dumps(payload, indent=2)
        + " as const;\n"
    )
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    print(f"n={N}")
    print(f"discrepancies={total_disc} rate={payload['discrepancyRateLabel']}")
    print("shift,n,discrepancies,rate")
    for row in by_shift:
        print(f"{row['shift']},{row['n']},{row['discrepancies']},{row['rateLabel']}")
    print("test,n,median,iqr")
    for row in by_test:
        print(f"{row['testType']},{row['n']},{row['medianLabel']},{row['iqrLabel']}")
    print(
        f"chi-square={payload['chiSquare']} df={payload['degreesOfFreedom']} p={payload['pValueLabel']}"
    )
    print(comparison)
    print(f"wrote {csv_path}")
    print(f"wrote {discrepancy_png}")
    print(f"wrote {tat_png}")
    print(f"wrote {SRC_OUT}")


if __name__ == "__main__":
    main()
