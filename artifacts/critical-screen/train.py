#!/usr/bin/env python3
"""Critical-value callback screen on synthetic laboratory panels.

Generates adult chemistry and hematology rows, labels a callback when any
analyte crosses a cutoff chosen for this exercise, then flips a share of
near-cutoff labels so the task is not a pure copy of the rule. Compares a
small PyTorch multilayer perceptron with a logistic-regression baseline.

The panels are synthetic. They are not UI Health records and not a clinical
device. Rerun from the repository root:

    python3 artifacts/critical-screen/train.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "artifacts" / "critical-screen"
GENERATED = ROOT / "src" / "generated" / "criticalScreen.ts"

SEED = 20261206
N = 4000
TEST_SIZE = 0.25
EPOCHS = 80
NEAR_FLIP = 0.45
FEATURES = [
    "Potassium (mmol/L)",
    "Sodium (mmol/L)",
    "Glucose (mg/dL)",
    "Hemoglobin (g/dL)",
    "Platelets (×10³/µL)",
    "Creatinine (mg/dL)",
]

# Cutoffs chosen for this exercise. They are in the range of published adult
# critical limits, and they are not a hospital policy.
CUTOFFS = [
    {"analyte": "Potassium", "rule": "< 2.8 or > 6.2 mmol/L"},
    {"analyte": "Sodium", "rule": "< 120 or > 160 mmol/L"},
    {"analyte": "Glucose", "rule": "< 40 or > 450 mg/dL"},
    {"analyte": "Hemoglobin", "rule": "< 7.0 g/dL"},
    {"analyte": "Platelets", "rule": "< 30 or > 1000 ×10³/µL"},
    {"analyte": "Creatinine", "rule": "> 7.0 mg/dL"},
]


def sample_panels(rng: np.random.Generator, n: int) -> np.ndarray:
    typical = rng.random(n) < 0.78
    potassium = np.where(typical, rng.normal(4.2, 0.35, n), rng.normal(4.4, 1.45, n))
    sodium = np.where(typical, rng.normal(140, 2.4, n), rng.normal(138, 14, n))
    glucose = np.where(typical, rng.normal(96, 14, n), rng.lognormal(np.log(120), 0.65, n))
    hemoglobin = np.where(typical, rng.normal(13.6, 1.15, n), rng.normal(11.2, 2.8, n))
    platelets = np.where(typical, rng.normal(245, 48, n), rng.normal(190, 160, n))
    creatinine = np.where(typical, rng.normal(0.95, 0.18, n), rng.lognormal(np.log(1.2), 0.75, n))
    panels = np.column_stack(
        [
            np.clip(potassium, 1.6, 8.5),
            np.clip(sodium, 105, 175),
            np.clip(glucose, 25, 700),
            np.clip(hemoglobin, 4.5, 18.5),
            np.clip(platelets, 8, 1300),
            np.clip(creatinine, 0.3, 12),
        ]
    )
    return panels.astype(np.float64)


def rule_label(x: np.ndarray) -> np.ndarray:
    k, na, glu, hgb, plt, cr = x.T
    return (
        (k < 2.8)
        | (k > 6.2)
        | (na < 120)
        | (na > 160)
        | (glu < 40)
        | (glu > 450)
        | (hgb < 7.0)
        | (plt < 30)
        | (plt > 1000)
        | (cr > 7.0)
    )


def near_cutoff(x: np.ndarray) -> np.ndarray:
    k, na, glu, hgb, plt, cr = x.T
    return (
        ((np.abs(k - 2.8) <= 0.3) | (np.abs(k - 6.2) <= 0.3))
        | ((np.abs(na - 120) <= 3) | (np.abs(na - 160) <= 3))
        | ((np.abs(glu - 40) <= 12) | (np.abs(glu - 450) <= 25))
        | (np.abs(hgb - 7.0) <= 0.4)
        | ((np.abs(plt - 30) <= 12) | (np.abs(plt - 1000) <= 60))
        | (np.abs(cr - 7.0) <= 0.7)
    )


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def pack_metrics(y_true: np.ndarray, y_pred: np.ndarray, near: np.ndarray) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    near_n = int(near.sum())
    near_acc = float(accuracy_score(y_true[near], y_pred[near])) if near_n else None
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracyLabel": pct(float(accuracy_score(y_true, y_pred))),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "precisionLabel": pct(float(precision_score(y_true, y_pred, zero_division=0))),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "recallLabel": pct(float(recall_score(y_true, y_pred, zero_division=0))),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1Label": pct(float(f1_score(y_true, y_pred, zero_division=0))),
        "confusion": matrix,
        "nearN": near_n,
        "nearAccuracy": near_acc,
        "nearAccuracyLabel": pct(near_acc) if near_acc is not None else "—",
    }


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(6, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 8),
            torch.nn.ReLU(),
            torch.nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main() -> None:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    panels = sample_panels(rng, N)
    labels = rule_label(panels).astype(np.int64)
    near = near_cutoff(panels)
    flip = near & (rng.random(N) < NEAR_FLIP)
    labels = np.where(flip, 1 - labels, labels)

    idx = np.arange(N)
    train_idx, test_idx = train_test_split(
        idx,
        test_size=TEST_SIZE,
        random_state=23,
        stratify=labels,
    )
    x_train, x_test = panels[train_idx], panels[test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]
    near_test = near[test_idx]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std == 0, 1, std)
    z_train = (x_train - mean) / std
    z_test = (x_test - mean) / std

    logistic = LogisticRegression(max_iter=400, class_weight="balanced", random_state=23)
    logistic.fit(z_train, y_train)
    logistic_pred = logistic.predict(z_test)

    pos = max(int(y_train.sum()), 1)
    neg = max(int(len(y_train) - y_train.sum()), 1)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    xt = torch.tensor(z_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    xv = torch.tensor(z_test, dtype=torch.float32)
    yv = torch.tensor(y_test, dtype=torch.float32)

    train_losses: list[float] = []
    val_losses: list[float] = []
    batch = 128
    for _epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(xt.shape[0])
        total = 0.0
        seen = 0
        for start in range(0, xt.shape[0], batch):
            take = order[start : start + batch]
            opt.zero_grad()
            loss = loss_fn(model(xt[take]), yt[take])
            loss.backward()
            opt.step()
            total += float(loss.item()) * take.shape[0]
            seen += int(take.shape[0])
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(xv), yv)
        train_losses.append(total / seen)
        val_losses.append(float(val.item()))

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(xv)).numpy()
    mlp_pred = (prob >= 0.5).astype(np.int64)

    mlp_metrics = pack_metrics(y_test, mlp_pred, near_test)
    logistic_metrics = pack_metrics(y_test, logistic_pred, near_test)

    examples = []
    # Prefer misses, then a correct callback and a correct routine.
    order_examples = np.argsort(np.abs(prob - 0.5))
    misses = [i for i in order_examples if mlp_pred[i] != y_test[i]]
    hits_pos = [i for i in order_examples if mlp_pred[i] == y_test[i] == 1]
    hits_neg = [i for i in order_examples if mlp_pred[i] == y_test[i] == 0]
    chosen = (misses[:3] + hits_pos[:1] + hits_neg[:1])[:5]
    for i in chosen:
        row = {
            "values": [round(float(v), 2) for v in x_test[i]],
            "actual": "callback" if int(y_test[i]) == 1 else "routine",
            "predicted": "callback" if int(mlp_pred[i]) == 1 else "routine",
            "probability": round(float(prob[i]), 3),
            "nearCutoff": bool(near_test[i]),
            "correct": bool(mlp_pred[i] == y_test[i]),
        }
        examples.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    GENERATED.parent.mkdir(parents=True, exist_ok=True)

    ink = "#06141b"
    teal = "#1c8f88"
    amber = "#e0a100"
    bone = "#f4efe6"

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    ax.plot(range(1, EPOCHS + 1), train_losses, color=teal, label="Training loss", linewidth=2)
    ax.plot(range(1, EPOCHS + 1), val_losses, color=amber, label="Held-out loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE with logits")
    ax.set_title("Neural net loss on synthetic panels")
    ax.legend(frameon=False)
    ax.set_facecolor(bone)
    fig.patch.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color("#d4cbb8")
    fig.tight_layout()
    fig.savefig(OUT / "training-curve.png")
    plt.close(fig)

    matrix = np.array(mlp_metrics["confusion"])
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=140)
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Routine", "Callback"])
    ax.set_yticks([0, 1], ["Routine", "Callback"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Held-out label")
    ax.set_title("Neural net, held-out panels")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(matrix[r, c]), ha="center", va="center", color=ink, fontsize=14)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "confusion-matrix.png")
    plt.close(fig)

    payload = {
        "dataLabel": "Synthetic panels generated in train.py. Not UI Health records.",
        "seed": SEED,
        "n": N,
        "nTrain": int(len(train_idx)),
        "nTest": int(len(test_idx)),
        "testSize": str(TEST_SIZE),
        "randomState": 23,
        "epochs": EPOCHS,
        "architecture": "Linear 6→16, ReLU, Linear 16→8, ReLU, Linear 8→1",
        "loss": "BCEWithLogitsLoss, positive-class weight = train negatives / positives",
        "threshold": 0.5,
        "nearFlip": NEAR_FLIP,
        "features": FEATURES,
        "cutoffs": CUTOFFS,
        "callbackRate": float(labels.mean()),
        "callbackRateLabel": pct(float(labels.mean())),
        "nearRate": float(near.mean()),
        "nearRateLabel": pct(float(near.mean())),
        "flipped": int(flip.sum()),
        "mlp": mlp_metrics,
        "logistic": logistic_metrics,
        "examples": examples,
        "finalTrainLoss": round(train_losses[-1], 4),
        "finalValLoss": round(val_losses[-1], 4),
        "charts": {
            "curve": "/artifacts/critical-screen/training-curve.png",
            "matrix": "/artifacts/critical-screen/confusion-matrix.png",
        },
        "script": "/artifacts/critical-screen/train.py",
    }
    (OUT / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    # The page imports this module. Keep it generated, not hand-edited.
    GENERATED.write_text(
        "/* Generated by artifacts/critical-screen/train.py. Do not edit by hand. */\n"
        f"export const criticalScreen = {json.dumps(payload, indent=2)} as const\n"
    )
    script_copy = OUT / "train.py"
    script_copy.write_text(Path(__file__).read_text())
    print(json.dumps({
        "nTest": payload["nTest"],
        "callbackRate": payload["callbackRateLabel"],
        "mlp": payload["mlp"]["accuracyLabel"],
        "mlpF1": payload["mlp"]["f1Label"],
        "mlpNear": payload["mlp"]["nearAccuracyLabel"],
        "logistic": payload["logistic"]["accuracyLabel"],
        "logisticNear": payload["logistic"]["nearAccuracyLabel"],
        "nearN": payload["mlp"]["nearN"],
    }, indent=2))


if __name__ == "__main__":
    main()
