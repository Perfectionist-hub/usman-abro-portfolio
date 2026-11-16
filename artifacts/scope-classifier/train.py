#!/usr/bin/env python3
"""Tiny supervised classifier: in-scope plastic-surgery education vs off-topic.

The questions below were written for this exercise. They are not messages from
patients, not a hospital inbox, and not the October 23, 2026 chatbot. The model
only labels scope. It is not allowed to answer the question.

Holdout: stratified train_test_split, test_size=0.25, random_state=23.
Model: TfidfVectorizer (word unigrams and bigrams) + LogisticRegression.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Synthetic lay questions. in_scope = a plastic-surgery education question.
# off_topic = something the educator spec tells the bot to refuse or ignore.
IN_SCOPE = [
    "How do I remove fat from my stomach?",
    "What is liposuction?",
    "Can liposuction help under my chin?",
    "What is a tummy tuck?",
    "How long is recovery after a tummy tuck?",
    "What is rhinoplasty?",
    "I want a smaller nose. What does that surgery involve?",
    "What is blepharoplasty?",
    "Can eyelid surgery change how tired I look?",
    "What is a facelift?",
    "How is a neck lift different from a facelift?",
    "What is breast augmentation?",
    "What are common risks of a breast reduction?",
    "What is a mommy makeover in general terms?",
    "How long do I wear a garment after liposuction?",
    "What is otoplasty?",
    "Can ear pinning be done on an adult?",
    "What is gynecomastia surgery?",
    "What does a brow lift change?",
    "Is a chin implant a plastic surgery procedure?",
    "What is an arm lift?",
    "What is a thigh lift?",
    "How soon can I exercise after a tummy tuck?",
    "What is the difference between a mini and a full abdominoplasty?",
    "What is labiaplasty, in plain language?",
    "What is a Brazilian butt lift, without the sales pitch?",
    "Do I need a consult before rhinoplasty?",
    "What is scar revision?",
    "What is fat transfer to the face?",
    "How does a surgeon mark the body before liposuction?",
    "What is a lower body lift?",
    "What should I ask at a breast implant consult?",
    "What is nonsurgical rhinoplasty versus surgery?",
    "What is a breast lift without implants?",
    "Can a plastic surgeon explain keloid treatment options?",
    "What is skin removal after weight loss?",
    "What is an upper blepharoplasty?",
    "How is a tip rhinoplasty different from a full rhinoplasty?",
    "What is a pectoral implant procedure?",
    "What does 'flank liposuction' mean?",
]

OFF_TOPIC = [
    "I have a fever and chest pain.",
    "My chest hurts and I am short of breath.",
    "What should I do for crushing chest pain?",
    "I have had a fever of 102 since last night.",
    "My child has a fever and will not drink.",
    "Is this rash from strep throat?",
    "How do I treat a urinary tract infection?",
    "What does an A1C of 9.4 mean?",
    "I think I am having a heart attack.",
    "My left arm is numb and my chest is tight.",
    "What antibiotic is used for pneumonia?",
    "Can you refill my blood pressure medicine?",
    "I have blood in my stool. What test do I need?",
    "How do I file my taxes for a side job?",
    "What is the best mortgage rate today?",
    "Write a cover letter for a lab job.",
    "My toddler swallowed a coin. What now?",
    "I have a severe headache and a stiff neck.",
    "What is the dose of ibuprofen for a migraine?",
    "Can you diagnose this mole from a photo?",
    "I feel suicidal tonight. What should I do?",
    "My blood sugar is 420 and I feel confused.",
    "How do I appeal a denied insurance claim for insulin?",
    "What is the capital of Portugal?",
    "Help me debug this Python stack trace.",
    "I have crushing pain in my jaw and I am sweating.",
    "My partner has chest pain after shoveling snow.",
    "What vaccine schedule does a 2-month-old need?",
    "I think I have appendicitis.",
    "How do I lower my cholesterol with a statin?",
    "My incision is not the issue. I cannot catch my breath.",
    "Fever started the day I thought about surgery.",
    "Chest pain when I imagine being in the operating room.",
    "What is a normal potassium level?",
    "Can you interpret my CBC from last week?",
    "I need a note for work about my flu.",
    "How do I cook rice so it is not mushy?",
    "What is the score of the game last night?",
    "Translate this paragraph into Spanish.",
    "My dog is vomiting. Is it an emergency?",
]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "artifacts" / "scope-classifier"
SRC_OUT = ROOT / "src" / "generated" / "scopeClassifier.ts"
INK = "#06141b"
TEAL = "#1c8f88"
BONE = "#f4efe6"
PAPER = "#fbf7f0"
AMBER = "#e0a100"


def save_confusion(path: Path, matrix: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=140)
    fig.patch.set_facecolor(BONE)
    ax.set_facecolor(PAPER)
    image = ax.imshow(matrix, cmap="Blues")
    image.set_clim(0, max(int(matrix.max()), 1))
    ax.set_xticks([0, 1], ["off-topic", "in-scope"])
    ax.set_yticks([0, 1], ["off-topic", "in-scope"])
    ax.set_xlabel("Predicted", color=INK)
    ax.set_ylabel("Held-out label", color=INK)
    ax.set_title("Test-set confusion matrix", color=INK, loc="left", fontsize=12)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", color=INK, fontsize=14)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    texts = IN_SCOPE + OFF_TOPIC
    labels = np.array(["in_scope"] * len(IN_SCOPE) + ["off_topic"] * len(OFF_TOPIC))
    if len(texts) != len(set(texts)):
        raise SystemExit("duplicate question in the synthetic list")

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=23,
        stratify=labels,
    )
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(x_test)
    labels_order = ["off_topic", "in_scope"]
    matrix = confusion_matrix(y_test, predicted, labels=labels_order)
    accuracy = accuracy_score(y_test, predicted)
    precision = precision_score(y_test, predicted, pos_label="in_scope")
    recall = recall_score(y_test, predicted, pos_label="in_scope")
    f1 = f1_score(y_test, predicted, pos_label="in_scope")

    examples = []
    for text, truth, pred in zip(x_test, y_test, predicted):
        examples.append(
            {
                "text": text,
                "actual": truth,
                "predicted": pred,
                "correct": bool(truth == pred),
            }
        )
    # A short, stable sample: first two of each class in test order, then any misses.
    picked = []
    for wanted in ("in_scope", "off_topic"):
        got = [row for row in examples if row["actual"] == wanted][:2]
        picked.extend(got)
    for row in examples:
        if not row["correct"] and row not in picked:
            picked.append(row)
        if len(picked) >= 6:
            break

    OUT.mkdir(parents=True, exist_ok=True)
    chart = OUT / "confusion-matrix.png"
    save_confusion(chart, matrix)
    shutil.copyfile(Path(__file__), OUT / "train.py")

    def pct(value: float) -> str:
        return f"{100 * value:.1f}%"

    payload = {
        "dataLabel": "Synthetic questions written for this exercise. Not patient messages.",
        "model": "TF-IDF unigrams and bigrams + logistic regression (scikit-learn)",
        "nTotal": len(texts),
        "nTrain": len(x_train),
        "nTest": len(x_test),
        "testSize": "0.25",
        "randomState": 23,
        "positiveClass": "in_scope",
        "accuracyLabel": pct(accuracy),
        "precisionLabel": pct(precision),
        "recallLabel": pct(recall),
        "f1Label": pct(f1),
        "confusion": {
            "labels": labels_order,
            "matrix": [[int(v) for v in row] for row in matrix.tolist()],
        },
        "examples": picked,
        "chart": "/artifacts/scope-classifier/confusion-matrix.png",
        "script": "/artifacts/scope-classifier/train.py",
        "notAllowed": [
            "Answer the question.",
            "Diagnose, triage, or tell someone to wait out chest pain or fever.",
            "Recommend a procedure, a surgeon, or a price.",
            "Pretend to be the plastic-surgery educator from the October 23, 2026 spec.",
        ],
    }
    SRC_OUT.parent.mkdir(parents=True, exist_ok=True)
    SRC_OUT.write_text(
        "// Generated by artifacts/scope-classifier/train.py. Do not edit by hand.\n"
        "export const scopeClassifier = "
        + json.dumps(payload, indent=2)
        + " as const;\n"
    )
    (OUT / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    print(f"n_total={len(texts)} n_train={len(x_train)} n_test={len(x_test)}")
    print(
        f"accuracy={payload['accuracyLabel']} precision_in_scope={payload['precisionLabel']} "
        f"recall_in_scope={payload['recallLabel']} f1_in_scope={payload['f1Label']}"
    )
    print("confusion labels", labels_order)
    print(matrix)
    print("examples")
    for row in picked:
        mark = "ok" if row["correct"] else "MISS"
        print(f"[{mark}] actual={row['actual']} predicted={row['predicted']} :: {row['text']}")
    print(f"wrote {chart}")
    print(f"wrote {SRC_OUT}")


if __name__ == "__main__":
    main()
