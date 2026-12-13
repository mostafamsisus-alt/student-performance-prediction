"""Compare score prediction with pass/fail classification on synthetic records."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import classification_report, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURES = ["Hours_Study", "Activities", "Sleep_Hours"]


def evaluate(data):
    x, y = data[FEATURES], data.Score
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y >= 60
    )
    scores = LinearRegression().fit(x_train, y_train).predict(x_test)
    classifier = make_pipeline(StandardScaler(), LogisticRegression())
    classifier.fit(x_train, y_train >= 60)
    passed = classifier.predict(x_test)
    metrics = {
        "test_rows": len(y_test),
        "baseline_mse": mean_squared_error(y_test, [y_train.mean()] * len(y_test)),
        "mse": mean_squared_error(y_test, scores),
        "r2": r2_score(y_test, scores),
        "classification": classification_report(
            y_test >= 60, passed, target_names=["fail", "pass"], output_dict=True,
            zero_division=0
        ),
    }
    return metrics, y_test, scores


if __name__ == "__main__":
    results, actual, predicted = evaluate(pd.read_csv(ROOT / "students.csv"))
    report = json.dumps(results, indent=2)
    print(report)
    (ROOT / "metrics.json").write_text(report + "\n", encoding="utf8")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot([20, 100], [20, 100], "--", color="#8a95a0", label="Perfect prediction")
    ax.scatter(actual, predicted, s=58, color="#087875", alpha=.8)
    ax.set(title="Score predictions on 20 held-out synthetic records",
           xlabel="Actual score", ylabel="Predicted score")
    ax.legend(frameon=False)
    fig.savefig(ROOT / "results.png", dpi=150)
