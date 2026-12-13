# Student performance prediction

How well can study hours, sleep and activities predict a score? How often does a separate classifier miss a passing student? This small Python experiment compares those questions on the same 80/20 stratified split (seed 42).

![Actual and predicted scores](results.png)

| Held-out metric | Result |
| --- | ---: |
| Mean-score baseline MSE | 182.32 |
| Linear regression MSE | 14.64 |
| Linear regression R² | 0.919 |
| Logistic regression accuracy | 80% |
| Recall for students who pass | 60% |

The classifier caught 6 of 10 passes and all 10 failures. A single accuracy figure hides those four missed passes. See [metrics.json](metrics.json) for the full report.

## Reproduce with Python 3.11 or 3.12

    python -m pip install -r requirements.txt
    python train.py
    python -m unittest

The script writes metrics.json and results.png. Standardization is fitted inside the classification pipeline on training rows only. A score of 60 or higher counts as passing.

## Data and limits

The 100 synthetic rows in students.csv reproduce a classroom exercise using NumPy RandomState(42). Independent integer draws for study hours (1–8), activities (1–3), and sleep (5–8) feed a linear formula of 8 × study + 2 × activities + 3 × sleep plus integer noise from −5 through 5. That formula favors linear regression. These results cannot establish causation or support decisions about real students.
