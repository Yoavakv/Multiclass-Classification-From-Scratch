# Multiclass Classification from Scratch

**Yoav Akirav** | Machine Learning | Academic group project (portfolio edition)

A six-class classifier built from scratch in NumPy. The project explores how polynomial feature engineering can make multinomial logistic regression capture nonlinear decision boundaries without using a library learning algorithm.

## Project overview

- 40,000 observations, 10 numerical features and 6 classes.
- 615 engineered features: 285 degree 1–3 monomials and 330 selective degree-4 monomials.
- Training-only standardization, numerically stable softmax, cross-entropy gradients, L2 regularization and mini-batch Adam.
- Final model: 2,000 epochs, batch size 512, initial learning rate 0.003, cosine decay, L2 1e-5 and uniform class weights.
- NumPy implements the learning algorithm; pandas loads CSV files and scikit-learn is used only for evaluation metrics.

## Model selection

The original report recorded baseline weighted F1 scores of 0.375 (perceptron), 0.504 (raw-feature softmax), 0.575 (Gaussian Naive Bayes), 0.621 (KNN) and 0.670 (decision tree). These exploratory baseline results are historical, not independently rerun; their implementations were not supplied. The final polynomial model is the implementation included here.

## Results

Re-run of the original 2,000-epoch model on the supplied seed-0 split; standard weighted F1 uses true class support. The original report quoted legacy F1 0.8366 and accuracy 0.8365.

| Metric | Score |
|---|---:|
| Standard weighted F1 | 0.8365 |
| Accuracy | 0.8365 |
| Macro F1 | 0.7137 |
| Standard training F1 | 0.8861 |
| Legacy course F1 | 0.8366 |

The original report recorded a course F1 of **0.8366**. The original evaluation called `f1_score(predictions, y_true, average="weighted")`, so predicted class counts determined the weights. The portfolio evaluator reports the standard true-support-weighted F1 and the historical convention separately. The split was used during model selection; it is not an independent external test.

![Historical convergence across epoch budgets](results/epoch_comparison.png)

The chart uses historical experiment logs, averaged across three split seeds, not newly rerun sweeps. See the [technical report](technical_report.pdf) for per-class results, matched-budget comparisons and limitations. In particular, class 4 has only 78 examples across the entire dataset.

## Repository structure

| Path | Purpose |
|---|---|
| `Classifier.py` | Original NumPy model and deterministic polynomial expansion |
| `evaluate.py` | Standalone evaluation and synthetic demo |
| `experiments.py` | Reproduce selected feature-map, epoch and regularization comparisons |
| `technical_report.pdf` | Corrected portfolio report |
| `results/` | Historical experiment CSV, convergence chart and rerun metrics JSON |
| `requirements.txt` | Tested dependency versions |

## Run locally

Tested with Python 3.13. From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment (Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`), then:

```bash
python -m pip install -r requirements.txt
python evaluate.py --demo
```

The demo creates an independent synthetic three-class dataset and verifies that training and evaluation work without the course dataset. Its scores are not the project results.

### Original data (authorized local copy only)

The course CSV files are intentionally not distributed because their redistribution permission is unverified. Place your authorized full file in the local `data/` directory as `train_data1.csv` (original upload: `train_data1(2).csv`). The expected columns are `f0` through `f9`, in order, followed by `label`. The original stratified split uses seed 0 and yields 29,997 training and 10,003 validation rows.

```bash
python evaluate.py --data data/train_data1.csv
```

Alternatively place the original split files locally and run:

```bash
python evaluate.py --train data/train_split.csv --test data/test_split.csv
```

Training for 2,000 epochs can take several minutes; use `--epochs 20` for a shorter functional check (not a comparable benchmark). To rerun selected tuning experiments:

```bash
python experiments.py data/train_data1.csv --configs A D9 D --epochs 800 --seeds 0 1 2
```

`results/experiment_results.csv` combines the four supplied historical sweeps. `legacy_*` uses predicted class support, `standard_test_f1` uses true class support. Timings were omitted because some recorded runs were interrupted or affected by machine delays. Some configurations appear in more than one experiment; compare matched epoch budgets and seeds.

## Limitations

- Severe class imbalance; weighted F1 alone is insufficient. Use macro F1 and class-level metrics.
- Feature selection and hyperparameters were tuned on repeated splits of this dataset. No independent final benchmark is available.
- The feature map for 10 inputs is dataset-specific. For other widths the implementation uses a generic polynomial map with a 5,000-column target budget (raw features retained if wider).
- Standardization is training-only; the original stateless non-finite-value fallback imputes each batch using its own column means. It was not used on the supplied data, which has no missing values. A production pipeline should fit imputation on training data only.

This portfolio edition preserves the original learning algorithm and updates its evaluation and documentation. It represents collaborative academic work, not a sole-authored project. No course dataset or instructor grading material is included.
