"""Evaluate the original NumPy classifier using standard classification metrics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from Classifier import Classifier


def read_data(path):
    df = pd.read_csv(path)
    if df.shape[1] < 2 or df.columns[-1] != "label":
        raise ValueError("CSV must have numeric feature columns followed by label.")
    return df.iloc[:, :-1].to_numpy(dtype=float), df["label"].to_numpy()


def stratified_split(y, seed=0):
    """Original project split: first of four shuffled per-class folds is test."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(4)]
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        for i, chunk in enumerate(np.array_split(idx, 4)):
            folds[i].append(chunk)
    folds = [np.sort(np.concatenate(f)) for f in folds]
    return np.sort(np.concatenate(folds[1:])), folds[0]


def demo_data():
    """Independent synthetic example, not a recreation of the course dataset."""
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (1500, 3))
    y = np.argmax(np.column_stack((X[:, 0]*X[:, 1], X[:, 2]**2 - .3,
                                  -X[:, 0]*X[:, 1])), axis=1)
    return X, y


def evaluate(X_train, y_train, X_test, y_test, epochs=2000):
    A = Classifier.preprocess(X_train)
    B = Classifier.preprocess(X_test)
    model = Classifier(epochs=epochs).fit(A, y_train)
    pred = model.predict(B)
    train_pred = model.predict(A)
    print(f"Rows: train={len(y_train)}, test={len(y_test)}; expanded features={A.shape[1]}")
    print(f"Weighted F1 (standard): {f1_score(y_test, pred, average='weighted', zero_division=0):.4f}")
    print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"Macro F1: {f1_score(y_test, pred, average='macro', zero_division=0):.4f}")
    print(f"Training weighted F1: {f1_score(y_train, train_pred, average='weighted', zero_division=0):.4f}")
    print(f"Legacy course F1 (prediction-weighted): {f1_score(pred, y_test, average='weighted', zero_division=0):.4f}")
    print(classification_report(y_test, pred, digits=4, zero_division=0))
    print("Confusion matrix (true rows, predicted columns):")
    print(confusion_matrix(y_test, pred, labels=np.unique(np.r_[y_test, pred])))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", type=Path, help="Full course CSV, split deterministically")
    group.add_argument("--train", type=Path, help="Existing training CSV; requires --test")
    group.add_argument("--demo", action="store_true", help="Run on independently generated synthetic data")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()
    if bool(args.test) != bool(args.train):
        parser.error("--train and --test must be supplied together")
    epochs = args.epochs if args.epochs is not None else (100 if args.demo else 2000)
    if epochs < 1:
        parser.error("--epochs must be positive")
    if args.train:
        X_train, y_train = read_data(args.train)
        X_test, y_test = read_data(args.test)
    else:
        X, y = demo_data() if args.demo else read_data(args.data)
        train, test = stratified_split(y, args.split_seed)
        X_train, y_train, X_test, y_test = X[train], y[train], X[test], y[test]
    if args.demo:
        print("Synthetic smoke demo; these scores are NOT course-project results.")
    evaluate(X_train, y_train, X_test, y_test, epochs)


if __name__ == "__main__":
    main()
