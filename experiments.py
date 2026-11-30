"""Reproduce selected feature-map experiments from the academic project."""
import argparse
import itertools
import numpy as np
from sklearn.metrics import f1_score
import Classifier as core
from evaluate import read_data, stratified_split

CONFIGS = {
    "A": (4, None),
    "B": (4, ((0, 2, 4, 5, 6, 8), 5)),
    "C": (4, (core.TOP8, 5)),
    "D": (3, (core.TOP8, 4)),
    "D9": (3, (tuple(range(9)), 4)),
    "D7": (3, ((0, 2, 4, 5, 6, 7, 8), 4)),
}


def terms_for_config(name):
    base, extra = CONFIGS[name]
    terms = [t for d in range(1, base+1)
             for t in itertools.combinations_with_replacement(range(10), d)]
    if extra:
        subset, degree = extra
        terms.extend(itertools.combinations_with_replacement(sorted(subset), degree))
    return tuple(terms)


def run(X, y, config, epochs, seed, l2, alpha):
    if X.shape[1] != 10 or not np.isfinite(X).all():
        raise ValueError("These tuned maps require the original finite 10-feature data.")
    tr, te = stratified_split(y, seed)
    terms = terms_for_config(config)
    # Separate expansion, with standardization fitted exclusively on training rows.
    A = core._expand(X[tr], terms, np.float32)
    B = core._expand(X[te], terms, np.float32)
    if A is None or B is None:
        raise OverflowError("Feature expansion overflowed; rescale raw inputs.")
    clf = core.Classifier(epochs=epochs, l2=l2, alpha=alpha, seed=0).fit(A, y[tr])
    p = clf.predict(B)
    q = clf.predict(A)
    def wf(a, b):
        return f1_score(a, b, average="weighted", zero_division=0)
    print(f"{config}: columns={len(terms)}, epochs={epochs}, split_seed={seed}, "
          f"train_f1={wf(y[tr], q):.4f}, test_f1={wf(y[te], p):.4f}, "
          f"legacy_test_f1={wf(p, y[te]):.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data")
    p.add_argument("--configs", nargs="+", choices=CONFIGS, default=["A", "D"])
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--l2", type=float, default=1e-5)
    p.add_argument("--alpha", type=float, default=0)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    X, y = read_data(args.data)
    for config in args.configs:
        for seed in args.seeds:
            run(X, y, config, args.epochs, seed, args.l2, args.alpha)


if __name__ == "__main__":
    main()
