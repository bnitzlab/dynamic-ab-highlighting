"""Compare Sum and Average logistic regressions on the original masked citations."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extract import extract, full_layers, load_model, load_split, prepare


def features(model, tokenizer, rows, split):
    layers = full_layers(model.config)
    heads = len(layers) * model.config.num_attention_heads
    examples = [paper["examples"][i] for paper, i in rows]
    offsets = np.cumsum([0] + [e["source"] for e in examples])
    targets = np.array([e["target"] for e in examples])
    sums = np.empty((offsets[-1], heads), dtype=np.float32)
    lengths = np.empty((offsets[-1], 1), dtype=np.float32)
    start = time.monotonic()
    for n, (paper, i) in enumerate(rows):
        ids, queries, paragraphs, _, _ = prepare(paper, i, tokenizer)
        a, b = offsets[n:n + 2]
        sums[a:b], = extract(model, ids, queries, paragraphs, layers, sum_only=True)
        lengths[a:b, 0] = list(map(len, paragraphs))
        if (n + 1) % 100 == 0 or n == 0:
            print(split, n + 1, "examples in", round(time.monotonic() - start, 1), "s", flush=True)
    assert np.isfinite(sums).all() and 0 <= sums.min() and 0 < sums.max() <= 1.0001
    assert lengths.min() >= 1
    return {"sum": sums, "average": sums / lengths}, offsets, targets


def fit(x, y):
    regression = make_pipeline(StandardScaler(copy=False),
                               LogisticRegression(C=0.01, tol=1e-7, max_iter=1500))
    return regression.fit(x, y)


def evaluate(regression, x, offsets, targets):
    logits = regression.decision_function(x)
    assert np.isfinite(logits).all()
    picks = [logits[a:b].argmax() for a, b in zip(offsets, offsets[1:])]
    return np.asarray(picks) == targets


def compare(get_features):
    x, offsets, targets = get_features("train")
    y = np.zeros(offsets[-1], dtype=np.int8)
    y[offsets[:-1] + targets] = 1
    assert len(y) == 286936 and y.sum() == 6000
    print("Training pairs and heads", x["sum"].shape, flush=True)

    # Fit on CPU while the GPU extracts test features. No test data enters either fit.
    with ThreadPoolExecutor(max_workers=2) as pool:
        fits = {name: pool.submit(fit, data, y) for name, data in x.items()}
        test_x, offsets, targets = get_features("test")
        assert len(targets) == 2000 and offsets[-1] == 95883
    hits = {}
    for name, future in fits.items():
        regression = future.result()
        iterations = regression[-1].n_iter_[0]
        hits[name] = evaluate(regression, test_x[name], offsets, targets)
        print(name, iterations, "iterations", hits[name].sum(), "of", len(targets),
              f"{hits[name].mean():.2%}", flush=True)
    print("Both correct", (hits["sum"] & hits["average"]).sum())


def main(checkpoint, train_path, test_path):
    rows = {"train": load_split(train_path, "train"), "test": load_split(test_path, "test")}
    model, tokenizer = load_model(checkpoint)
    compare(lambda split: features(model, tokenizer, rows[split], split))


if __name__ == "__main__":
    main(*sys.argv[1:])
