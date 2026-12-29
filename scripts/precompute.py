"""Build the Ministral 3 8B LR Average lookup from the original arXiv v7 HTML."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from lxml import html

from extract import ALL_ATTENTION_FUNCTIONS, MODELS, full_layers, load_model

MODEL = "mistralai/Ministral-3-8B-Base-2512"
WEIGHTS = Path("results/weights/average") / f"{MODEL.split('/')[-1]}.npz"


def math_offsets(math):
    """Match rendered MathML symbols to their positions in $TeX$, even when scripts swap order."""
    symbols = {"cdot": "⋅", "times": "×", "in": "∈", "infty": "∞", "alpha": "α",
               "beta": "β", "pi": "π", "epsilon": "ε", "min": "min", "max": "max", "_": "_"}
    positions = defaultdict(deque)
    for m in re.finditer(r"\\([a-zA-Z]+|_)|[^{}^_~\s]", math.get("alttext")):
        glyph = symbols.get(m[1], "") if m[1] else m[0]
        for c in glyph:
            positions[c].append([m.start() + 1, m.end() + 1])

    offsets = []
    for leaf in math.xpath(".//mi|.//mo|.//mn|.//mtext"):
        glyph = unicodedata.normalize("NFKC", leaf.text or "").replace("−", "-")
        points = [positions[c].popleft() for c in glyph if c not in "\u200b\u2061"]
        offsets.append([points[0][0], points[-1][1]] if points else None)
    assert not any(positions.values())
    return offsets


def paragraphs(path, formulas):
    paper = html.fromstring(Path(path).read_text(encoding="utf-8")).find_class("ltx_document")[0]
    paper.get_element_by_id("p1").drop_tree()  # Permissions notice in the demo footer.
    for cls in ("ltx_title", "ltx_note", "ltx_figure", "ltx_table", "ltx_tabular", "ltx_bibliography"):
        for el in list(paper.find_class(cls)):
            el.drop_tree()
    for el in paper.iter():
        parents = list(el.iterancestors())
        abstract = el.tag == "p" and any("ltx_abstract" in x.classes for x in parents)
        if (abstract or "ltx_para" in el.classes) and not any("ltx_para" in x.classes for x in parents):
            for math in el.xpath('.//math[@alttext]'):
                formulas[math.get("id")] = math_offsets(math)
                math.text = "$" + math.get("alttext") + "$"
                for child in list(math):
                    math.remove(child)
            text = " ".join(el.text_content().split())
            if text:
                yield el.get("id"), text


def prepare(path, tokenizer):
    formulas = {}
    names, texts = zip(*paragraphs(path, formulas))
    text = "\n\n".join(texts)
    enc = tokenizer.encode(text)
    assert max(map(ord, text)) <= 0xffff  # Python and browser UTF-16 offsets agree.
    ends, pos = [], 0
    for p in texts:
        spans = [(a - pos, min(len(p), b - pos)) for (a, b), special in
                 zip(enc.offsets, enc.special_tokens_mask)
                 if not special and a < b and b > pos and a < pos + len(p)]
        assert [a for a, _ in spans] == [0] + [b for _, b in spans[:-1]]
        assert spans[-1][1] == len(p)
        ends.append([b for _, b in spans])
        pos += len(p) + 2
    counts = list(map(len, ends))
    assert len(names) == 66 and len(enc.ids) == sum(counts) + 1 == 5484
    assert enc.special_tokens_mask[0] and min(counts) > 0
    assert sum(n * (n + 1) // 2 for n in counts[1:]) == 277501
    index = dict(ids=names, ends=ends, formulas=formulas, sha256=hashlib.sha256(text.encode()).hexdigest())
    return enc.ids, index


def capture_layer(q, k, scale, future, bounds):
    """Mean attention to each paragraph for every query token and head."""
    heads, length, d = q.shape
    grouped = q.reshape(k.size(0), -1, d)
    logits = torch.bmm(grouped.float(), k.float().transpose(1, 2)).view(heads, length, length)
    logits.mul_(scale).masked_fill_(future, -torch.inf)
    attention = logits.softmax(-1)
    return torch.stack([attention[:, :, a:b].mean(-1) for a, b in bounds], dim=-1).permute(1, 2, 0)


def rank(scores):
    """Rank earlier paragraphs by span length, then starting token."""
    prefix = torch.cat([torch.zeros_like(scores[:1]), scores.cumsum(0)])
    # Dividing by the selection length would scale every candidate equally.
    return torch.cat([(prefix[n:] - prefix[:-n]).argmax(-1)
                      for n in range(1, len(prefix))]).byte()


def fit_average(config, features, offsets, targets):
    """Fit the same LR Average model as the pooling evaluation and keep its weights."""
    from evaluate_pooling import fit

    labels = np.zeros(offsets[-1], dtype=np.int8)
    labels[offsets[:-1] + targets] = 1
    assert len(labels) == 286936 and labels.sum() == 6000
    heads = [(l + 1, h) for l in full_layers(config) for h in range(config.num_attention_heads)]
    assert features.shape == (len(labels), len(heads))
    scaler, regression = fit(features, labels)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(WEIGHTS, heads=heads, mean=scaler.mean_, scale=scaler.scale_,
             average=regression.coef_[0], average_intercept=regression.intercept_[0])


@torch.inference_mode()
def compute(model, ids, counts):
    layers = full_layers(model.config)
    heads = model.config.num_attention_heads
    with np.load(WEIGHTS) as w:
        assert np.array_equal(w["heads"], [(l + 1, h) for l in layers for h in range(heads)])
        # Centering and the intercept add the same constant to every candidate.
        coeff = torch.as_tensor(w["average"] / w["scale"], device=model.device).view(len(layers), heads)
    offsets = np.cumsum([1, *counts]).tolist()  # Skip BOS in candidates, keep it in softmax.
    bounds = list(zip(offsets, offsets[1:]))
    future = torch.ones((len(ids), len(ids)), dtype=torch.bool, device=model.device).triu_(1)
    scores = torch.zeros((len(ids), len(counts)), device=model.device, dtype=torch.float64)
    native = ALL_ATTENTION_FUNCTIONS["sdpa"]
    seen = []

    def capture(module, query, key, value, attention_mask=None, **kwargs):
        assert module.layer_idx == layers[len(seen)] and not kwargs.get("sliding_window")
        means = capture_layer(query[0], key[0], kwargs["scaling"], future, bounds)
        scores.add_(means.double() @ coeff[len(seen)])
        seen.append(module.layer_idx)
        return native(module, query, key, value, attention_mask, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = capture
    try:
        model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = native
    assert seen == layers and torch.isfinite(scores).all()
    for i, (a, b) in enumerate(bounds[1:], 1):
        winners = rank(scores[a:b, :i]).cpu().numpy()
        assert len(winners) == counts[i] * (counts[i] + 1) // 2 and winners.max() < i
        yield winners.tobytes()


def load():
    path = snapshot_download(MODEL, revision=MODELS[MODEL], allow_patterns=[
        "config.json", "tokenizer.json", "model*.safetensors", "model*.index.json"])
    return load_model(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper")
    parser.add_argument("--train", help="Refit LR Average from train.jsonl.gz before scoring")
    args = parser.parse_args()
    model, tokenizer = load()
    ids, index = prepare(args.paper, tokenizer)
    if args.train:
        from evaluate_pooling import features
        from extract import load_split

        x, offsets, targets = features(model, tokenizer, load_split(args.train, "train"), "train")
        fit_average(model.config, x["average"], offsets, targets)
    data = b"".join(compute(model, ids, list(map(len, index["ends"]))))
    Path("demo/highlights.bin").write_bytes(data)
    Path("demo/tokens.json").write_text(json.dumps(index, separators=(",", ":")) + "\n")
