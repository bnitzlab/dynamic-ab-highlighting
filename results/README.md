# Citation recovery results

**Ministral 3 14B recovered 1,431 of 2,000 masked citations (71.55%)** with a logistic regression combining Top Five and Token Coverage. Sum recovered 1,430 (71.50%) with half as many features.

## Evaluation

The [test set](../data/README.md) contains 2,000 references from 862 papers held out from training. Given a sentence with one citation removed, each method picks one earlier paragraph.

**Accuracy** is the percentage of selections for which the method picks the paragraph the author cited. We also report [accuracy by citation distance](#accuracy-by-citation-distance). Whether the same paragraph would help a reader is a separate question.

### Baselines

**Claude Haiku 5.5 recovered 775 of 2,000 citations (38.75%)**, the best baseline result. Ministral 3 14B’s mixed regression recovered 656 more citations, a gap of 32.80 percentage points.

| Baseline | How it picks a paragraph | Correct | Accuracy |
|---|---|---:|---:|
| Uniform random | Draw uniformly from all earlier paragraphs. | 51 | 2.55% |
| Previous paragraph | Pick the paragraph immediately before the one containing the selection. | 134 | 6.70% |
| Random numbered statement | Draw uniformly from earlier numbered statements that occupy one paragraph. | 359 | 17.95% |
| Nearest numbered statement | Pick the most recent such statement. | 498 | 24.90% |
| BM25 | Rank earlier paragraphs by how closely their words and symbols match the masked sentence. | 480 | 24.00% |
| Claude Haiku 5.5 | Ask which earlier paragraph would most help the reader understand the selection. | **775** | **38.75%** |

### LLM baseline

We send one independent request per selection to Claude Haiku 5.5 (`anthropic/claude-haiku-5.5`) through OpenRouter, with Anthropic as the provider and thinking disabled. The system prompt gives no hint that a citation was removed.

```text
You are assisting a reader in understanding a scientific paper.

The reader has highlighted a passage marked by <selection> tags.

Which earlier paragraph would be most helpful for the reader
to revisit in order to understand the highlighted passage?

Return only the paragraph ID as JSON.
```

The user message numbers every earlier paragraph from zero in reading order. It then includes the unnumbered source paragraph through the end of the selection, wraps the masked passage in `<selection>…</selection>`, and repeats the final instruction. We omit the dataset's `is_numbered_statement` flags and give no examples.

The [evaluation script](../scripts/evaluate_llm.py) constrains the response to a JSON object such as `{"id":"8"}`. The only allowed IDs are those of earlier paragraphs. We allow up to 32 output tokens and compare the returned ID with the author's original citation. Invalid answers count as misses. All 2,000 responses were valid. Since the model and training setup both differ, the comparison with Ministral cannot isolate the effect of using attention.

## Accuracy by model and method

We compare seven [scoring methods](#scoring-methods) across nine [models](#models). The first two columns of scores use one attention head each. The five logistic regressions (LR) use all full-attention heads, with coefficients and normalization statistics fitted on the 6,000 training references. Bold marks the best result in each column.

| Model | Top Five | Token Coverage | LR Top Five | LR Coverage | LR Mixed | LR Sum | LR Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5 0.8B | 30.50% | 27.80% | 35.40% | 40.10% | 40.95% | 41.70% | 43.35% |
| Qwen3.5 4B | 33.40% | 31.70% | 47.75% | 53.55% | 56.15% | 55.60% | 57.80% |
| Qwen3.8 27B | 35.20% | 36.45% | 60.95% | 64.20% | 67.10% | 66.45% | 65.35% |
| Gemma 4 E2B | 30.60% | 29.90% | 34.30% | 40.45% | 42.50% | 44.45% | 45.50% |
| Gemma 4 12B | 34.30% | 32.45% | 45.35% | 50.50% | 52.40% | 55.60% | 54.25% |
| Gemma 4 31B | **39.55%** | **38.20%** | 59.05% | 61.60% | 63.35% | 65.35% | 65.00% |
| Ministral 3 3B | 37.95% | 35.55% | 60.80% | 62.65% | 65.50% | 63.95% | 63.80% |
| Ministral 3 8B | 37.55% | 35.00% | 65.40% | 67.25% | 69.70% | 69.65% | 69.45% |
| Ministral 3 14B | 37.85% | 37.15% | **67.15%** | **69.15%** | **71.55%** | **71.50%** | **70.30%** |

**Head selection matters.** We tested every full-attention head and reported the best one separately for each score on these same 2,000 examples. This makes the single-head estimates optimistic. Gemma 4 31B led both columns with layer 36, head 5.

## Sum and Average

For each head, **Sum** adds the attention weights assigned to all tokens in a candidate paragraph, then averages over the selected tokens. **Average** divides that result by the paragraph's token count. Each method uses one feature per head. Mixed uses two, Top Five and Token Coverage.

**Average had the highest mean accuracy across the nine models (59.42%)**, followed by Sum (59.36%) and Mixed (58.80%). Each model counts equally and uses the same 2,000 test citations.

- **Average** led on Qwen3.5 0.8B, Qwen3.5 4B and Gemma 4 E2B. It recovered 48, 33 and 60 more citations than Mixed, respectively.
- **Sum** led on Gemma 4 12B and 31B. It recovered 64 and 40 more citations than Mixed, respectively.
- **Mixed** led on Qwen3.8 27B and all three Ministral models. On Ministral 8B and 14B, Sum recovered just one fewer citation than Mixed.

The [experiment](../scripts/evaluate_pooling.py) fits the two regressions separately with the same training-only standardization, L2 penalty (`C=0.01`) and test split as Mixed. Both use the same forward pass. For Qwen3.8 27B and Gemma 4 31B, four RTX PRO 6000 GPUs each processed a quarter of each split. We combined the quarters in their original order before fitting and scoring. The other seven models each ran on one A100.

## Accuracy by citation distance

Distance is the source paragraph number minus the cited paragraph number. The first row shows the LLM baseline. The remaining rows show mixed regression accuracy for each attention model.

| Model | 1 (134 cases) | 2–5 (623) | 6–20 (807) | 21+ (436) |
|---|---:|---:|---:|---:|
| Claude Haiku 5.5 (baseline) | 33.58% | 45.43% | 37.67% | 32.80% |
| Qwen3.5 0.8B | 52.24% | 49.76% | 37.55% | 31.19% |
| Qwen3.5 4B | 64.93% | 64.04% | 53.53% | 47.02% |
| Qwen3.8 27B | **76.12%** | 74.48% | 66.05% | 55.73% |
| Gemma 4 E2B | 55.22% | 50.56% | 38.66% | 34.17% |
| Gemma 4 12B | 67.16% | 59.07% | 49.94% | 42.89% |
| Gemma 4 31B | 65.67% | 69.98% | 61.96% | 55.73% |
| Ministral 3 3B | 74.63% | 76.40% | 63.57% | 50.69% |
| Ministral 3 8B | 73.13% | 78.81% | **69.02%** | 56.88% |
| Ministral 3 14B | 75.37% | **80.42%** | **69.02%** | **62.39%** |

Ministral 3 14B and 8B each recovered 557 of 807 citations at distances of 6–20 paragraphs. At 21 or more paragraphs, 14B recovered 272 and 8B recovered 248. That difference accounts for 24 of the 37 additional correct answers from 14B overall.

## Scoring methods

Which earlier paragraph should we highlight? The [LLM baseline](#llm-baseline) asks a model to return a paragraph ID. The attention methods use the weights from a single forward pass (prefill), without generating any new tokens.

Within each [attention head](https://www.3blue1brown.com/lessons/attention/), a token $t_i$ assigns weights to itself and all preceding tokens. These weights sum to 1. Let $A^{(h)}_{ij}$ be the weight that token $t_i$ assigns to token $t_j$, where $h$ identifies the layer and head.

Let $T$ be the tokens in the selection and $P_r$ the tokens in an earlier paragraph. Each attention method uses the weights from $T$ to $P_r$ to score every earlier paragraph and picks the one with the highest score.

### Top Five

Pick one head $h$. Take the five largest attention weights from $T$ to $P_r$ and average them to compute the paragraph score.

$$
S_{\mathrm{top5}}^{(h)}(T,P_r) = \frac{w_1 + w_2 + w_3 + w_4 + w_5}{5}
$$

If there are fewer than five weights, average them all.

### Token Coverage

What if all five weights in Top Five come from a single token? Token Coverage gives every selected token an equal say, rewarding paragraphs that many tokens in $T$ attend to.

**1. Score each token.** Pick one head $h$. For each token $t_i \in T$, let $M(t_i,P_r)$ be its largest attention weight to any token in $P_r$. Divide this by the largest weight the same token assigns to any token across all earlier paragraphs.

$$
C(t_i,P_r) = \frac{M(t_i,P_r)}{\max_{r'} M(t_i,P_{r'})}
$$

**2. Score the paragraph.** Average the token scores over the selected passage $T$.

$$
S_{\mathrm{coverage}}(T,P_r) = \frac{1}{|T|}\sum_{t_i \in T} C(t_i,P_r)
$$

### Logistic regression

Top Five and Token Coverage each use one head. Logistic regression learns how much each full-attention head should count.

$$
S_{\mathrm{logistic}}(T,P_r) = \operatorname{sigmoid}\left(b + \sum_f \beta_f x_f\right)
$$

Each feature $x_f$ is a standardized score from one head. We learn its weight $\beta_f$ and the intercept $b$.

The original three regressions use **Top Five**, **Token Coverage**, or **Mixed**, which includes both scores with separate weights for each head. The [data README](../data/README.md#learned-weights) describes how we standardize features and fit these regressions. Two further regressions use [Sum and Average](#sum-and-average), each with one feature per head.

## Models

All nine models receive the [same text](../data/README.md#reconstructing-one-input) from the start of the paper through the end of $T$. We keep an example only if the full input fits within 12,288 tokens and $T$ within 96 tokens for every model. We never truncate.

We record the character spans of $T$ and each paragraph after masking. For each model, we use its tokenizer’s offsets to select the tokens that overlap each span, excluding special tokens. All seven methods use only full-attention heads.

| Family | Small | Medium | Large |
|---|---|---|---|
| Qwen | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Gemma 4 | [E2B](https://huggingface.co/google/gemma-4-E2B) | [12B](https://huggingface.co/google/gemma-4-12B) | [31B](https://huggingface.co/google/gemma-4-31B) |
| Ministral 3 | [3B](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512) | [8B](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512) | [14B](https://huggingface.co/mistralai/Ministral-3-14B-Base-2512) |

## Files

- [Baseline accuracy](baseline_accuracy.csv) and [baseline predictions](baseline_predictions.jsonl) cover the five non-LLM baselines. Each `predictions[method]` is a paragraph ID. Match rows across files by `arxiv_id` and `example`.
- [LLM accuracy](llm_structured_accuracy.csv) gives overall and per-distance scores. [LLM predictions](llm_structured_predictions.jsonl) include the JSON reply, parsed paragraph ID, target, model, provider, finish reason, token counts and cost in USD for each reference.
- [Original accuracy](accuracy.csv) lists the correct count, denominator and percentage for the first five methods. For single heads, layers start at 1 and heads at 0.
- [Sum and Average accuracy](pooling_accuracy.csv) lists the counts and percentages for each completed model, including how many citations both methods recovered. Only aggregate results were retained.
- [Accuracy by distance](accuracy_by_distance.csv) uses the same selected heads across all four groups.
- [Predictions](predictions.jsonl) contains one line per test reference for the first five methods. Use `arxiv_id` and `example` to locate the original record. Each `predictions[model][method]` value is a zero-based paragraph ID to compare with `target`.

## Reproduce

Run from the repository root with Python 3.11+ and the [test JSONL](../data/test.jsonl) checked out via Git LFS.

The [baseline script](../scripts/evaluate_baselines.py) uses the Python standard library. The random methods share seed 42 and each draw once per reference. BM25 uses words, TeX commands and math operators with `k1=1.5` and `b=0.75`. It computes document frequencies over the earlier paragraphs for each reference. Ties go to the earliest paragraph.

```sh
python3 scripts/evaluate_baselines.py
```

The [LLM script](../scripts/evaluate_llm.py) validates and scores the saved replies offline by default.

```sh
python3 scripts/evaluate_llm.py
```

For a fresh paid run, set `OPENROUTER_API_KEY` and run `python3 scripts/evaluate_llm.py --run`. This checks one example per category from [train.jsonl](../data/train.jsonl), then sends all 2,000 test prompts and replaces the LLM results. The recorded test requests cost $2.50 in total. A new run may produce different answers.

For the first five attention methods, install NumPy and the Hugging Face CLI. Sign in with `hf auth login` for access to the private score files. The [evaluation script](../scripts/evaluate.py) uses the saved [weights](weights/) on CPU. Ties go to the earliest paragraph or the first head in stored order.

```sh
snapshot=$(hf download --quiet demivoleegaston/dynamikoa-attention-4ff0fee --repo-type dataset \
  --revision 88dab38383bc4c20b54d55943defc8a8129c00c8 --include 'scores/*/test/*.npz')
python3 scripts/evaluate.py "$snapshot/scores"
```

Sum and Average require a fresh forward pass. Set `CHECKPOINT` to the local directory of a [pinned checkpoint](../scripts/extract.py). The experiment uses PyTorch 2.8.0, Transformers 5.27.1, Accelerate, SentencePiece and scikit-learn 1.7.2.

```sh
inputs=$(mktemp -d)
gzip -c data/train.jsonl > "$inputs/train.jsonl.gz"
gzip -c data/test.jsonl > "$inputs/test.jsonl.gz"
USE_HUB_KERNELS=NO python3 scripts/evaluate_pooling.py "$CHECKPOINT" "$inputs/train.jsonl.gz" "$inputs/test.jsonl.gz"
```
