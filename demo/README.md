# [Demo](https://bnitzlab.github.io/dynamic-ab-highlighting/) · *Attention Is All You Need*

From the Introduction onward, double-click a word, drag to select a passage within one paragraph, or triple-click a whole paragraph. You can select symbols, formulas and formatted text. Titles and headings are excluded.

The reader highlights the entire earlier paragraph with the highest score. The abstract can also be highlighted. Click the yellow marker on the right to jump to the highlight and the green marker to return to your selection.

## How it works

The demo uses **Ministral 3 8B with LR Average**. For each of the model’s 1,088 heads, we average the attention from every selected token to every token in an earlier paragraph. A [trained logistic regression](../results/weights/average/Ministral-3-8B-Base-2512.npz) combines the head scores.

We precompute the winner for all 277,501 token spans across 65 selectable paragraphs. The browser maps your selection to tokens with [tokens.json](tokens.json) and looks up the result locally in [highlights.bin](highlights.bin).

To rebuild on a GPU, save the [arXiv v7 HTML](https://arxiv.org/html/1706.03762v7) as `paper.html` and run `USE_HUB_KERNELS=NO python scripts/precompute.py paper.html` from the repository root.
