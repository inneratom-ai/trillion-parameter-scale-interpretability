# Trillion-parameter-scale interpretability

Code, labels and measured tables behind **“Amazon Ergo & Mistral Large 4: A Study of Labelability and Sparsity”** by InnerAtom.

- Write-up: https://inneratom.ai/posts/amazon-ergo-mistral-large-4/
- Archived version: https://doi.org/10.5281/zenodo.24977979
- Earlier parts and their code: https://github.com/inneratom-ai/llms-are-not-already-clean

We labelled the neurons of two open-weight mixture-of-experts models at the trillion-parameter scale, Amazon Ergo (1.1T parameters) and Mistral Large 4 (1.05T), with the labeller and rule from our earlier study, and measured how many of their active neurons each model needs to keep per token. This repository holds every label we used, the scorers that turn them into the post’s numbers, and the sparsity tables.

## Rescore everything in one command

```
pip install numpy
python3 replicate.py
```

This runs the four scorers on the released labels, checks that each output equals the matching file in `reference/` exactly, and prints the readings the post quotes. It needs no model, GPU or API key, and takes about 5 to 15 minutes on a laptop.

## Where each number in the post comes from

| the post says | value | file and key |
|---|---|---|
| Ergo routed neurons, one-job share | 0.47 [0.41, 0.52] | `reference/score_ergo_k0.json`: `levels.p_K0_one` |
| Mistral Large 4 routed neurons | 0.52 [0.48, 0.57] | `reference/score_mm.json`: `rules.registered.K0_one_job` |
| Mistral Large 4 shared-expert neurons | 0.46 [0.39, 0.52] | `reference/score_m4.json`: `1_one_job_share.shared.one_job` |
| without the extra text: Ergo, about the top 3 % | 0.37 | `reference/score_ergo_eb.json`: `base.by_kind.routed.one` |
| without the extra text: Mistral Large 4, about the top 5 % | 0.33 | `reference/score_m4.json`: `1_one_job_share.routed.one_job` |
| random snippets called one job: Ergo / Mistral Large 4 | 6 % / 7 % | `score_ergo_k0.json`: `arms.N.one`; `score_mm.json`: `rules.registered.N_one_job` |
| random snippets, no-pattern answers dropped (Ergo) | 41 % | `score_ergo_k0.json`: `arms.N.gf` |
| real minus shuffled firing: Ergo / Mistral Large 4 | 0.20 / 0.34 | `score_ergo_k0.json`: `readings.G_K0_one`; `score_mm.json`: `rules.registered.K0_minus_S0_paired` |
| scoring by jobs alone, gap to random text (Mistral Large 4) | 0.12 | `score_mm.json`: `rules.gate_free.K0_minus_N` |
| Ergo corrected for labeller mistakes on the controls | 0.40 to 0.43 | `score_ergo_k0.json`: `readings.t_TD_K0_one.pi`, `readings.t_TA_K0_one.pi` |
| Ergo shared-expert neurons; sets with no pattern | about 0.27; 40 % | `score_ergo_eb.json`: `base.by_kind.shared` |
| active neurons kept at +2.9 % loss: Ergo / Mistral Large 4 | 4.5 % / 12.3 % | `sparsity/amazon_ergo/part1_ergo.json`: `crossings.K_zero`, `mistral_large_4.crossings.K_zero` |
| Ergo with each expert’s output scale pinned, 7.8 % kept | +28.5 % loss (0.2 % unpinned) | `part1_ergo.json`: `KF.KF7.8.ce_rise`, `K_curve.K7.8_zero.ce_rise` |

The dense comparison points (0.6B to 32B parameters, one-job shares 0.46 to 0.61) and the Qwen3-32B figures quoted beside them come from Part 2; its labels and scorer are in the repository linked above.

## Layout

| path | what it holds |
|---|---|
| `replicate.py` | runs all four scorers and checks them against `reference/` |
| `ergo/label/` | Ergo’s scorers (`score_ergo_k0.py` for the top-0.1 % cut, `score_ergo.py` for natural depth) and a shared helper |
| `ergo/label/build/ek/`, `ergo/label/build/ezc/` | Ergo at the top 0.1 %: the neuron sets with their known mixtures (`ek`) and the control sets (`ezc`) |
| `ergo/label/build_eb/eb/` | Ergo at natural depth, routed and shared-expert neurons |
| `mistral4_labels/` | Mistral Large 4 at natural depth and its shared expert, with `score_m4.py` |
| `mistral4_labels/matched/` | Mistral Large 4 at the top 0.1 %, with its controls and `score_mm.py` |
| `labelstudy/` | the rule and bootstrap code the scorers import, unchanged from Part 2’s study |
| `prompts/` | the frozen labeller prompt and its JSON schema (byte-identical to Part 2’s) |
| `reference/` | the score files the post was written from |
| `sparsity/` | the measured sparsity tables for both models, and Ergo’s parameter and configuration facts |
| `PROCEDURE.md` | how the sets and labels were made, every arm, and the fields in each file |
| `SHA256SUMS.txt` | sha256 of every file; check with `sha256sum -c SHA256SUMS.txt` |

In each labelled folder, `labels_*.jsonl` holds the labeller’s outputs, `key*.csv` says what each set is (model layer, expert, neuron, pole, arm and cut), and `contexts_*.jsonl.gz` holds the 20 text snippets each label was written from, so any label can be read beside its evidence.

## Licence

MIT, see `LICENSE`. The text snippets are excerpts of OpenWebText documents. Amazon Ergo is used under the Amazon Ergo Open-Weights License and Mistral Large 4 under its own licence; this repository contains no model weights.
