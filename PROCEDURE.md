# Procedure, arms and file fields

This is how the labels in this repository were made and what every file holds. The method is the one from Part 2 of “LLMs Are Not Already Clean”; its `PROCEDURE.md` (in the repository linked from the README) describes the labeller, validation and re-ask rule in full, and everything there applies here unchanged.

## Models and text

- **Amazon Ergo**: `Amazon-FMR/Ergo-bf16`, a mixture-of-experts model with 1.1T parameters, 256 routed experts per layer of which a token uses 8, and one shared expert per layer. In the files it is called `m28`, an alias the labeller never saw.
- **Mistral Large 4**: `mistralai/Mistral-Large-4-1T-A52B`, 1.05T parameters in the text model, 128 routed experts per layer of which a token uses 4, and one shared expert per layer.
- **Text**: OpenWebText. Each snippet shows up to 60 tokens before the firing and 8 after (`window` = `60/8`), with the firing token marked by double brackets, `[[like this]]`.
- **Forward passes**: exact, in bf16, on the published weights. The weights are not included here.

## What a set is

A *pole* is one sign of a neuron’s activation, so each neuron has a positive and a negative pole. For each pole we take its 320 strongest firings, draw 20 of them from distinct documents, and show those 20 snippets to the labeller in a random order. The labeller sees the text only: no activation values, no model name, no layer and no indication of whether a set is real or a control.

A routed neuron only sees the tokens the router sends to its expert, so its 320 strongest firings can reach much deeper into its own tokens than a dense neuron’s. *Cut depth* is 320 divided by the number of positions the neuron saw. At *natural depth* we use the text pool as it is. At the *matched cut* (arm `K0`) we added about 128,000 extra OpenWebText documents until the 320 strongest firings were about the top 0.1 % of each routed neuron’s own positions, as for the dense models.

## The labeller and the rule

- **Labeller**: Claude Opus 5.5 at medium effort, through Claude Code’s workflow feature, with the frozen prompt and schema in `prompts/` (sha256 `c3523d95…` and `1b7a0442…`, byte-identical to Part 2).
- **Output**: a main job, up to a few further jobs each marked *related* or *unrelated* to the main one, an assignment of each of the 20 snippets to a job or to “unclear”, and an overall coherence of `coherent`, `partial` or `none`.
- **One main job** (the registered rule, `ls_rules.category`): not understood if coherence is `none` or more than half the snippets are unclear; otherwise one main job if the largest job holds more than half the snippets and no unrelated job holds two or more.
- **Gate-free rule**: the same, without the coherence `none` exit. The post calls this “dropping the no-pattern answers” or “scoring by jobs alone”.
- **Validity**: every output was checked against the schema and its own set; an invalid output was re-asked once. No set used in a result is missing a valid label.

## Arms

**Ergo at the matched cut** (`ergo/label/build/`)

| arm | sets labelled | what it is |
|---|---|---|
| `K0` (`ek`) | 336 | routed poles at the matched cut |
| `C2b_K0` (`ek`) | 100 | known mixtures: 15 snippets from one pole and 5 from a pole of another neuron, from distinct documents; a labeller that notices the mixture should not call them one job |
| `N` (`ezc`) | 150 | 20 uniformly random positions in the text; the floor for how often noise is called one job |
| `S0` (`ezc`) | 50 | shuffled neuron: the same poles with each firing moved within its document, then drawn the same way |
| `TR`, `TD0`, `TA0` (`ezc`) | 50 each | planted sets built by a simple known rule (a word split across tokens, a date, a word inside quotation marks or brackets): at random positions (`TR`), with a real pole’s spread over documents (`TD0`), and from a pole’s own firings that follow the rule (`TA0`). They measure how often the labeller finds a job that is really there, which the correction in `readings.t_*_K0_one.pi` uses |

The keys also list sets for deeper cuts (`K1`, `K2`, `C2b_K1`, `C2b_K2`, `S1`, `S2`, `TD1`, `TD2`, `TA1`, `TA2`). They were built but never labelled, and no result uses them.

**Ergo at natural depth** (`ergo/label/build_eb/eb/`): arm `A`, 151 routed and 159 shared-expert poles (310), and 100 known mixtures (`C2b`).

**Mistral Large 4 at natural depth** (`mistral4_labels/`): arm `A`, 398 routed and 200 shared-expert poles (598), and 100 known mixtures (`C2b`). Two routed units had fewer than 320 routed positions and were excluded. `labels_prod-M4r.jsonl` holds the two re-asked labels.

**Mistral Large 4 at the matched cut** (`mistral4_labels/matched/`): `K0` 400 routed poles, `C2b` 100, `N` 150 and `S0` 50, defined as for Ergo.

The shared-expert neurons see every token, so their 320 strongest firings are already the top 0.1 % (320 of 319,024 positions); they need no matched cut.

## Statistics

Shares give equal weight to each depth third of the model. Intervals are 95 % percentile intervals from 2,000 bootstrap resamples of neurons within thirds (of sets, for the control arms), with fixed seeds, so a rerun gives identical numbers. Everything is descriptive: no reading here was tested against a registered threshold.

## File fields

**`labels_*.jsonl`** (one JSON object per line):
- `item_id`: the set’s opaque id, shared with the key and contexts files;
- `valid`, `errors`, `soft`, `duplicated`: the validation result (`soft` lists style notes, such as a job description over 15 words, that do not invalidate a label);
- `output`: the labeller’s raw structured output (`set_id`, `main`, `jobs` with `text` and `relation`, `assign`, `coherence`).

**`key*.csv`**: what each set is. `arm` (or `cond` for Ergo’s controls), `cut`, `layer`, `col`/`unit`/`slot` (the neuron), `pole` (`pos` or `neg`), `partner_col`/`partner_pole` (a mixture’s second pole), `dbin` (depth third, 0 to 2), `n` (snippets, 20), and where present `population` (positions the neuron saw), `realised_depth` (320 / population), `median_position` and `median_visible60` (where the firings sit in their documents), and `prompt_chars`.

**`covariates_*.csv`** and **`elig_*.csv`**: per-pole cut depth, expert kind (routed or shared) and eligibility, read by the natural-depth scorers.

**`contexts_*.jsonl.gz`**: one record per labelled set: `item_id`, `set_name`, `arm`, `window`, `order` (the display order) and `contexts`, the 20 snippets exactly as the labeller saw them.

**`sparsity/`**: `rows_*.csv` holds the measured loss rise for each keep rule and share of neurons kept; `crossings_*.csv` and `part1_*.json` give the share at which the loss rise crosses +2.9 %, with bootstrap intervals, computed by Part 1’s own table code. `part1_ergo.json` also holds the pinned-scale rows (`KF`) and Mistral Large 4’s crossing beside Ergo’s. `model_facts.json` holds Ergo’s parameter counts and configuration. The per-token activations these were computed from are several hundred gigabytes and are not included.

## What is not here

- **Agent transcripts and run logs.** They carry session ids, agent ids and workflow run ids. What matters in them is the prompts (here, frozen), the outputs (here) and the validation (summarised above).
- **The activation packs.** See `sparsity/` above.
- **A relabelling script.** The labels were made through Claude Code’s workflow feature, which changes between versions, so a relabelling today would measure a somewhat different labeller. That is why we release the labels themselves.
