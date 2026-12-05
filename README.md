# What Makes a Story Land?

Code for the CS230 final report *What Makes a Story Land? Discovering Narrative Features from Language-Model Activations*.

The project asks whether a frozen language model's activations predict which of two Reddit stories, written for the same prompt, got more upvotes, and whether that signal comes from the plot or from the prose. Gemma 2 2B reads each story. We take the residual stream after layer 12, encode it with a Gemma Scope sparse autoencoder (SAE), and train a linear "probe" on the averaged features. We then shuffle the text, steer the model along the probe's direction, and ask LLM judges to compare plot and language, whole and blind.

## What is here

```
src/          analysis scripts (run on a laptop, CPU only)
notebooks/    Google Colab notebooks that run Gemma 2 2B on a GPU and save features
scripts/      run_notebook.py: runs a notebook as a plain Python program on a GPU machine that is not Colab
splits/       the prompt-level train / validation / test split (seed 230)
```

Not included: the datasets, the saved features (tens of GB) and the result files. The scripts rebuild them.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p data results
```

Run every script from the repository root, with `src` on the path:

```bash
PYTHONPATH=src .venv/bin/python src/probe_litbench.py
```

Scripts read from `data/` and write to `results/`. Set `CS230_DATA` or `CS230_RESULTS` to use other folders. The docstring at the top of each script gives its inputs, its outputs and the exact command.

## Data

| Data | Where to put it | Used for |
|---|---|---|
| [LitBench-Train](https://huggingface.co/datasets/SAA-Lab/LitBench-Train) (Reddit r/WritingPrompts story pairs with upvote labels) | `data/litbench/train.parquet` | the main experiments |
| [HANNA](https://github.com/dig-team/hanna-benchmark-asg) (`annotations.csv`, stories rated by annotators) | `data/hanna/annotations.csv` | the first dataset (Appendix A) |
| Project Gutenberg books labelled by Goodreads ratings (Maharjan et al., EACL 2017) | see `notebooks/litbench_tokens_novels_colab.ipynb` | transfer to published books (Appendix B) |
| CMU Book Summary and CMU Movie Summary corpora, IMDb ratings, UCSD Book Graph (Goodreads) | `data/plots/raw/`, listed in `src/plots_build.py` | transfer to film and novel plots (Appendix B) |

Gemma 2 2B and the Gemma Scope SAE (`layer_12/width_16k/average_l0_82`) are downloaded by the notebooks from Hugging Face. Accept the Gemma license on the [google/gemma-2-2b](https://huggingface.co/google/gemma-2-2b) page first.

`splits/litbench_pairs.csv` gives each LitBench pair's row in the source file and its split. `splits/hanna_stories.csv` holds the HANNA story IDs, prompts and splits. Prompts were kept whole within one split.

## The notebooks (Google Colab)

1. In Google Drive, make a folder `CS230` that holds `data/` and `splits/` as above.
2. Open a notebook in Colab, add a Hugging Face read token as a Colab secret named `HF_TOKEN`, and choose a T4 GPU.
3. Run all cells. Most notebooks run a short pilot first and save their work in Drive as they go, so a run that disconnects can continue. The first cells of each notebook say what it needs.
4. Download the outputs from Drive into `data/features/`. For the LitBench features, then run `src/litbench_cache.py` once: it unpacks them into plain arrays under `data/cache/` (about 12 GB), so the probes load quickly.

## Where each result comes from

Main text:

| Report section | Notebooks | Scripts |
|---|---|---|
| 3 Dataset: cleaning and splits | | `audit_litbench.py`, `make_splits.py` |
| 4 Methods: features | `litbench_features_colab.ipynb` | `litbench_cache.py`, `litbench_features.py` |
| 5.1 The probe and its baselines (Table 1) | | `probe_litbench.py`, `baseline_litbench.py`, `baseline_litbench_text.py`, `common.py` |
| 5.1 Removing line breaks | `litbench_flat_colab.ipynb` | `litbench_flat.py`, `litbench_flat_groups.py` |
| 5.2 Shuffling the text (Figure 1) | `litbench_levels_colab.ipynb` | `litbench_shuffle_levels.py` |
| 5.2 The model's surprise, the story path and the order measures | `litbench_order_colab.ipynb` | `litbench_order_analysis.py`, `litbench_order_extra.py`, `litbench_order_samepairs.py` |
| 5.3 Steering (Figure 2) | `litbench_steering_colab.ipynb` | `litbench_steering_inputs.py`, `litbench_steering_analysis.py`, `litbench_steering_figure.py` |
| 5.3 LLM judges of the steered text | | `litbench_judge_pairs.py`, `litbench_judge_run.py`*, `litbench_judge_analysis.py`, `litbench_judge_figure.py` |
| 5.4 Plot and language, judged whole | | `litbench_claims.py`*, `litbench_claims_analysis.py`, `litbench_claims_conflict.py` |
| 5.4 Plot and language, judged blind (Figure 3) | | `litbench_blind.py`*, `litbench_blind_analysis.py`, `litbench_blind_balanced.py` |
| Report figures | | `report_figures.py` |

Appendix:

| Appendix | Notebooks | Scripts |
|---|---|---|
| A HANNA and the datasets | `hanna_features_colab.ipynb`, `hanna_layers_colab.ipynb` | `baseline_hanna.py`, `probe_hanna.py`, `check_probe.py`, `probe_control.py`, `probe_layers.py`, `noise_ceiling.py`, `make_figures.py`, `make_report.py` |
| B Transfer to published books | `litbench_tokens_novels_colab.ipynb` | `books_analysis.py`, `books_shape.py`, `books_whole.py` |
| B Transfer to film and novel plots | `plots_colab.ipynb` | `plots_build.py`, `plots_analysis.py`, `plots_transfer.py`, `plots_hanna.py` |
| C More results: what the probe's features fire on | | `litbench_top_features.py`, `litbench_families.py`, `litbench_family_descriptions.py`, `litbench_probe_groups.py`, `litbench_feature_spots.py`, `litbench_feature_words.py`, `litbench_feature_analysis.py`, `litbench_themes.py`, `litbench_feature_levels.py`, `litbench_pooling.py`, `litbench_structure.py`, `litbench_endings.py`, `litbench_learning_curve.py`, `litbench_figures.py` |
| C More results: erasing the vote directions | | `litbench_shared.py`, `litbench_shared_sae.py` |
| C More results: probe form on HANNA (linear, kernel, MLP) | | `probe_nonlinear.py` |
| C More results: HANNA feature labels | | `feature_evidence.py`, `feature_families.py`, `family_descriptions.py`, `build_label_page.py` |
| C More results: story-level checks and word-by-word scores | `litbench_story_level_colab.ipynb`, `litbench_tokens_novels_colab.ipynb` | `litbench_story_level.py`, `litbench_tokens.py`, `litbench_token_shape.py`, `litbench_token_viewer.py` |
| D Definitions (order measures, judges' panel) | | `litbench_order_analysis.py`, `litbench_claims_analysis.py`, `litbench_blind_balanced.py` |
| E More on the judges (position, repeated answers) | | `litbench_judge_analysis.py`, `litbench_claims_analysis.py`, `litbench_blind_balanced.py` |
| Browsing tools (not in the report) | | `export_explorer.py`, `litbench_explorer.py` |

\* These scripts call paid hosted models (see below).

Some scripts were written after earlier results had been seen. Their docstrings say so, and the report labels those analyses as exploratory.

## LLM judges (paid API calls)

`litbench_judge_run.py`, `litbench_claims.py` and `litbench_blind.py` send story texts to hosted models through Amazon Bedrock (in the report: GLM 5, Kimi K2.5 and DeepSeek V3.2), and these calls cost money. Copy `.env.example` to `.env` and add your own Bedrock API key. `.gitignore` keeps `.env` out of git, and the scripts never print the key. Read each script's docstring before running it. `litbench_judge_run.py` has a `--dry-run` option.

## Reproducibility notes

- The random seed is 230 throughout.
- Brackets in the report are 95% intervals from 2,000 resamples of whole prompts.
- Probe penalties are chosen on the validation pairs. Test pairs are scored once.
