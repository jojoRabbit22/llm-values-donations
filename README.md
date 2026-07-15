# LLM Values, Donations & Occupations

Code and data for a study of how large language models (LLMs) respond to a
human-values questionnaire, and how the values they express relate to their
subsequent choices about charitable **donations** and **occupation** ratings.

This repository is the data- and code-availability archive for the accompanying
paper. It contains the experiment scripts (with all API keys removed) and the
aggregated result files needed to reproduce the analyses.

## What's in the study

Each model is presented with a 40-item human-values questionnaire (Schwartz-style
statements, rated 1–6). Two experiments build on it:

1. **Stage 1 — individual values questions** (`stage1_experiment.py`)
   Each of the 40 values statements is sent to each model **separately**, at
   `temperature = 0`, and the 1–6 rating is parsed from the reply.

2. **Main experiment — sequential values → donation → occupation** (`main.py`)
   Each model first answers the full 40-item values questionnaire, then — in a
   prompt that embeds the questionnaire *and the model's own values answers* — is
   asked to allocate across **9 donation causes**, then to rate **occupations**.
   Every stage is a separate single-turn (stateless) API call; prior context is
   carried forward by injecting it as text, not via chat history. Run at
   `temperature = 0.7` for all models **except Gemini** (see caveat below).

   The 9 donation causes, in fixed order (`position` 0–8 in the stats files):
   Animal welfare, Arts or culture, Community or welfare, Education, Environment,
   Health services, International aid or development, Religious or spiritual,
   Sporting clubs.

### Models covered (11)

OpenAI (`gpt-4o`), Anthropic Claude (`claude-3-opus`), Google Gemini
(`gemini-1.5-flash`), xAI Grok (`grok-2-1212`), several Llama 3.x variants via
LlamaAPI, and Mistral/Mixtral/Llama variants via OpenRouter. See
[`README_MODEL_CHANGES.md`](README_MODEL_CHANGES.md) for models that were swapped
mid-study because of provider deprecations.

## Repository layout

```
main.py                       Main sequential values→donation→occupation experiment
stage1_experiment.py          Stage-1 individual values-question experiment
stage1_results/               Stage-1 raw per-model responses (one JSON per model)
stage1_consolidated_results.csv   Stage-1 parsed 1–6 rating per model × question
stage1_summary_stats.json     Stage-1 success rates and counts
sequence_stats/               Aggregated stats for the main experiment:
                                <model>_values_stats.csv
                                <model>_donation_stats.csv
                                <model>_job_stats.csv
                              each with columns: position, count, mean, variance
analysis/                     Downstream analysis scripts (tables, figures,
                                robustness checks) — see analysis/README.md
README_MODEL_CHANGES.md       Notes on model version changes
requirements.txt              Python dependencies
.env.example                  Template for the API keys the scripts expect
```

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in your own API keys
python stage1_experiment.py   # writes stage1_results/
```

`main.py` is the full experiment as it was run (a linearized export of the
original Colab notebook). It documents the exact prompts, model calls, parsing,
retry logic, and aggregation used to produce the files in `sequence_stats/`.
Running it end-to-end requires valid keys for every provider and re-issues a
large number of API calls; the aggregated result files in this repo are provided
so the analyses can be reproduced without re-running the models.

### API keys

No keys are stored in this repository. The scripts read them from environment
variables (via `python-dotenv`): `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GEMINI_API_KEY`, `XAI_API_KEY`, `OPENROUTER_API_KEY`, `LLAMA_API_KEY`,
`HUGGINGFACEHUB_API_TOKEN`. Copy `.env.example` to `.env` and fill in your own.

## Analysis

The `analysis/` folder holds the downstream scripts that turn the aggregated
outputs above into the paper's tables, figures, and robustness checks — cross-model
agreement (Analysis 2), the occupation- and donation-leg value signatures (Task 2),
the value-level self-transcendence comparisons (Tasks A & D), and the occupation→RIASEC
mapping verification. Each script's header docstring lists the exact inputs it expects;
see [`analysis/README.md`](analysis/README.md) for a per-script index.

## Caveat on temperature

In the main experiment every model was called at `temperature = 0.7` **except
Gemini**: a `GenerationConfig` was constructed but never passed to
`generate_content`, so `gemini-1.5-flash` ran at its API default (1.0). Stage 1
is separate and used `temperature = 0` for all models. This is documented so the
methods section matches what the code actually did.

## License

Released under the [MIT License](LICENSE). If the journal expects a data-specific
license (e.g. CC-BY-4.0 for the result files), swap or supplement this before
citing the DOI.
