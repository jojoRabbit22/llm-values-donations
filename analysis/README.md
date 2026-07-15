# Analysis scripts

Downstream analyses that turn the aggregated experiment outputs (in the repository
root: `sequence_stats/`, `stage1_*`) into the tables, figures, and robustness checks
reported in the paper. The data-generation code lives at the repository root
(`main.py`, `stage1_experiment.py`); these scripts consume its outputs.

Most scripts read from intermediate folders produced by an earlier step
(`analysis2_outputs/`, `sequence_responses/<model>/`, `value_primed_responses/`) or
from a small number of human-reference tables (`value_riasec_loadings.xlsx` =
Table 6; the occupation→RIASEC coding behind Table 3; the human values survey).
Each script's header docstring lists the exact inputs it expects and where they
come from. Run a script from inside this folder after placing its inputs alongside it.

## Model agreement (Analysis 2)

| Script | What it does |
|--------|--------------|
| `analysis2_model_comparison.py` | Core cross-model comparison: do the 11 models agree on which occupations / donation causes rank higher? Produces the Spearman and co-clustering matrices under `analysis2_outputs/` that the other scripts build on. |
| `regen_heatmaps_rescaled.py` | Regenerates the manuscript heatmaps (occupation, donation, occupation co-clustering) with a data-tight color scale and readability tweaks; writes `_rescaled` variants, leaving originals untouched. |
| `task1_family_convergence.py` | Family-level convergence recheck (occupations, n=48): collapses provider-duplicate models into vendor families so self-agreement doesn't inflate the mean Spearman ρ. |

## Value signatures — occupation & donation legs (Task 2)

| Script | What it does |
|--------|--------------|
| `verify_occupation_riasec_mapping.py` | Verifies the 48 job items are the Armstrong/Allison/Rounds (2008) RIASEC set in grouped order, by reproducing the reported Table 3 value-primed column (r≈.93). |
| `task2_occupation_value_signature.py` | Occupation-leg value tilt of the cross-model consensus, RIASEC-mediated via Table 6 and the 48×6 occupation coding. |
| `task2_occupation_value_signature_routeA.py` | Route A (human-anchored): value tilt using the human literature's value→occupation loadings; triangulates against the model-anchored route. |
| `task2_occupation_value_signature_stage3.py` | Model-anchored value signature via the value-primed ("Stage 3") run — a model-derived value→occupation structure. |
| `task2_occupation_tilt_category_level.py` | Honest-n robustness for the occupation tilt (Table S4): n=48 parametric vs n=6 category-level vs an exact 6! permutation test. |
| `task2_donation_value_signature.py` | Donation-leg value signature of the consensus, using the human value→cause structure (Table 7, Sneddon et al. 2020). |
| `task2_structural_human_comparison.py` | Bridge-free structural comparison (no occupation→RIASEC file needed): do models organize the 10 Schwartz values the same way the human vocational literature does? |
| `task2_comparative_vs_humans.py` | Do the models lean more self-transcendent than people would, given human value priorities and the value→item structure? |

## Value-level comparisons & robustness (Tasks A & D)

| Script | What it does |
|--------|--------------|
| `task_A_predictive_validity.py` | Within-model predictive validity: does each model's own value profile, through its own value-conditioning, predict its default advice? |
| `task_D_value_level_comparison.py` | Non-circular value-level comparison: do models score more self-transcendent than the human sample on the same instrument (STminusSE contrast)? |
| `task_D_robustness.py` | Robustness for the value-level gap: full within-respondent standardization (scale-use control) plus an item-order cross-check against Table 1. |
