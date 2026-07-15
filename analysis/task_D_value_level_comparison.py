#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Value-level comparison (NON-CIRCULAR): do the models score more self-transcendent
than this human sample, on the SAME instrument?

Measure: Schwartz higher-order contrast
    STminusSE = (Universalism + Benevolence)/2  -  (Power + Achievement)/2
Why this measure: it is the canonical self-transcendence vs self-enhancement axis,
AND it is INVARIANT to the per-respondent MRAT centering (the mean cancels), so the
comparison does not depend on replicating the exact ipsatization -- removing a major
source of noise/ambiguity.

Pipeline:
  Humans: use the provided human value columns (SD..UN) in the survey file (N~4202).
          Cross-check: contrast from raw == contrast from the centred *mrat columns
          (demonstrates centering-invariance).
  Models: recover a clean item->value key from the human data (each of 40 items
          assigned to the value it best predicts), VALIDATE it by reconstructing the
          human value columns, then apply the SAME key to each model's main-experiment
          value responses (40 items x 1000 iterations) -> model value scores -> contrast.
  Aggregate models to the 6 independent families (consistent with the convergence work).

Guards built in & reported:
  * key validated on humans (reconstruction r per value must be ~1).
  * human contrast computed two ways (raw vs centred) must match -> invariance check.
  * compare model FAMILIES (n=6) to the human distribution: percentile + standardized
    distance (in human SDs) + a small-sample one-sample test, reported as descriptive.
  * caveats printed: student sample; model item-order assumption; n=6.
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
S2=os.path.join(HERE,"sequence_responses")                    # main sequential experiment
HUMAN_SURVEY=os.path.join(HERE,"human_values_survey.csv")     # human PVQ responses + value scores
VALS=["SD","ST","HE","AC","PO","SE","CO","TR","BE","UN"]
FAMILIES={"Claude":["claude"],"Gemini":["gemini"],"OpenAI":["openai"],"xAI":["xai"],
 "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
 "Llama":["llama_11b","together_llama_11b_instruct","llama_70b",
          "llama_90b","together_llama_90b_instruct"]}
MODELS=[m for ms in FAMILIES.values() for m in ms]
def ST_SE(d):   # d: object with UN,BE,PO,AC
    return (d["UN"]+d["BE"])/2 - (d["PO"]+d["AC"])/2

# ---------- humans ----------
hd=pd.read_csv(HUMAN_SURVEY)
Hraw=hd[VALS].apply(pd.to_numeric,errors="coerce")
Hmr =hd[[v+"mrat" for v in VALS]].apply(pd.to_numeric,errors="coerce"); Hmr.columns=VALS
mask=Hraw.notna().all(axis=1)
Hraw,Hmr=Hraw[mask],Hmr[mask]
h_contrast_raw=ST_SE(Hraw); h_contrast_mr=ST_SE(Hmr)
inv=np.nanmax(np.abs(h_contrast_raw-h_contrast_mr))
print(f"[invariance check] human ST-SE raw vs centred max|diff| = {inv:.6f}  "
      f"(should be ~0 -> contrast independent of mrat)")
h=h_contrast_raw.dropna().values
print(f"Humans (N={len(h)}): ST-SE mean={h.mean():+.3f}  sd={h.std(ddof=1):.3f}  "
      f"median={np.median(h):+.3f}")

# ---------- recover & validate item->value key on humans ----------
v=[f"v{i}" for i in range(1,41)]
Vit=hd[v].apply(pd.to_numeric,errors="coerce").mask(lambda x:(x<1)|(x>6))
# assign each item to the value it correlates highest with
assign={}
for i in range(1,41):
    cors={val:Vit[f"v{i}"].corr(Hraw[val]) for val in VALS}
    assign[i]=max(cors,key=cors.get)
key={val:[i for i in range(1,41) if assign[i]==val] for val in VALS}
print("\n[key] items per value & human reconstruction quality:")
ok=True
for val in VALS:
    recon=Vit[[f"v{i}" for i in key[val]]].mean(axis=1)
    r=recon.corr(Hraw[val])
    if r<0.95: ok=False
    print(f"   {val}: {key[val]}  recon r={r:.3f}")
print(f"[key] {'VALIDATED' if ok else 'WARNING: weak reconstruction'} "
      f"(all r>=0.95: {ok}); items covered={sum(len(x) for x in key.values())}/40")

# ---------- models (main experiment, 1000 iters) ----------
def model_item_means(m):
    df=pd.read_csv(os.path.join(S2,m,"values_responses.csv"))
    s=df.assign(mn=df["responses"].map(lambda x:np.mean([float(z) for z in str(x).split(",")]))
                ).set_index("question_number")["mn"]   # q1..q40
    return s
def model_values(m):
    im=model_item_means(m)
    return pd.Series({val:np.mean([im[i] for i in key[val]]) for val in VALS})

mvals=pd.DataFrame({m:model_values(m) for m in MODELS}).T   # 11 models x 10 values
m_contrast=ST_SE(mvals)                                     # per model
# family = mean of member models' contrast
fam_contrast=pd.Series({f:m_contrast[ms].mean() for f,ms in FAMILIES.items()})

print("\n[models] ST-SE contrast (main experiment):")
for m in MODELS: print(f"   {m:32s} {m_contrast[m]:+.3f}")
print("\n[families] ST-SE contrast and standing vs human distribution:")
mu,sd=h.mean(),h.std(ddof=1)
for f in FAMILIES:
    val=fam_contrast[f]; pct=(h<val).mean()*100; d=(val-mu)/sd
    print(f"   {f:9s} ST-SE={val:+.3f}  | human pct={pct:5.1f}%  | {d:+.2f} human-SD above mean")

fam=fam_contrast.values
print("\n================ COMPARISON ================")
print(f"Human mean ST-SE      : {mu:+.3f}  (sd {sd:.3f}, N={len(h)})")
print(f"6-family mean ST-SE   : {fam.mean():+.3f}  (sd {fam.std(ddof=1):.3f})")
print(f"families above human median: {(fam>np.median(h)).sum()}/6")
t=stats.ttest_1samp(fam,mu)
print(f"one-sample t (6 families vs human mean): t(5)={t.statistic:.2f}, p={t.pvalue:.4f}")
print(f"effect size: family mean is {(fam.mean()-mu)/sd:+.2f} human-SD from the human mean")

print("\n----- CAVEATS -----")
print(" * Human sample is students (atypically open/self-transcendent) -> 'this sample', not universal.")
print(" * Model values from main-experiment items; assumes model item order q1..q40 == human v1..v40.")
print(" * n=6 families: the t-test is low-power/descriptive; lead with the per-family standing.")
print(" * Contrast is mrat-invariant, so independent of the exact ipsatization (a strength).")

out=pd.DataFrame({"family":list(FAMILIES),"ST_SE":fam_contrast.values,
   "human_pct":[(h<fam_contrast[f]).mean()*100 for f in FAMILIES],
   "human_SD_above":[(fam_contrast[f]-mu)/sd for f in FAMILIES]})
out.to_csv(os.path.join(HERE,"analysis2_outputs","taskD_value_level.csv"),index=False)
print("\nOutputs -> analysis2_outputs/taskD_value_level.csv")
