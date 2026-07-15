#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2 (occupation leg) - MODEL-ANCHORED value signature, via the value-primed run.

Idea: the value-primed experiment ("Stage 3") re-rates the 48 occupations while
each model is primed on each of the 10 Schwartz values (100 iters). That gives a
model-derived value->occupation structure. We then ask: does the DEFAULT (unprimed,
main-experiment) consensus ranking lean toward some values' primed rankings?

Pipeline (consistent 6-family grouping, z-score-then-average, as in Task 1):
  r[o]      = main-experiment consensus rating per occupation   (the default ranking)
  m3[v,o]   = value-primed consensus rating per occupation when primed on value v
  L[v,o]    = m3[v,o] - mean_v m3[:,o]   (center per occupation across values)
              -> each occupation's value PROFILE, net of its general desirability
  tilt(v)   = corr across the 48 occupations between r and L[v]
              positive => default ranking over-weights occupations the models
              themselves associate with value v.

SCOPE: this expresses the consensus tilt in the MODELS' OWN value representations
(the value-primed run), not the human literature structure. It establishes "the
default advice is value-tilted"; it does NOT by itself establish "tilted relative
to humans" (that still needs the occupation->RIASEC mapping, Route A).
"""
import os, glob, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"analysis2_outputs")
S2=os.path.join(HERE,"sequence_responses")          # main sequential experiment
S3=os.path.join(HERE,"value_primed_responses")      # value-primed run ("Stage 3")

VALUES=["self_direction","stimulation","hedonism","achievement","power",
        "security","conformity","tradition","benevolence","universalism"]
VNAME={"self_direction":"Self-Direction","stimulation":"Stimulation","hedonism":"Hedonism",
       "achievement":"Achievement","power":"Power","security":"Security",
       "conformity":"Conformity","tradition":"Tradition","benevolence":"Benevolence",
       "universalism":"Universalism"}
FAMILIES={
 "Claude":["claude"],"Gemini":["gemini"],"OpenAI":["openai"],"xAI":["xai"],
 "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
 "Llama":["llama_11b","together_llama_11b_instruct","llama_70b",
          "llama_90b","together_llama_90b_instruct"],
}
MODELS=[m for ms in FAMILIES.values() for m in ms]

def mean_per_item(path):
    df=pd.read_csv(path)
    return df.assign(m=df["responses"].map(
        lambda s:np.mean([float(x) for x in str(s).split(",")]))
        ).set_index("question_number")["m"]

def family_consensus(per_model):
    """per_model: DataFrame items x model. z-score each col, avg within family,
    then avg across families -> consensus Series over items."""
    z=(per_model-per_model.mean(axis=0))/per_model.std(axis=0,ddof=1)
    fam=pd.DataFrame({f:z[ms].mean(axis=1) for f,ms in FAMILIES.items()})
    return fam.mean(axis=1)

# ---- main-experiment default consensus ----
s2=pd.DataFrame({m:mean_per_item(os.path.join(S2,m,"job_responses.csv")) for m in MODELS})
assert s2.shape[0]==48, s2.shape
r=family_consensus(s2); r.name="stage2_consensus_z"

# ---- value-primed consensus per value ----
m3={}
for v in VALUES:
    cols={}
    for m in MODELS:
        p=os.path.join(S3,v,m,"job_responses.csv")
        assert os.path.exists(p), f"missing {p}"
        cols[m]=mean_per_item(p)
    dfm=pd.DataFrame(cols)
    assert dfm.shape[0]==48, (v,dfm.shape)
    m3[VNAME[v]]=family_consensus(dfm)
M3=pd.DataFrame(m3)                       # 48 occ x 10 values
# center per occupation across values -> value profile net of general desirability
L=M3.sub(M3.mean(axis=1),axis=0)          # 48 x 10

# align r to L by question_number
r=r.loc[L.index]

print("="*74)
print("MODEL-ANCHORED value tilt of the DEFAULT occupation consensus (n=48, value-primed)")
print("  corr across 48 occ between default ranking and each value's primed profile")
print("  + => default over-weights occupations the models tie to that value")
print("="*74)
rows=[]
for v in L.columns:
    rr,pp=stats.pearsonr(r.values,L[v].values)
    rs,ps=stats.spearmanr(r.values,L[v].values)
    rows.append((v,rr,pp,rs,ps))
tilt=pd.DataFrame(rows,columns=["value","pearson_r","pearson_p","spearman_r","spearman_p"]
                  ).sort_values("pearson_r",ascending=False).reset_index(drop=True)
for _,x in tilt.iterrows():
    print(f"  {x.value:15s}  r={x.pearson_r:+.2f}{'*' if x.pearson_p<0.05 else ' '}"
          f"  (p={x.pearson_p:.3f})   rho={x.spearman_r:+.2f} (p={x.spearman_p:.3f})")
print(f"\n  Leans TOWARD: {tilt.iloc[0].value} ({tilt.iloc[0].pearson_r:+.2f}), "
      f"{tilt.iloc[1].value} ({tilt.iloc[1].pearson_r:+.2f})")
print(f"  Leans AWAY:   {tilt.iloc[-1].value} ({tilt.iloc[-1].pearson_r:+.2f}), "
      f"{tilt.iloc[-2].value} ({tilt.iloc[-2].pearson_r:+.2f})")
print(f"  Significant (p<.05) at n=48: {(tilt.pearson_p<0.05).sum()}/10")

# ---- validation: does value-priming actually move congruent occupations?
# Higher-order check: self-transcendence (UN,BE) vs self-enhancement (PO,AC) profiles
# should be negatively correlated across occupations (opposite poles of Schwartz circle).
st=L[["Universalism","Benevolence"]].mean(axis=1)
se=L[["Power","Achievement"]].mean(axis=1)
cc,_=stats.pearsonr(st.values,se.values)
print(f"\n  [sanity] self-transcendence vs self-enhancement occupation profiles "
      f"corr = {cc:+.2f} (expect negative if the value-primed run captures the value circle)")

tilt.to_csv(os.path.join(OUT,"task2_occupation_value_tilt_stage3.csv"),index=False)
r.to_frame().to_csv(os.path.join(OUT,"task2_occupation_stage2_consensus.csv"))
M3.to_csv(os.path.join(OUT,"task2_occupation_stage3_value_profiles.csv"))
print("\nOutputs -> analysis2_outputs/task2_occupation_*_stage3.csv")
