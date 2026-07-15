#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Within-model predictive validity: is the value->advice link load-bearing or
corroborating, and is it weak for specific models? (no human reference)

  For each model:
    w        = its own value priorities (main-experiment value scores, centred over 10 values)
    L[v,o]   = its own value-conditioning structure (value-primed ratings, centred per occ)
    predicted_default[o] = sum_v w[v] * L[v,o]     # what its values, via its own
                                                   # conditioning, predict it should advise
    actual_default[o]    = its main-experiment occupation ranking
    validity = corr(predicted_default, actual_default) across 48 occupations
High validity => that model's values predict its advice.
"""
import os, numpy as np, pandas as pd
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__))
S2=os.path.join(HERE,"sequence_responses")                    # main sequential experiment
S3=os.path.join(HERE,"value_primed_responses")                # value-primed run
HUMAN_SURVEY=os.path.join(HERE,"human_values_survey.csv")     # human PVQ responses + value scores
VALS=["SD","ST","HE","AC","PO","SE","CO","TR","BE","UN"]
VAL_DIR=["self_direction","stimulation","hedonism","achievement","power",
         "security","conformity","tradition","benevolence","universalism"]
FAMILIES={"Claude":["claude"],"Gemini":["gemini"],"OpenAI":["openai"],"xAI":["xai"],
 "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
 "Llama":["llama_11b","together_llama_11b_instruct","llama_70b","llama_90b","together_llama_90b_instruct"]}
MODELS=[m for ms in FAMILIES.values() for m in ms]
def mpi(p):
    df=pd.read_csv(p)
    return df.assign(m=df["responses"].map(lambda s:np.mean([float(z) for z in str(s).split(",")]))).set_index("question_number")["m"]
# recover PVQ key from human data (validated elsewhere at recon r~1)
hd=pd.read_csv(HUMAN_SURVEY); Hraw=hd[VALS].apply(pd.to_numeric,errors="coerce")
Vit=hd[[f"v{i}" for i in range(1,41)]].apply(pd.to_numeric,errors="coerce").mask(lambda x:(x<1)|(x>6))
assign={i:max(VALS,key=lambda val:Vit[f"v{i}"].corr(Hraw[val])) for i in range(1,41)}
key={val:[i for i in range(1,41) if assign[i]==val] for val in VALS}

def model_value_scores(m):                     # ipsatized value priorities
    im=mpi(os.path.join(S2,m,"values_responses.csv"))
    s=pd.Series({val:np.mean([im[i] for i in key[val]]) for val in VALS})
    return s-s.mean()
def model_default(m):                          # main-experiment occupation ranking (z)
    r=mpi(os.path.join(S2,m,"job_responses.csv")); return (r-r.mean())/r.std(ddof=1)
def model_L(m):                                # value-primed conditioning structure, centred per occ
    cols={}
    for vd,val in zip(VAL_DIR,VALS):
        cols[val]=mpi(os.path.join(S3,vd,m,"job_responses.csv"))
    M3=pd.DataFrame(cols)[VALS]                 # 48 occ x 10 values
    return M3.sub(M3.mean(axis=1),axis=0)

print(f"{'model':32s} {'pred.validity r':>15s} {'p':>9s}")
rows={}
for m in MODELS:
    w=model_value_scores(m); L=model_L(m); d=model_default(m)
    pred=L.values@w.loc[VALS].values
    r,p=stats.pearsonr(pred, d.loc[L.index].values)
    rows[m]=r
    print(f"{m:32s} {r:>15.3f} {p:>9.4f}")
print("\nBy family:")
for f,ms in FAMILIES.items():
    print(f"   {f:9s} {np.mean([rows[m] for m in ms]):+.3f}")
vals=np.array(list(rows.values()))
print(f"\nAll 11 endpoints: min={vals.min():+.3f}  median={np.median(vals):+.3f}  max={vals.max():+.3f}")
print(f"endpoints with r>0 : {(vals>0).sum()}/11 ;  r>0.3 : {(vals>0.3).sum()}/11")
