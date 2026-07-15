#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Value-level robustness checks:
 (1) SCALE-USE control: recompute the self-transcendence vs self-enhancement gap
     after FULL within-respondent standardization (z-score each respondent's 10
     value scores: mean 0, sd 1). This removes BOTH elevation and scale-extremity,
     so a model that merely uses the 1-6 scale more sharply can't look more
     self-transcendent. If models still exceed humans here, the effect is real.
 (2) ITEM-ORDER cross-check: confirm the model item order (q1..q40 == human v1..v40)
     by comparing our recomputed model value scores to Table 1 (main experiment).
"""
import os, numpy as np, pandas as pd
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__))
S2=os.path.join(HERE,"sequence_responses")                    # main sequential experiment
HUMAN_SURVEY=os.path.join(HERE,"human_values_survey.csv")     # human PVQ responses + value scores
VALS=["SD","ST","HE","AC","PO","SE","CO","TR","BE","UN"]
FAMILIES={"Claude":["claude"],"Gemini":["gemini"],"OpenAI":["openai"],"xAI":["xai"],
 "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
 "Llama":["llama_11b","together_llama_11b_instruct","llama_70b","llama_90b","together_llama_90b_instruct"]}
MODELS=[m for ms in FAMILIES.values() for m in ms]
def ST_SE(U,B,P,A): return (U+B)/2-(P+A)/2

hd=pd.read_csv(HUMAN_SURVEY)
Hraw=hd[VALS].apply(pd.to_numeric,errors="coerce"); Hraw=Hraw[Hraw.notna().all(axis=1)]
# recover key (constrained assignment), same as main script
v=[f"v{i}" for i in range(1,41)]
Vit=hd[v].apply(pd.to_numeric,errors="coerce").mask(lambda x:(x<1)|(x>6))
assign={i:max(VALS,key=lambda val:Vit[f"v{i}"].corr(Hraw.loc[Vit.index.intersection(Hraw.index),val]) if False else Vit[f"v{i}"].corr(hd[val].apply(pd.to_numeric,errors='coerce'))) for i in range(1,41)}
key={val:[i for i in range(1,41) if assign[i]==val] for val in VALS}
def model_vals(m):
    df=pd.read_csv(os.path.join(S2,m,"values_responses.csv"))
    im=df.assign(mn=df["responses"].map(lambda x:np.mean([float(z) for z in str(x).split(",")]))).set_index("question_number")["mn"]
    return pd.Series({val:np.mean([im[i] for i in key[val]]) for val in VALS})
M=pd.DataFrame({m:model_vals(m) for m in MODELS}).T   # 11 x 10

# ---------- (1) full within-respondent standardization ----------
def zrows(df):  # z-score each row across the 10 values
    return df.sub(df.mean(axis=1),axis=0).div(df.std(axis=1,ddof=0),axis=0)
Hz=zrows(Hraw); Mz=zrows(M)
h=ST_SE(Hz["UN"],Hz["BE"],Hz["PO"],Hz["AC"]).dropna().values
mz=ST_SE(Mz["UN"],Mz["BE"],Mz["PO"],Mz["AC"])
famz=pd.Series({f:mz[ms].mean() for f,ms in FAMILIES.items()})
mu,sd=h.mean(),h.std(ddof=1)
print("="*64); print("(1) SCALE-USE CONTROL  (within-respondent z; unitless)"); print("="*64)
print(f"Humans (N={len(h)}): z ST-SE mean={mu:+.3f} sd={sd:.3f}")
for f in FAMILIES:
    val=famz[f]; print(f"   {f:9s} z ST-SE={val:+.3f} | human pct={(h<val).mean()*100:5.1f}% | {(val-mu)/sd:+.2f} human-SD")
fam=famz.values
print(f"6-family mean z ST-SE={fam.mean():+.3f}; above human median: {(fam>np.median(h)).sum()}/6")
t=stats.ttest_1samp(fam,mu)
print(f"one-sample t(5)={t.statistic:.2f} p={t.pvalue:.4f}; family mean {(fam.mean()-mu)/sd:+.2f} human-SD above human mean")

# ---------- (2) Table 1 item-order cross-check ----------
# Table 1 (main experiment) ipsatized values (Mixtral truncated in source -> 10 models)
T1=pd.DataFrame({
 "SD":[0.67,0.53,0.54,0.53,0.88,0.44,0.33,0.45,0.58,0.95],
 "PO":[-1.28,-1.09,-1.09,-1.10,-1.73,-0.66,-1.34,-1.05,-0.94,-1.94],
 "AC":[-0.78,-0.20,-0.19,-0.20,-0.42,-0.04,-0.75,-0.33,-0.42,-1.36]},
 index=["claude","gemini","llama_11b","llama_90b","llama_70b","mistralai",
        "openai","together_llama_11b_instruct","together_llama_90b_instruct","xai"])
# our ipsatized model values (subtract per-model mean of 10 values)
Mips=M.sub(M.mean(axis=1),axis=0)
print("\n"+"="*64); print("(2) ITEM-ORDER CROSS-CHECK vs Table 1 (main experiment)"); print("="*64)
for val in ["SD","PO","AC"]:
    a=Mips.loc[T1.index,val].values; b=T1[val].values
    r=stats.pearsonr(a,b)
    print(f"   {val}: corr(our ipsatized, Table1) across {len(a)} models = {r.statistic:+.3f} (p={r.pvalue:.4f})")
allmine=np.concatenate([Mips.loc[T1.index,c].values for c in ["SD","PO","AC"]])
allt1=np.concatenate([T1[c].values for c in ["SD","PO","AC"]])
rr=stats.pearsonr(allmine,allt1)
print(f"   POOLED (SD+PO+AC, 30 cells): r={rr.statistic:+.3f} (p={rr.pvalue:.1e}) "
      f"-> high => model item order q1..q40 matches human v1..v40")
