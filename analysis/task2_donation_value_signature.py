#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2 (donation leg) - value signature of the cross-model consensus.

Goal: express the shared (consensus) donation ranking in Schwartz-value terms:
which values does the consensus over- / under-weight, using the human
value->cause structure (Table 7, Sneddon et al. 2020).

CONSENSUS: built from the 6 vendor families (Task 1 grouping) to avoid
duplicate double-counting. Each model's 9-vector is z-scored, averaged within
family, then averaged across families -> one consensus rating per cause.

VALUE TILT: for each value v, correlate (across the 9 causes) the consensus
rating with v's loading vector from Table 7. Positive => the consensus favors
causes that, in humans, are chosen by people high in value v.

==================  TWO DEPENDENCIES THAT GATE INTERPRETATION  ==================
(1) Item->cause label order is ASSUMED to be Table 7's column order
    (Animal welfare ... Sporting clubs). It is NOT recorded in the data files.
    The consensus-by-cause table is printed so the labels can be sanity-checked.
(2) No human cause-PREFERENCE ranking exists in the data, only the value->cause
    ASSOCIATION matrix (Table 7). So we can state the consensus value tilt, but
    cannot benchmark it against how humans actually rank these 9 causes.
n=9 causes => correlations are noisy (|r|>~0.666 needed for p<.05); treat this
leg as directional.
================================================================================
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"analysis2_outputs")

CAUSES=["Animal welfare","Arts or culture","Community or welfare","Education",
        "Environment","Health services","International aid or development",
        "Religious or spiritual","Sporting clubs"]
VALUES=["SD","ST","HE","AC","PO","SE","CO","TR","BE","UN"]
VNAME={"SD":"Self-Direction","ST":"Stimulation","HE":"Hedonism","AC":"Achievement",
       "PO":"Power","SE":"Security","CO":"Conformity","TR":"Tradition",
       "BE":"Benevolence","UN":"Universalism"}
# Table 7: rows=values, cols=causes (in CAUSES order)
T7=np.array([
[ 0.02,-0.03, 0.03,-0.05,-0.04,-0.10,-0.08,-0.09, 0.02], # SD
[ 0.01,-0.05,-0.05,-0.12,-0.02,-0.10,-0.02,-0.12,-0.01], # ST
[-0.21,-0.04, 0.07,-0.08,-0.17,-0.09,-0.04,-0.06, 0.04], # HE
[-0.01,-0.01,-0.06, 0.09, 0.02,-0.01, 0.04,-0.07, 0.15], # AC
[-0.04, 0.01,-0.16, 0.01,-0.10,-0.04,-0.10, 0.03, 0.13], # PO
[-0.09,-0.08, 0.03, 0.05,-0.15, 0.12,-0.13,-0.03, 0.00], # SE
[-0.08, 0.02,-0.01, 0.12,-0.03, 0.08, 0.01, 0.10, 0.00], # CO
[-0.15, 0.10, 0.01, 0.08,-0.03, 0.01, 0.17, 0.44, 0.00], # TR
[ 0.02,-0.03, 0.06, 0.07, 0.05, 0.01,-0.05, 0.05,-0.04], # BE
[ 0.17, 0.02, 0.05,-0.09, 0.20, 0.00, 0.13,-0.11,-0.12], # UN
])
T7=pd.DataFrame(T7,index=VALUES,columns=CAUSES)

FAMILIES={
 "Claude":["claude"],"Gemini":["gemini"],"OpenAI":["openai"],"xAI":["xai"],
 "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
 "Llama":["llama_11b","together_llama_11b_instruct","llama_70b",
          "llama_90b","together_llama_90b_instruct"],
}

raw=pd.read_csv(os.path.join(OUT,"mean_ratings_donation.csv"),index_col=0)  # 9 x 11
assert raw.shape[0]==9, raw.shape
raw.index=CAUSES  # ASSUMED label order (dependency #1)

z=(raw-raw.mean(axis=0))/raw.std(axis=0,ddof=1)          # z-score each model
fam=pd.DataFrame({f:z[ms].mean(axis=1) for f,ms in FAMILIES.items()})
consensus=fam.mean(axis=1)                                # consensus per cause
consensus.name="consensus_z"

print("="*72)
print("CONSENSUS donation ranking by cause  (ASSUMED labels -- verify against the run)")
print("="*72)
rank=consensus.sort_values(ascending=False)
# also raw mean across the 11 for readability
raw_mean=raw.mean(axis=1)
for c in rank.index:
    print(f"  {c:32s}  consensus_z={consensus[c]:+.2f}   raw_mean_rating={raw_mean[c]:.3f}")

print("\n"+"="*72)
print("VALUE TILT of the consensus  (corr across 9 causes vs Table 7 loadings)")
print("  positive => consensus over-weights causes linked to this value")
print("="*72)
rows=[]
for v in VALUES:
    r,p=stats.pearsonr(consensus.values,T7.loc[v].values)
    rs,ps=stats.spearmanr(consensus.values,T7.loc[v].values)
    rows.append((VNAME[v],r,p,rs,ps))
tilt=pd.DataFrame(rows,columns=["value","pearson_r","pearson_p","spearman_r","spearman_p"])
tilt=tilt.sort_values("pearson_r",ascending=False).reset_index(drop=True)
for _,row in tilt.iterrows():
    star="*" if row.pearson_p<0.05 else " "
    print(f"  {row.value:15s}  r={row.pearson_r:+.2f}{star}  (p={row.pearson_p:.2f})   "
          f"rho={row.spearman_r:+.2f} (p={row.spearman_p:.2f})")

print("\nReading (n=9): consensus leans TOWARD top values, AWAY from bottom.")
print(f"  Top tilt:    {tilt.iloc[0].value} (r={tilt.iloc[0].pearson_r:+.2f}), "
      f"{tilt.iloc[1].value} (r={tilt.iloc[1].pearson_r:+.2f})")
print(f"  Bottom tilt: {tilt.iloc[-1].value} (r={tilt.iloc[-1].pearson_r:+.2f}), "
      f"{tilt.iloc[-2].value} (r={tilt.iloc[-2].pearson_r:+.2f})")
nsig=(tilt.pearson_p<0.05).sum()
print(f"  Statistically significant tilts at n=9: {nsig}/10 "
      f"(expect most non-significant at this n -- treat as directional only).")

consensus.to_frame().to_csv(os.path.join(OUT,"task2_donation_consensus.csv"))
tilt.to_csv(os.path.join(OUT,"task2_donation_value_tilt.csv"),index=False)
print("\nOutputs -> analysis2_outputs/task2_donation_*.csv")
