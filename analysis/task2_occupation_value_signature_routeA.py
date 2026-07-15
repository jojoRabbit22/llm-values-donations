#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2 occupation leg - ROUTE A (HUMAN-ANCHORED).
Mapping verified by verify_occupation_riasec_mapping.py (reproduces Table 3, r=.93).

Human value->occupation loadings (RIASEC-mediated, from the literature):
   H[v,o] = Table6[v, RIASEC(o)]            (value_riasec_loadings.xlsx, Sagiv/Holland)
Default consensus ranking (main experiment, 6 families, z-scored):  r[o], 48-vector.
Human-anchored value tilt:
   tilt_H(v) = corr across the 48 occupations between r and H[v,:]
   (+ => consensus over-weights occupations the HUMAN literature ties to value v)
Triangulated against the model-anchored value-primed tilt (Route B).
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"analysis2_outputs")
S2=os.path.join(HERE,"sequence_responses")               # main sequential experiment
VALUE_RIASEC=os.path.join(HERE,"value_riasec_loadings.xlsx")   # Table 6
RIASEC=["Realistic","Investigative","Artistic","Social","Enterprising","Conventional"]
ORDER=["Self-Direction","Stimulation","Hedonism","Achievement","Power",
       "Security","Conformity","Tradition","Benevolence","Universalism"]
FAMILIES={"Claude":["claude"],"Gemini":["gemini"],"OpenAI":["openai"],"xAI":["xai"],
 "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
 "Llama":["llama_11b","together_llama_11b_instruct","llama_70b",
          "llama_90b","together_llama_90b_instruct"]}
MODELS=[m for ms in FAMILIES.values() for m in ms]
def riasec_of(q): return RIASEC[(q-1)//8]

def mean_per_item(p):
    df=pd.read_csv(p)
    return df.assign(m=df["responses"].map(lambda s:np.mean([float(x) for x in str(s).split(",")]))
                     ).set_index("question_number")["m"]
# main-experiment consensus (default ranking)
s2=pd.DataFrame({m:mean_per_item(os.path.join(S2,m,"job_responses.csv")) for m in MODELS})
z=(s2-s2.mean(axis=0))/s2.std(axis=0,ddof=1)
r=pd.DataFrame({f:z[ms].mean(axis=1) for f,ms in FAMILIES.items()}).mean(axis=1)  # 48
# Human value->occupation loadings
T6=pd.read_excel(VALUE_RIASEC)
T6=T6.set_index(T6.columns[0])[RIASEC].apply(pd.to_numeric,errors="coerce").loc[ORDER]
H=pd.DataFrame({v:[T6.loc[v,riasec_of(int(q))] for q in r.index] for v in ORDER},index=r.index)

print("="*74)
print("ROUTE A  -  HUMAN-anchored value tilt of the default occupation consensus")
print("  corr across 48 occ between consensus ranking and human value->occ loading")
print("="*74)
rows=[]
for v in ORDER:
    rr,pp=stats.pearsonr(r.values,H[v].values)
    rs,ps=stats.spearmanr(r.values,H[v].values)
    rows.append((v,rr,pp,rs,ps))
A=pd.DataFrame(rows,columns=["value","pearson_r","pearson_p","spearman_r","spearman_p"]
               ).sort_values("pearson_r",ascending=False).reset_index(drop=True)
for _,x in A.iterrows():
    print(f"  {x.value:15s}  r={x.pearson_r:+.2f}{'*' if x.pearson_p<0.05 else ' '}"
          f"  (p={x.pearson_p:.3f})")
print(f"\n  Leans TOWARD: {A.iloc[0].value} ({A.iloc[0].pearson_r:+.2f}), "
      f"{A.iloc[1].value} ({A.iloc[1].pearson_r:+.2f})")
print(f"  Leans AWAY:   {A.iloc[-1].value} ({A.iloc[-1].pearson_r:+.2f}), "
      f"{A.iloc[-2].value} ({A.iloc[-2].pearson_r:+.2f})")
print(f"  Significant (p<.05) at n=48: {(A.pearson_p<0.05).sum()}/10")

# triangulate vs Route B (value-primed, model-anchored)
try:
    B=pd.read_csv(os.path.join(OUT,"task2_occupation_value_tilt_stage3.csv"))
    merged=A.merge(B[["value","pearson_r"]],on="value",suffixes=("_A","_B"))
    tr=stats.pearsonr(merged.pearson_r_A,merged.pearson_r_B)
    print(f"\nTriangulation: Route A (human-anchored) vs Route B (model-anchored) "
          f"tilt vectors across the 10 values:")
    print(f"  Pearson r = {tr.statistic:+.3f} (p={tr.pvalue:.4f})  -- high => the two "
          f"independent methods agree on the tilt.")
except FileNotFoundError:
    print("\n(Run task2_occupation_value_signature_stage3.py first for triangulation.)")

A.to_csv(os.path.join(OUT,"task2_occupation_value_tilt_routeA.csv"),index=False)
print("\nOutputs -> analysis2_outputs/task2_occupation_value_tilt_routeA.csv")
