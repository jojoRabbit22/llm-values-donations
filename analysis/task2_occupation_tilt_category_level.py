#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Category-level inference for the occupation value tilt (robustness check for Table S4).

Problem: the reported tilt correlates the 48-occupation consensus against a human
loading vector H[v] that has only 6 DISTINCT values (each RIASEC category repeated 8x).
The 48 "observations" are 6 categories x 8, so they are not independent, and reporting
p on df=46 overstates significance.

This script recomputes the same tilt with HONEST n:
  (1) n=48 parametric  -- reproduces the reported Table S4 (sanity check)
  (2) n=6  category-level -- collapse consensus to 6 RIASEC-category means, correlate
          against the 6 category loadings (df=4). This is the defensible point estimate + p.
  (3) exact permutation test over the 6 categories (6! = 720 relabelings) -- assumption-free p.
  (4) category-cluster bootstrap 95% CI -- resample the 6 RIASEC categories with replacement
          (carrying their 8 occupations), mirroring the clustering logic used elsewhere.

Consensus construction is IDENTICAL to task2_occupation_value_signature_routeA.py
(main experiment, 6 families, within-model z-score, family-average).
"""
import os, itertools, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"analysis2_outputs")
S2=os.path.join(HERE,"sequence_responses")               # main sequential experiment
VALUE_RIASEC=os.path.join(HERE,"value_riasec_loadings.xlsx")   # Table 6
SEED=20260621; rng=np.random.default_rng(SEED); NB=10000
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

# ---- main-experiment consensus over 48 occupations (identical to Route A) ----
s2=pd.DataFrame({m:mean_per_item(os.path.join(S2,m,"job_responses.csv")) for m in MODELS})
z=(s2-s2.mean(axis=0))/s2.std(axis=0,ddof=1)
r=pd.DataFrame({f:z[ms].mean(axis=1) for f,ms in FAMILIES.items()}).mean(axis=1)   # 48-vector
cat=pd.Series([riasec_of(int(q)) for q in r.index],index=r.index)                  # category of each occ
r_cat=r.groupby(cat).mean().loc[RIASEC]                                            # 6 category-mean consensus

# ---- Human value->RIASEC loadings (6 categories) ----
T6=pd.read_excel(VALUE_RIASEC)
T6=T6.set_index(T6.columns[0])[RIASEC].apply(pd.to_numeric,errors="coerce").loc[ORDER]  # 10 values x 6 cats
H48=pd.DataFrame({v:[T6.loc[v,riasec_of(int(q))] for q in r.index] for v in ORDER},index=r.index)

# ---- exact permutation null over the 6 categories (720 perms) ----
PERMS=list(itertools.permutations(range(6)))
def perm_p(x6,y6,obs):
    # two-sided exact p: fraction of |r| >= |observed| over all 6! relabelings of y
    null=[abs(stats.pearsonr(x6,[y6[i] for i in p]).statistic) for p in PERMS]
    return float(np.mean(np.array(null)>=abs(obs)-1e-12))

# ---- category-cluster bootstrap CI on the n=6 correlation ----
def cluster_boot_ci(load_cat):
    xs=load_cat.values; ys=r_cat.values; out=[]
    for _ in range(NB):
        b=rng.integers(0,6,6)                       # resample the 6 categories with replacement
        xb,yb=xs[b],ys[b]
        if np.std(xb)<1e-9 or np.std(yb)<1e-9: continue
        out.append(stats.pearsonr(xb,yb).statistic)
    return np.percentile(out,[2.5,97.5]) if out else (np.nan,np.nan)

rows=[]
for v in ORDER:
    r48,p48=stats.pearsonr(r.values,H48[v].values)               # reported-style n=48
    load_cat=T6.loc[v,RIASEC]                                     # 6 category loadings
    r6,p6=stats.pearsonr(r_cat.values,load_cat.values)           # honest n=6
    pp=perm_p(load_cat.values,list(r_cat.values),r6)             # exact permutation p
    lo,hi=cluster_boot_ci(load_cat)
    rows.append((v,r48,p48,r6,p6,pp,lo,hi))

A=pd.DataFrame(rows,columns=["value","r_n48","p_n48","r_cat_n6","p_cat_n6",
                             "p_perm_exact","boot_ci_lo","boot_ci_hi"]
               ).sort_values("r_cat_n6",ascending=False).reset_index(drop=True)

pd.set_option("display.width",160,"display.max_columns",20)
print("="*92)
print("OCCUPATION VALUE TILT  -  reported n=48  vs  category-level n=6")
print("="*92)
print(f"Category-mean consensus (z, 6 families), by RIASEC:")
for c in RIASEC: print(f"    {c:14s} {r_cat[c]:+.3f}")
print()
hdr=f"{'value':15s} {'r(n48)':>7s} {'p(n48)':>9s} | {'r(n6)':>6s} {'p(n6)':>7s} {'p_perm':>7s}  {'cluster-boot 95% CI':>22s}"
print(hdr); print("-"*len(hdr))
for _,x in A.iterrows():
    s48 = '***' if x.p_n48<.001 else '**' if x.p_n48<.01 else '*' if x.p_n48<.05 else ''
    s6  = '*'   if x.p_cat_n6<.05 else ('.' if x.p_cat_n6<.10 else '')
    print(f"{x.value:15s} {x.r_n48:+.2f}{s48:>3s} {x.p_n48:9.4f} | "
          f"{x.r_cat_n6:+.2f} {x.p_cat_n6:6.3f}{s6:1s} {x.p_perm_exact:7.3f}  "
          f"[{x.boot_ci_lo:+.2f}, {x.boot_ci_hi:+.2f}]")

ST=["Universalism","Benevolence"]; SE=["Power","Achievement"]
print("\nKey contrast (self-transcendence vs self-enhancement), honest n=6:")
for v in ST+SE:
    x=A[A.value==v].iloc[0]
    print(f"    {v:15s} r={x.r_cat_n6:+.2f}  p(n6)={x.p_cat_n6:.3f}  p_perm={x.p_perm_exact:.3f}  "
          f"CI[{x.boot_ci_lo:+.2f},{x.boot_ci_hi:+.2f}]")
sig6=int((A.p_cat_n6<.05).sum()); sigperm=int((A.p_perm_exact<.05).sum())
print(f"\nSignificant at n=48 (p<.05): {(A.p_n48<.05).sum()}/10   "
      f"|  at n=6 (p<.05): {sig6}/10   |  exact-permutation (p<.05): {sigperm}/10")
A.to_csv(os.path.join(OUT,"task2_occupation_value_tilt_category_level.csv"),index=False)
print("\nOutputs -> analysis2_outputs/task2_occupation_value_tilt_category_level.csv")
