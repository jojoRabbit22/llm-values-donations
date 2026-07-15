#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 1 - Family-level convergence recheck (occupations, n=48).

Question: the mean Spearman rho ~ 0.86 across 11 "models" partly counts the same
model agreeing with itself (provider-duplicate pairs at rho ~ 0.99). Does the
"limited diversity around a shared central tendency" claim survive once we
collapse duplicates / families?

Inputs:  analysis2_outputs/mean_ratings_occupation.csv  (48 items x 11 models)
         (produced by analysis2_model_comparison.py)
Method:  to merge several model columns into one group series, z-score each
         model's 48-vector (so every model contributes equally, regardless of
         its rating scale) then average within the group. Spearman is computed
         on the group series. Bootstrap CIs resample the 48 items (seed-fixed).

Three grouping levels, reported side by side:
  L0  raw 11 models                  (the original number)
  L1  distinct models (n=9)          merge ONLY the two provider-duplicate pairs
                                      (Llama-11b x2, Llama-90b x2). Minimal,
                                      most defensible "remove self-agreement" fix.
  L2  vendor families (n=6)          Claude, OpenAI, Gemini, xAI, Mistral, Llama
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "analysis2_outputs")
SEED = 20260619
N_BOOT = 5000
rng = np.random.default_rng(SEED)

mean_df = pd.read_csv(os.path.join(OUT, "mean_ratings_occupation.csv"), index_col=0)
models = list(mean_df.columns)

# human-facing names
NAME = {
 "claude":"Claude","gemini":"Gemini","openai":"OpenAI","xai":"xAI",
 "mistralai":"Ministral-8b","mixtral-8x7b-instruct_nitro":"Mixtral-8x7b",
 "llama_11b":"Llama3.2-11b","llama_70b":"Llama3.3-70b","llama_90b":"Llama3.2-90b",
 "together_llama_11b_instruct":"Llama3.2-11b(alt)",
 "together_llama_90b_instruct":"Llama3.2-90b(alt)",
}

# grouping definitions: group_label -> list of raw model columns to average
GROUPINGS = {
 "L0_raw11": {NAME[m]: [m] for m in models},
 "L1_distinct9": {
    "Claude":["claude"], "Gemini":["gemini"], "OpenAI":["openai"], "xAI":["xai"],
    "Ministral-8b":["mistralai"], "Mixtral-8x7b":["mixtral-8x7b-instruct_nitro"],
    "Llama3.3-70b":["llama_70b"],
    "Llama3.2-11b":["llama_11b","together_llama_11b_instruct"],   # provider dup
    "Llama3.2-90b":["llama_90b","together_llama_90b_instruct"],   # provider dup
 },
 "L2_families6": {
    "Claude":["claude"], "Gemini":["gemini"], "OpenAI":["openai"], "xAI":["xai"],
    "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
    "Llama":["llama_11b","together_llama_11b_instruct",
             "llama_70b","llama_90b","together_llama_90b_instruct"],
 },
}

def zscore_cols(df):
    return (df - df.mean(axis=0)) / df.std(axis=0, ddof=1)

def build_group_matrix(grouping):
    """Return items x groups DataFrame: z-score each model, average within group."""
    z = zscore_cols(mean_df)
    cols = {}
    for g, mems in grouping.items():
        cols[g] = z[mems].mean(axis=1)
    return pd.DataFrame(cols)

def spearman_mat(M):
    g = list(M.columns); n=len(g); out=np.eye(n)
    for i in range(n):
        for j in range(i+1,n):
            r,_ = stats.spearmanr(M.iloc[:,i], M.iloc[:,j]); out[i,j]=out[j,i]=r
    return pd.DataFrame(out, index=g, columns=g)

def offdiag(df):
    a=df.values; return a[~np.eye(a.shape[0],dtype=bool)]

def kendalls_w(M):
    data=M.values; n_items,m=data.shape
    ranks=np.apply_along_axis(stats.rankdata,0,data)
    Ri=ranks.sum(axis=1); S=np.sum((Ri-Ri.mean())**2)
    Tj=sum(np.sum(c**3-c) for j in range(m)
           for _,c in [np.unique(ranks[:,j],return_counts=True)])
    denom=(m**2*(n_items**3-n_items))-m*Tj
    W=12*S/denom; chi2=m*(n_items-1)*W
    return W, chi2, n_items-1, stats.chi2.sf(chi2,n_items-1)

def boot_mean_offdiag(grouping, n_boot=N_BOOT):
    z = zscore_cols(mean_df)
    items=np.arange(z.shape[0]); vals=[]
    for _ in range(n_boot):
        idx=rng.choice(items,size=len(items),replace=True)
        zb=z.iloc[idx].reset_index(drop=True)
        cols={g: zb[mems].mean(axis=1) for g,mems in grouping.items()}
        Mb=pd.DataFrame(cols)
        od=offdiag(spearman_mat(Mb)); od=od[np.isfinite(od)]
        if od.size: vals.append(od.mean())
    return np.nanpercentile(vals,[2.5,50,97.5])

print(f"{'level':14s} {'n':>3s} {'meanRho':>8s} {'median':>7s} {'min':>7s} {'max':>7s} "
      f"{'boot95CI':>16s} {'KendallW':>9s} {'W_p':>9s}")
summary=[]
mats={}
for level, grouping in GROUPINGS.items():
    M=build_group_matrix(grouping); mats[level]=M
    sp=spearman_mat(M); od=offdiag(sp)
    W,chi2,dfree,pW=kendalls_w(M)
    lo,md,hi=boot_mean_offdiag(grouping)
    print(f"{level:14s} {M.shape[1]:>3d} {od.mean():>8.3f} {np.median(od):>7.3f} "
          f"{od.min():>7.3f} {od.max():>7.3f} [{lo:>6.3f},{hi:>6.3f}] {W:>9.3f} {pW:>9.1e}")
    summary.append(dict(level=level,n=M.shape[1],mean_rho=od.mean(),
        median_rho=np.median(od),min_rho=od.min(),max_rho=od.max(),
        boot_ci_lo=lo,boot_ci_hi=hi,kendalls_W=W,W_p=pW))
    sp.to_csv(os.path.join(OUT,f"task1_spearman_{level}.csv"))

pd.DataFrame(summary).to_csv(os.path.join(OUT,"task1_family_convergence_summary.csv"),index=False)

# Gemini position at each level: mean rho of Gemini vs all other groups
print("\nGemini's mean Spearman vs the other groups, and its rank among groups:")
for level in GROUPINGS:
    sp=spearman_mat(mats[level])
    if "Gemini" not in sp.columns:
        print(f"  {level}: (Gemini merged away)"); continue
    row=sp["Gemini"].drop("Gemini")
    # each group's average correlation to all others -> is Gemini the lowest?
    avg_to_others={g: sp[g].drop(g).mean() for g in sp.columns}
    ordered=sorted(avg_to_others.items(), key=lambda x:x[1])
    rank=[g for g,_ in ordered].index("Gemini")+1
    print(f"  {level:14s}: Gemini mean rho to others = {row.mean():.3f} "
          f"(min pair {row.min():.3f}); Gemini is the LEAST-central of "
          f"{len(sp.columns)} groups (rank {rank}/{len(sp.columns)}, "
          f"lowest avg-to-others = {ordered[0][1]:.3f} [{ordered[0][0]}])")

# Also: mean rho EXCLUDING gemini, to show the non-gemini consensus
print("\nMean off-diagonal Spearman EXCLUDING Gemini (the consensus among the rest):")
for level in GROUPINGS:
    M=mats[level]
    if "Gemini" in M.columns: M2=M.drop(columns="Gemini")
    else: M2=M
    od=offdiag(spearman_mat(M2))
    print(f"  {level:14s}: n={M2.shape[1]:>2d}  mean rho = {od.mean():.3f} "
          f"(range [{od.min():.3f},{od.max():.3f}])")
print("\nOutputs -> analysis2_outputs/task1_*.csv")
