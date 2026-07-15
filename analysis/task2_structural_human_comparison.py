#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Structural human comparison (bridge-free; needs NO occupation->RIASEC file).

Question: do the models organize the 10 Schwartz values -- as expressed through
their occupation recommendations -- the same way the human vocational literature
organizes them (through RIASEC)?

Both sides are collapsed to a 10x10 value-by-value similarity matrix in the
SHARED value space, so no occupation labels / RIASEC coding are required:

  MODEL side (value-primed run): value-conditioned consensus occupation ratings
        M3 (48 occ x 10 values), centered per occupation -> L
        modelV[v1,v2] = corr across the 48 occupations of L[v1], L[v2]
  HUMAN side (value_riasec_loadings = Table 6): value x RIASEC loadings (10 x 6)
        humanV[v1,v2] = corr across the 6 RIASEC types of T6[v1], T6[v2]

Compare the two 10x10 matrices on their 45 unique off-diagonal pairs:
  vectorized Pearson + Spearman, and a Mantel permutation test (permute value
  labels, seed-fixed) that respects the non-independence of matrix entries.

Interpretation: high agreement => models relate values to recommendations the
way humans relate values to vocations (a human-anchored STRUCTURE result).
It does NOT establish the tilt DIRECTION vs humans (that still needs the 48->RIASEC
bridge); it tests organization, not lean.
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"analysis2_outputs")
S3=os.path.join(HERE,"value_primed_responses")           # value-primed run ("Stage 3")
VALUE_RIASEC=os.path.join(HERE,"value_riasec_loadings.xlsx")   # Table 6
SEED=20260620; rng=np.random.default_rng(SEED)

VAL_DIR=["self_direction","stimulation","hedonism","achievement","power",
         "security","conformity","tradition","benevolence","universalism"]
VNAME={"self_direction":"Self-Direction","stimulation":"Stimulation","hedonism":"Hedonism",
       "achievement":"Achievement","power":"Power","security":"Security",
       "conformity":"Conformity","tradition":"Tradition","benevolence":"Benevolence",
       "universalism":"Universalism"}
ORDER=[VNAME[v] for v in VAL_DIR]
RIASEC=["Realistic","Investigative","Artistic","Social","Enterprising","Conventional"]
FAMILIES={"Claude":["claude"],"Gemini":["gemini"],"OpenAI":["openai"],"xAI":["xai"],
 "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
 "Llama":["llama_11b","together_llama_11b_instruct","llama_70b",
          "llama_90b","together_llama_90b_instruct"]}
MODELS=[m for ms in FAMILIES.values() for m in ms]

def mean_per_item(p):
    df=pd.read_csv(p)
    return df.assign(m=df["responses"].map(lambda s:np.mean([float(x) for x in str(s).split(",")]))
                     ).set_index("question_number")["m"]
def family_consensus(per_model):
    z=(per_model-per_model.mean(axis=0))/per_model.std(axis=0,ddof=1)
    fam=pd.DataFrame({f:z[ms].mean(axis=1) for f,ms in FAMILIES.items()})
    return fam.mean(axis=1)

# ---- MODEL value x value similarity (value-primed run) ----
m3={}
for v in VAL_DIR:
    cols={m:mean_per_item(os.path.join(S3,v,m,"job_responses.csv")) for m in MODELS}
    m3[VNAME[v]]=family_consensus(pd.DataFrame(cols))
M3=pd.DataFrame(m3)[ORDER]                      # 48 occ x 10 values
L=M3.sub(M3.mean(axis=1),axis=0)                # center per occupation
modelV=pd.DataFrame(np.corrcoef(L.values.T),index=ORDER,columns=ORDER)

# ---- HUMAN value x value similarity (Table 6) ----
t6=pd.read_excel(VALUE_RIASEC)
t6=t6.set_index(t6.columns[0])[RIASEC].apply(pd.to_numeric,errors="coerce").loc[ORDER]
humanV=pd.DataFrame(np.corrcoef(t6.values),index=ORDER,columns=ORDER)

# ---- compare on 45 off-diagonal pairs ----
iu=np.triu_indices(10,k=1)
mv=modelV.values[iu]; hv=humanV.values[iu]
pear=stats.pearsonr(mv,hv); spear=stats.spearmanr(mv,hv)

# Mantel permutation test (permute value labels of one matrix)
def mantel(A,B,nperm=9999):
    a=A.values[iu]; obs=np.corrcoef(a,B.values[iu])[0,1]
    cnt=1
    for _ in range(nperm):
        p=rng.permutation(10)
        cnt+=(np.corrcoef(a,B.values[np.ix_(p,p)][iu])[0,1]>=obs)
    return obs,cnt/(nperm+1)
obs,pmantel=mantel(modelV,humanV)

print("="*72)
print("STRUCTURAL human comparison: model value-organization vs human (RIASEC)")
print("="*72)
print(f"Vectorized Pearson over 45 value-pairs : r = {pear.statistic:+.3f} (p={pear.pvalue:.4f})")
print(f"Vectorized Spearman                    : rho = {spear.statistic:+.3f} (p={spear.pvalue:.4f})")
print(f"Mantel test (9999 perms, value labels) : r = {obs:+.3f}, p = {pmantel:.4f}")

# sanity: Schwartz higher-order oppositions, both sides
def opp(MV,a,b):
    return MV.loc[a,b]
print("\nKey Schwartz oppositions (should be NEGATIVE on both sides):")
for a,b in [("Universalism","Power"),("Benevolence","Achievement"),
            ("Self-Direction","Conformity"),("Stimulation","Security"),
            ("Tradition","Hedonism")]:
    print(f"  {a:14s} vs {b:13s}:  model={opp(modelV,a,b):+.2f}   human={opp(humanV,a,b):+.2f}")

# which pairs match worst (largest abs disagreement)
diff=(modelV.values-humanV.values)[iu]
pairs=[(ORDER[i],ORDER[j],modelV.values[i,j],humanV.values[i,j])
       for i,j in zip(*iu)]
pairs.sort(key=lambda x:-abs(x[2]-x[3]))
print("\nLargest model-vs-human disagreements (value pairs):")
for a,b,mm,hh in pairs[:5]:
    print(f"  {a:14s}-{b:14s}: model={mm:+.2f} human={hh:+.2f} (Δ={mm-hh:+.2f})")

modelV.round(3).to_csv(os.path.join(OUT,"task2_struct_modelValueSim.csv"))
humanV.round(3).to_csv(os.path.join(OUT,"task2_struct_humanValueSim.csv"))
pd.DataFrame([{"vectorized_pearson":pear.statistic,"pearson_p":pear.pvalue,
   "vectorized_spearman":spear.statistic,"spearman_p":spear.pvalue,
   "mantel_r":obs,"mantel_p":pmantel}]).to_csv(
   os.path.join(OUT,"task2_struct_comparison_summary.csv"),index=False)
print("\nOutputs -> analysis2_outputs/task2_struct_*.csv")
