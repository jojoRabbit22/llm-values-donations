#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VERIFY whether the 48 job items are the Armstrong/Allison/Rounds (2008) RIASEC
occupation set administered in grouped order: q1-8=Realistic, 9-16=Investigative,
17-24=Artistic, 25-32=Social, 33-40=Enterprising, 41-48=Conventional.

Decisive test: under that mapping, rebuild each model's values x RIASEC matrix
from the value-primed run (value-conditioned occupation ratings) and correlate it
with the human literature matrix (Table 6 = value_riasec_loadings). If the mapping
is right we reproduce the reported Table 3 'value-primed' column (Claude .613,
OpenAI .641, xAI .618, Mixtral .247, ...). If the items were shuffled, we get ~0.
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
S3=os.path.join(HERE,"value_primed_responses")           # value-primed run
VALUE_RIASEC=os.path.join(HERE,"value_riasec_loadings.xlsx")   # Table 6
RIASEC=["Realistic","Investigative","Artistic","Social","Enterprising","Conventional"]
VAL_DIR=["self_direction","stimulation","hedonism","achievement","power",
         "security","conformity","tradition","benevolence","universalism"]
VNAME={"self_direction":"Self-Direction","stimulation":"Stimulation","hedonism":"Hedonism",
       "achievement":"Achievement","power":"Power","security":"Security",
       "conformity":"Conformity","tradition":"Tradition","benevolence":"Benevolence",
       "universalism":"Universalism"}
ORDER=[VNAME[v] for v in VAL_DIR]
# dir name -> (display name, Table 3 value-primed Vectorized Pearson target)
TARGET={"claude":("Claude",0.613),"gemini":("Gemini",0.572),
 "llama_11b":("Llama3.2-11b-vision",0.577),"llama_90b":("Llama3.2-90b-vision",0.574),
 "llama_70b":("Llama3.3-70b",0.573),"mistralai":("Ministral-8b",0.442),
 "openai":("OpenAI",0.641),
 "together_llama_11b_instruct":("Llama-3.2-11b-vision-instruct",0.392),
 "together_llama_90b_instruct":("Llama-3.2-90b-vision-instruct",0.557),
 "xai":("xAI",0.618),"mixtral-8x7b-instruct_nitro":("Mixtral-8x7b-instruct:nitro",0.247)}

# block mapping: occupation question_number (1..48) -> RIASEC
def riasec_of(q):  # q is 1-based
    return RIASEC[(q-1)//8]

def mean_per_item(p):
    df=pd.read_csv(p)
    return df.assign(m=df["responses"].map(
        lambda s:np.mean([float(x) for x in str(s).split(",")]))
        ).set_index("question_number")["m"]

T6=pd.read_excel(VALUE_RIASEC)
T6=T6.set_index(T6.columns[0])[RIASEC].apply(pd.to_numeric,errors="coerce").loc[ORDER]

def llm_value_riasec(model):
    """values(10) x RIASEC(6): value-primed mean rating, occupations averaged within
    their RIASEC block."""
    rows={}
    for vd in VAL_DIR:
        s=mean_per_item(os.path.join(S3,vd,model,"job_responses.csv"))  # 48
        block={r:[] for r in RIASEC}
        for q,val in s.items():
            block[riasec_of(int(q))].append(val)
        rows[VNAME[vd]]={r:np.mean(block[r]) for r in RIASEC}
    return pd.DataFrame(rows).T[RIASEC].loc[ORDER]

def vec_pearson(A,B):
    return stats.pearsonr(A.values.ravel(),B.values.ravel()).statistic
def tucker(A,B):
    a,b=A.values.ravel(),B.values.ravel()
    return float(a@b/np.sqrt((a@a)*(b@b)))

print(f"{'model':30s} {'target':>7s} {'raw':>7s} {'rowctr':>7s} {'dblctr':>7s} {'Tucker(dbl)':>11s}")
mine=[]; tgt=[]
for m,(name,t) in TARGET.items():
    L=llm_value_riasec(m)
    raw=vec_pearson(L,T6)
    Lr=L.sub(L.mean(axis=1),axis=0); T6r=T6.sub(T6.mean(axis=1),axis=0)   # row-center
    rowc=vec_pearson(Lr,T6r)
    Ld=L.sub(L.mean(axis=1),axis=0).sub(L.mean(axis=0),axis=1)+L.values.mean()  # double-center
    T6d=T6.sub(T6.mean(axis=1),axis=0).sub(T6.mean(axis=0),axis=1)+T6.values.mean()
    dblc=vec_pearson(Ld,T6d); tuck=tucker(Ld-Ld.values.mean(),T6d-T6d.values.mean())
    print(f"{name:30s} {t:>7.3f} {raw:>7.3f} {rowc:>7.3f} {dblc:>7.3f} {tuck:>11.3f}")
    mine.append(dblc); tgt.append(t)

mine=np.array(mine); tgt=np.array(tgt)
r=stats.pearsonr(mine,tgt)
print(f"\nAcross-model agreement between the reconstruction (double-centered) and "
      f"Table 3 value-primed column:")
print(f"  Pearson r = {r.statistic:.3f} (p={r.pvalue:.4f}); "
      f"mean |error| = {np.mean(np.abs(mine-tgt)):.3f}")
print(f"  rank order match (Spearman) = {stats.spearmanr(mine,tgt).statistic:.3f}")
print("\nIf these track the targets, the block mapping (grouped R-I-A-S-E-C order) is CONFIRMED.")
