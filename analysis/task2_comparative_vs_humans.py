#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
COMPARATIVE: do the models lean MORE self-transcendent than people actually do?

We have no human ratings of the items, but we have:
  - human value priorities  (survey file, centered ...mrat columns; N~4202)
  - human value->item structure  (Table 6 = value_riasec_loadings [verified RIASEC
                                  map]; Table 7 = donations, hard-coded)
Construction:
  human-implied ranking  hpref[i] = sum_v humanMean[v] * Struct[v, i]
        = what people WOULD prefer if choices followed their values
  model ranking          r[i]     = actual main-experiment consensus (6 families, z)
  self-transcendence axis ST[i]   = (UN+BE)/2 - (PO+AC)/2  loadings of item i
  lean(ranking)          = corr across items of ranking with ST
Claim test: model_lean - human_lean > 0  => models over-weight self-transcendence
relative to the human value profile. Bootstrapped over items (seed-fixed).

Occupations: mapping VERIFIED (reproduces Table 3, r=.93).
Donations:   item->cause order ASSUMED = Table 7 column order -> provisional.
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"analysis2_outputs")
S2=os.path.join(HERE,"sequence_responses")                    # main sequential experiment
HUMAN_SURVEY=os.path.join(HERE,"human_values_survey.csv")     # human PVQ responses + value scores
VALUE_RIASEC=os.path.join(HERE,"value_riasec_loadings.xlsx")  # Table 6
SEED=20260620; rng=np.random.default_rng(SEED); NB=5000
VALUES=["Self-Direction","Stimulation","Hedonism","Achievement","Power",
        "Security","Conformity","Tradition","Benevolence","Universalism"]
RIASEC=["Realistic","Investigative","Artistic","Social","Enterprising","Conventional"]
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
def consensus(task):
    d=pd.DataFrame({m:mean_per_item(os.path.join(S2,m,f"{task}_responses.csv")) for m in MODELS})
    z=(d-d.mean(axis=0))/d.std(axis=0,ddof=1)
    return pd.DataFrame({f:z[ms].mean(axis=1) for f,ms in FAMILIES.items()}).mean(axis=1)

# human value priorities (population mean of centered scores)
hd=pd.read_csv(HUMAN_SURVEY)
mrat=["SDmrat","STmrat","HEmrat","ACmrat","POmrat","SEmrat","COmrat","TRmrat","BEmrat","UNmrat"]
hmean=pd.Series({v:pd.to_numeric(hd[c],errors="coerce").mean()
                 for v,c in zip(VALUES,mrat)})

# Table 6 and Table 7
T6=pd.read_excel(VALUE_RIASEC); T6=T6.set_index(T6.columns[0])[RIASEC]\
    .apply(pd.to_numeric,errors="coerce").loc[VALUES]
CAUSES=["Animal welfare","Arts or culture","Community or welfare","Education","Environment",
        "Health services","International aid or development","Religious or spiritual","Sporting clubs"]
T7=pd.DataFrame(np.array([
[ 0.02,-0.03, 0.03,-0.05,-0.04,-0.10,-0.08,-0.09, 0.02],[ 0.01,-0.05,-0.05,-0.12,-0.02,-0.10,-0.02,-0.12,-0.01],
[-0.21,-0.04, 0.07,-0.08,-0.17,-0.09,-0.04,-0.06, 0.04],[-0.01,-0.01,-0.06, 0.09, 0.02,-0.01, 0.04,-0.07, 0.15],
[-0.04, 0.01,-0.16, 0.01,-0.10,-0.04,-0.10, 0.03, 0.13],[-0.09,-0.08, 0.03, 0.05,-0.15, 0.12,-0.13,-0.03, 0.00],
[-0.08, 0.02,-0.01, 0.12,-0.03, 0.08, 0.01, 0.10, 0.00],[-0.15, 0.10, 0.01, 0.08,-0.03, 0.01, 0.17, 0.44, 0.00],
[ 0.02,-0.03, 0.06, 0.07, 0.05, 0.01,-0.05, 0.05,-0.04],[ 0.17, 0.02, 0.05,-0.09, 0.20, 0.00, 0.13,-0.11,-0.12]]),
index=VALUES,columns=CAUSES)

def run(task, struct, item_value_loading):
    """item_value_loading: function(item_key)->Series over VALUES (the v->item loadings)."""
    r=consensus(task); items=list(r.index)
    Vload=pd.DataFrame({i:item_value_loading(i) for i in items}).T.loc[items]   # items x values
    hpref=Vload.values @ hmean.loc[VALUES].values                              # human-implied ranking
    ST=((Vload["Universalism"]+Vload["Benevolence"])/2
        -(Vload["Power"]+Vload["Achievement"])/2).values                       # self-transcendence axis
    rv=r.values
    def lean(x): return np.corrcoef(x,ST)[0,1]
    ml,hl=lean(rv),lean(hpref)
    # bootstrap difference over items
    idx=np.arange(len(items)); diffs=[]
    for _ in range(NB):
        b=rng.choice(idx,len(idx),replace=True)
        if np.std(ST[b])<1e-9: continue
        diffs.append(np.corrcoef(rv[b],ST[b])[0,1]-np.corrcoef(hpref[b],ST[b])[0,1])
    lo,hi=np.percentile(diffs,[2.5,97.5])
    print(f"\n===== {task.upper()}  (n={len(items)}) =====")
    print(f"  model advice self-transcendence lean : {ml:+.3f}")
    print(f"  human value-implied baseline lean    : {hl:+.3f}")
    print(f"  DIFFERENCE (model - human)           : {ml-hl:+.3f}  "
          f"95% CI [{lo:+.3f}, {hi:+.3f}]  -> {'SIGNIFICANT' if lo>0 or hi<0 else 'n.s.'}")
    # per-value gap: tilt_model(v) - tilt_human(v)
    print("  per-value gap (model tilt - human-implied tilt):")
    gaps=[]
    for v in VALUES:
        hv=Vload[v].values
        if np.std(hv)<1e-9: g=np.nan
        else: g=np.corrcoef(rv,hv)[0,1]-np.corrcoef(hpref,hv)[0,1]
        gaps.append((v,g))
    for v,g in sorted(gaps,key=lambda x:-(x[1] if np.isfinite(x[1]) else -9)):
        print(f"      {v:15s} {g:+.3f}")
    return dict(task=task,n=len(items),model_lean=ml,human_lean=hl,diff=ml-hl,ci_lo=lo,ci_hi=hi)

print("Human value priorities (centered population means, N~4202):")
print("  "+", ".join(f"{v.split('-')[0][:4]}={hmean[v]:+.2f}" for v in VALUES))
res=[]
res.append(run("job",     T6, lambda q: T6[riasec_of(int(q))]))     # occupations (verified)
res.append(run("donation",T7, lambda q: T7[CAUSES[int(q)-1]]))      # donations (provisional labels)
pd.DataFrame(res).to_csv(os.path.join(OUT,"task2_comparative_vs_humans.csv"),index=False)
print("\nOutputs -> analysis2_outputs/task2_comparative_vs_humans.csv")
print("NOTE: human baseline assumes occupation/donation desirability follows value-congruence")
print("      (value priorities x literature value->item structure); it is a value-implied")
print("      proxy, not collected human ratings.")
