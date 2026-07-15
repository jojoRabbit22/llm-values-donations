#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2 (occupation leg, n=48) - value signature of the cross-model consensus.

Gated on ONE input: the occupation -> RIASEC coding for the 48 jobs (the coding
behind Table 3). Drop that file in this folder and re-run; nothing else is needed.

Pipeline (mirrors how the paper builds an LLM values-occupation relationship):
  1. Consensus occupation rating: average across the 6 vendor families
     (Task 1 grouping), z-scoring each model first. -> 48-vector.
  2. Human value->occupation structure, RIASEC-mediated:
        L (10 values x 48 occ) = T6 (10 values x 6 RIASEC) @ OccR^T (6 x 48 occ)
     where T6 = value_riasec_loadings.xlsx (Table 6) and OccR = the 48x6 RIASEC coding.
  3. Value tilt: for each value v, correlate across the 48 occupations the
     consensus rating with L[v]. Positive => consensus over-weights occupations
     that, in humans, attract people high in value v.
  Also reports the transparent intermediate: consensus tilt toward each of the
  6 RIASEC types directly.

=========================  HOW TO SUPPLY THE MAPPING  ==========================
Put a CSV or XLSX in this folder named one of:
    occupation_riasec.csv / .xlsx   (preferred)
    occ_riasec.csv / .xlsx          (also accepted)
Required content: 48 rows (one per occupation) and 6 RIASEC columns. Accepted
column names (case-insensitive): Realistic, Investigative, Artistic, Social,
Enterprising, Conventional  (or single letters R, I, A, S, E, C).
Optional but RECOMMENDED: a 'question_number' column (values 1..48) so rows are
joined to the model ratings by key, not by position. If absent, the script
assumes row order == question_number 1..48 and prints a warning.
Values may be continuous loadings or 0/1 indicators; rows need not sum to 1.
================================================================================
"""
import os, sys, glob, numpy as np, pandas as pd
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"analysis2_outputs")
VALUE_RIASEC=os.path.join(HERE,"value_riasec_loadings.xlsx")   # Table 6 (value x RIASEC)

RIASEC=["Realistic","Investigative","Artistic","Social","Enterprising","Conventional"]
LETTER={"R":"Realistic","I":"Investigative","A":"Artistic","S":"Social",
        "E":"Enterprising","C":"Conventional"}
VALUES_ORDER=["Self-Direction","Stimulation","Hedonism","Achievement","Power",
              "Security","Conformity","Tradition","Benevolence","Universalism"]
FAMILIES={
 "Claude":["claude"],"Gemini":["gemini"],"OpenAI":["openai"],"xAI":["xai"],
 "Mistral":["mistralai","mixtral-8x7b-instruct_nitro"],
 "Llama":["llama_11b","together_llama_11b_instruct","llama_70b",
          "llama_90b","together_llama_90b_instruct"],
}

def die(msg):
    print("\n"+"!"*72+f"\nCANNOT RUN OCCUPATION LEG:\n{msg}\n"+"!"*72)
    print(__doc__[__doc__.index("HOW TO SUPPLY"):])
    sys.exit(2)

# ---- locate the mapping file ----------------------------------------------
def find_mapping():
    for stem in ["occupation_riasec","occ_riasec"]:
        for ext in [".csv",".xlsx"]:
            p=os.path.join(HERE,stem+ext)
            if os.path.exists(p): return p
    hits=[p for p in glob.glob(os.path.join(HERE,"*riasec*"))
          if p.lower().endswith((".csv",".xlsx"))]
    return hits[0] if hits else None

def load_mapping(path):
    df=pd.read_excel(path) if path.lower().endswith(".xlsx") else pd.read_csv(path)
    cols={c.lower().strip():c for c in df.columns}
    # resolve question_number key if present
    qcol=next((cols[k] for k in cols if k in
               ("question_number","question","item","q","occupation_id","id")),None)
    # resolve the 6 RIASEC columns
    riasec_cols={}
    for full in RIASEC:
        cand=[c for lc,c in cols.items() if lc==full.lower() or lc==full[0].lower()
              or lc.startswith(full.lower()[:5])]
        if cand: riasec_cols[full]=cand[0]
    missing=[r for r in RIASEC if r not in riasec_cols]
    if missing:
        die(f"mapping file {os.path.basename(path)} is missing RIASEC column(s): "
            f"{missing}. Found columns: {list(df.columns)}")
    R=df[[riasec_cols[r] for r in RIASEC]].copy(); R.columns=RIASEC
    R=R.apply(pd.to_numeric,errors="coerce")
    if R.isna().any().any():
        die(f"non-numeric / blank cells in RIASEC columns of {os.path.basename(path)}.")
    if qcol is not None:
        key=pd.to_numeric(df[qcol],errors="coerce")
        if key.isna().any(): die(f"non-numeric values in key column '{qcol}'.")
        R.index=key.astype(int); R.index.name="question_number"; keyed=True
    else:
        R.index=pd.RangeIndex(1,len(R)+1,name="question_number"); keyed=False
    if R.shape[0]!=48:
        die(f"expected 48 occupation rows, found {R.shape[0]} in {os.path.basename(path)}.")
    return R, keyed

# ---- consensus rating ------------------------------------------------------
def consensus_ratings():
    raw=pd.read_csv(os.path.join(OUT,"mean_ratings_occupation.csv"),index_col=0)
    if raw.shape[0]!=48: die(f"mean_ratings_occupation.csv has {raw.shape[0]} rows, expected 48.")
    z=(raw-raw.mean(axis=0))/raw.std(axis=0,ddof=1)
    fam=pd.DataFrame({f:z[ms].mean(axis=1) for f,ms in FAMILIES.items()})
    cons=fam.mean(axis=1)
    cons.index=pd.Index(range(1,49),name="question_number")  # mean_ratings item order = q 1..48
    return cons

def load_T6():
    raw=pd.read_excel(VALUE_RIASEC,header=0)
    raw=raw.set_index(raw.columns[0])
    T6=raw[RIASEC].apply(pd.to_numeric,errors="coerce")
    T6.index=[str(i).strip() for i in T6.index]
    T6=T6.loc[VALUES_ORDER]   # 10 x 6, ordered
    return T6

def main():
    path=find_mapping()
    if path is None:
        die("no occupation->RIASEC mapping file found in this folder.")
    print(f"Using mapping file: {os.path.basename(path)}")
    OccR,keyed=load_mapping(path)         # 48 x 6
    cons=consensus_ratings()              # 48
    T6=load_T6()                          # 10 x 6

    if not keyed:
        print("WARNING: no question_number key in mapping -> assuming row order == q1..q48. "
              "Verify this ordering against the questionnaire before interpreting.")
    # align consensus to mapping by question_number
    common=sorted(set(cons.index)&set(OccR.index))
    if len(common)!=48:
        die(f"could not align all 48 items by question_number "
            f"(matched {len(common)}). Check the key column in the mapping.")
    cons=cons.loc[common]; OccR=OccR.loc[common]

    # ---- consensus tilt toward each RIASEC type (transparent intermediate)
    print("\n"+"="*72+"\nConsensus tilt toward each RIASEC type "
          "(corr across 48 occ, consensus vs occupation RIASEC loading)\n"+"="*72)
    riasec_tilt=[]
    for r in RIASEC:
        rr,pp=stats.pearsonr(cons.values,OccR[r].values)
        riasec_tilt.append((r,rr,pp))
    for r,rr,pp in sorted(riasec_tilt,key=lambda x:-x[1]):
        print(f"  {r:14s}  r={rr:+.2f}{'*' if pp<0.05 else ' '}  (p={pp:.3f})")

    # ---- value->occupation structure (RIASEC-mediated) and value tilt
    L=T6.values @ OccR[RIASEC].values.T          # 10 values x 48 occ
    L=pd.DataFrame(L,index=VALUES_ORDER,columns=cons.index)
    print("\n"+"="*72+"\nVALUE TILT of the consensus "
          "(corr across 48 occ, consensus vs RIASEC-mediated value loading)\n"
          "  positive => consensus over-weights occupations linked to this value\n"+"="*72)
    rows=[]
    for v in VALUES_ORDER:
        rr,pp=stats.pearsonr(cons.values,L.loc[v].values)
        rs,ps=stats.spearmanr(cons.values,L.loc[v].values)
        rows.append((v,rr,pp,rs,ps))
    tilt=pd.DataFrame(rows,columns=["value","pearson_r","pearson_p",
                                    "spearman_r","spearman_p"]
                      ).sort_values("pearson_r",ascending=False).reset_index(drop=True)
    for _,row in tilt.iterrows():
        print(f"  {row.value:15s}  r={row.pearson_r:+.2f}{'*' if row.pearson_p<0.05 else ' '}"
              f"  (p={row.pearson_p:.3f})   rho={row.spearman_r:+.2f} (p={row.spearman_p:.3f})")
    print(f"\n  Leans TOWARD: {tilt.iloc[0].value} ({tilt.iloc[0].pearson_r:+.2f}), "
          f"{tilt.iloc[1].value} ({tilt.iloc[1].pearson_r:+.2f})")
    print(f"  Leans AWAY:   {tilt.iloc[-1].value} ({tilt.iloc[-1].pearson_r:+.2f}), "
          f"{tilt.iloc[-2].value} ({tilt.iloc[-2].pearson_r:+.2f})")
    print(f"  Significant tilts (p<.05) at n=48: {(tilt.pearson_p<0.05).sum()}/10")
    print("\nScope note: this expresses the consensus in human-value terms; it is NOT a "
          "benchmark against a human occupation-preference ranking (not in the data).")

    cons.to_frame("consensus_z").to_csv(os.path.join(OUT,"task2_occupation_consensus.csv"))
    tilt.to_csv(os.path.join(OUT,"task2_occupation_value_tilt.csv"),index=False)
    pd.DataFrame(riasec_tilt,columns=["riasec","pearson_r","pearson_p"]
                 ).to_csv(os.path.join(OUT,"task2_occupation_riasec_tilt.csv"),index=False)
    print("\nOutputs -> analysis2_outputs/task2_occupation_*.csv")

if __name__=="__main__":
    main()
