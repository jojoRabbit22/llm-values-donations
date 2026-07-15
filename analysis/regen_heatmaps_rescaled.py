#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regenerate the manuscript figures with a TIGHT color scale + readability tweaks:
  - color scale clamped to the actual data range (so high-agreement differences show)
  - underscores removed from model labels
  - no plot titles (captions live in the manuscript)
  - larger fonts for tick labels, cell annotations, and the colorbar
Covers the occupation heatmap, the donation heatmap, and the occupation
co-clustering figure. Originals untouched; new files get the _rescaled suffix.

Inputs (produced by analysis2_model_comparison.py):
  analysis2_outputs/spearman_<task>.csv
  analysis2_outputs/coclustering_stability_<task>.csv
"""
import os, math, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"analysis2_outputs")

TICK_FS=13; CELL_FS=11; CBAR_FS=13          # font sizes

def nice(name):                              # drop underscores -> spaces
    return name.replace("_"," ")

def cluster_order(corr):
    d=1.0-corr.values; np.fill_diagonal(d,0.0); d=(d+d.T)/2
    Z=linkage(squareform(d,checks=False),method="average")
    return [corr.index[i] for i in leaves_list(Z)]

def draw(d, order, vmin, vmax, cmap, cbar_label, path, text_dark_on_light=True):
    labels=[nice(o) for o in order]
    fig,ax=plt.subplots(figsize=(9.5,8))
    im=ax.imshow(d.values,vmin=vmin,vmax=vmax,cmap=cmap)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels,rotation=90,fontsize=TICK_FS)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(labels,fontsize=TICK_FS)
    thr=vmin+0.55*(vmax-vmin)
    for i in range(len(order)):
        for j in range(len(order)):
            v=d.values[i,j]
            dark = v>thr if text_dark_on_light else v<thr
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=CELL_FS,
                    color="white" if dark else "black")
    cb=fig.colorbar(im,ax=ax,shrink=0.8)
    cb.set_label(cbar_label,fontsize=CBAR_FS); cb.ax.tick_params(labelsize=TICK_FS-2)
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)

def heatmap(task,cmap="rocket_r"):
    corr=pd.read_csv(os.path.join(OUT,f"spearman_{task}.csv"),index_col=0)
    order=cluster_order(corr); d=corr.loc[order,order]
    off=d.values[~np.eye(len(d),dtype=bool)]
    vmin=math.floor(off.min()*20)/20
    try: import seaborn  # noqa
    except Exception: cmap="YlGnBu"
    draw(d,order,vmin,1.0,cmap,f"Spearman $\\rho$ (scale {vmin:.2f}–1.00)",
         os.path.join(OUT,f"fig_heatmap_{task}_rescaled.png"))
    print(f"{task} heatmap: off-diag [{off.min():.3f}, {off.max():.3f}] -> vmin={vmin:.2f}")

def coclustering(task):
    co=pd.read_csv(os.path.join(OUT,f"coclustering_stability_{task}.csv"),index_col=0)
    sp=pd.read_csv(os.path.join(OUT,f"spearman_{task}.csv"),index_col=0)
    order=cluster_order(sp); d=co.loc[order,order]
    draw(d,order,0.0,1.0,"viridis","co-cluster frequency",
         os.path.join(OUT,f"fig_coclustering_{task}_rescaled.png"),text_dark_on_light=False)
    print(f"{task} co-clustering regenerated")

for t in ["occupation","donation"]:
    heatmap(t)
coclustering("occupation")
