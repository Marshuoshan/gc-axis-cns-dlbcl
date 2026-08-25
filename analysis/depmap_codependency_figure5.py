#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DepMap 24Q2 genome-wide co-dependency analysis of GC-axis genes (Figure S10).
Data: CRISPRGeneEffect.csv (DepMap Public 24Q2, figshare 25880521, file 46489063).
Steps:
  1) Pearson correlation of GNA13 / S1PR2 / RHOA Chronos dependency scores
     against all 17,107 screened genes across 1,150 cell lines.
  2) Preranked GSEA (MSigDB 2023.2, KEGG legacy + Reactome) on ranked
     correlations per axis gene.
  3) Figure S10: (A) enrichment-score bars; (B) RHOA co-dependency rank plot.
"""
import numpy as np, pandas as pd
import gseapy as gp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ge = pd.read_csv('CRISPRGeneEffect.csv', index_col=0)
ge.columns = [c.split(' (')[0] for c in ge.columns]
genes = np.array(ge.columns)
X = ge.values.astype(np.float64)
keep = np.isnan(X).sum(0) == 0
Xc, gcols = X[:, keep], genes[keep]
Xz = (Xc - Xc.mean(0)) / Xc.std(0)

def codep(g):
    y = ge[g].values
    return pd.Series((Xz * ((y - y.mean()) / y.std())[:, None]).mean(0), index=gcols)

cd = {g: codep(g) for g in ['GNA13', 'S1PR2', 'RHOA']}

msig = gp.Msigdb()
sets = {}
for cat, pats in [('c2.cp.kegg_legacy', ['KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY', 'KEGG_CHEMOKINE_SIGNALING_PATHWAY']),
                  ('c2.cp.reactome', ['REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR',
                                      'REACTOME_G_ALPHA_12_13_SIGNALLING_EVENTS', 'REACTOME_RHO_GTPASE_CYCLE'])]:
    gmt = msig.get_gmt(category=cat, dbver='2023.2.Hs')
    for k in gmt:
        if any(p in k for p in pats):
            sets[k] = gmt[k]

res_all = {}
for g in ['GNA13', 'S1PR2', 'RHOA']:
    pre = gp.prerank(rnk=cd[g].sort_values(ascending=False), gene_sets=sets,
                     min_size=5, max_size=500, permutation_num=1000, seed=1,
                     outdir=None, no_plot=True)
    res_all[g] = pre.res2d

# ---- Figure S10 ----
terms = ['REACTOME_G_ALPHA_12_13_SIGNALLING_EVENTS', 'REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR',
         'KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY', 'KEGG_CHEMOKINE_SIGNALING_PATHWAY', 'REACTOME_RHO_GTPASE_CYCLE']
labels = ['Gα12/13 signalling\n(Reactome)', 'BCR signalling\n(Reactome)', 'BCR signalling\n(KEGG)',
          'Chemokine signalling\n(KEGG)', 'Rho GTPase cycle\n(Reactome)']
colors = {'GNA13': '#4C72B0', 'S1PR2': '#C44E52', 'RHOA': '#8172B3'}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1.15, 1]})
ax = axes[0]
yp = np.arange(len(terms))[::-1]; w = 0.26
for j, g in enumerate(['GNA13', 'S1PR2', 'RHOA']):
    tt = res_all[g].set_index('Term')
    es = [tt.loc[t, 'ES'] for t in terms]; fdr = [tt.loc[t, 'FDR q-val'] for t in terms]
    ax.barh(yp + (1 - j) * w, es, height=w * 0.9, color=colors[g], label=g, edgecolor='white')
    for y0, e, f in zip(yp + (1 - j) * w, es, fdr):
        star = '***' if f < 0.001 else ('**' if f < 0.01 else ('*' if f < 0.05 else ''))
        if star:
            ax.text(e + (0.015 if e > 0 else -0.015), y0, star, va='center',
                    ha='left' if e > 0 else 'right', fontsize=9, color=colors[g])
ax.set_yticks(yp); ax.set_yticklabels(labels, fontsize=9)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Enrichment score (preranked GSEA)')
ax.legend(frameon=False, fontsize=9, loc='lower left')
ax.set_title('A', loc='left', fontsize=13, fontweight='bold')
ax.spines[['top', 'right']].set_visible(False)

ax = axes[1]
s = cd['RHOA'].drop('RHOA').sort_values(ascending=False)
rk = np.arange(1, len(s) + 1)
bcr_genes = ['DOCK2', 'CD79A', 'SYK', 'BTK', 'BLNK', 'RAC2', 'CD79B', 'LYN', 'CARD11']
is_bcr = s.index.isin(bcr_genes)
ax.scatter(rk[~is_bcr], s.values[~is_bcr], s=2.5, color='#CCCCCC', rasterized=True)
ax.scatter(rk[is_bcr], s.values[is_bcr], s=26, color='#C44E52', zorder=5)
offsets = {'DOCK2': (8, 2), 'CD79A': (8, -1), 'SYK': (-2, 8), 'BTK': (8, 4), 'BLNK': (10, -6),
           'RAC2': (-14, 8), 'CD79B': (8, -3), 'LYN': (-16, -10), 'CARD11': (8, -4)}
for g in bcr_genes:
    x = list(s.index).index(g) + 1
    ax.annotate(g, (x, s[g]), textcoords='offset points', xytext=offsets[g],
                fontsize=8.5, color='#8B2E32', fontweight='bold')
ax.set_xscale('log'); ax.set_xlim(0.8, 3e4)
ax.axhline(0, color='black', lw=0.6)
ax.set_xlabel('Genome-wide co-dependency rank (log scale; 17,107 genes)')
ax.set_ylabel('Co-dependency with RHOA\n(Pearson r, n = 1,150 lines)')
ax.set_title('B', loc='left', fontsize=13, fontweight='bold')
ax.spines[['top', 'right']].set_visible(False)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#C44E52', label='BCR-pathway member'),
                   Line2D([], [], marker='o', ls='', color='#CCCCCC', label='Other genes')],
          frameon=False, fontsize=8.5, loc='lower left')
plt.tight_layout()
plt.savefig('FigureS10_codependency.png', dpi=300, bbox_inches='tight')
