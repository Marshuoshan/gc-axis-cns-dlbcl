# -*- coding: utf-8 -*-
"""
CRG850 无偏筛选（定稿版）→ Figure S1、Figure 1A
分析集：Reddy 队列 210 例结局注释患者（41 例 CNS 复发 + 169 例 ≥3 年随访对照）
定义：变异 = 非同义突变 或 |log2 CNA| ≥ 0.5（主阈值）
锚点：全队列 43.9% vs 25.4%（OR 2.29）；ABC 57.9% vs 16.9%（OR 6.74）；GCB 30.0% vs 37.3%（OR 0.72）
"""
import numpy as np, pandas as pd
from scipy.stats import fisher_exact

R = '/mnt/agents/output/Reddy_CRG公共数据与复现包'   # 复现包根目录（GitHub 仓库中改为相对路径）
AXIS = ['GNA13', 'S1PR2', 'RHOA']
THR = 0.5

# ---------- 数据 ----------
m210 = pd.read_csv(f'{R}/03_分析结果/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
crg = pd.read_csv(f'{R}/02_CRG基因集/CRG_geneset_v1.csv')['gene'].tolist()      # 850 基因
cna = pd.read_csv(f'{R}/01_原始公共数据/data_log2_cna.txt', sep='\t', index_col=0)
mut = pd.read_csv(f'{R}/01_原始公共数据/data_mutations.txt', sep='\t', low_memory=False)

ids = m210.index
y = m210['group'].astype(str).str.lower().eq('relapse').astype(int)
coo = m210['ABC GCB (RNAseq)'].astype(str).str.upper()
abc, gcb = coo.eq('ABC'), coo.eq('GCB')

# ---------- 突变（非同义）× 样本矩阵 ----------
NS = ['Missense_Mutation','Nonsense_Mutation','Frame_Shift_Ins','Frame_Shift_Del',
      'In_Frame_Ins','In_Frame_Del','Splice_Site','Splice_Region','Translation_Start_Site']
m_ns = mut[mut['Variant_Classification'].isin(NS)]
mut_genes = m_ns.groupby('Hugo_Symbol')['Tumor_Sample_Barcode'].apply(set)

def gene_altered(g, thr=THR):
    s = pd.Series(False, index=ids)
    if g in mut_genes.index:
        s |= pd.Series(ids.isin(mut_genes[g]), index=ids)
    if g in cna.index:
        v = pd.to_numeric(cna.loc[g, ids], errors='coerce')
        s |= (v >= thr) | (v <= -thr)
    return s

# ---------- 850 基因逐一筛选（Fisher，复发富集） ----------
rows = []
for g in crg:
    s = gene_altered(g)
    a = int((s & (y == 1)).sum()); b = int((~s & (y == 1)).sum())
    c = int((s & (y == 0)).sum()); d = int((~s & (y == 0)).sum())
    OR, p = fisher_exact([[a, b], [c, d]])
    rows.append({'gene': g, 'alt_relapsers': a, 'alt_controls': c, 'OR': round(OR, 2), 'P': p})
scr = pd.DataFrame(rows).sort_values('P')
scr.to_csv('筛选_CRG850_单基因_Fisher.csv', index=False, encoding='utf-8-sig')
print('筛选 Top10:'); print(scr.head(10).to_string(index=False))

# ---------- GC 轴复合变异 ----------
axis_mut = m210[[g + '_mut' for g in AXIS]].apply(pd.to_numeric, errors='coerce').fillna(0).astype(bool).values
cn = cna.loc[AXIS, ids].T.apply(pd.to_numeric, errors='coerce').values
gc05 = pd.Series((axis_mut | (cn >= THR) | (cn <= -THR)).any(axis=1), index=ids)

def or_p_in(mask, sub):
    yy, mm = y[sub], mask[sub]
    tab = [[int((mm & (yy == 1)).sum()), int((~mm & (yy == 1)).sum())],
           [int((mm & (yy == 0)).sum()), int((~mm & (yy == 0)).sum())]]
    OR, p = fisher_exact(tab)
    return tab, round(OR, 2), p

tab, OR, p = or_p_in(gc05, y == y)
print(f'\n全队列: 复发者 {tab[0][0]}/{tab[0][0]+tab[0][1]} ({tab[0][0]/(tab[0][0]+tab[0][1]):.1%}) vs '
      f'对照 {tab[1][0]}/{tab[1][0]+tab[1][1]} ({tab[1][0]/(tab[1][0]+tab[1][1]):.1%}), OR={OR}, P={p:.4f}  [锚点 43.9% vs 25.4%, OR 2.29]')
tab, OR, p = or_p_in(gc05, abc)
print(f'ABC : {tab[0][0]}/{tab[0][0]+tab[0][1]} ({tab[0][0]/(tab[0][0]+tab[0][1]):.1%}) vs '
      f'{tab[1][0]}/{tab[1][0]+tab[1][1]} ({tab[1][0]/(tab[1][0]+tab[1][1]):.1%}), OR={OR}, P={p:.2e}  [锚点 57.9% vs 16.9%, OR 6.74]')
tab, OR, p = or_p_in(gc05, gcb)
print(f'GCB : {tab[0][0]}/{tab[0][0]+tab[0][1]} ({tab[0][0]/(tab[0][0]+tab[0][1]):.1%}) vs '
      f'{tab[1][0]}/{tab[1][0]+tab[1][1]} ({tab[1][0]/(tab[1][0]+tab[1][1]):.1%}), OR={OR}, P={p:.3f}  [锚点 30.0% vs 37.3%, OR 0.72]')
