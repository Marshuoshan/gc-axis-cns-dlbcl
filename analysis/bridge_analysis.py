# -*- coding: utf-8 -*-
"""
主文增强 2/3: Table S4 桥接 — GC轴变异 × 通路signature活性 (全队列ABC/GCB分层)
S4: 1227个geneset × ~624样本的signature评分 (Reddy 2017)
GC轴状态: 突变+CNA(±0.5), 与Figure1同规则, 用于全部可及患者
检验: ABC内 GC轴变异 vs 野生 MWU (BH-FDR); GCB对照
输出: /tmp/s4bridge/results/
"""
import pandas as pd, numpy as np, os, re
from scipy.stats import mannwhitneyu, false_discovery_control

RAW = '/mnt/agents/output/Reddy_CRG公共数据与复现包/01_原始公共数据/'
R = '/tmp/s4bridge/results'; os.makedirs(R, exist_ok=True)

# --- S4 解析 ---
s4 = pd.read_excel(RAW + 'Cell补充表/Table_S4_supplement-9.xlsx', header=2)
s4 = s4.rename(columns={s4.columns[0]: 'Geneset'})
samp_cols = [c for c in s4.columns if isinstance(c, (int, float)) or re.match(r'^\d+(\.0)?$', str(c))]
id_map = {c: 'DLBCL_DUKE_' + str(c).replace('.0', '') for c in samp_cols}
sig = s4.set_index('Geneset')[samp_cols].rename(columns=id_map).T
sig = sig.apply(pd.to_numeric, errors='coerce')
print('S4 signature矩阵:', sig.shape)

# --- GC轴状态 (全部患者) ---
GC = ['GNA13', 'S1PR2', 'RHOA']
cna = pd.read_csv(RAW + 'data_log2_cna.txt', sep='\t')
cna_t = cna.set_index('Hugo_Symbol').drop(columns=['Entrez_Gene_Id']).T
mut = pd.read_csv(RAW + 'data_mutations.txt', sep='\t', low_memory=False)
mut_pat = set(mut[mut['Hugo_Symbol'].isin(GC)]['Tumor_Sample_Barcode'])
gc_status = pd.Series(False, index=cna_t.index)
for g in GC:
    gc_status = gc_status | (cna_t[g] <= -0.5) | (cna_t[g] >= 0.5)
gc_status = gc_status | gc_status.index.isin(mut_pat)

# --- COO (Table S1 RNAseq) ---
t1 = pd.read_excel(RAW + 'Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1['PID'] = 'DLBCL_DUKE_' + t1['Sample  ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
coo_col = [c for c in t1.columns if 'ABC' in str(c) and 'GCB' in str(c)][0]
coo = t1.set_index('PID')[coo_col]
print('COO列:', coo_col, coo.value_counts(dropna=False).to_dict())

common = sig.index.intersection(gc_status.index).intersection(coo.index)
sig = sig.loc[common]; gc_status = gc_status.loc[common]; coo = coo.loc[common]
print('三表交集患者:', len(common), '| ABC:', (coo == 'ABC').sum(), '| GCB:', (coo == 'GCB').sum())

# --- 关键词选取geneset ---
kws = {'BCR': r'\bBCR\b|B_CELL_RECEPTOR|BCR_', 'PI3K/AKT/mTOR': r'PI3K|AKT|MTOR|MTORC',
       'NF-kB': r'NFKB|NF_KB|NF-KB', '肌动蛋白/细胞骨架': r'ACTIN|CYTOSKELETON',
       '迁移/趋化': r'MIGRAT|CHEMOTAX|CHEMOKINE', 'RHO/RAC': r'\bRHO|\bRAC|RHOPH',
       'OXPHOS': r'OXPHOS|OXIDATIVE_PHOS', 'MYC': r'\bMYC'}
sel = {}
for lab, pat in kws.items():
    hits = [g for g in sig.columns if re.search(pat, str(g), re.I)]
    sel[lab] = hits
    print(f'{lab}: {len(hits)} sets')

rows = []
for coo_lab, mask_coo in [('ABC', coo == 'ABC'), ('GCB', coo == 'GCB')]:
    alt = mask_coo & gc_status; wt = mask_coo & ~gc_status
    print(f'{coo_lab}: 变异{alt.sum()} vs 野生{wt.sum()}')
    for lab, hits in sel.items():
        for gsname in hits:
            a = sig.loc[alt, gsname].dropna(); w = sig.loc[wt, gsname].dropna()
            if len(a) < 8 or len(w) < 8:
                continue
            u = mannwhitneyu(a, w)
            rows.append([coo_lab, lab, gsname, len(a), len(w),
                         round(a.median(), 4), round(w.median(), 4),
                         round(a.median() - w.median(), 4), u.pvalue])
res = pd.DataFrame(rows, columns=['COO', '通路类', 'geneset', 'n变异', 'n野生',
                                  '中位_变异', '中位_野生', '中位差', 'p'])
res['padj'] = np.nan
for coo_lab in ['ABC', 'GCB']:
    m = res['COO'] == coo_lab
    if m.sum() > 0:
        res.loc[m, 'padj'] = false_discovery_control(res.loc[m, 'p'])
res = res.sort_values(['COO', 'p'])
res.to_csv(f'{R}/S4桥接_GC轴变异x通路signature.csv', index=False, encoding='utf-8-sig')
print('\nABC内 FDR<0.10:')
print(res[(res['COO'] == 'ABC') & (res['padj'] < 0.10)].to_string(index=False))
print('\nGCB内 FDR<0.10 (前10):')
print(res[(res['COO'] == 'GCB') & (res['padj'] < 0.10)].head(10).to_string(index=False))
print('BRIDGE DONE')
