# -*- coding: utf-8 -*-
"""
Science(2026, DOI:10.1126/science.adz7928) 转移定植机制 × GC轴 交叉验证
两条独立检验：
A) Reddy队列: GC轴变异(GNA13/S1PR2/RHOA 突变或CNA±0.5) × 通路signature (Table S4, 1224 genesets)
   ABC亚组(69变异 vs 183野生) MWU + BH-FDR; GCB(98 vs 180)为对照
B) PCNSL vs 淋巴结DLBCL全基因组DE: 丝氨酸合成/PRC2/趋化因子/CX3CL1/IGF目标基因提取
输出: Reddy_ABC_轴变异x生态位签名.csv / Reddy_GCB对照.csv / PCNSL_vs_Nodal_目标基因DE.csv
"""
import pandas as pd, numpy as np, os, re
from scipy.stats import mannwhitneyu, false_discovery_control

RAW = '/mnt/agents/output/Reddy_CRG公共数据与复现包/01_原始公共数据/'
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------- 检验A: Reddy signature矩阵 ----------
s4 = pd.read_excel(RAW + 'Cell补充表/Table_S4_supplement-9.xlsx', header=2)
s4 = s4.rename(columns={s4.columns[0]: 'Geneset'})
samp_cols = [c for c in s4.columns if re.match(r'^\d+(\.0)?$', str(c))]
id_map = {c: 'DLBCL_DUKE_' + str(c).replace('.0', '') for c in samp_cols}
sig = s4.set_index('Geneset')[samp_cols].rename(columns=id_map).T.apply(pd.to_numeric, errors='coerce')

# GC轴状态 (与稿件Figure1同规则: 核心三基因 突变 或 log2-CNA±0.5)
GC = ['GNA13', 'S1PR2', 'RHOA']
cna = pd.read_csv(RAW + 'data_log2_cna.txt', sep='\t').set_index('Hugo_Symbol').drop(columns=['Entrez_Gene_Id']).T
mut = pd.read_csv(RAW + 'data_mutations.txt', sep='\t', low_memory=False)
gc_status = pd.Series(False, index=cna.index)
for g in GC:
    gc_status |= (cna[g].abs() >= 0.5)
gc_status |= cna.index.isin(mut[mut['Hugo_Symbol'].isin(GC)]['Tumor_Sample_Barcode'])

# COO分型 (Table S1 RNA-seq)
t1 = pd.read_excel(RAW + 'Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1['PID'] = 'DLBCL_DUKE_' + t1['Sample  ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
coo_col = [c for c in t1.columns if 'ABC' in str(c) and 'GCB' in str(c)][0]
coo = t1.set_index('PID')[coo_col]

common = sig.index.intersection(gc_status.index).intersection(coo.index)
sig = sig.loc[common]; gc_status = gc_status.loc[common]; coo = coo.loc[common]

# 目标通路: 对应Science文章的三条机制链
pats = {'丝氨酸/一碳代谢': r'SERINE|ONE_CARBON|FOLATE|GLYCINE_SERINE|PHGDH',
        'PRC2/H3K27': r'PRC2|EZH2|H3K27|POLYCOMB|SUZ12',
        '趋化因子/IFNγ': r'CHEMOKINE|INTERFERON_GAMMA|IFNG|CXCL',
        'CX3CL1/FRACTALKINE': r'FRACTALKINE|CX3C',
        'IGF信号': r'\bIGF\b|INSULIN_LIKE'}
hits = {k: [g for g in sig.columns if re.search(p, str(g), re.I)] for k, p in pats.items()}

def run(coo_lab):
    rows = []
    for lab, gslist in hits.items():
        for gs in gslist:
            a = sig.loc[gc_status & (coo == coo_lab), gs].dropna()
            w = sig.loc[(~gc_status) & (coo == coo_lab), gs].dropna()
            if len(a) < 8 or len(w) < 8:
                continue
            u, pv = mannwhitneyu(a, w)
            rows.append({'类别': lab, 'geneset': gs, '变异组中位': a.median(),
                         '野生组中位': w.median(), 'Δ': a.median() - w.median(), 'P': pv})
    r = pd.DataFrame(rows)
    r['FDR'] = false_discovery_control(r['P'])
    r['方向'] = np.where(r['变异组中位'] > r['野生组中位'], '↑变异组更高', '↓变异组更低')
    return r.sort_values('P')

res_abc = run('ABC'); res_gcb = run('GCB')
res_abc.to_csv(OUT + '/Reddy_ABC_轴变异x生态位签名.csv', index=False, encoding='utf-8-sig')
res_gcb.to_csv(OUT + '/Reddy_GCB对照.csv', index=False, encoding='utf-8-sig')

# ---------- 检验B: PCNSL vs Nodal 目标基因 ----------
de = pd.read_csv('/mnt/agents/output/Figure2_表达层中枢嗜性/分析中间结果/DE_全基因组_PCNSL_vs_Nodal.csv')
targets = ['PHGDH', 'PSAT1', 'PSPH', 'SHMT1', 'SHMT2', 'MTHFD1', 'MTHFD2',
           'EZH2', 'EED', 'SUZ12', 'KDM6A', 'KDM6B',
           'CCL2', 'CXCL9', 'CXCL10', 'CX3CL1', 'CX3CR1', 'IGF1', 'IGF1R']
sub = de[de['gene'].isin(targets)][['gene', 'logFC', 'p', 'padj']].sort_values('logFC', ascending=False)
sub.to_csv(OUT + '/PCNSL_vs_Nodal_目标基因DE.csv', index=False, encoding='utf-8-sig')

print('ABC FDR<0.05:', (res_abc['FDR'] < 0.05).sum(), '| GCB FDR<0.05:', (res_gcb['FDR'] < 0.05).sum())
print('完成，结果存于', OUT)
