# -*- coding: utf-8 -*-
"""
主文增强 1/3: Reddy Table S3 CRISPR功能验证
- GC轴16基因 ABC vs GCB fitness (负=必需, 已验证符号: BTK/MYD88 ABC负, TP53正)
- 全基因组: CRG850的|ABC-GCB|差异 vs 非CRG (MWU)
- CNA方向定量: 210集中GNA13/S1PR2/RHOA的缺失vs扩增构成 (呼应"剂量敏感"机制)
输出: /tmp/s3crispr/results/
"""
import pandas as pd, numpy as np, os
from scipy.stats import mannwhitneyu

BASE = '/mnt/agents/output/Reddy_CRG公共数据与复现包/01_原始公共数据/Cell补充表/'
R = '/tmp/s3crispr/results'; os.makedirs(R, exist_ok=True)

t3 = pd.read_excel(BASE + 'Table_S3_supplement-8.xlsx', header=7).set_index('Gene')
crg = pd.read_csv('/mnt/agents/work/reddy_crg/CRG_geneset_v1.csv')['gene'].tolist()
gc16 = ['GNA13','S1PR2','RHOA','RHOH','GNAI2','P2RY8','ARHGEF1','S1PR1',
        'CXCR4','CXCR5','DOCK2','RAC2','PREX1','PREX2','VAV2','VAV3']

# --- 1) GC轴16 + 对照 提取表 ---
ctrl = ['BTK','MYD88','CARD11','CD79B','IRF4','TP53','B2M','CDKN2A','CDCA7']
cols = ['DLBCL crispr score','ABC crispr score','GCB crispr score',
        'ABC pvalue','GCB pvalue','ABC fdr','GCB fdr',
        'Ly3 crispr score','HBL1 crispr score','TMD8 crispr score',
        'SUDHL4 crispr score','Pfeiffer crispr score','BJAB crispr score']
tab = t3.loc[[g for g in gc16 + ctrl if g in t3.index], cols].copy()
tab['ABC-GCB差'] = tab['ABC crispr score'] - tab['GCB crispr score']
tab['类别'] = ['GC轴16']*len([g for g in gc16 if g in t3.index]) + ['对照']*len([g for g in ctrl if g in t3.index])
tab.round(4).to_csv(f'{R}/CRISPR_GC轴16与对照.csv', encoding='utf-8-sig')

# --- 2) 全基因组: CRG的|ABC-GCB|差是否更大 ---
t3a = t3.dropna(subset=['ABC crispr score','GCB crispr score'])
diff = (t3a['ABC crispr score'] - t3a['GCB crispr score']).abs()
crg_in = [g for g in crg if g in diff.index]
u = mannwhitneyu(diff.loc[crg_in], diff.drop(index=crg_in))
summ = pd.DataFrame([
    ['CRG基因数(可测)', len(crg_in)],
    ['CRG |ABC-GCB|差中位', round(diff.loc[crg_in].median(), 4)],
    ['非CRG |ABC-GCB|差中位', round(diff.drop(index=crg_in).median(), 4)],
    ['MWU p', u.pvalue],
    ['GC轴16 |ABC-GCB|差中位', round(diff.loc[[g for g in gc16 if g in diff.index]].median(), 4)],
], columns=['指标','值'])
summ.to_csv(f'{R}/CRISPR_CRG亚型差异富集.csv', index=False, encoding='utf-8-sig')
print(summ.to_string(index=False))

# --- 3) CNA方向定量 (210分析集) ---
m210 = pd.read_csv('/mnt/agents/work/reddy_crg/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
rows = []
for g in ['GNA13','S1PR2','RHOA']:
    for grp in ['relapse','control']:
        sub = m210[m210['group'] == grp]
        n = len(sub)
        rows.append([g, grp, n,
                     int(sub[f'{g}_CNAdel'].sum()), round(sub[f'{g}_CNAdel'].mean()*100, 1),
                     int(sub[f'{g}_CNAamp'].sum()), round(sub[f'{g}_CNAamp'].mean()*100, 1),
                     int(sub[f'{g}_mut'].sum())])
dir_tab = pd.DataFrame(rows, columns=['基因','组别','n','缺失n','缺失%','扩增n','扩增%','突变n'])
dir_tab.to_csv(f'{R}/CNA方向定量_210集.csv', index=False, encoding='utf-8-sig')
print(dir_tab.to_string(index=False))

# ABC亚组单独
rows = []
abc = m210[m210['ABC GCB (RNAseq)'] == 'ABC']
for g in ['GNA13','S1PR2','RHOA']:
    for grp in ['relapse','control']:
        sub = abc[abc['group'] == grp]
        rows.append([g, grp, len(sub),
                     int(sub[f'{g}_CNAdel'].sum()), round(sub[f'{g}_CNAdel'].mean()*100, 1),
                     int(sub[f'{g}_CNAamp'].sum()), round(sub[f'{g}_CNAamp'].mean()*100, 1),
                     int(sub[f'{g}_mut'].sum())])
dir_abc = pd.DataFrame(rows, columns=['基因','组别','n','缺失n','缺失%','扩增n','扩增%','突变n'])
dir_abc.to_csv(f'{R}/CNA方向定量_ABC亚组.csv', index=False, encoding='utf-8-sig')
print(dir_abc.to_string(index=False))
print('CRISPR MODULE DONE')
