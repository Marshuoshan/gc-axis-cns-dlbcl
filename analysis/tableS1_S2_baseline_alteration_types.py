# -*- coding: utf-8 -*-
"""
Table S1 / Table S2（定稿版）
  S1 ABC 分析队列（n=78）按 GC 轴状态（变异 n=21 vs 未变异 n=57）的基线特征
     连续变量报告中位数 (IQR) 与 Mann-Whitney P；分类变量报告 n/N (%) 与 Fisher P
     睾丸受累仅男性可评估（7/9 vs 7/28, P=0.014）
  S2 GC 轴各基因×变异类型（突变/缺失/扩增）在 19 例复发者 vs 59 例对照中的分布
     锚点：RHOA 扩增 15.8% vs 1.7% (P=0.043)
"""
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

R = '/mnt/agents/output/Reddy_CRG公共数据与复现包'   # 复现包根目录（GitHub 仓库中改为相对路径）
AXIS = ['GNA13', 'S1PR2', 'RHOA']

# ---------- 数据 ----------
m210 = pd.read_csv(f'{R}/03_分析结果/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
t1 = pd.read_excel(f'{R}/01_原始公共数据/Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1['pid'] = 'DLBCL_DUKE_' + t1['Sample  ID'].astype(str)
mut = pd.read_csv(f'{R}/01_原始公共数据/data_mutations.txt', sep='\t', low_memory=False)

axcols = [f'{g}_{s}' for g in AXIS for s in ('mut', 'CNAdel', 'CNAamp')]
m210['axis'] = m210[axcols].fillna(0).astype(bool).any(axis=1)
clin = ['pid', 'Gender', 'IPI', 'B symptoms at diagnosis', 'ECOG IPI', 'AnnArbor stage IPI',
        'LDH IPI', 'multiple extranodal IPI', 'Testicular involvement',
        'Response to initial therapy', 'Overall Survival years', 'CNS Relapse', 'age at diagnosis']
abc = m210[m210['ABC GCB (RNAseq)'] == 'ABC'].merge(t1[clin], left_index=True, right_on='pid', how='left')
abc['relapse'] = abc['group'].eq('relapse')
myd88 = set(mut.loc[mut['Hugo_Symbol'] == 'MYD88', 'Tumor_Sample_Barcode'])
abc['MYD88mut'] = abc['pid'].isin(myd88)

A, U = abc[abc['axis']], abc[~abc['axis']]

def cat_row(label, df, col, cond, subset=None):
    d = df if subset is None else df[subset(df)]
    a, u = d[d['axis']], d[~d['axis']]
    ka, na = int(cond(a[col].dropna()).sum()), int(a[col].notna().sum())
    ku, nu = int(cond(u[col].dropna()).sum()), int(u[col].notna().sum())
    p = fisher_exact([[ka, na - ka], [ku, nu - ku]])[1]
    print(f'  {label:<44s} {ka}/{na} ({100*ka/na:.1f})  vs  {ku}/{nu} ({100*ku/nu:.1f})   P={p:.3f}')

def cont_row(label, col):
    a, u = A[col].dropna(), U[col].dropna()
    p = mannwhitneyu(a, u)[1]
    print(f'  {label:<44s} {a.median():.2f} ({a.quantile(.25):.2f}-{a.quantile(.75):.2f})  vs  '
          f'{b if False else ""}{u.median():.2f} ({u.quantile(.25):.2f}-{u.quantile(.75):.2f})   P={p:.3f}')

print(f'== Table S1. Baseline by GC-axis status (ABC, n=78; altered n={len(A)}, unaltered n={len(U)}) ==')
cont_row('Age, years, median (IQR)', 'age at diagnosis')
cat_row('Male sex', abc, 'Gender', lambda s: s == 'M')
cat_row('B symptoms', abc, 'B symptoms at diagnosis', lambda s: s == 'yes')
cont_row('IPI score, median (IQR)', 'IPI')
cat_row('IPI high (4-5)', abc, 'IPI', lambda s: s >= 4)
cat_row('ECOG performance status >=2', abc, 'ECOG IPI', lambda s: s == 1)
cat_row('Ann Arbor stage III-IV', abc, 'AnnArbor stage IPI', lambda s: s == 1)
cat_row('Elevated LDH', abc, 'LDH IPI', lambda s: s == 1)
cat_row('Extranodal sites >=2', abc, 'multiple extranodal IPI', lambda s: s == 1)
cat_row('Age >60 years', abc, 'age at diagnosis', lambda s: s > 60)
cat_row('Testicular involvement (males only)', abc, 'Testicular involvement',
        lambda s: s == 'yes', subset=lambda d: (d['Gender'] == 'M').fillna(False))
cat_row('Complete response to first-line therapy', abc, 'Response to initial therapy',
        lambda s: s == 'Complete response')
cont_row('Follow-up, years, median (IQR)', 'Overall Survival years')
cat_row('MYD88 mutation', abc, 'MYD88mut', lambda s: s)
cat_row('CNS relapse', abc, 'CNS Relapse', lambda s: s == 'yes')

print(f'\n== Table S2. Alteration types in relapsers (n={int(abc["relapse"].sum())}) '
      f'vs non-relapsers (n={int((~abc["relapse"]).sum())}), ABC ==')
rl, nr = abc[abc['relapse']], abc[~abc['relapse']]
for gene in ['GNA13', 'S1PR2', 'RHOA', 'GNAI2']:
    for typ, col in [('Mutation', f'{gene}_mut'), ('Copy-number deletion', f'{gene}_CNAdel'),
                     ('Copy-number amplification', f'{gene}_CNAamp')]:
        if col not in abc.columns:
            print(f'  {gene:<7s} {typ:<26s} n/a'); continue
        kr = int(rl[col].fillna(0).astype(bool).sum()); kn = int(nr[col].fillna(0).astype(bool).sum())
        if kr + kn == 0:
            print(f'  {gene:<7s} {typ:<26s} 0 ({0.0:.1f}%) vs 0 ({0.0:.1f}%)   P=—'); continue
        p = fisher_exact([[kr, len(rl) - kr], [kn, len(nr) - kn]])[1]
        print(f'  {gene:<7s} {typ:<26s} {kr} ({100*kr/len(rl):.1f}%) vs {kn} ({100*kn/len(nr):.1f}%)   P={p:.3f}')
