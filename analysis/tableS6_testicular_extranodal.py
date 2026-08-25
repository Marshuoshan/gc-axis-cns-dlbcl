# -*- coding: utf-8 -*-
"""
Table S6：睾丸受累与结外部位数的敏感性分析（定稿版）
  S6A 单因素关联：睾丸受累 全队列 n=210 OR 1.73 (P=0.37)、ABC n=78 OR 1.04 (P=1.000)；
       结外部位 >1 全队列 OR 3.81 (P<0.001)
  S6B M1+结外部位（ABC，n=77，19 事件）：GC 轴 OR 4.75 (1.41-15.98), P=0.012
  S6C M1+睾丸+结外（男性可评估子集，n=37，13 事件）：GC 轴 OR 2.87 (0.23-36.46), P=0.416
约定：IPI 按全 ABC 队列中位数（2.0）填补；B 症状缺失按无处理；睾丸受累仅男性可评估。
"""
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, norm

R = '/mnt/agents/output/Reddy_CRG公共数据与复现包'   # 复现包根目录（GitHub 仓库中改为相对路径）
AXIS = ['GNA13', 'S1PR2', 'RHOA']

# ---------- 数据 ----------
m210 = pd.read_csv(f'{R}/03_分析结果/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
t1 = pd.read_excel(f'{R}/01_原始公共数据/Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1['pid'] = 'DLBCL_DUKE_' + t1['Sample  ID'].astype(str)

axcols = [f'{g}_{s}' for g in AXIS for s in ('mut', 'CNAdel', 'CNAamp')]
m210['axis'] = m210[axcols].fillna(0).astype(bool).any(axis=1)
clin = ['pid', 'IPI', 'B symptoms at diagnosis', 'Testicular involvement',
        'multiple extranodal IPI', 'Gender']
full = m210.merge(t1[clin], left_index=True, right_on='pid', how='left')
rel210 = full['group'].eq('relapse')
abc = full[full['ABC GCB (RNAseq)'] == 'ABC'].copy()
abc['relapse'] = abc['group'].eq('relapse')
IPI_MED = abc['IPI'].median()                                   # 2.0

# ---------- S6A 单因素 ----------
def or_fisher(e, r, label):
    e = np.asarray(e); r = np.asarray(r)
    a = int((e & r).sum()); b = int((e & ~r).sum())
    c = int((~e & r).sum()); d = int((~e & ~r).sum())
    o, p = fisher_exact([[a, b], [c, d]])
    print(f'  {label:<52s}: {a}/{a+b} vs {c}/{c+d}  OR={o:.2f}  Fisher P={p:.3f}')

print('== Table S6A. Univariable associations with CNS relapse ==')
m210m = full[(full['Gender'] == 'M') & full['Testicular involvement'].isin(['yes', 'no'])]
or_fisher(m210m['Testicular involvement'].eq('yes'), m210m['group'].eq('relapse'),
          f'Testicular involvement, full cohort (male-annotated n={len(m210m)})')
abcm = abc[(abc['Gender'] == 'M') & abc['Testicular involvement'].isin(['yes', 'no'])]
or_fisher(abcm['Testicular involvement'].eq('yes'), abcm['relapse'],
          f'Testicular involvement, ABC subgroup (male-annotated n={len(abcm)})')
fx = full.dropna(subset=['multiple extranodal IPI'])
or_fisher(fx['multiple extranodal IPI'].eq(1), fx['group'].eq('relapse'),
          f'Extranodal sites >1, full cohort (n={len(fx)})')

# ---------- Firth logistic ----------
def firth_fit(X, y, steps=200):
    X = np.asarray(X, float); y = np.asarray(y, float)
    X1 = np.column_stack([np.ones(len(X)), X]); beta = np.zeros(X1.shape[1])
    for _ in range(steps):
        eta = X1 @ beta; p = 1 / (1 + np.exp(-eta)); W = p * (1 - p) + 1e-12
        I = X1.T @ (X1 * W[:, None]); I_inv = np.linalg.inv(I)
        h = np.einsum('ij,jk,ik->i', X1 * W[:, None], I_inv, X1)
        U = X1.T @ (y - p + (0.5 - p) * h)
        nb = beta + np.linalg.solve(I, U)
        if np.max(np.abs(nb - beta)) < 1e-9: beta = nb; break
        beta = nb
    eta = X1 @ beta; p = 1 / (1 + np.exp(-eta)); W = p * (1 - p) + 1e-12
    cov = np.linalg.inv(X1.T @ (X1 * W[:, None]))
    return beta, np.sqrt(np.diag(cov))

def report(X, y, names, label):
    b, s = firth_fit(X, np.asarray(y, float))
    print(f'\n== {label} ==')
    for j, nm in enumerate(names, start=1):
        o, lo, hi = np.exp(b[j]), np.exp(b[j] - 1.96 * s[j]), np.exp(b[j] + 1.96 * s[j])
        p = 2 * (1 - norm.cdf(abs(b[j] / s[j])))
        print(f'  {nm:<24s} OR {o:.2f} ({lo:.2f}-{hi:.2f})  P={p:.3f}')

# ---------- S6B：M1 + 结外部位（结外缺失 1 例，完整病例 n=77） ----------
cc6 = abc.dropna(subset=['multiple extranodal IPI'])
X6 = np.column_stack([cc6['IPI'].fillna(IPI_MED),
                      cc6['B symptoms at diagnosis'].eq('yes').astype(int),
                      cc6['axis'].astype(int),
                      cc6['multiple extranodal IPI']])
report(X6, cc6['relapse'].astype(int), ['IPI score', 'B symptoms', 'GC axis', 'Extranodal sites >1'],
       f'Table S6B. Firth M1 + extranodal sites (ABC, n={len(cc6)}, {int(cc6["relapse"].sum())} events)')

# ---------- S6C：M1 + 睾丸 + 结外（男性可评估 n=37） ----------
X7 = np.column_stack([abcm['IPI'].fillna(IPI_MED),
                      abcm['B symptoms at diagnosis'].eq('yes').astype(int),
                      abcm['axis'].astype(int),
                      abcm['Testicular involvement'].eq('yes').astype(int),
                      abcm['multiple extranodal IPI']])
report(X7, abcm['relapse'].astype(int),
       ['IPI score', 'B symptoms', 'GC axis', 'Testicular involvement', 'Extranodal sites >1'],
       f'Table S6C. Firth M1 + testicular + extranodal (male-annotated, n={len(abcm)}, '
       f'{int(abcm["relapse"].sum())} events)')
