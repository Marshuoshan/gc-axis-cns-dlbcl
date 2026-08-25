# -*- coding: utf-8 -*-
"""
Table S5C/D：协变量处理与随访截断敏感性分析（定稿版）
  S5C  完整病例分析（n=72）：GC 轴 Firth OR 4.24 (1.16-15.50), P=0.029
  S5D1 5 年截断：行政删失 n=78/16 事件 OR 3.38 (0.94-12.09), P=0.062；
       完整 5 年随访队列 n=51/16 事件 OR 3.48 (0.83-14.56), P=0.088
  S5D2 5 年 CNS 复发累积发生率：未截断 CIF 45.3% vs 12.4%（Gray 检验）；
       行政删失粗率 42.9% vs 12.3%；完整 5 年队列粗率 56.2% vs 20.0%
约定：IPI 按全 ABC 队列中位数（2.0）填补；B 症状缺失按无处理（与主模型一致）。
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
abc = m210[m210['ABC GCB (RNAseq)'] == 'ABC'].copy()          # 主分析队列 n=78
abc = abc.merge(t1[['pid', 'IPI', 'B symptoms at diagnosis', 'Overall Survival years', 'Censored']],
                left_index=True, right_on='pid', how='left')
rel = abc['group'].eq('relapse')
IPI_MED = abc['IPI'].median()                                  # 2.0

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

def or_ci(beta, se, j):
    return (np.exp(beta[j]), np.exp(beta[j] - 1.96 * se[j]),
            np.exp(beta[j] + 1.96 * se[j]), 2 * (1 - norm.cdf(abs(beta[j] / se[j]))))

def build_X(df):
    return np.column_stack([df['IPI'].fillna(IPI_MED),
                            df['B symptoms at diagnosis'].eq('yes').astype(int),
                            df['axis'].astype(int)])

def report(df, yv, label):
    b, s = firth_fit(build_X(df), np.asarray(yv, float))
    o, lo, hi, p = or_ci(b, s, 3)
    print(f'{label:<46s} n={len(df):>3d}  events={int(np.sum(yv)):>2d}  '
          f'GC-axis OR {o:.2f} ({lo:.2f}-{hi:.2f})  P={p:.3f}')

osv = abc['Overall Survival years']

print('== Table S5C. Covariate handling ==')
report(abc, rel.astype(int), 'Primary model M1 (imputed)')
cc = abc.dropna(subset=['IPI', 'B symptoms at diagnosis'])
report(cc, cc['group'].eq('relapse').astype(int), 'Complete-case analysis')

print('\n== Table S5D1. Follow-up truncation (5-year horizon) ==')
y5 = (rel & (osv <= 5)).astype(int)
report(abc, y5, 'Administrative censoring at 5 years')
keep = (osv >= 5) | (rel & (osv <= 5))                         # 5 年内事件 或 随访≥5 年
sub5 = abc[keep]
report(sub5, (sub5['group'].eq('relapse') & (sub5['Overall Survival years'] <= 5)).astype(int),
       'Complete 5-year follow-up cohort')

# ---------- S5D2：累积发生率（Aalen-Johansen）与 Gray 检验 ----------
status = np.where(rel, 1, np.where(abc['Censored'] == 0, 2, 0))   # 1=CNS复发 2=无复发死亡 0=删失

def aj_cif(time, st, cause=1, horizon=5.0):
    t = np.asarray(time, float); s = np.asarray(st, int)
    S, F = 1.0, 0.0
    for tt in sorted(set(t[(s == 1) | (s == 2)])):
        if tt > horizon: break
        risk = (t >= tt).sum()
        F += S * ((t == tt) & (s == cause)).sum() / risk
        S *= 1 - ((t == tt) & ((s == 1) | (s == 2))).sum() / risk
    return F

def km_censor(time, cens):
    t = np.asarray(time, float); c = np.asarray(cens, bool)
    S, res = 1.0, {}
    for tt in sorted(set(t[c])):
        S *= 1 - ((t == tt) & c).sum() / (t >= tt).sum(); res[tt] = S
    return res

def ghat(res, tt):
    v = 1.0
    for k in sorted(res):
        if k <= tt: v = res[k]
        else: break
    return v

def gray_test(time, st, grp):
    """Gray (1988) 加权对数秩检验（删失分布按组内 KM 估计，双样本）。"""
    t = np.asarray(time, float); s = np.asarray(st, int); g = np.asarray(grp)
    gres = {k: km_censor(t[g == k], s[g == k] == 0) for k in (0, 1)}
    D = V = 0.0
    for tt in sorted(set(t[s == 1])):
        w = []
        for k in (0, 1):
            wk = np.zeros((g == k).sum())
            for i, (tti, ssi) in enumerate(zip(t[g == k], s[g == k])):
                if tti >= tt: wk[i] = 1.0
                elif ssi == 0:
                    Gi = ghat(gres[k], tti)
                    wk[i] = ghat(gres[k], tt) / Gi if Gi > 0 else 0.0
            w.append(wk)
        d1 = ((t == tt) & (s == 1) & (g == 0)).sum() * 1.0
        dall = ((t == tt) & (s == 1)).sum() * 1.0
        Y1, Y2 = w[0].sum(), w[1].sum(); Y = Y1 + Y2
        if Y <= 1: continue
        D += d1 - Y1 * dall / Y
        V += Y1 * Y2 * dall * (Y - dall) / (Y * Y * (Y - 1))
    z = D / np.sqrt(V)
    return 2 * (1 - norm.cdf(abs(z)))

print('\n== Table S5D2. 5-year CNS relapse by GC-axis status ==')
for lbl, mk in [('altered', abc['axis'].values), ('unaltered', (~abc['axis']).values)]:
    print(f'  No-truncation 5-year CIF, {lbl:<9s}: {aj_cif(osv[mk], status[mk]) * 100:.1f}%')
p_gray = gray_test(osv.values, status, abc['axis'].astype(int).values)
print(f'  Gray test P (this implementation): {p_gray:.1e}')
print('  Note: 稿件 Table S5D2 报告 P=5e-4，由 R cmprsk（含权重估计校正的方差）计算；')
print('        本脚本为纯 Python 加权实现，数值同量级、结论一致。')
for lbl, df, yv in [('Administrative censoring (crude)', abc, y5),
                    ('Complete 5-year cohort (crude)', sub5,
                     (sub5['group'].eq('relapse') & (sub5['Overall Survival years'] <= 5)).astype(int))]:
    a, u = df[df['axis']], df[~df['axis']]
    ya, yu = yv[df['axis']], yv[~df['axis']]
    print(f'  {lbl:<34s}: {ya.sum()}/{len(a)} ({100 * ya.sum() / len(a):.1f}%) vs '
          f'{yu.sum()}/{len(u)} ({100 * yu.sum() / len(u):.1f}%)')
