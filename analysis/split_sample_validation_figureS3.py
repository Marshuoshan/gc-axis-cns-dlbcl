# -*- coding: utf-8 -*-
"""
拆样本内部验证（200 次分层 7:3，default_rng 种子 0–199）→ Figure S3、Table S4B
模型 M1：IPI（中位填补）+ B 症状（缺失→0）+ GC 轴（阈值 ±0.5），ABC 亚组 n=78
锚点（本脚本输出，与 SI Table S4B 一致）：
  held-out AUC 中位 0.801 (IQR 0.722–0.852)；训练集 AUC 中位 0.821
  训练集 GC 轴 OR 中位 4.41 (IQR 3.44–5.70)；预设拆分 seed=42：训练 0.806 / held-out 0.833
  全样本 Firth OR 4.59
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R = '/mnt/agents/output/Reddy_CRG公共数据与复现包'   # 复现包根目录（GitHub 仓库中改为相对路径）
AXIS = ['GNA13', 'S1PR2', 'RHOA']

# ---------- Firth 惩罚 logistic（自实现，与 joint_model_p1.py 一致） ----------
def firth_fit(X, y, max_iter=200, tol=1e-9):
    X = np.column_stack([np.ones(len(X)), X]); n, k = X.shape
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta; p = 1 / (1 + np.exp(-eta)); W = p * (1 - p)
        I = (X * W[:, None]).T @ X
        I_inv = np.linalg.pinv(I)
        h = np.einsum('ij,jk,ik->i', X * W[:, None], I_inv, X)
        U = X.T @ (y - p + h * (0.5 - p))
        step = I_inv @ U
        beta += step
        if np.max(np.abs(step)) < tol: break
    eta = X @ beta; p = 1 / (1 + np.exp(-eta)); W = p * (1 - p)
    I = (X * W[:, None]).T @ X
    se = np.sqrt(np.diag(np.linalg.pinv(I)))
    return beta, se, p

def predict(Xnew, beta):
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(Xnew)), Xnew]) @ beta)))

# ---------- 分层 7:3 拆分器（default_rng；类别内 shuffle 后取 30% 为测试集） ----------
def strat_split(yv, seed, frac=0.3):
    rng = np.random.default_rng(seed); te = []
    for cls in [0, 1]:
        idx = np.where(yv == cls)[0]; rng.shuffle(idx)
        te.extend(idx[:int(round(len(idx) * frac))])
    te = np.array(sorted(te)); tr = np.array(sorted(set(range(len(yv))) - set(te)))
    return tr, te

# ---------- 数据 ----------
m210 = pd.read_csv(f'{R}/03_分析结果/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
t1 = pd.read_excel(f'{R}/01_原始公共数据/Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1['sid'] = 'DLBCL_DUKE_' + t1['Sample  ID'].astype(str)
t1 = t1.set_index('sid'); t1 = t1[~t1.index.str.contains('Table S1|nan', na=False)]
cna = pd.read_csv(f'{R}/01_原始公共数据/data_log2_cna.txt', sep='\t', index_col=0)

ids = m210.index
y = m210['group'].astype(str).str.lower().eq('relapse').astype(int)
abc = m210['ABC GCB (RNAseq)'].astype(str).str.upper().eq('ABC')

axis_mut = m210[[g + '_mut' for g in AXIS]].apply(pd.to_numeric, errors='coerce').fillna(0).astype(bool).values
cn = cna.loc[AXIS, ids].T.apply(pd.to_numeric, errors='coerce').values
gc = pd.Series((axis_mut | (cn >= 0.5) | (cn <= -0.5)).any(axis=1), index=ids).astype(int)

ipi = pd.to_numeric(t1.loc[ids, 'IPI'], errors='coerce')
ipi = ipi.fillna(ipi.median())
bsym = t1.loc[ids, 'B symptoms at diagnosis'].astype(str).str.lower().eq('yes').astype(int)

X = pd.DataFrame({'IPI': ipi, 'Bsym': bsym, 'GC': gc})[abc]
ya = y[abc]
print(f'ABC n={len(ya)}, events={int(ya.sum())}')

# ---------- 全样本锚点 ----------
beta, se, _ = firth_fit(X.values, ya.values)
print(f'全样本 Firth: GC轴 OR={np.exp(beta[3]):.2f}  [锚点 4.59]')

# ---------- 200 次分层 7:3 拆样本（种子 0–199） ----------
aucs, ors, traucs = [], [], []
for s in range(200):
    tr, te = strat_split(ya.values, s)
    b_, _, _ = firth_fit(X.values[tr], ya.values[tr])
    aucs.append(roc_auc_score(ya.values[te], predict(X.values[te], b_)))
    traucs.append(roc_auc_score(ya.values[tr], predict(X.values[tr], b_)))
    ors.append(np.exp(b_[3]))
aucs, ors, traucs = np.array(aucs), np.array(ors), np.array(traucs)
print(f'held-out AUC: 中位 {np.median(aucs):.3f} (IQR {np.percentile(aucs,25):.3f}–{np.percentile(aucs,75):.3f})')
print(f'训练集 AUC: 中位 {np.median(traucs):.3f}')
print(f'训练集 GC轴 OR: 中位 {np.median(ors):.2f} (IQR {np.percentile(ors,25):.2f}–{np.percentile(ors,75):.2f})')

# ---------- 预设拆分（seed=42） ----------
tr, te = strat_split(ya.values, 42)
b42, _, _ = firth_fit(X.values[tr], ya.values[tr])
print(f'预设拆分 seed=42: 训练 AUC={roc_auc_score(ya.values[tr], predict(X.values[tr], b42)):.3f}, '
      f'held-out AUC={roc_auc_score(ya.values[te], predict(X.values[te], b42)):.3f}')

pd.DataFrame({'heldout_AUC': aucs, 'train_AUC': traucs, 'train_OR': ors}).to_csv(
    'FigureS3_拆样本200次.csv', index=False, encoding='utf-8-sig')
