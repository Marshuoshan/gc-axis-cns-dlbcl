# -*- coding: utf-8 -*-
"""
路径2: 临床效用分析 — 竞争风险CIF(Aalen-Johansen) + Gray检验 + DCA + 列线图
数据: Reddy Table S1 (Overall Survival years + Censored + CNS Relapse), ABC n=78
规范:
  - 状态编码: 0=存活删失, 1=CNS复发, 2=无复发死亡 (竞争事件)
  - 时间: Overall Survival years (CNS复发精确日期未注释, 以随访时间近似——诚实声明)
  - Gray检验: 组内删失KM加权的经典实现
  - DCA: Firth模型预测概率 (M0临床/M1+GC轴/M3联合)
  - 列线图: M1 (IPI+B症状+GC轴), 分值比例=100/max贡献=65.6分/单位beta
依赖: /tmp/p2/base.pkl (由joint_model_p1.py重建的基础对象)
日期: 2026-07-20
"""
import pandas as pd, numpy as np, pickle
from scipy import stats as sst

# ---- Firth (与joint_model_p1.py一致) ----
def firth_fit(X, y, max_iter=200, tol=1e-9):
    X = np.asarray(X, float); y = np.asarray(y, float)
    X1 = np.column_stack([np.ones(len(X)), X]); beta = np.zeros(X1.shape[1])
    for _ in range(max_iter):
        p = 1/(1+np.exp(-(X1 @ beta))); W = p*(1-p)
        I = (X1*W[:,None]).T @ X1; I_inv = np.linalg.pinv(I)
        Wh = np.sqrt(W); H = (Wh[:,None]*X1) @ I_inv @ (Wh[:,None]*X1).T
        U = X1.T @ (y - p + np.diag(H)*(0.5-p))
        step = I_inv @ U; beta += step
        if np.max(np.abs(step)) < tol: break
    p = 1/(1+np.exp(-(X1 @ beta))); W = p*(1-p)
    I = (X1*W[:,None]).T @ X1
    ll = np.sum(y*np.log(p+1e-12)+(1-y)*np.log(1-p+1e-12))
    sign, logdet = np.linalg.slogdet(I)
    return beta, np.sqrt(np.diag(np.linalg.pinv(I))), ll + (0.5*logdet if sign>0 else 0)

# ---- Aalen-Johansen CIF ----
def km_surv(time, status_any):
    t = np.asarray(time); e = np.asarray(status_any) > 0
    S = 1.0; out = [(0.0, 1.0)]
    for tj in np.sort(np.unique(t[e])):
        Yj = (t >= tj).sum(); dj = ((t == tj) & e).sum()
        S *= (1 - dj/Yj); out.append((tj, S))
    return out

def cif_cause(time, status, cause=1):
    t = np.asarray(time); s = np.asarray(status)
    S_all = km_surv(t, s)
    def S_at(x):
        v = 1.0
        for tj, sv in S_all:
            if tj <= x: v = sv
            else: break
        return v
    cif = 0.0; out = [(0.0, 0.0)]
    for tj in np.sort(np.unique(t[s > 0])):
        Yj = (t >= tj).sum(); dj = ((t == tj) & (s == cause)).sum()
        cif += S_at(tj - 1e-9) * dj / Yj; out.append((tj, cif))
    return out

# ---- Gray (1988) 检验 ----
def gray_test(time, status, group):
    t = np.asarray(time); s = np.asarray(status); g = np.asarray(group)
    def cens_km(gg):
        tc, ec = t[g==gg], (s[g==gg]==0).astype(int)
        S = 1.0; tab = [(0.0,1.0)]
        for tj in np.sort(np.unique(tc[ec==1])):
            Yj = (tc >= tj).sum(); dj = ((tc==tj)&(ec==1)).sum()
            if Yj>0: S *= (1-dj/Yj)
            tab.append((tj,S))
        return tab
    Gkm = {0: cens_km(0), 1: cens_km(1)}
    def G_at(gg, x):
        v = 1.0
        for tj, sv in Gkm[gg]:
            if tj <= x: v = sv
            else: break
        return max(v, 1e-8)
    def w_risk(gg, x):
        tot = 0.0
        for i in np.where(g==gg)[0]:
            if t[i] >= x: tot += 1.0
            elif s[i] == 2: tot += G_at(gg, x)/G_at(gg, t[i])
        return tot
    U1 = 0.0; V = 0.0
    for tj in np.sort(np.unique(t[s==1])):
        d = {gg: float(((t==tj)&(s==1)&(g==gg)).sum()) for gg in (0,1)}
        Y = {gg: w_risk(gg, tj) for gg in (0,1)}
        dT = d[0]+d[1]; YT = Y[0]+Y[1]
        if YT <= 0 or dT == 0: continue
        U1 += d[1] - Y[1]*dT/YT
        if YT > 1: V += (Y[0]*Y[1]/YT**2) * dT*(YT-dT)/(YT-1)
    z = U1/np.sqrt(V) if V > 0 else 0.0
    return 2*(1-sst.norm.cdf(abs(z)))

# ---- 主流程 ----
B = pickle.load(open('/tmp/p2/base.pkl','rb'))
ids, y_all, abc = B['ids'], B['y_all'], B['abc']
ipi_imp, bsym_imp, gc05, comp_any = B['ipi_imp'], B['bsym_imp'], B['gc05'], B['comp_any']
t1 = pd.read_excel('/mnt/agents/output/Reddy_CRG公共数据与复现包/01_原始公共数据/Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1 = t1.rename(columns={t1.columns[0]:'PATIENT_ID'})
t1['PATIENT_ID'] = 'DLBCL_DUKE_' + t1['PATIENT_ID'].astype(str).str.strip().str.replace(r'\.0$','',regex=True)
t1 = t1.set_index('PATIENT_ID'); t1 = t1[~t1.index.str.contains('Table S1|nan', na=False)]
time_all = pd.to_numeric(t1['Overall Survival years'], errors='coerce').reindex(ids)
cens = pd.to_numeric(t1['Censored'], errors='coerce').reindex(ids)
status_all = pd.Series(np.where(y_all==1,1,np.where(cens==0,2,0)), index=ids, dtype=float); status_all[cens.isna()] = np.nan
dfS = pd.DataFrame({'time':time_all[abc],'status':status_all[abc],'GC':gc05[abc].astype(int),
                    'IPI':ipi_imp[abc],'Bsym':bsym_imp[abc],'comp':comp_any[abc].astype(int)}).dropna(subset=['time','status'])
y = y_all[abc].values

print('Gray GC轴:', gray_test(dfS['time'].values, dfS['status'].values, dfS['GC'].values))
for gv_, lbl in [(0,'GC-'),(1,'GC+')]:
    sub = dfS[dfS['GC']==gv_]
    c1 = cif_cause(sub['time'].values, sub['status'].values, 1)
    for x in (2,5):
        v = max([cv for tj,cv in c1 if tj<=x]+[0]); print(lbl, f'CIF {x}y={v*100:.1f}%')

# DCA
def firth_prob(X, y):
    beta,_,_ = firth_fit(X, y)
    return 1/(1+np.exp(-(np.column_stack([np.ones(len(y)), X]) @ beta)))
X0 = np.column_stack([dfS['IPI'].values, dfS['Bsym'].values])
probs = {'M0': firth_prob(X0, y), 'M1': firth_prob(np.column_stack([X0, dfS['GC'].values]), y),
         'M3': firth_prob(np.column_stack([X0, dfS['GC'].values, dfS['comp'].values]), y)}
ths = np.linspace(0.05, 0.6, 56); n = len(y)
for nm, p in probs.items():
    nb = [((p>=pt)&(y==1)).sum()/n - ((p>=pt)&(y==0)).sum()/n*pt/(1-pt) for pt in ths]
    print(nm, 'NB@0.2=', round(nb[list(ths).index(min(ths,key=lambda x:abs(x-0.2)))],4))
print('DONE')
