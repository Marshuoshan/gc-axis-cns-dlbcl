# -*- coding: utf-8 -*-
"""
三指标精简基因组预测模型 (Reddy队列, ABC亚组 n=78, 19事件)
问题: 能否把 GC轴 + MYD88 L265P + CDKN2A loss 三个panel可测基因组事件合成一个精简预测模型?
对比: M0临床基线 / M1+GC轴 / M3c(+CDKN2A, 既往最优) / M3g三指标版 / M3cnt打击计数评分(0-3)
统计: Firth惩罚回归 + 表观AUC + bootstrap optimism校正AUC + 惩罚LR检验 + IDI/NRI
规范: 继承 joint_model_p1.py (IPI中位填补, B症状缺失->0, CNA阈值0.5, ABC by RNAseq)
日期: 2026-08-15
"""
import pandas as pd, numpy as np, os
from scipy.stats import fisher_exact, chi2
from scipy import stats as sst

SRC = '/mnt/agents/output/Reddy_CRG公共数据与复现包'
OUT = '/mnt/agents/output/三指标精简预测模型/分析中间结果'
os.makedirs(OUT, exist_ok=True)

# ---------- Firth ----------
def firth_fit(X, y, max_iter=200, tol=1e-9):
    X = np.asarray(X, float); y = np.asarray(y, float)
    X1 = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X1.shape[1])
    for _ in range(max_iter):
        p = 1/(1+np.exp(-(X1 @ beta))); W = p*(1-p)
        I = (X1*W[:,None]).T @ X1; I_inv = np.linalg.pinv(I)
        Wh = np.sqrt(W); H = (Wh[:,None]*X1) @ I_inv @ (Wh[:,None]*X1).T
        U = X1.T @ (y - p + np.diag(H)*(0.5-p))
        step = I_inv @ U; beta += step
        if np.max(np.abs(step)) < tol: break
    p = 1/(1+np.exp(-(X1 @ beta))); W = p*(1-p)
    I = (X1*W[:,None]).T @ X1
    ll = np.sum(y*np.log(p+1e-12) + (1-y)*np.log(1-p+1e-12))
    sign, logdet = np.linalg.slogdet(I)
    pll = ll + 0.5*logdet if sign > 0 else ll
    se = np.sqrt(np.diag(np.linalg.pinv(I)))
    return beta, se, pll

def firth_table(X, y, names):
    beta, se, pll = firth_fit(X, y)
    z = beta/se
    return pd.DataFrame({'var':['(Intercept)']+list(names), 'beta':beta, 'OR':np.exp(beta),
        'CI_lo':np.exp(beta-1.96*se), 'CI_hi':np.exp(beta+1.96*se),
        'p':2*(1-sst.norm.cdf(np.abs(z)))}), pll, beta

def auc_score(y, s):
    y = np.asarray(y); s = np.asarray(s)
    r = sst.rankdata(s); n1 = y.sum(); n0 = len(y)-n1
    return (r[y==1].sum() - n1*(n1+1)/2) / (n1*n0)

def boot_corrected_auc(X, y, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    beta, _, _ = firth_fit(X, y)
    auc_app = auc_score(y, np.column_stack([np.ones(len(y)), X]) @ beta)
    opt = []
    for b in range(B):
        bi = rng.integers(0, len(y), len(y))
        if y[bi].sum() in (0, len(y)): continue
        try:
            bb, _, _ = firth_fit(X[bi], y[bi])
            lpb = np.column_stack([np.ones(len(bi)), X[bi]]) @ bb
            lpo = np.column_stack([np.ones(len(y)), X]) @ bb
            opt.append(auc_score(y[bi], lpb) - auc_score(y, lpo))
        except Exception: pass
    opt = np.array(opt)
    return auc_app, opt.mean(), auc_app - opt.mean(), len(opt)

# ---------- 数据载入 ----------
m210 = pd.read_csv(f'{SRC}/03_分析结果/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
t1 = pd.read_excel(f'{SRC}/01_原始公共数据/Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1 = t1.rename(columns={t1.columns[0]: 'PATIENT_ID'})
t1['PATIENT_ID'] = 'DLBCL_DUKE_' + t1['PATIENT_ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
t1 = t1.set_index('PATIENT_ID')
t1 = t1[~t1.index.str.contains('Table S1|nan', na=False)]
cna = pd.read_csv(f'{SRC}/01_原始公共数据/data_log2_cna.txt', sep='\t')
cna_t = cna.set_index('Hugo_Symbol').drop(columns=['Entrez_Gene_Id']).T
maf = pd.read_csv(f'{SRC}/01_原始公共数据/data_mutations.txt', sep='\t', low_memory=False)

ids = m210.index.tolist()
y_all = (m210['group'] == 'relapse').astype(int)
ipi = pd.to_numeric(t1['IPI'], errors='coerce').reindex(ids)
bsym = t1['B symptoms at diagnosis'].astype(str).str.strip().str.lower().reindex(ids).map(
    {'yes':1,'no':0,'1':1,'0':0,'y':1,'n':0})
ipi_imp = ipi.fillna(ipi.median()); bsym_imp = bsym.fillna(0)
abc = m210['ABC GCB (RNAseq)'] == 'ABC'

# ---------- 三个基因组指标 ----------
GC = ['GNA13','S1PR2','RHOA']
gc05 = pd.Series(False, index=ids)
for g in GC:
    v = cna_t[g].reindex(ids)
    gc05 = gc05 | m210[f'{g}_mut'].astype(bool) | (v <= -0.5) | (v >= 0.5)
l265 = maf[(maf['Hugo_Symbol']=='MYD88') & maf['HGVSp'].astype(str).str.contains('Leu265Pro', na=False)]
myd88_l265p = pd.Series([i in set(l265['Tumor_Sample_Barcode']) for i in ids], index=ids)
cdkn2a_loss = (cna_t['CDKN2A'].reindex(ids) <= -0.5)

# ---------- ABC亚组建模 ----------
mask = abc
y = y_all[mask].values
print(f'ABC亚组: n={mask.sum()}, 事件={y.sum()}')
base = pd.DataFrame({'IPI': ipi_imp[mask].values, 'B_sym': bsym_imp[mask].values})
gc_ = gc05[mask].astype(int).values
my_ = myd88_l265p[mask].astype(int).values
cd_ = cdkn2a_loss[mask].astype(int).values
hits = gc_ + my_ + cd_

models = {
    'M0_临床基线(IPI+B症状)': base,
    'M1_+GC轴': base.assign(GC_axis=gc_),
    'M3c_+GC轴+CDKN2A(既往最优)': base.assign(GC_axis=gc_, CDKN2A_loss=cd_),
    'M3g_三指标(GC+MYD88+CDKN2A)': base.assign(GC_axis=gc_, MYD88_L265P=my_, CDKN2A_loss=cd_),
    'M3cnt_打击计数(0-3)': base.assign(hit_count=hits),
}
mrows, plls, tabs, lps = [], {}, {}, {}
for mn, X in models.items():
    t, pll, beta = firth_table(X.values, y, X.columns)
    lp = np.column_stack([np.ones(len(y)), X.values]) @ beta
    plls[mn] = (pll, X.shape[1]); tabs[mn] = t; lps[mn] = lp
    auc_app, optm, auc_cor, nboot = boot_corrected_auc(X.values, y)
    mrows.append({'模型': mn, 'n参数': X.shape[1], '惩罚logLik': round(pll,2),
                  '表观AUC': round(auc_app,3), 'optimism': round(optm,4),
                  'bootstrap校正AUC': round(auc_cor,3), 'bootstrap成功': nboot})
    print(f'\n--- {mn} | 表观AUC={auc_app:.3f} 校正AUC={auc_cor:.3f} ---')
    print(t.round(3).to_string(index=False))
mdf = pd.DataFrame(mrows)

# ---------- 惩罚LR检验 ----------
def lr_test(full, reduced):
    dpll = 2*(plls[full][0]-plls[reduced][0]); df = plls[full][1]-plls[reduced][1]
    return dpll, df, 1-chi2.cdf(dpll, df)
lrs = []
for full, red, note in [
    ('M1_+GC轴','M0_临床基线(IPI+B症状)','GC轴|基线'),
    ('M3g_三指标(GC+MYD88+CDKN2A)','M1_+GC轴','MYD88+CDKN2A|GC轴'),
    ('M3g_三指标(GC+MYD88+CDKN2A)','M3c_+GC轴+CDKN2A(既往最优)','MYD88|GC+CDKN2A (三指标版新增量)'),
    ('M3cnt_打击计数(0-3)','M1_+GC轴','计数评分|GC轴 (单参数替代)'),
    ('M3g_三指标(GC+MYD88+CDKN2A)','M3cnt_打击计数(0-3)','分项vs计数 (计数是否足够)'),
]:
    d, df_, p = lr_test(full, red)
    lrs.append({'比较': f'{full} vs {red}', '检验': note, 'LR统计量': round(d,2), 'df': df_, 'P': round(p,4)})
    print(f'[LR] {note}: chi2={d:.2f} df={df_} P={p:.4f}')
lrdf = pd.DataFrame(lrs)

# ---------- IDI / 连续NRI: M3g vs M3c, M3cnt vs M3g ----------
def idi_nri(y, lp_old, lp_new):
    p_old = 1/(1+np.exp(-lp_old)); p_new = 1/(1+np.exp(-lp_new))
    ev, nev = y==1, y==0
    idi = (p_new[ev].mean()-p_old[ev].mean()) - (p_new[nev].mean()-p_old[nev].mean())
    nri = ((p_new[ev]>p_old[ev]).mean() - (p_new[ev]<p_old[ev]).mean()) \
        + ((p_new[nev]<p_old[nev]).mean() - (p_new[nev]>p_old[nev]).mean())
    return idi, nri
cmp_rows = []
for new, old in [('M3g_三指标(GC+MYD88+CDKN2A)','M3c_+GC轴+CDKN2A(既往最优)'),
                 ('M3cnt_打击计数(0-3)','M3g_三指标(GC+MYD88+CDKN2A)'),
                 ('M3cnt_打击计数(0-3)','M1_+GC轴')]:
    idi, nri = idi_nri(y, lps[old], lps[new])
    cmp_rows.append({'比较': f'{new} vs {old}', 'IDI': round(idi,4), '连续NRI': round(nri,4)})
    print(f'[IDI/NRI] {new} vs {old}: IDI={idi:.4f} NRI={nri:.4f}')
cmpdf = pd.DataFrame(cmp_rows)

# ---------- 打击计数风险梯度 (患者级, 四层) ----------
grad = []
for k in range(4):
    m = hits == k
    n_k = int(m.sum()); e_k = int(y[m].sum())
    grad.append({'打击数': k, '基因组合': '/'.join([g for g,f in zip(['GC轴','MYD88','CDKN2A'],[gc_,my_,cd_]) if False]) or '',
                 'n': n_k, '事件': e_k, '事件率%': round(e_k/n_k*100,1) if n_k else np.nan})
# 补充: 每个组合明细
comb = pd.DataFrame({'GC轴': gc_, 'MYD88_L265P': my_, 'CDKN2A_loss': cd_, 'y': y})
detail = comb.groupby(['GC轴','MYD88_L265P','CDKN2A_loss'])['y'].agg(['sum','count']).reset_index()
detail['事件率%'] = (detail['sum']/detail['count']*100).round(1)
graddf = pd.DataFrame(grad)[['打击数','n','事件','事件率%']]
print('\n=== 打击计数风险梯度 (ABC, n=78) ==='); print(graddf.to_string(index=False))
print('\n=== 组合明细 ==='); print(detail.to_string(index=False))

# Fisher: >=2 hits vs 0 hits
for lo, hi, lab in [(2,3,'≥2 vs 0'), (1,3,'≥1 vs 0')]:
    a = int(y[(hits>=lo)&(hits<=hi)].sum()); b = int(((hits>=lo)&(hits<=hi)).sum()-a)
    c = int(y[hits==0].sum()); d = int((hits==0).sum()-c)
    orr, p = fisher_exact([[a,b],[c,d]])
    print(f'[Fisher] {lab}个打击: {a}/{a+b} vs {c}/{c+d}, OR={orr:.2f}, P={p:.4f}')

# ---------- 保存 ----------
mdf.to_csv(f'{OUT}/三指标_模型比较.csv', index=False, encoding='utf-8-sig')
lrdf.to_csv(f'{OUT}/三指标_LR检验.csv', index=False, encoding='utf-8-sig')
cmpdf.to_csv(f'{OUT}/三指标_IDI_NRI.csv', index=False, encoding='utf-8-sig')
graddf.to_csv(f'{OUT}/三指标_打击计数风险梯度.csv', index=False, encoding='utf-8-sig')
detail.to_csv(f'{OUT}/三指标_组合明细.csv', index=False, encoding='utf-8-sig')
for mn, t in tabs.items():
    t.round(4).to_csv(f'{OUT}/三指标_系数_{mn}.csv', index=False, encoding='utf-8-sig')
print('\nDONE ->', OUT)
