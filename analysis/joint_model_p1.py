# -*- coding: utf-8 -*-
"""
路径1: 竞争对手基因集复现 + GC轴联合模型 (Reddy队列, n=210分析集)
背景: 2025 Blood Research 同队列研究 (MYD88 L265P+CDKN2A loss, TET2, ARID1A, INO80)
目的: 复现其特征 -> 检验GC轴是否提供独立增量 (Firth惩罚LR + AUC + bootstrap)
规范: 继承敏感性复核_Figure1.py (IPI中位填补+B症状缺失->0, ABC by RNAseq, CNA阈值0.5)
日期: 2026-07-20
"""
import pandas as pd, numpy as np, os
from scipy.stats import fisher_exact, chi2
from scipy import stats as sst

D = '/tmp/p1'; OUT = f'{D}/results'; os.makedirs(OUT, exist_ok=True)

# ---------- Firth (含惩罚logLik, 用于LR检验) ----------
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
    pll = ll + 0.5*logdet if sign > 0 else ll   # Firth惩罚似然 (Jeffreys)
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

# ---------- 数据载入 ----------
m210 = pd.read_csv(f'{D}/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
t1 = pd.read_excel('/mnt/agents/output/Reddy_CRG公共数据与复现包/01_原始公共数据/Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1 = t1.rename(columns={t1.columns[0]: 'PATIENT_ID'})
t1['PATIENT_ID'] = 'DLBCL_DUKE_' + t1['PATIENT_ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
t1 = t1.set_index('PATIENT_ID')
t1 = t1[~t1.index.str.contains('Table S1|nan', na=False)]
cna = pd.read_csv(f'{D}/data_log2_cna.txt', sep='\t')
cna_t = cna.set_index('Hugo_Symbol').drop(columns=['Entrez_Gene_Id']).T
maf = pd.read_csv(f'{D}/data_mutations.txt', sep='\t', low_memory=False)

ids = m210.index.tolist()
y_all = (m210['group'] == 'relapse').astype(int)
ipi = pd.to_numeric(t1['IPI'], errors='coerce').reindex(ids)
bsym = t1['B symptoms at diagnosis'].astype(str).str.strip().str.lower().reindex(ids).map(
    {'yes':1,'no':0,'1':1,'0':0,'y':1,'n':0})
ipi_imp = ipi.fillna(ipi.median()); bsym_imp = bsym.fillna(0)
abc = m210['ABC GCB (RNAseq)'] == 'ABC'
gcb = m210['ABC GCB (RNAseq)'] == 'GCB'

# ---------- GC轴状态 (主规范: thr=0.5) ----------
GC = ['GNA13','S1PR2','RHOA']
gc05 = pd.Series(False, index=ids)
for g in GC:
    v = cna_t[g].reindex(ids)
    gc05 = gc05 | m210[f'{g}_mut'].astype(bool) | (v <= -0.5) | (v >= 0.5)

# ---------- 竞争对手特征构建 ----------
NONSILENT = ['Missense_Mutation','Nonsense_Mutation','Frame_Shift_Ins','Frame_Shift_Del',
             'In_Frame_Ins','In_Frame_Del','Splice_Site','Translation_Start_Site','Nonstop_Mutation']
mns = maf[maf['Variant_Classification'].isin(NONSILENT)]

def mut_flag(gene):
    sids = set(mns.loc[mns['Hugo_Symbol']==gene, 'Tumor_Sample_Barcode'])
    return pd.Series([i in sids for i in ids], index=ids)

# MYD88 L265P 热点 (HGVSp p.Leu265Pro)
l265 = maf[(maf['Hugo_Symbol']=='MYD88') & maf['HGVSp'].astype(str).str.contains('Leu265Pro', na=False)]
myd88_l265p = pd.Series([i in set(l265['Tumor_Sample_Barcode']) for i in ids], index=ids)
cdkn2a_loss = (cna_t['CDKN2A'].reindex(ids) <= -0.5)
tet2_mut = mut_flag('TET2'); arid1a_mut = mut_flag('ARID1A'); ino80_mut = mut_flag('INO80')
combo_myd88_cdkn2a = myd88_l265p & cdkn2a_loss          # 对手标志性组合
comp_any = myd88_l265p | cdkn2a_loss | tet2_mut | arid1a_mut | ino80_mut
comp_n = pd.concat([myd88_l265p, cdkn2a_loss, tet2_mut, arid1a_mut, ino80_mut], axis=1).sum(axis=1)

feat = {'MYD88_L265P': myd88_l265p, 'CDKN2A_loss': cdkn2a_loss, 'TET2_mut': tet2_mut,
        'ARID1A_mut': arid1a_mut, 'INO80_mut': ino80_mut, 'MYD88+CDKN2A组合': combo_myd88_cdkn2a,
        '对手任一特征': comp_any, 'GC轴(本研究)': gc05}

# ---------- A. 单因素复现 (全队列/ABC/GCB, Fisher) ----------
rows = []
for fname, fv in feat.items():
    for label, mask in [('全队列', pd.Series(True, index=ids)), ('ABC', abc), ('GCB', gcb)]:
        f_, y_ = fv[mask].astype(bool), y_all[mask]
        a = int((f_ & (y_==1)).sum()); b = int((~f_ & (y_==1)).sum())
        c = int((f_ & (y_==0)).sum()); d = int((~f_ & (y_==0)).sum())
        if a+b+c+d == 0: continue
        orr, p = fisher_exact([[a,b],[c,d]])
        rows.append({'特征': fname, '亚组': label, 'n': int(mask.sum()), '事件': a+b,
                     '阳性例数': a+c, '复发组%': round(a/(a+b)*100,1) if a+b else np.nan,
                     '对照组%': round(c/(c+d)*100,1) if c+d else np.nan,
                     'OR': round(orr,2), 'P': round(p,4)})
uni = pd.DataFrame(rows)
uni.to_csv(f'{OUT}/P1_单因素复现.csv', index=False, encoding='utf-8-sig')
print('=== 单因素复现 (全队列) ===')
print(uni[uni['亚组']=='全队列'].to_string(index=False))
print('\n=== 单因素 (ABC) ===')
print(uni[uni['亚组']=='ABC'].to_string(index=False))

# ---------- B. ABC亚组 Firth 联合模型 ----------
mask = abc
y = y_all[mask].values
base = pd.DataFrame({'IPI': ipi_imp[mask].values, 'B_sym': bsym_imp[mask].values})
models = {}
models['M0_临床基线(IPI+B症状)'] = base
models['M1_基线+GC轴'] = base.assign(GC_axis=gc05[mask].astype(int).values)
models['M2_基线+对手任一'] = base.assign(comp_any=comp_any[mask].astype(int).values)
models['M3_基线+GC轴+对手任一'] = base.assign(GC_axis=gc05[mask].astype(int).values,
                                            comp_any=comp_any[mask].astype(int).values)
# 对手组合版 (MYD88+CDKN2A)
models['M3b_基线+GC轴+MYD88_CDKN2A组合'] = base.assign(GC_axis=gc05[mask].astype(int).values,
                                            combo=combo_myd88_cdkn2a[mask].astype(int).values)

mrows, plls, tabs = [], {}, {}
for mn, X in models.items():
    t, pll, beta = firth_table(X.values, y, X.columns)
    lp = np.column_stack([np.ones(len(y)), X.values]) @ beta
    plls[mn] = (pll, X.shape[1]); tabs[mn] = t
    aucv = auc_score(y, lp)
    mrows.append({'模型': mn, 'n参数': X.shape[1], '惩罚logLik': round(pll,2), '表观AUC': round(aucv,3)})
    print(f'\n--- {mn} (AUC={aucv:.3f}) ---')
    print(t.round(3).to_string(index=False))

# Firth惩罚LR检验: 嵌套比较
def lr_test(full, reduced):
    dpll = 2*(plls[full][0]-plls[reduced][0]); df = plls[full][1]-plls[reduced][1]
    return dpll, df, 1-chi2.cdf(dpll, df)

lrs = []
for full, red, note in [
    ('M1_基线+GC轴','M0_临床基线(IPI+B症状)','GC轴增量'),
    ('M2_基线+对手任一','M0_临床基线(IPI+B症状)','对手特征增量'),
    ('M3_基线+GC轴+对手任一','M1_基线+GC轴','对手特征|GC轴 增量'),
    ('M3_基线+GC轴+对手任一','M2_基线+对手任一','GC轴|对手特征 增量'),
    ('M3b_基线+GC轴+MYD88_CDKN2A组合','M1_基线+GC轴','MYD88+CDKN2A组合|GC轴 增量'),
]:
    d, df_, p = lr_test(full, red)
    lrs.append({'比较': f'{full} vs {red}', '检验': note, 'LR统计量': round(d,2), 'df': df_, 'P': round(p,4)})
    print(f'[LR] {note}: chi2={d:.2f} df={df_} P={p:.4f}')
lrdf = pd.DataFrame(lrs)

# ---------- C. 联合模型 bootstrap (optimism校正AUC + GC轴OR稳定性) ----------
rng = np.random.default_rng(42)
Xj = models['M3_基线+GC轴+对手任一'].values
tj, pllj, bj = firth_table(Xj, y, models['M3_基线+GC轴+对手任一'].columns)
auc_app = auc_score(y, np.column_stack([np.ones(len(y)), Xj]) @ bj)
B = 1000; opt, or_gc = [], []
for b in range(B):
    bi = rng.integers(0, len(y), len(y))
    if y[bi].sum() in (0, len(y)): continue
    try:
        bb, seb, _ = firth_fit(Xj[bi], y[bi])
        lpb = np.column_stack([np.ones(len(bi)), Xj[bi]]) @ bb
        lpo = np.column_stack([np.ones(len(y)), Xj]) @ bb
        opt.append(auc_score(y[bi], lpb) - auc_score(y, lpo))
        or_gc.append(np.exp(bb[list(models['M3_基线+GC轴+对手任一'].columns).index('GC_axis')+1]))
    except Exception: pass
opt = np.array(opt); or_gc = np.array(or_gc)
bs = pd.DataFrame([
    ['联合模型表观AUC', round(auc_app,3)], ['optimism', round(opt.mean(),4)],
    ['optimism校正AUC', round(auc_app-opt.mean(),3)], ['bootstrap成功', len(opt)],
    ['GC轴OR_中位', round(np.median(or_gc),2)],
    ['GC轴OR_95%区间', f"{np.percentile(or_gc,2.5):.2f}-{np.percentile(or_gc,97.5):.2f}"],
    ['P(OR>1)', round((or_gc>1).mean(),3)],
], columns=['指标','值'])
bs.to_csv(f'{OUT}/P1_联合模型bootstrap.csv', index=False, encoding='utf-8-sig')
print('\n=== 联合模型bootstrap ==='); print(bs.to_string(index=False))

# ---------- 汇总输出 ----------
pd.DataFrame(mrows).to_csv(f'{OUT}/P1_模型比较.csv', index=False, encoding='utf-8-sig')
lrdf.to_csv(f'{OUT}/P1_LR检验.csv', index=False, encoding='utf-8-sig')
with pd.ExcelWriter(f'{OUT}/Tables_P1_联合模型.xlsx', engine='openpyxl') as w:
    uni.to_excel(w, sheet_name='单因素复现', index=False)
    pd.DataFrame(mrows).to_excel(w, sheet_name='模型比较', index=False)
    lrdf.to_excel(w, sheet_name='LR检验', index=False)
    bs.to_excel(w, sheet_name='联合模型bootstrap', index=False)
    for mn, t in tabs.items():
        t.round(4).to_excel(w, sheet_name=mn[:31], index=False)
print('\nP1 DONE ->', OUT)
