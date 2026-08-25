# -*- coding: utf-8 -*-
"""
Figure 1 敏感性复核 (B级):
  S1 CNA阈值扫描 {0.3,0.4,0.5,0.6,0.7} × GC轴 × 中枢复发 (全队列/ABC/GCB: Fisher + Firth)
  S2 三套COO (RNAseq/Hans/Nanostring) 一致性 (阈值0.5)
  S3 Bootstrap内部验证 (1000次): OR分布 + optimism校正AUC
主模型: ABC(RNAseq)亚组, Firth(GC_axis + IPI + B症状), 阈值±0.5
  复现锚点: 全队列 43.9%vs25.4% OR2.29; ABC 57.9%vs16.9% OR6.74; Firth OR4.60 p=0.0119
日期: 2026-07-20
"""
import pandas as pd, numpy as np
from scipy.stats import fisher_exact
from scipy import stats as sst

D = '/tmp/sens'
OUT = f'{D}/results'
import os; os.makedirs(OUT, exist_ok=True)

# ---------- Firth (与Figure1脚本一致) ----------
def firth_logit(X, y, names, max_iter=200, tol=1e-9):
    X = np.asarray(X, float); y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1/(1+np.exp(-(X @ beta))); W = p*(1-p)
        I = (X*W[:,None]).T @ X; I_inv = np.linalg.pinv(I)
        Wh = np.sqrt(W); H = (Wh[:,None]*X) @ I_inv @ (Wh[:,None]*X).T
        U = X.T @ (y - p + np.diag(H)*(0.5-p))
        step = I_inv @ U; beta += step
        if np.max(np.abs(step)) < tol: break
    p = 1/(1+np.exp(-(X @ beta))); W = p*(1-p)
    I = (X*W[:,None]).T @ X; se = np.sqrt(np.diag(np.linalg.pinv(I)))
    z = beta/se
    return pd.DataFrame({'var':['(Intercept)']+list(names), 'beta':beta, 'OR':np.exp(beta),
                         'CI_lo':np.exp(beta-1.96*se), 'CI_hi':np.exp(beta+1.96*se),
                         'p':2*(1-sst.norm.cdf(np.abs(z)))}), beta

def auc_score(y, s):
    y = np.asarray(y); s = np.asarray(s)
    r = sst.rankdata(s)
    n1 = y.sum(); n0 = len(y)-n1
    return (r[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)

# ---------- 数据 ----------
m210 = pd.read_csv(f'{D}/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
t1 = pd.read_excel('/mnt/agents/output/Reddy_CRG公共数据与复现包/01_原始公共数据/Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1 = t1.rename(columns={t1.columns[0]: 'PATIENT_ID'})
t1['PATIENT_ID'] = 'DLBCL_DUKE_' + t1['PATIENT_ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
t1 = t1.set_index('PATIENT_ID')
t1 = t1[~t1.index.str.contains('Table S1|nan', na=False)]
cna = pd.read_csv(f'{D}/data_log2_cna.txt', sep='\t')
cna_t = cna.set_index('Hugo_Symbol').drop(columns=['Entrez_Gene_Id']).T

GC = ['GNA13', 'S1PR2', 'RHOA']
ids = m210.index.tolist()
group = m210['group']
y_all = (group == 'relapse').astype(int)

# 协变量 (Table S1): IPI(0-5), B症状
ipi = pd.to_numeric(t1['IPI'], errors='coerce').reindex(ids)
bsym_raw = t1['B symptoms at diagnosis'].astype(str).str.strip().str.lower().reindex(ids)
bsym = bsym_raw.map({'yes': 1, 'no': 0, '1': 1, '0': 0, 'y': 1, 'n': 0})
print('协变量缺失: IPI', ipi.isna().sum(), '| B症状', bsym.isna().sum())
# 主模型规范(匹配原始锚点OR4.60): IPI中位填补 + B症状缺失→0
ipi_imp = ipi.fillna(ipi.median()); bsym_imp = bsym.fillna(0)

mut_bin = {g: m210[f'{g}_mut'].astype(bool) for g in GC}

def gc_axis_status(thr):
    """阈值thr下的GC轴任一变异 (mut | CNAdel | CNAamp)"""
    st = pd.Series(False, index=ids)
    for g in GC:
        v = cna_t[g].reindex(ids)
        st = st | mut_bin[g] | (v <= -thr) | (v >= thr)
    return st

def analyze(mask, label, thr, gc_st, do_firth=True):
    """在给定患者mask上跑 Fisher + Firth"""
    sub = mask & gc_st.notna()
    g_ = gc_st[sub]; y_ = y_all[sub]
    a = int((g_ & (y_ == 1)).sum()); b = int((~g_ & (y_ == 1)).sum())
    c = int((g_ & (y_ == 0)).sum()); d = int((~g_ & (y_ == 0)).sum())
    orr, p = fisher_exact([[a, b], [c, d]])
    row = {'分析': label, '阈值': thr, 'n': int(sub.sum()), '事件': a+b,
           '复发组GC轴%': round(a/(a+b)*100, 1) if a+b else np.nan,
           '对照组GC轴%': round(c/(c+d)*100, 1) if c+d else np.nan,
           'OR': round(orr, 2), 'p': p}
    if do_firth:
        cc = sub  # 填补后无缺失
        X = pd.DataFrame({'GC_axis': gc_st[cc].astype(int), 'IPI_score': ipi_imp[cc], 'B_sym': bsym_imp[cc]})
        try:
            fr, beta = firth_logit(X.values, y_all[cc].values, X.columns)
            gr = fr[fr['var'] == 'GC_axis'].iloc[0]
            row.update({'Firth_n': int(cc.sum()), 'Firth_OR': round(gr['OR'], 2),
                        'Firth_CI': f"{gr['CI_lo']:.2f}-{gr['CI_hi']:.2f}", 'Firth_p': gr['p'],
                        'beta': beta})
        except Exception as e:
            row.update({'Firth_n': int(cc.sum()), 'Firth_OR': np.nan, 'Firth_CI': 'FAIL', 'Firth_p': np.nan})
    return row

coo_cols = {'RNAseq': 'ABC GCB (RNAseq)', 'Hans': 'Hans GCB NonGCB', 'Nanostring': 'Nanostring ABC GCB'}
abc_of = {'RNAseq': m210[coo_cols['RNAseq']] == 'ABC',
          'Hans': m210[coo_cols['Hans']].str.upper().str.contains('NON'),
          'Nanostring': m210[coo_cols['Nanostring']] == 'ABC'}
gcb_of = {'RNAseq': m210[coo_cols['RNAseq']] == 'GCB',
          'Hans': m210[coo_cols['Hans']].str.upper() == 'GCB',
          'Nanostring': m210[coo_cols['Nanostring']] == 'GCB'}

# ---------- S0 锚点复现 (阈值0.5) ----------
gc05 = gc_axis_status(0.5)
r0a = analyze(pd.Series(True, index=ids), '全队列', 0.5, gc05, do_firth=False)
r0b = analyze(abc_of['RNAseq'], 'ABC(RNAseq)', 0.5, gc05)
print(f"[锚点] 全队列: {r0a['复发组GC轴%']}% vs {r0a['对照组GC轴%']}% OR={r0a['OR']} (期望43.9/25.4/2.29)")
print(f"[锚点] ABC: {r0b['复发组GC轴%']}% vs {r0b['对照组GC轴%']}% OR={r0b['OR']} p={r0b['p']:.4f} (期望57.9/16.9/6.74/0.001)")
print(f"[锚点] ABC Firth: OR={r0b.get('Firth_OR')} p={r0b.get('Firth_p'):.4f} (期望4.60/0.0119)")
# 协变量处理变体(完例) 留档
cc_var = abc_of['RNAseq'] & ipi.notna() & bsym.notna()
Xv = pd.DataFrame({'GC_axis': gc05[cc_var].astype(int), 'IPI_score': ipi[cc_var], 'B_sym': bsym[cc_var]})
frv, _ = firth_logit(Xv.values, y_all[cc_var].values, Xv.columns)
gv = frv[frv['var'] == 'GC_axis'].iloc[0]
pd.DataFrame([
    ['主模型(IPI中位填补+Bsym缺→0)', int(abc_of['RNAseq'].sum()), r0b['Firth_OR'], r0b['Firth_CI'], r0b['Firth_p']],
    ['完例分析(剔除协变量缺失)', int(cc_var.sum()), round(gv['OR'], 2), f"{gv['CI_lo']:.2f}-{gv['CI_hi']:.2f}", gv['p']],
], columns=['协变量处理', 'n', 'GC轴OR', 'CI', 'p']).to_csv(f'{OUT}/敏感性0_锚点与协变量处理.csv', index=False, encoding='utf-8-sig')
print(f"[变体] 完例: OR={gv['OR']:.2f} p={gv['p']:.4f}")

# ---------- S1 CNA阈值扫描 ----------
rows1 = []
for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
    gst = gc_axis_status(thr)
    rows1.append(analyze(pd.Series(True, index=ids), '全队列', thr, gst, do_firth=False))
    rows1.append(analyze(abc_of['RNAseq'], 'ABC(RNAseq)', thr, gst))
    rows1.append(analyze(gcb_of['RNAseq'], 'GCB(RNAseq)', thr, gst, do_firth=False))
s1 = pd.DataFrame(rows1).drop(columns=['beta'], errors='ignore')
s1.to_csv(f'{OUT}/敏感性1_CNA阈值扫描.csv', index=False, encoding='utf-8-sig')
print('\n[S1 阈值扫描]'); print(s1.to_string(index=False))

# ---------- S2 三套COO (阈值0.5) ----------
rows2 = []
for coo in ['RNAseq', 'Hans', 'Nanostring']:
    rows2.append(analyze(abc_of[coo], f'ABC({coo})', 0.5, gc05))
    rows2.append(analyze(gcb_of[coo], f'GCB({coo})', 0.5, gc05, do_firth=False))
s2 = pd.DataFrame(rows2).drop(columns=['beta'], errors='ignore')
s2.to_csv(f'{OUT}/敏感性2_三套COO.csv', index=False, encoding='utf-8-sig')
print('\n[S2 三套COO]'); print(s2.to_string(index=False))

# ---------- S3 Bootstrap (主模型: ABC RNAseq, thr 0.5, Firth GC+IPI+Bsym) ----------
rng = np.random.default_rng(42)
mask = abc_of['RNAseq']
sub_ids = np.array(ids)[mask.values]
y = y_all[mask].values
Xfull = pd.DataFrame({'GC_axis': gc05[mask].astype(int).values,
                      'IPI_score': ipi_imp[mask].values, 'B_sym': bsym_imp[mask].values})
fr0, beta0 = firth_logit(Xfull.values, y, Xfull.columns)
lp_full = np.column_stack([np.ones(len(y)), Xfull.values]) @ beta0
auc_app = auc_score(y, lp_full)
g0 = fr0[fr0['var'] == 'GC_axis'].iloc[0]
print(f"\n[S3] 主模型 n={len(y)} 事件={int(y.sum())} | 表观AUC={auc_app:.3f} | GC轴 OR={g0['OR']:.2f} p={g0['p']:.4f}")

B = 1000
boot_or, boot_p, opt, fails = [], [], [], 0
for b in range(B):
    bi = rng.integers(0, len(y), len(y))
    if y[bi].sum() in (0, len(y)):  # 单类跳过
        fails += 1; continue
    try:
        frb, betab = firth_logit(Xfull.values[bi], y[bi], Xfull.columns)
        gb = frb[frb['var'] == 'GC_axis'].iloc[0]
        boot_or.append(gb['OR']); boot_p.append(gb['p'])
        lpb = np.column_stack([np.ones(len(bi)), Xfull.values[bi]]) @ betab
        lp_orig = np.column_stack([np.ones(len(y)), Xfull.values]) @ betab
        opt.append(auc_score(y[bi], lpb) - auc_score(y, lp_orig))
    except Exception:
        fails += 1
boot_or = np.array(boot_or); boot_p = np.array(boot_p); opt = np.array(opt)
auc_corr = auc_app - opt.mean()
summ = pd.DataFrame([
    ['主模型表观AUC', auc_app], ['optimism(均值)', opt.mean()], ['optimism校正AUC', auc_corr],
    ['bootstrap成功次数', len(boot_or)], ['失败/跳过', fails],
    ['GC轴OR_bootstrap中位', np.median(boot_or)],
    ['GC轴OR_bootstrap_2.5%', np.percentile(boot_or, 2.5)],
    ['GC轴OR_bootstrap_97.5%', np.percentile(boot_or, 97.5)],
    ['P(OR>1)', (boot_or > 1).mean()], ['bootstrap中p<0.05比例', (boot_p < 0.05).mean()],
], columns=['指标', '值'])
summ.to_csv(f'{OUT}/敏感性3_bootstrap汇总.csv', index=False, encoding='utf-8-sig')
pd.DataFrame({'OR': boot_or, 'p': boot_p}).to_csv(f'{OUT}/敏感性3_bootstrap_OR分布.csv', index=False)
print(summ.to_string(index=False))
print('\nSENSITIVITY DONE')
