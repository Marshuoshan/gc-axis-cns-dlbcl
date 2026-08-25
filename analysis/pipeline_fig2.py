# -*- coding: utf-8 -*-
"""
Figure 2 分析管线：CRG表达层中枢嗜性分析（PCNSL vs 系统性DLBCL）
输入：/tmp/fig2/ 下的4个GEO series matrix + probe2gene.json + CRG基因集
输出：/tmp/fig2/results/ 下全部结果表
日期：2026-07-18
"""
import pandas as pd, numpy as np, gzip, json, os
from scipy import stats as sst
from scipy.stats import mannwhitneyu, fisher_exact, false_discovery_control

D = '/tmp/fig2'; R = f'{D}/results'
os.makedirs(R, exist_ok=True)

# ---------- 工具 ----------
def parse_series_matrix(path):
    with gzip.open(path, 'rt', errors='ignore') as f:
        lines = f.readlines()
    meta = {}; ch = {}; table_start = None
    for i, l in enumerate(lines):
        if l.startswith('!series_matrix_table_begin'):
            table_start = i+1; break
        if l.startswith('!Sample_'):
            key, *vals = l.rstrip('\n').split('\t')
            vals = [v.strip('"') for v in vals]
            if key == '!Sample_characteristics_ch1':
                n = ch.get(key, 0); ch[key] = n+1; meta[f'char_{n}'] = vals
            else:
                meta[key] = vals
    header = [h.strip('"') for h in lines[table_start].rstrip('\n').split('\t')]
    expr = pd.read_csv(path, sep='\t', skiprows=table_start+1, compression='gzip',
                       names=header, index_col=0, low_memory=False)
    expr = expr[expr.index != '!series_matrix_table_end']
    return pd.DataFrame(meta), expr

def collapse_probes(expr, probe2gene):
    df = expr.copy()
    df['gene'] = df.index.map(probe2gene)
    df = df[df['gene'].notna() & (df['gene'] != '')]
    iqr = df.drop(columns='gene').apply(lambda r: r.quantile(0.75)-r.quantile(0.25), axis=1)
    idx = iqr.groupby(df['gene']).idxmax()
    out = df.loc[idx].drop(columns='gene'); out.index = df.loc[idx, 'gene']
    return out

def to_num_log(mat, thresh=100):
    m = mat.apply(pd.to_numeric, errors='coerce')
    if m.max().max() > thresh:
        m = np.log2(m + 1)
    return m

def lm_de(mat, case_cols, ctrl_cols, batch_of):
    """线性模型 expression ~ 组别 + 批次，返回logFC/t/p/padj"""
    cols = case_cols + ctrl_cols
    batches = sorted(set(batch_of[c] for c in cols))
    X = [np.ones(len(cols)), [1]*len(case_cols)+[0]*len(ctrl_cols)]
    for b in batches[1:]:
        X.append([1 if batch_of[c] == b else 0 for c in cols])
    X = np.column_stack(X)
    Y = mat[cols].values
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    H = X @ XtX_inv @ X.T
    resid = Y - Y @ H.T
    sigma2 = (resid**2).sum(axis=1) / (n-k)
    beta = Y @ X @ XtX_inv
    se = np.sqrt(np.outer(sigma2, np.diag(XtX_inv)))
    t = beta[:, 1] / se[:, 1]
    p = 2*(1 - sst.t.cdf(np.abs(t), df=n-k))
    return pd.DataFrame({'logFC': beta[:, 1], 't': t, 'p': p,
                         'padj': false_discovery_control(p)}, index=mat.index).sort_values('p')

def gsea_preranked(rank_vec, gene_set, n_perm=1000, seed=42):
    rng = np.random.default_rng(seed)
    ranked = rank_vec.sort_values(ascending=False)
    genes = ranked.index.values; vals = ranked.values
    hits = np.isin(genes, list(gene_set))
    def es(h):
        Nh = h.sum(); N = len(h)
        if Nh == 0: return 0.0
        w = np.abs(vals); cum = np.cumsum(w*h/((w*h).sum()+1e-12) - (~h)/(N-Nh))
        return cum[np.argmax(np.abs(cum))]
    obs = es(hits)
    perm = np.array([es(rng.permutation(hits)) for _ in range(n_perm)])
    p = (perm >= obs).mean() if obs >= 0 else (perm <= obs).mean()
    return obs, max(p, 1/n_perm)

# ---------- 1. 数据加载 ----------
probe2gene = json.load(open(f'{D}/probe2gene.json'))
crg = pd.read_csv('/mnt/agents/work/reddy_crg/CRG_geneset_v1.csv')['gene'].tolist()

si34, ex34 = parse_series_matrix(f'{D}/GSE34771_matrix.gz')
si10, ex10 = parse_series_matrix(f'{D}/GSE10524_matrix.gz')
si10846, ex10846 = parse_series_matrix(f'{D}/GSE10846_matrix.gz')
si31312, ex31312 = parse_series_matrix(f'{D}/GSE31312_matrix.gz')

g34 = collapse_probes(to_num_log(ex34), probe2gene)
g10 = collapse_probes(to_num_log(ex10), probe2gene)
g10846 = collapse_probes(to_num_log(ex10846), probe2gene)
g31312 = collapse_probes(to_num_log(ex31312), probe2gene)

gsm10 = si10['!Sample_geo_accession']; src10 = si10['!Sample_source_name_ch1']
cns10 = gsm10[src10 == 'Central nervous system DLBCL'].tolist()
tes10 = gsm10[src10 == 'Testicular DLBCL'].tolist()
nod10 = gsm10[src10 == 'Nodal DLBCL'].tolist()
pcnsl_cols = list(g34.columns) + cns10
test_cols = tes10
nodal_cols = nod10 + list(g10846.columns) + list(g31312.columns)
batch_of = {**{c: 'GSE34771' for c in g34.columns}, **{c: 'GSE10524' for c in g10.columns},
            **{c: 'GSE10846' for c in g10846.columns}, **{c: 'GSE31312' for c in g31312.columns}}

common = g34.index.intersection(g10.index).intersection(g10846.index).intersection(g31312.index)
merged = pd.concat([g34.loc[common], g10.loc[common], g10846.loc[common], g31312.loc[common]], axis=1)
merged.to_csv(f'{R}/表达矩阵_基因级_4队列合并.csv')
print('合并矩阵:', merged.shape, '| PCNSL:', len(pcnsl_cols), '| Nodal:', len(nodal_cols))

# ---------- 2. 差异分析 ----------
de = lm_de(merged, pcnsl_cols, nodal_cols, batch_of)
de.to_csv(f'{R}/DE_全基因组_PCNSL_vs_Nodal.csv')
sig = de[(de['padj'] < 0.05) & (de['logFC'].abs() > 1)]
print('显著( padj<0.05 & |logFC|>1 ):', (sig['logFC'] > 0).sum(), '上调 /', (sig['logFC'] < 0).sum(), '下调')

de_crg = de.loc[[g for g in crg if g in de.index]]
de_crg.to_csv(f'{R}/DE_CRG824_PCNSL_vs_Nodal.csv')
crg_sig = de_crg[de_crg['padj'] < 0.05]
cts_up = crg_sig[crg_sig['logFC'] > 0].index.tolist()
cts_down = crg_sig[crg_sig['logFC'] < 0].index.tolist()
json.dump({'cts_up': cts_up, 'cts_down': cts_down}, open(f'{R}/CTS基因构成.json', 'w'))
print('CTS:', len(cts_up), '上调 +', len(cts_down), '下调')

# ---------- 3. 富集检验 ----------
es_crg, p_crg = gsea_preranked(de['t'], set(crg))
gc_axis = {'GNA13','S1PR2','RHOA','P2RY8','GNAI2','S1PR1','ARHGEF1','DOCK2','RAC2','CXCR4','CXCR5','RHOH','PREX1','PREX2','VAV2','VAV3'}
es_gc, p_gc = gsea_preranked(de['t'], gc_axis)
sig_set = set(sig.index)
a = len(sig_set & set(crg)); b_ = len(set(crg))-a; c_ = len(sig_set)-a; d_ = len(de)-a-b_-c_
orr, p_f = fisher_exact([[a, b_], [c_, d_]])
enrich = pd.DataFrame([['GSEA_CRG824', es_crg, p_crg], ['GSEA_GC囚禁迁移轴16', es_gc, p_gc],
                       ['Fisher_CRG在显著基因中', orr, p_f]],
                      columns=['检验', '统计量', 'p'])
enrich.to_csv(f'{R}/富集检验.csv', index=False, encoding='utf-8-sig')
print(enrich.to_string(index=False))

# ---------- 4. CTS评分与验证 ----------
z_all = merged.sub(merged.mean(axis=1), axis=0).div(merged.std(axis=1), axis=0)
cts = z_all.loc[cts_up].mean(axis=0) - z_all.loc[cts_down].mean(axis=0)
cts.to_csv(f'{R}/CTS评分_全样本.csv')

grp = pd.Series({**{c: 'PCNSL' for c in pcnsl_cols}, **{c: 'Testicular' for c in test_cols},
                 **{c: 'Nodal' for c in nodal_cols}})
val_rows = []
for g1, g2 in [('PCNSL', 'Nodal'), ('PCNSL', 'Testicular'), ('Testicular', 'Nodal')]:
    s1, s2 = cts[grp == g1], cts[grp == g2]
    val_rows.append(['CTS_组间', f'{g1} vs {g2}', s1.mean().round(3), s2.mean().round(3), mannwhitneyu(s1, s2).pvalue])

# GSE10846临床
def ext(si, col, prefix):
    return si[col].str.replace(f'Clinical info: {prefix}: ', '', regex=False).str.replace(f'{prefix}: ', '', regex=False)
clin10 = pd.DataFrame({
    'COO': ext(si10846, 'char_6', 'Final microarray diagnosis').str.replace(' DLBCL', '', regex=False).values,
    'status': ext(si10846, 'char_7', 'Follow up status').values,
    'fu_years': pd.to_numeric(ext(si10846, 'char_8', 'Follow up years'), errors='coerce').values,
    'chemo': ext(si10846, 'char_9', 'Chemotherapy').values,
    'extranodal': pd.to_numeric(ext(si10846, 'char_13', 'Number of extranodal sites'), errors='coerce').values,
}, index=si10846['!Sample_geo_accession'].values)
clin10.to_csv(f'{R}/GSE10846_临床注释.csv')
for coo_g in ['ABC', 'GCB', 'Unclassified']:
    sub = clin10.index[clin10['COO'] == coo_g]
    val_rows.append(['CTS_COO', coo_g, cts[sub].mean().round(3), len(sub), np.nan])
abc_s = cts[clin10.index[clin10['COO'] == 'ABC']]; gcb_s = cts[clin10.index[clin10['COO'] == 'GCB']]
val_rows.append(['CTS_COO', 'ABC vs GCB', abc_s.mean().round(3), gcb_s.mean().round(3), mannwhitneyu(abc_s, gcb_s).pvalue])
# 结外部位数
ex_hi = cts[clin10.index[clin10['extranodal'] >= 2]]; ex_lo = cts[clin10.index[clin10['extranodal'] < 2]]
val_rows.append(['CTS_结外≥2', 'hi vs lo', ex_hi.mean().round(3), ex_lo.mean().round(3), mannwhitneyu(ex_hi, ex_lo).pvalue])

pd.DataFrame(val_rows, columns=['分析', '分组', '均值1', '均值2', 'p']).to_csv(f'{R}/CTS验证_组间与临床.csv', index=False, encoding='utf-8-sig')
print(pd.DataFrame(val_rows, columns=['分析','分组','均值1','均值2','p']).to_string(index=False))

# ---------- 5. 生存分析（GSE10846 R-CHOP亚组 + GSE31312） ----------
surv_rows = []
os.makedirs(f'{R}', exist_ok=True)
# GSE10846 R-CHOP
sub = clin10[clin10['chemo'] == 'R-CHOP'].dropna(subset=['fu_years', 'status'])
c_sub = cts[sub.index]
med = c_sub.median()
surv_rows.append(['GSE10846_RCHOP', len(sub), med])
# GSE31312临床解析
ch_cols = [c for c in si31312.columns if c.startswith('char_')]
si31_chars = {}
for c in ch_cols:
    key = si31312[c].str.split(': ').str[0].iloc[0]
    si31_chars[key] = si31312[c].str.split(': ').str[-1].values
pd.DataFrame(si31_chars, index=si31312['!Sample_geo_accession'].values).to_csv(f'{R}/GSE31312_临床注释原始.csv')
print('GSE10846 R-CHOP亚组 n=', len(sub), ' CTS中位数=', round(med, 3))
print('GSE31312 characteristics键:', list(si31_chars.keys())[:15])
print('PIPELINE DONE')
