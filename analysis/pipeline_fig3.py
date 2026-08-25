# -*- coding: utf-8 -*-
"""
Figure 3 分析管线 S1-S3：CRG × BTKi(伊布替尼)敏感性
输入:
  /tmp/fig3/GSE138126_matrix.gz          Agilent GPL13497 4x44K, 耐药vs亲本, 3系×3重复 (PMID 32926124)
  /tmp/fig3/GPL13497_annot.txt           平台注释(ID->GENE_SYMBOL 第7列)
  /tmp/fig3/GSE223150_FPKM-TMD8.txt.gz   RNA-seq FPKM, TMD8 亲本3 + 耐药克隆10 (PMID 37738652)
  /tmp/fig3/GSE223150_FPKM-LY10.txt.gz   RNA-seq FPKM, OCI-LY10 亲本3 + 耐药克隆10
  /tmp/fig3/kegg_bcr.txt                 KEGG hsa04662 BCR signaling
  /mnt/agents/work/reddy_crg/CRG_geneset_v1.csv
  /mnt/agents/output/Figure2_表达层中枢嗜性/分析中间结果/CTS基因构成.json
输出: /tmp/fig3/results/
日期: 2026-07-20
"""
import pandas as pd, numpy as np, gzip, json, os, re
from scipy import stats as sst
from scipy.stats import mannwhitneyu, fisher_exact, false_discovery_control, spearmanr

D = '/tmp/fig3'; R = f'{D}/results'
os.makedirs(R, exist_ok=True)

# ---------- 工具(与Figure2管线一致) ----------
def collapse_probes(expr, probe2gene):
    df = expr.copy()
    df['gene'] = df.index.map(probe2gene)
    df = df[df['gene'].notna() & (df['gene'] != '')]
    iqr = df.drop(columns='gene').apply(lambda r: r.quantile(0.75) - r.quantile(0.25), axis=1)
    idx = iqr.groupby(df['gene']).idxmax()
    out = df.loc[idx].drop(columns='gene'); out.index = df.loc[idx, 'gene']
    return out

def lm_de(mat, case_cols, ctrl_cols, batch_of):
    """线性模型 expression ~ 组别 + 批次(细胞系), 返回 logFC/t/p/padj"""
    cols = case_cols + ctrl_cols
    batches = sorted(set(batch_of[c] for c in cols))
    X = [np.ones(len(cols)), [1]*len(case_cols) + [0]*len(ctrl_cols)]
    for b in batches[1:]:
        X.append([1 if batch_of[c] == b else 0 for c in cols])
    X = np.column_stack(X)
    Y = mat[cols].values
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    H = X @ XtX_inv @ X.T
    resid = Y - Y @ H.T
    sigma2 = (resid**2).sum(axis=1) / (n - k)
    beta = Y @ X @ XtX_inv
    se = np.sqrt(np.outer(sigma2, np.diag(XtX_inv)))
    t = beta[:, 1] / se[:, 1]
    p = 2 * (1 - sst.t.cdf(np.abs(t), df=n - k))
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
        w = np.abs(vals)
        cum = np.cumsum(w * h / ((w * h).sum() + 1e-12) - (~h) / (N - Nh))
        return cum[np.argmax(np.abs(cum))]
    obs = es(hits)
    perm = np.array([es(rng.permutation(hits)) for _ in range(n_perm)])
    p = (perm >= obs).mean() if obs >= 0 else (perm <= obs).mean()
    return obs, max(p, 1 / n_perm)

# ---------- 基因集 ----------
crg = pd.read_csv('/mnt/agents/work/reddy_crg/CRG_geneset_v1.csv')['gene'].tolist()
cts = json.load(open('/mnt/agents/output/Figure2_表达层中枢嗜性/分析中间结果/CTS基因构成.json'))
cts_genes = cts['cts_up'] + cts['cts_down']
gc_axis = {'GNA13','S1PR2','RHOA','P2RY8','GNAI2','S1PR1','ARHGEF1','DOCK2','RAC2',
           'CXCR4','CXCR5','RHOH','PREX1','PREX2','VAV2','VAV3'}
# KEGG BCR signaling hsa04662
bcr_genes = set()
in_sec = False
for line in open(f'{D}/kegg_bcr.txt'):
    if line.startswith('GENE'):
        in_sec = True
    elif in_sec and line[0] != ' ':
        break
    if in_sec:
        m = re.search(r'\d+\s+([A-Z0-9]+);', line)
        if m: bcr_genes.add(m.group(1))
json.dump({'CRG': crg, 'CTS': cts_genes, 'GC轴': sorted(gc_axis), 'BCR_KEGG': sorted(bcr_genes)},
          open(f'{R}/S0_基因集.json', 'w'))
print(f'基因集: CRG={len(crg)} CTS={len(cts_genes)} GC轴={len(gc_axis)} BCR_KEGG={len(bcr_genes)}')

# ---------- S1: GSE138126 (Agilent 44K, 已log2) ----------
# 平台注释
p2g = {}
with open(f'{D}/GPL13497_annot.txt', errors='ignore') as f:
    in_tab = False
    for line in f:
        if line.startswith('!platform_table_begin'):
            in_tab = True; header = next(f).rstrip('\n').split('\t'); continue
        if line.startswith('!platform_table_end'):
            break
        if in_tab:
            v = line.rstrip('\n').split('\t')
            if len(v) >= 7 and v[2] in ('FALSE', '0') and v[6]:
                p2g[v[0]] = v[6]
print('GPL13497 探针->基因:', len(p2g))

ex = pd.read_csv(f'{D}/GSE138126_table.tsv', sep='\t', index_col=0)
ex.index = ex.index.str.strip('"'); ex.columns = ex.columns.str.strip('"')
g138 = collapse_probes(ex, p2g)
g138.to_csv(f'{R}/S1_GSE138126_基因级矩阵.csv')
print('GSE138126 基因级矩阵:', g138.shape)

order = ex.columns.tolist()
line_of = {}; status_of = {}
for i, gsm in enumerate(order):
    j = i % 9
    ln = ['OCI-LY1','OCI-LY10','HBL-1'][(j // 3) % 3]
    st = 'Parental' if i < 9 else 'Resistant'
    line_of[gsm] = ln; status_of[gsm] = st
res_cols = [g for g in order if status_of[g] == 'Resistant']
par_cols = [g for g in order if status_of[g] == 'Parental']
abc_res = [g for g in res_cols if line_of[g] in ('OCI-LY10', 'HBL-1')]
abc_par = [g for g in par_cols if line_of[g] in ('OCI-LY10', 'HBL-1')]

de138_all = lm_de(g138, res_cols, par_cols, line_of)
de138_all.to_csv(f'{R}/S1_DE_GSE138126_耐药vs亲本_全系.csv')
de138_abc = lm_de(g138, abc_res, abc_par, line_of)
de138_abc.to_csv(f'{R}/S1_DE_GSE138126_耐药vs亲本_ABC系.csv')
print('GSE138126 全系 DE(padj<0.05): 上', ((de138_all['padj'] < 0.05) & (de138_all['logFC'] > 0)).sum(),
      '下', ((de138_all['padj'] < 0.05) & (de138_all['logFC'] < 0)).sum(),
      '| ABC系: 上', ((de138_abc['padj'] < 0.05) & (de138_abc['logFC'] > 0)).sum(),
      '下', ((de138_abc['padj'] < 0.05) & (de138_abc['logFC'] < 0)).sum())

# ---------- S2: GSE223150 (FPKM -> log2) ----------
def load_fpkm(path, line_name):
    m = pd.read_csv(path, sep='\t', index_col=0, encoding='latin-1')  # 表头含0xCA字节
    m = m.groupby(m.index).mean()          # 去重基因
    keep = m.mean(axis=1) >= 1             # 表达过滤: 均值FPKM>=1
    m = np.log2(m[keep] + 1)
    batch = {c: line_name for c in m.columns}
    status = {c: ('Parental' if 'parental' in c.lower() else 'Resistant') for c in m.columns}
    return m, batch, status

m_tmd8, b_t, s_t = load_fpkm(f'{D}/GSE223150_FPKM-TMD8.txt.gz', 'TMD8')
m_ly10, b_l, s_l = load_fpkm(f'{D}/GSE223150_FPKM-LY10.txt.gz', 'OCI-LY10')
common223 = m_tmd8.index.intersection(m_ly10.index)
g223 = pd.concat([m_tmd8.loc[common223], m_ly10.loc[common223]], axis=1)
g223.columns = [f'TMD8|{c}' for c in m_tmd8.columns] + [f'LY10|{c}' for c in m_ly10.columns]
batch223 = {**{f'TMD8|{c}': 'TMD8' for c in m_tmd8.columns}, **{f'LY10|{c}': 'OCI-LY10' for c in m_ly10.columns}}
status223 = {**{f'TMD8|{c}': s_t[c] for c in m_tmd8.columns}, **{f'LY10|{c}': s_l[c] for c in m_ly10.columns}}
g223.to_csv(f'{R}/S2_GSE223150_基因级矩阵_log2FPKM.csv')
res223 = [c for c in g223.columns if status223[c] == 'Resistant']
par223 = [c for c in g223.columns if status223[c] == 'Parental']
de223_all = lm_de(g223, res223, par223, batch223)
de223_all.to_csv(f'{R}/S2_DE_GSE223150_耐药vs亲本_合并.csv')
# 分系
res_t = [c for c in res223 if batch223[c] == 'TMD8']; par_t = [c for c in par223 if batch223[c] == 'TMD8']
res_l = [c for c in res223 if batch223[c] == 'OCI-LY10']; par_l = [c for c in par223 if batch223[c] == 'OCI-LY10']
de223_t = lm_de(g223, res_t, par_t, {c: 'x' for c in res_t + par_t})
de223_l = lm_de(g223, res_l, par_l, {c: 'x' for c in res_l + par_l})
de223_t.to_csv(f'{R}/S2_DE_GSE223150_TMD8.csv'); de223_l.to_csv(f'{R}/S2_DE_GSE223150_LY10.csv')
print('GSE223150 合并 DE(padj<0.05): 上', ((de223_all['padj'] < 0.05) & (de223_all['logFC'] > 0)).sum(),
      '下', ((de223_all['padj'] < 0.05) & (de223_all['logFC'] < 0)).sum())
print('GSE223150 EGR1 (验证, 应上调):', de223_all.loc['EGR1'].round(4).to_dict() if 'EGR1' in de223_all.index else '缺失')

# ---------- S3: CRG聚焦 + 跨队列一致性 ----------
rows = []
universe = sorted(set(de138_all.index) & set(de223_all.index))
print('两数据集共同基因宇宙:', len(universe))
t1 = de138_all.loc[universe, 't']; t2 = de223_all.loc[universe, 't']
rho_all, pr_all = spearmanr(t1, t2)
crg_u = [g for g in crg if g in universe]
rho_crg, pr_crg = spearmanr(t1[crg_u], t2[crg_u])
rows.append(['t值Spearman_全基因组', rho_all, pr_all])
rows.append([f't值Spearman_CRG({len(crg_u)})', rho_crg, pr_crg])

# 各数据集富集
for name, de in [('GSE138126_全系', de138_all), ('GSE138126_ABC系', de138_abc), ('GSE223150_合并', de223_all)]:
    for gs_name, gs in [('CRG', set(crg)), ('CTS24', set(cts_genes)), ('GC轴16', gc_axis), ('BCR_KEGG', bcr_genes)]:
        es_, p_ = gsea_preranked(de['t'], gs & set(de.index))
        rows.append([f'GSEA_{name}_{gs_name}', es_, p_])

# 方向一致基因 (两数据集 p<0.05 且同号)
up_both = sorted([g for g in universe if de138_all.loc[g, 'p'] < 0.05 and de223_all.loc[g, 'p'] < 0.05
                  and de138_all.loc[g, 'logFC'] > 0 and de223_all.loc[g, 'logFC'] > 0])
dn_both = sorted([g for g in universe if de138_all.loc[g, 'p'] < 0.05 and de223_all.loc[g, 'p'] < 0.05
                  and de138_all.loc[g, 'logFC'] < 0 and de223_all.loc[g, 'logFC'] < 0])
sig_both = set(up_both) | set(dn_both)
a = len(sig_both & set(crg_u)); b_ = len(set(crg_u) - sig_both); c_ = len(sig_both - set(crg_u)); d_ = len(universe) - a - b_ - c_
orr, p_f = fisher_exact([[a, b_], [c_, d_]])
rows.append([f'Fisher_CRG在方向一致基因中({a}/{len(sig_both)})', orr, p_f])

# BTKiR-CRG 签名 = CRG ∩ 方向一致
sig_up = sorted(set(up_both) & set(crg_u)); sig_dn = sorted(set(dn_both) & set(crg_u))
json.dump({'btkir_crg_up': sig_up, 'btkir_crg_down': sig_dn,
           'def': 'CRG基因 且 在GSE138126(全系)与GSE223150(合并)中p<0.05且logFC同号'},
          open(f'{R}/S3_BTKiR_CRG签名.json', 'w'))
print(f'BTKiR-CRG签名: 上调{len(sig_up)} + 下调{len(sig_dn)} = {len(sig_up)+len(sig_dn)}')

# 一致基因明细表
det = pd.DataFrame({'gene': up_both + dn_both,
                    '方向': ['耐药上调'] * len(up_both) + ['耐药下调'] * len(dn_both)})
det['CRG'] = det['gene'].isin(crg_u)
det['CTS'] = det['gene'].isin(cts_genes)
det['logFC_GSE138126'] = det['gene'].map(de138_all['logFC']).round(3)
det['padj_GSE138126'] = det['gene'].map(de138_all['padj']).map('{:.2e}'.format)
det['logFC_GSE223150'] = det['gene'].map(de223_all['logFC']).round(3)
det['padj_GSE223150'] = det['gene'].map(de223_all['padj']).map('{:.2e}'.format)
det.to_csv(f'{R}/S3_方向一致基因明细.csv', index=False, encoding='utf-8-sig')

# 关键基因表
key_genes = ['EGR1', 'GNA13', 'S1PR2', 'RHOA', 'CDCA7', 'BTK', 'CD79A', 'CD79B', 'CARD11',
             'SYK', 'BLNK', 'PLCG2', 'NFKB1', 'NFKB2', 'MYC'] + cts_genes
kr = []
for g in key_genes:
    row = {'gene': g, 'CRG': g in crg, 'CTS': g in cts_genes}
    for nm, de in [('138126全系', de138_all), ('138126ABC', de138_abc), ('223150合并', de223_all)]:
        if g in de.index:
            row[f'logFC_{nm}'] = round(de.loc[g, 'logFC'], 3)
            row[f'p_{nm}'] = f"{de.loc[g, 'p']:.2e}"
            row[f'padj_{nm}'] = f"{de.loc[g, 'padj']:.2e}"
        else:
            row[f'logFC_{nm}'] = np.nan; row[f'p_{nm}'] = 'NA'; row[f'padj_{nm}'] = 'NA'
    kr.append(row)
pd.DataFrame(kr).to_csv(f'{R}/S3_关键基因表.csv', index=False, encoding='utf-8-sig')

pd.DataFrame(rows, columns=['检验', '统计量', 'p']).to_csv(f'{R}/S3_富集与一致性检验.csv', index=False, encoding='utf-8-sig')
print(pd.DataFrame(rows, columns=['检验', '统计量', 'p']).to_string(index=False))
print('PIPELINE S1-S3 DONE')
