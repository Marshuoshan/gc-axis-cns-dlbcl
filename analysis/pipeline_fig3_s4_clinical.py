# -*- coding: utf-8 -*-
"""
Figure 3 S4: 临床队列验证 (GSE10846, Lenz 2008, n=420 含COO/方案/随访)
GC轴16 / BCR_KEGG 表达评分 × COO × 总生存
输入:
  /mnt/agents/work/Figure2_raw/GSE10846_matrix.gz
  /mnt/agents/output/Figure2_表达层中枢嗜性/代码/probe2gene_GPL570.json
  /mnt/agents/output/Figure2_表达层中枢嗜性/分析中间结果/GSE10846_临床注释.csv
  /tmp/fig3/results/S0_基因集.json
输出: /tmp/fig3/results/S4_*
"""
import pandas as pd, numpy as np, gzip, json, os
from scipy import stats as sst
from scipy.stats import mannwhitneyu, spearmanr

R = '/tmp/fig3/results'
RAW = '/mnt/agents/work/Figure2_raw/GSE10846_matrix.gz'
P2G = '/mnt/agents/output/Figure2_表达层中枢嗜性/代码/probe2gene_GPL570.json'
CLIN = '/mnt/agents/output/Figure2_表达层中枢嗜性/分析中间结果/GSE10846_临床注释.csv'

def collapse_probes(expr, probe2gene):
    df = expr.copy()
    df['gene'] = df.index.map(probe2gene)
    df = df[df['gene'].notna() & (df['gene'] != '')]
    iqr = df.drop(columns='gene').apply(lambda r: r.quantile(0.75) - r.quantile(0.25), axis=1)
    idx = iqr.groupby(df['gene']).idxmax()
    out = df.loc[idx].drop(columns='gene'); out.index = df.loc[idx, 'gene']
    return out

# 解析 series matrix
with gzip.open(RAW, 'rt', errors='ignore') as f:
    lines = f.readlines()
tstart = next(i + 1 for i, l in enumerate(lines) if l.startswith('!series_matrix_table_begin'))
header = [h.strip('"') for h in lines[tstart].rstrip('\n').split('\t')]
ex = pd.read_csv(RAW, sep='\t', skiprows=tstart + 1, compression='gzip',
                 names=header, index_col=0, low_memory=False)
ex = ex[ex.index != '!series_matrix_table_end']
probe2gene = json.load(open(P2G))
g = collapse_probes(ex.apply(pd.to_numeric, errors='coerce'), probe2gene)
print('GSE10846 基因级矩阵:', g.shape)

# 基因集与评分
gs = json.load(open(f'{R}/S0_基因集.json'))
gc_axis = [x for x in gs['GC轴'] if x in g.index]
bcr = [x for x in gs['BCR_KEGG'] if x in g.index]
print(f'GC轴 {len(gc_axis)}/16, BCR {len(bcr)}/{len(gs["BCR_KEGG"])} 可测')
z = g.sub(g.mean(axis=1), axis=0).div(g.std(axis=1), axis=0)
scores = pd.DataFrame({
    'GC轴评分': z.loc[gc_axis].mean(axis=0),
    'BCR评分': z.loc[bcr].mean(axis=0),
    'S1PR2': z.loc['S1PR2'] if 'S1PR2' in z.index else np.nan,
    'GNA13': z.loc['GNA13'] if 'GNA13' in z.index else np.nan,
    'RHOA': z.loc['RHOA'] if 'RHOA' in z.index else np.nan,
    'PTEN': z.loc['PTEN'] if 'PTEN' in z.index else np.nan,
    'PIK3CB': z.loc['PIK3CB'] if 'PIK3CB' in z.index else np.nan,
})
clin = pd.read_csv(CLIN, index_col=0)
clin['event'] = (clin['status'] == 'DEAD').astype(int)
dat = clin.join(scores).dropna(subset=['GC轴评分'])
dat.to_csv(f'{R}/S4_GSE10846_表达评分与临床.csv', encoding='utf-8-sig')
print('联合数据:', dat.shape)

# 检验
rows = []
abc = dat[dat['COO'] == 'ABC']; gcb = dat[dat['COO'] == 'GCB']
for sc in ['GC轴评分', 'BCR评分', 'S1PR2', 'GNA13', 'PTEN', 'PIK3CB']:
    u = mannwhitneyu(abc[sc], gcb[sc])
    rows.append([f'ABC(n={len(abc)}) vs GCB(n={len(gcb)})', sc,
                 round(abc[sc].mean(), 3), round(gcb[sc].mean(), 3), u.pvalue])
rho, pr = spearmanr(dat['GC轴评分'], dat['BCR评分'])
rows.append([f'全队列Spearman(n={len(dat)})', 'GC轴 vs BCR', round(rho, 3), '', pr])

# 生存 (手写log-rank, 与Figure2一致)
def logrank(t1, e1, t2, e2):
    times = np.sort(np.unique(np.concatenate([t1, t2])))
    O = E = V = 0.0
    for t in times:
        n1 = (t1 >= t).sum(); n2 = (t2 >= t).sum(); n = n1 + n2
        d1 = ((t1 == t) & (e1 == 1)).sum(); d2 = ((t2 == t) & (e2 == 1)).sum(); d = d1 + d2
        if d == 0 or n == 0:
            continue
        O += d1; E += d * n1 / n
        if n > 1:
            V += n1 * n2 * d * (n - d) / (n * n * (n - 1))
    chi2 = (O - E) ** 2 / V if V > 0 else 0.0
    return chi2, 1 - sst.chi2.cdf(chi2, 1), O, E

km_rows = []
for chemo_lab, chemo_key in [('R-CHOP', 'R-CHOP-Like Regimen'), ('CHOP', 'CHOP-Like Regimen')]:
    for coo in ['ABC', 'GCB']:
        sub = dat[(dat['chemo'] == chemo_key) & (dat['COO'] == coo)].dropna(subset=['fu_years'])
        if len(sub) < 20:
            continue
        med = sub['GC轴评分'].median()
        hi = sub[sub['GC轴评分'] >= med]; lo = sub[sub['GC轴评分'] < med]
        chi2, p, O, E = logrank(hi['fu_years'].values, hi['event'].values,
                                lo['fu_years'].values, lo['event'].values)
        hr = (hi['event'].sum() / hi['fu_years'].sum()) / (lo['event'].sum() / lo['fu_years'].sum())
        rows.append([f'{chemo_lab}-{coo} OS(n={len(sub)})', 'GC轴高 vs 低(中位)', round(hr, 2),
                     f'{hi["event"].sum()}/{len(hi)} vs {lo["event"].sum()}/{len(lo)}', p])
        for lab, s in [('高', hi), ('低', lo)]:
            for _, r_ in s.iterrows():
                km_rows.append([f'{chemo_lab}-{coo}', lab, r_['fu_years'], r_['event']])
pd.DataFrame(km_rows, columns=['队列', '分组', 'time', 'event']).to_csv(f'{R}/S4_生存KM数据.csv', index=False)

out = pd.DataFrame(rows, columns=['分析', '指标', '统计量1', '统计量2', 'p'])
out.to_csv(f'{R}/S4_检验汇总.csv', index=False, encoding='utf-8-sig')
print(out.to_string(index=False))
print('S4 DONE')
