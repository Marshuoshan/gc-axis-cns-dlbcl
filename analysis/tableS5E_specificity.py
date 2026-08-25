# -*- coding: utf-8 -*-
"""
Table S5E：特异性分析（定稿版）
  E1 早期失败（一般侵袭性对照）：无 CNS 复发且诊断时无 CNS 受累的 ABC 患者（n=116），
     36 个月内死亡 4/28 (14.3%) vs 15/88 (17.0%)，Fisher P=1.000
  E2 MCD 样遗传背景分层（ABC，n=78）：MYD88 / CD79B 分层内 GC 轴与 CNS 复发的关联
     MYD88 阴性 6/15 vs 5/43 (P=0.025)；MYD88 突变 5/6 vs 3/14 (P=0.018)
     CD79B 阴性 8/17 vs 8/53 (P=0.016)；CD79B 突变 3/4 vs 0/4 (P=0.143)
"""
import numpy as np, pandas as pd
from scipy.stats import fisher_exact

R = '/mnt/agents/output/Reddy_CRG公共数据与复现包'   # 复现包根目录（GitHub 仓库中改为相对路径）
AXIS = ['GNA13', 'S1PR2', 'RHOA']
NS = ['Missense_Mutation', 'Nonsense_Mutation', 'Frame_Shift_Ins', 'Frame_Shift_Del',
      'In_Frame_Ins', 'In_Frame_Del', 'Splice_Site', 'Splice_Region',
      'Translation_Start_Site', 'Nonstop_Mutation']

# ---------- 数据 ----------
m210 = pd.read_csv(f'{R}/03_分析结果/患者级_CRG变异矩阵_分析集210_含COO.csv', index_col=0)
t1 = pd.read_excel(f'{R}/01_原始公共数据/Cell补充表/Table_S1_supplement-6.xlsx', header=3)
t1['pid'] = 'DLBCL_DUKE_' + t1['Sample  ID'].astype(str)
cp = pd.read_csv(f'{R}/01_原始公共数据/data_clinical_patient.txt', sep='\t', comment='#', low_memory=False)
t1['OS_MONTHS'] = t1['pid'].map(cp.set_index('PATIENT_ID')['OS_MONTHS'])
cna = pd.read_csv(f'{R}/01_原始公共数据/data_log2_cna.txt', sep='\t', index_col=0)
mut = pd.read_csv(f'{R}/01_原始公共数据/data_mutations.txt', sep='\t', low_memory=False)

# ---------- 全队列 GC 轴状态（非同义突变 或 |log2 CNA| >= 0.5） ----------
mset = {g: set(mut.loc[(mut['Hugo_Symbol'] == g) &
                       mut['Variant_Classification'].isin(NS), 'Tumor_Sample_Barcode']) for g in AXIS}
cnasub = cna.loc[[g for g in AXIS if g in cna.index]]
def axis_of(pid):
    if any(pid in mset[g] for g in AXIS): return True
    if pid in cnasub.columns: return bool((cnasub[pid].abs() >= 0.5).any())
    return False
t1['axis'] = t1['pid'].map(axis_of)

print('== Table S5E1. Early failure (ABC, no CNS relapse, no CNS involvement at presentation) ==')
e1 = t1[(t1['ABC GCB (RNAseq)'] == 'ABC') & (t1['CNS Relapse'] == 'no') & (t1['CNS Involvement'] == 'no')]
e1 = e1.copy()
e1['death36'] = (e1['Censored'] == 0) & (e1['OS_MONTHS'] <= 36)   # 36 个月内死亡（OS_MONTHS 精确判定）
a, u = e1[e1['axis']], e1[~e1['axis']]
ka, ku = int(a['death36'].sum()), int(u['death36'].sum())
p = fisher_exact([[ka, len(a) - ka], [ku, len(u) - ku]])[1]
print(f'  n={len(e1)}  Death within 36 months: {ka}/{len(a)} ({100*ka/len(a):.1f}%) vs '
      f'{ku}/{len(u)} ({100*ku/len(u):.1f}%)  Fisher P={p:.3f}')

print('\n== Table S5E2. GC-axis association within MYD88/CD79B strata (ABC, n=78) ==')
axcols = [f'{g}_{s}' for g in AXIS for s in ('mut', 'CNAdel', 'CNAamp')]
m210['axis'] = m210[axcols].fillna(0).astype(bool).any(axis=1)
abc = m210[m210['ABC GCB (RNAseq)'] == 'ABC'].copy()
abc['relapse'] = abc['group'].eq('relapse')
for gene in ['MYD88', 'CD79B']:
    flag = abc.index.isin(set(mut.loc[(mut['Hugo_Symbol'] == gene) &
                                      mut['Variant_Classification'].isin(NS), 'Tumor_Sample_Barcode']))
    for lvl, val in [('negative', False), ('mutant', True)]:
        s = abc[flag == val]
        ga, gu = s[s['axis']], s[~s['axis']]
        ka, ku = int(ga['relapse'].sum()), int(gu['relapse'].sum())
        p = fisher_exact([[ka, len(ga) - ka], [ku, len(gu) - ku]])[1]
        print(f'  {gene} {lvl:<8s}: {ka}/{len(ga)} ({100*ka/len(ga):.1f}%) vs '
              f'{ku}/{len(gu)} ({100*ku/len(gu):.1f}%)  Fisher P={p:.3f}')
