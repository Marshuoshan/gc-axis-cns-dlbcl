# -*- coding: utf-8 -*-
"""
CCLE/PharmacoDB 药敏基因组学验证模块（C级证据，DepMap自助替代通道）
课题：CRG预测DLBCL中枢转移/复发及BTKi疗效 —— 细胞系药敏正交验证
数据通道（用户本地上传失败后的自助替代方案，全部公开直链，无需注册）：
  1. 药敏: PharmacoDB GraphQL API (https://www.pharmacodb.ca/graphql)
     - compound: Ibrutinib; experiments(compoundId) 全量分页(去重后 3,479 实验)
     - 数据集: gCSI / GDSC2 / CTRPv2 (PRISM 19Q4 无悬浮系, NCI60 无DLBCL)
  2. 表达: DepMap Public 22Q2 CCLE_expression.csv (log2(TPM+1), 蛋白编码)
     - figshare 直链: https://ndownloader.figshare.com/files/34989919
     - 19Q4 备用: https://ndownloader.figshare.com/files/20234346
  3. 注释: sample_info 19Q4 (https://ndownloader.figshare.com/files/20274744)
规范：
  - z分数: 全矩阵(1406系) gene-wise z，再取DLBCL子集
  - COO: 文献注释(Chapuy 2018 Nat Med; Wright 2003; Phelan 2018)为主，
         DLBCL内标志基因(IRF4/MNDA/SPIB vs BCL6/LMO2/MME/AICDA)仅作参考
  - AAC合并: 数据集内z标准化后合并; 各数据集分别验证
  - 阴性结果如实报告(CRG850/CTS24零相关; ABC vs GCB无差异)
"""
import pandas as pd, numpy as np, json, subprocess
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ---------- 0. 输入 ----------
EXPR_22Q2 = '/tmp/pdb/CCLE_TPM_22Q2.csv'          # 需预先下载(见头部URL)
EXPR_19Q4 = '/tmp/pdb/CCLE_TPM_19Q4.csv.gz'
EXPS_JSON = '/tmp/pdb/ibrutinib_experiments.json'  # PharmacoDB GraphQL拉取(见 gql())
GENESETS  = '/mnt/agents/output/Figure3_BTKi敏感性/分析中间结果/S0_基因集.json'

def gql(q):
    """PharmacoDB GraphQL 查询。注意: experiments分页参数无效, 每次返回全量, 需按id去重"""
    out = subprocess.run(['curl','-s','--max-time','120','-X','POST',
        'https://www.pharmacodb.ca/graphql','-H','Content-Type: application/json',
        '-d',json.dumps({'query':q})], capture_output=True, text=True).stdout
    return json.loads(out)

# ---------- 1. DLBCL细胞系(DepMap sample_info disease_subtype=DLBCL) + COO ----------
dlbcl_ids = {'DOHH2':'ACH-000056','OCILY19':'ACH-000124','PFEIFFER':'ACH-000140','A4FUK':'ACH-000157',
'OCILY3':'ACH-000158','SUDHL10':'ACH-000271','TOLEDO':'ACH-000285','NUDUL1':'ACH-000287',
'KARPAS422':'ACH-000315','DB':'ACH-000334','SUDHL4':'ACH-000365','NUDHL1':'ACH-000388',
'WSUDLCL2':'ACH-000534','SUDHL6':'ACH-000611','SUDHL8':'ACH-000656','SUDHL5':'ACH-000660',
'A3KAW':'ACH-000697','OCILY10':'ACH-001146','OCILY7':'ACH-001617','VAL':'ACH-001703',
'CTB1':'ACH-002221','KARPAS231':'ACH-002255'}

coo = {'OCILY3':'ABC','DB':'ABC','OCILY10':'ABC','CTB1':'ABC',          # 文献ABC
'DOHH2':'GCB','OCILY19':'GCB','PFEIFFER':'GCB','SUDHL10':'GCB','TOLEDO':'GCB','NUDUL1':'GCB',
'KARPAS422':'GCB','SUDHL4':'GCB','NUDHL1':'GCB','WSUDLCL2':'GCB','SUDHL6':'GCB','SUDHL8':'GCB',
'SUDHL5':'GCB','OCILY7':'GCB','VAL':'GCB','A3KAW':'GCB','A4FUK':'GCB','KARPAS231':'GCB'}

# ---------- 2. 表达 -> 全集z -> DLBCL子集评分 ----------
expr = pd.read_csv(EXPR_22Q2, index_col=0)
expr.columns = [c.split(' (')[0] for c in expr.columns]
mu, sd = expr.mean(), expr.std(ddof=0)
z = (expr - mu) / sd.replace(0, np.nan)
in22 = {k:v for k,v in dlbcl_ids.items() if v in expr.index}   # 19/22系有表达(22Q2)
dz = z.loc[list(in22.values())]; dz.index = list(in22.keys())

gs = json.load(open(GENESETS))
GC16, CRG, CTS, BCR = gs['GC轴'], gs['CRG'], gs['CTS'], gs['BCR_KEGG']
scores = pd.DataFrame(index=dz.index)
for nm, g_ in [('GC轴16',GC16),('CRG850',CRG),('CTS24',CTS),('BCR82',BCR)]:
    scores[nm] = dz[[x for x in g_ if x in dz.columns]].mean(axis=1)

# ---------- 3. 药敏去重 + 名称规范化匹配 ----------
exps = json.load(open(EXPS_JSON))
exps = list({e['id']: e for e in exps}.values())               # 按实验id去重 69,580 -> 3,479
def norm(s): return ''.join(c for c in s.upper() if c.isalnum())
name_map = {norm(k): k for k in dlbcl_ids}
rows = []
for e in exps:
    n = norm(e['cell_line']['name'])
    if n in name_map and e['profile']['AAC'] is not None:
        rows.append({'细胞系':name_map[n],'数据集':e['dataset']['name'],'AAC':e['profile']['AAC']})
dm = pd.DataFrame(rows).groupby(['细胞系','数据集'],as_index=False)['AAC'].mean()  # gCSI重复取均值

# ---------- 4. 合并长表 ----------
M = scores.copy(); M['COO'] = pd.Series(coo)
for ds in ['CTRPv2','GDSC2','gCSI']:
    M['AAC_'+ds] = dm[dm['数据集']==ds].set_index('细胞系')['AAC']
long = dm.merge(M.reset_index().rename(columns={'index':'细胞系'}), on='细胞系')
long['AAC_z'] = long.groupby('数据集')['AAC'].transform(lambda x:(x-x.mean())/x.std(ddof=0))

# ---------- 5. 检验 ----------
# 5a. 基因集评分 x AAC (分数据集 + 合并z)
res = []
for sc in ['GC轴16','CRG850','CTS24','BCR82']:
    for ds in ['CTRPv2','GDSC2','gCSI','合并z']:
        if ds=='合并z': x,y = long[sc], long['AAC_z']
        else:
            s = long[long['数据集']==ds]; x,y = s[sc], s['AAC']
        m = x.notna() & y.notna()
        if m.sum()>=5:
            rho,p = stats.spearmanr(x[m],y[m])
            res.append({'评分':sc,'数据集':ds,'n':int(m.sum()),'rho':rho,'P':p})
R = pd.DataFrame(res)

# 5b. 单基因 x 合并AAC_z (FDR-BH)
key = [g for g in dict.fromkeys(GC16+['PIK3CB','BCL6','EGR1','BTK','IRF4','MYD88','CARD11','CD79B','PRKCB']) if g in dz.columns]
sg = []
lgene = long.merge(dz[key].reset_index().rename(columns={'index':'细胞系'}), on='细胞系', suffixes=('','_e'))
for g in key:
    m = lgene[g].notna() & lgene['AAC_z'].notna()
    rho,p = stats.spearmanr(lgene[g][m], lgene['AAC_z'][m])
    sg.append({'基因':g,'n':int(m.sum()),'rho':rho,'P':p})
SG = pd.DataFrame(sg); SG['FDR'] = multipletests(SG['P'], method='fdr_bh')[1]

# 5c. ABC vs GCB (最大药敏集, 含无表达的OCILY10/KARPAS231)
fd = dm.copy(); fd['COO'] = fd['细胞系'].map(coo); fd = fd.dropna(subset=['COO'])
fd['AAC_z'] = fd.groupby('数据集')['AAC'].transform(lambda x:(x-x.mean())/x.std(ddof=0))
a_,g_ = fd[fd['COO']=='ABC']['AAC_z'], fd[fd['COO']=='GCB']['AAC_z']
print('ABC vs GCB 合并z: n=%d/%d, MWU P=%.4f' % (len(a_),len(g_),stats.mannwhitneyu(a_,g_)[1]))

# 5d. 仅GCB内 GC轴16 x AAC (COO混杂排除)
lg = long[long['COO']=='GCB']
for ds in ['gCSI','GDSC2','CTRPv2','合并z']:
    if ds=='合并z': x,y=lg['GC轴16'],lg['AAC_z']
    else:
        s=lg[lg['数据集']==ds]; x,y=s['GC轴16'],s['AAC']
    m=x.notna()&y.notna()
    if m.sum()>=5:
        print('GCB内 %s n=%d rho=%+.3f P=%.4f' % ((ds,)+ (int(m.sum()),)+stats.spearmanr(x[m],y[m])))

# ---------- 6. 输出 ----------
print(R.round(4).to_string(index=False))
print(SG.sort_values('P').round(4).to_string(index=False))
M.to_csv('M_主表.csv'); R.to_csv('分析_基因集相关.csv',index=False)
SG.to_csv('分析_单基因相关.csv',index=False); long.to_csv('分析_long表.csv',index=False)
