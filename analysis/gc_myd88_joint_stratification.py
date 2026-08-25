# gc_myd88_joint_stratification.py
# Joint GC-axis/MYD88 stratification in ABC-DLBCL (n=78) and Figure 2B.
#
# Data inputs (Reddy et al. Cell 2017 public data, see 01_原始公共数据/):
#   - 患者级_CRG变异矩阵_分析集210_含COO.csv  (per-patient alteration matrix + COO)
#   - Table_S1_supplement-6.xlsx             (clinical outcomes; header=3)
#
# Definitions:
#   GC axis positive: any non-synonymous mutation in GNA13/S1PR2/RHOA,
#                     or |log2 CNA| >= 0.5 in any of the three genes.
#   MYD88 positive:   any non-synonymous MYD88 mutation.
#   Endpoint: CNS relapse (status 1) with death without CNS relapse as
#             competing event (status 2); time = Overall Survival (years).
#
# Outputs: Table S3 numbers (crude rates, 5-year CIF, Gray tests, Fisher)
#          and Figure 2B (four-stratum cumulative incidence curves).

import numpy as np
import pandas as pd
from scipy.stats import chi2, fisher_exact
from lifelines import AalenJohansenFitter

# ---------------------------------------------------------------- load data
mat = pd.read_csv('患者级_CRG变异矩阵_分析集210_含COO.csv')   # adjust path as needed
clin = pd.read_excel('Table_S1_supplement-6.xlsx', header=3)
clin['PATIENT_ID'] = 'DLBCL_DUKE_' + clin['PATIENT_ID'].astype(str)

abc = mat[mat['COO_RNAseq'] == 'ABC'].copy()                 # n = 78
abc['stratum'] = np.select(
    [(abc['GC_axis'] == 0) & (abc['MYD88_any'] == 0),
     (abc['GC_axis'] == 1) & (abc['MYD88_any'] == 0),
     (abc['GC_axis'] == 0) & (abc['MYD88_any'] == 1),
     (abc['GC_axis'] == 1) & (abc['MYD88_any'] == 1)],
    ['GC-/MYD88-', 'GC+/MYD88-', 'GC-/MYD88+', 'GC+/MYD88+'])

df = abc.merge(clin[['PATIENT_ID', 'Overall Survival (Years)', 'CNS relapse status']],
               on='PATIENT_ID', how='left')

# ------------------------------------------------- k-group Gray (log-rank type)
def gray_test_k(time, status, group):
    """Censoring-KM weighted log-rank-type k-sample test for CIF equality.
    U vector + hypergeometric covariance; U' V^-1 U ~ chi2(k-1)."""
    groups = np.unique(group)
    k = len(groups)
    ev_times = np.sort(np.unique(time[status == 1]))
    U = np.zeros(k); V = np.zeros((k, k))
    for t in ev_times:
        atrisk = time >= t
        n = atrisk.sum()
        d = ((time == t) & (status == 1)).sum()
        if n <= 1 or d == 0:
            continue
        # censoring-KM weight w(t) = 1/G(t-) per group pooled
        cens = status[atrisk & (time <= t)]
        # pooled KM of censoring up to t-
        ct = np.sort(np.unique(time[(status == 0) & (time < t)]))
        G = 1.0
        for s in ct:
            m = (time >= s).sum()
            dc = ((time == s) & (status == 0)).sum()
            G *= (1 - dc / m)
        w = 1.0 / G if G > 0 else 0.0
        n_g = np.array([((group == g) & atrisk).sum() for g in groups], float)
        d_g = np.array([((group == g) & (time == t) & (status == 1)).sum()
                        for g in groups], float)
        p = n_g / n
        U += w * (d_g - d * p)
        V += w ** 2 * d * (n - d) / (n - 1) * (np.diag(p) - np.outer(p, p))
    U_k, V_k = U[:-1], V[:-1, :-1]
    stat = U_k @ np.linalg.pinv(V_k) @ U_k
    return stat, chi2.sf(stat, k - 1)

# ------------------------------------------------------------- per-stratum stats
out = []
for s in ['GC-/MYD88-', 'GC+/MYD88-', 'GC-/MYD88+', 'GC+/MYD88+']:
    sub = df[df['stratum'] == s]
    n = len(sub); e = int((sub['CNS relapse status'] == 1).sum())
    aj = AalenJohansenFitter().fit(sub['Overall Survival (Years)'],
                                   sub['CNS relapse status'], event_of_interest=1)
    cif5 = float(aj.cumulative_density_.iloc[:, 0].asof(5.0)) * 100
    out.append((s, n, e, round(e / n * 100, 1), round(cif5, 1)))
print(pd.DataFrame(out, columns=['Stratum', 'n', 'Events', 'Crude %', '5yr CIF %']))

stat, p4 = gray_test_k(df['Overall Survival (Years)'].values,
                       df['CNS relapse status'].values, df['stratum'].values)
print(f'Four-group Gray test: chi2 = {stat:.2f}, P = {p4:.1e}')

dp = df[df['stratum'] == 'GC+/MYD88+']; dn = df[df['stratum'] == 'GC-/MYD88-']
both = df[df['stratum'].isin(['GC+/MYD88+', 'GC-/MYD88-'])]
stat2, p2 = gray_test_k(both['Overall Survival (Years)'].values,
                        both['CNS relapse status'].values, both['stratum'].values)
print(f'Double-pos vs double-neg Gray: P = {p2:.1e}')
print('Fisher:', fisher_exact([[5, 1], [5, 38]])[1])   # 5/6 vs 5/43

# ------------------------------------------------------------------ Figure 2B
import matplotlib.pyplot as plt
colors = {'GC-/MYD88-': '#b8b8b8', 'GC+/MYD88-': '#6fa8a0',
          'GC-/MYD88+': '#c9a54a', 'GC+/MYD88+': '#1b6e5a'}
fig, ax = plt.subplots(figsize=(6.2, 5.2))
for s, c in colors.items():
    sub = df[df['stratum'] == s]
    aj = AalenJohansenFitter().fit(sub['Overall Survival (Years)'],
                                   sub['CNS relapse status'], event_of_interest=1)
    aj.plot(ax=ax, color=c, label=s)
ax.set_xlabel('Years from diagnosis'); ax.set_ylabel('Cumulative incidence of CNS relapse')
ax.legend(loc='upper left', frameon=False, fontsize=8)
fig.savefig('Figure2B_joint_stratification.jpg', dpi=300, bbox_inches='tight')
