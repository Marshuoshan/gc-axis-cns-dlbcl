# figure3_dca_case_decomposition.py
# Figure 3: (A) decision-curve analysis vs clinical baseline model (ABC subgroup, n=78);
#           (B) per-patient SHAP-style decomposition of the primary Firth model M1
#               (IPI + B symptoms + GC axis) for one true-positive and one
#               true-negative ABC patient.
#
# Decomposition is exact for the linear predictor: contribution_j = beta_j * (x_j - mean_j),
# base value E[f(X)] = intercept + sum_j beta_j * mean_j. For linear models this equals
# the exact Shapley (SHAP) decomposition. Force/waterfall panels are rendered with the
# official `shap` plotting functions (shap.plots.force / shap.plots.waterfall).

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import statsmodels.api as sm
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------ data
mat = pd.read_csv('患者级_CRG变异矩阵_分析集210_含COO.csv')   # adjust path
GC = ['GNA13', 'S1PR2', 'RHOA']
mat['GC_axis'] = ((mat[[g + '_mut' for g in GC]].sum(axis=1) > 0) |
                  (mat[[g + '_CNAdel' for g in GC]].sum(axis=1) > 0) |
                  (mat[[g + '_CNAamp' for g in GC]].sum(axis=1) > 0)).astype(int)
abc = mat[mat['ABC GCB (RNAseq)'] == 'ABC'].copy()
c = pd.read_excel('Table_S1_supplement-6.xlsx', header=3)   # adjust path
c['PID'] = 'DLBCL_DUKE_' + c['Sample  ID'].astype(str)
d = abc.merge(c, left_on='Unnamed: 0', right_on='PID', how='left')
d['y'] = (d['CNS Relapse'] == 'yes').astype(int)
d['IPI_imp'] = d['IPI'].fillna(d['IPI'].median())
d['Bsym'] = np.where(d['B symptoms at diagnosis'] == 'yes', 1.0, 0.0)

# ------------------------------------------------- Firth M1 (Jeffreys prior)
X = d[['IPI_imp', 'Bsym', 'GC_axis']].values.astype(float)
y = d['y'].values
Xd = np.column_stack([np.ones(len(d)), X])

def firth_npll(b):
    eta = Xd @ b
    p = 1 / (1 + np.exp(-eta))
    ll = np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    W = p * (1 - p)
    I = Xd.T @ (Xd * W[:, None])
    return -(ll + 0.5 * np.linalg.slogdet(I)[1])

beta = minimize(firth_npll, np.zeros(4), method='BFGS').x
means = X.mean(axis=0)
base_val = beta[0] + (beta[1:] * means).sum()
FEAT = ['IPI score', 'B symptoms', 'GC axis']

# ------------------------------------------------- Panel A: DCA (n = 78)
# Clinical baseline reference: IPI (median-imputed) + B symptoms, the
# covariates of the primary model. CNS-IPI is not used: renal and adrenal
# involvement is not annotated in the source cohort.
def logit_prob(df, cols):
    Xm = sm.add_constant(df[cols].values.astype(float))
    return sm.Logit(df['y'].values, Xm).fit(disp=0).predict(Xm)

d['p0'] = logit_prob(d, ['IPI_imp', 'Bsym'])
d['p1'] = logit_prob(d, ['IPI_imp', 'Bsym', 'GC_axis'])

def net_benefit(yy, pp, ths):
    n = len(yy); out = []
    for t in ths:
        pred = pp >= t
        tp = (pred & (yy == 1)).sum(); fp = (pred & (yy == 0)).sum()
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)

ths = np.arange(0.01, 0.61, 0.005)
nb0 = net_benefit(d['y'].values, d['p0'].values, ths)
nb1 = net_benefit(d['y'].values, d['p1'].values, ths)
prev = d['y'].mean()
treat_all = prev - (1 - prev) * ths / (1 - ths)

fig, ax = plt.subplots(figsize=(6.2, 5.4))
ax.plot(ths, nb1, color='#1B6E5A', lw=2.2, label='Clinical baseline + GC axis (M1)')
ax.plot(ths, nb0, color='#C9A227', lw=2.2, ls='--', label='Clinical baseline (M0)')
ax.plot(ths, treat_all, color='#cccccc', lw=1.4, ls='--', label='Treat all')
ax.axhline(0, color='#333333', lw=1.4, ls=':', label='Treat none')
ax.set_xlim(0, 0.6); ax.set_ylim(-0.02, 0.16)
ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit')
ax.legend(frameon=False); ax.spines[['top', 'right']].set_visible(False)
fig.savefig('fig3_dca.png', dpi=300, bbox_inches='tight')
plt.close('all')

# --------------------------------------------- Panel B: per-case SHAP panels
def make_explanation(pid):
    r = d[d['PID'] == pid].iloc[0]
    xv = r[['IPI_imp', 'Bsym', 'GC_axis']].values.astype(float)
    return shap.Explanation(values=beta[1:] * (xv - means),
                            base_values=base_val, data=xv, feature_names=FEAT)

for tag, pid in [('TP', 'DLBCL_DUKE_3622'), ('TN', 'DLBCL_DUKE_2226')]:
    ex = make_explanation(pid)
    shap.plots.force(ex, matplotlib=True, show=False, figsize=(20, 3))
    plt.gcf().savefig(f'shap_force_{tag}.png', dpi=300, bbox_inches='tight')
    plt.close('all')
    shap.plots.waterfall(ex, show=False, max_display=8)
    f = plt.gcf(); f.set_size_inches(9, 3.2)
    for ax_ in f.axes:
        ax_.set_facecolor('#E5E5E5'); ax_.grid(False)
    ax0 = f.axes[0]
    for gx in ax0.get_xticks():
        ax0.axvline(gx, color='white', lw=1.3, zorder=0)
    for gy in ax0.get_yticks():
        ax0.axhline(gy, color='white', lw=1.3, zorder=0)
    f.axes[1].tick_params(labeltop=False)
    f.axes[2].tick_params(labelbottom=False)
    f.savefig(f'shap_wf_{tag}.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close('all')

# compose force + waterfall per case, then stack (PIL) — see session record for layout
