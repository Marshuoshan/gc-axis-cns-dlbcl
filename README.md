# GC-axis CNS Relapse Risk in ABC-DLBCL

Companion code and web calculator for the manuscript:

**GNA13–S1PR2–RHOA germinal-centre axis alterations predict CNS relapse and mark Bruton tyrosine kinase inhibitor sensitivity in ABC-DLBCL** (under review at *BMC Genomics*).

## Web calculator

`index.html` is a self-contained, client-side risk calculator implementing the primary Firth penalised logistic model (ABC subgroup of the Reddy cohort, n=78, 19 CNS-relapse events):

```
lp   = -2.796 + 0.281 * IPI + 1.168 * B_symptoms + 1.524 * GC_axis
risk = 1 / (1 + exp(-lp))
```

- IPI score: 0–5 at diagnosis
- B symptoms: absent = 0, present = 1
- GC axis: altered = 1 if any of *GNA13*, *S1PR2*, *RHOA* carries a non-synonymous mutation or copy-number change (|log2 CNA| ≥ 0.5)

No server or dependencies are required; the page runs entirely in the browser. When GitHub Pages is enabled on this repository, the calculator is served directly at `https://<username>.github.io/<repo>/`.

## Analysis code

`analysis/` contains the Python scripts used for the analyses reported in the manuscript:

| Script | Content |
|---|---|
| `screen_crg850_figureS1_1A.py` | Unbiased 850-gene CRG screen (Figure S1, Figure 1A) |
| `three_marker_model.py`, `joint_model_p1.py` | Firth penalised models (M0/M1/M3b/M3c), bootstrap validation, NRI/IDI |
| `sensitivity_fig1.py`, `分析代码_crossvalidation.py` | Sensitivity and cross-validation analyses |
| `split_sample_validation_figureS3.py` | 200 stratified split-sample validations (Figure S3, Table S4B) |
| `tableS1_S2_baseline_alteration_types.py` | Baseline characteristics by GC-axis status (Table S1) and per-gene alteration types (Table S2) |
| `tableS5CD_covariate_truncation.py` | Covariate-handling and 5-year follow-up truncation sensitivity analyses (Table S5C, D) |
| `tableS5E_specificity.py` | Specificity analyses: early failure and MYD88/CD79B strata (Table S5E) |
| `tableS6_testicular_extranodal.py` | Testicular involvement and extranodal-site sensitivity analyses (Table S6) |
| `pipeline_fig2.py`, `pipeline_fig3.py`, `pipeline_fig3_s4_clinical.py`, `figure3_dca_case_decomposition.py`, `p2_clinical_utility.py` | Competing-risk cumulative incidence, decision-curve analysis, per-patient decomposition |
| `gc_myd88_joint_stratification.py` | Joint GC-axis/MYD88 four-stratum analyses |
| `crispr_analysis.py`, `depmap_codependency_figure5.py` | CRISPR fitness and DepMap co-dependency analyses (Figure 5) |
| `ccle_ibrutinib_pharmacogenomics.py`, `bridge_analysis.py` | Pharmacogenomic and transcriptional bridging analyses |

## Data sources

All input data are public: the Reddy DLBCL resource via cBioPortal (`dlbcl_duke_2017`), DepMap 24Q2, CCLE/GDSC pharmacogenomic compendia. No patient-level private data are included.

## Disclaimer

The calculator is a research prototype derived from a single retrospective cohort and has not been independently validated. It must not be used alone to guide clinical decisions.
