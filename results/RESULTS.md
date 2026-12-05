# Results summary (auto-generated)

Cohort flow: {'clinical': 211, 'ct_mask': 144, 'ct_mask_rna': 117, 'ct_mask_egfr': 117, 'ct_mask_rfs': 144, 'ct_mask_rna_rfs': 117}
Feature blocks present: {'R': True, 'F': True, 'V': True, 'T': True, 'C': True, 'G': True, 'K': True}

## EGFR (Table 3, top 8)

| model | learner | fusion | AUC (95% CI) | Brier | slope |
|---|---|---|---|---|---|
| G | lr | early | 0.877 (0.792-0.963) | 0.124 | 1.09 |
| VO_full | lr | stack | 0.851 (0.738-0.964) | 0.165 | 2.06 |
| G | rf | early | 0.850 (0.724-0.976) | 0.111 | 1.88 |
| G | svm | early | 0.849 (0.733-0.966) | 0.148 | 3.04 |
| VL_full | lr | stack | 0.849 (0.737-0.960) | 0.166 | 1.99 |
| VL_full | lr | early | 0.836 (0.729-0.943) | 0.148 | 1.61 |
| VO_full | lr | early | 0.830 (0.722-0.937) | 0.147 | 1.36 |
| VO_full | rf | early | 0.819 (0.677-0.961) | 0.120 | 1.99 |

## RFS (Table 4)

| model | fusion | Harrell C (95% CI) | Uno C | IBS | log-rank p |
|---|---|---|---|---|---|
| G | early | 0.608 (0.525-0.685) | 0.605 | 0.225 | 0.0354 |
| K+G | early | 0.598 (0.514-0.676) | 0.594 | 0.225 | 0.0304 |
| VO_full | late | 0.558 (0.473-0.641) | 0.552 | 0.237 | 0.583 |
| VO_full | stack | 0.558 (0.474-0.637) | 0.555 | 0.236 | 0.259 |
| C | early | 0.550 (0.467-0.633) | 0.548 | 0.224 | 0.566 |
| VL_full | late | 0.548 (0.470-0.625) | 0.541 | 0.247 | 0.993 |
| VO_full | early | 0.546 (0.459-0.635) | 0.541 | 0.236 | 0.419 |
| VL_full | stack | 0.545 (0.463-0.627) | 0.543 | 0.238 | 0.505 |
| VL_full | early | 0.529 (0.445-0.614) | 0.525 | 0.240 | 0.528 |
| F | early | 0.519 (0.442-0.602) | 0.518 | 0.233 | 0.41 |
| VL_imaging | late | 0.517 (0.439-0.593) | 0.512 | 0.247 | 0.975 |
| VO_imaging | late | 0.517 (0.434-0.602) | 0.512 | 0.233 | 0.628 |
| V+T | early | 0.516 (0.432-0.602) | 0.512 | 0.237 | 0.869 |
| VO_imaging | stack | 0.516 (0.438-0.600) | 0.511 | 0.233 | 0.936 |
| V | early | 0.510 (0.428-0.593) | 0.507 | 0.233 | 0.592 |
| K | early | 0.499 (0.413-0.582) | 0.492 | 0.223 | 0.676 |
| VL_imaging | early | 0.489 (0.408-0.568) | 0.483 | 0.260 | 0.186 |
| VL_imaging | stack | 0.487 (0.409-0.568) | 0.484 | 0.240 | 0.363 |
| R | early | 0.486 (0.394-0.578) | 0.478 | 0.228 | 0.162 |
| VO_imaging | early | 0.485 (0.408-0.564) | 0.482 | 0.241 | 0.569 |
| T | early | 0.467 (0.378-0.550) | 0.463 | 0.236 | 0.182 |

## EGFR comparisons

| model_a             | model_b             |   auc_a |   auc_b |   delta |   delta_lo |   delta_hi |   delong_z |   delong_p |   boot_p |   delong_p_holm |
|:--------------------|:--------------------|--------:|--------:|--------:|-----------:|-----------:|-----------:|-----------:|---------:|----------------:|
| VL_full|lr|early    | VO_full|lr|early    |   0.836 |   0.83  |   0.007 |     -0.025 |      0.035 |      0.446 |      0.655 |    0.724 |           1     |
| VL_imaging|lr|early | VO_imaging|lr|early |   0.498 |   0.542 |  -0.045 |     -0.216 |      0.121 |     -0.525 |      0.6   |    0.59  |           1     |
| V|lr|early          | C|lr|early          |   0.571 |   0.546 |   0.025 |     -0.169 |      0.216 |      0.257 |      0.797 |    0.821 |           1     |
| T|lr|early          | C|lr|early          |   0.425 |   0.546 |  -0.121 |     -0.329 |      0.086 |     -1.144 |      0.253 |    0.259 |           1     |
| V+T|lr|early        | C|lr|early          |   0.556 |   0.546 |   0.01  |     -0.169 |      0.194 |      0.113 |      0.91  |    0.95  |           1     |
| VL_full|lr|early    | K|lr|early          |   0.836 |   0.692 |   0.145 |      0.02  |      0.275 |      2.241 |      0.025 |    0.02  |           0.175 |
| VL_imaging|lr|early | K|lr|early          |   0.498 |   0.692 |  -0.194 |     -0.337 |     -0.055 |     -2.723 |      0.006 |    0.008 |           0.052 |
| VL_full|lr|stack    | VO_full|lr|stack    |   0.849 |   0.851 |  -0.002 |     -0.011 |      0.005 |     -0.607 |      0.544 |    0.605 |           1     |

## RFS comparisons

| model_a          | model_b          |   c_a |   c_b |   delta |   delta_lo |   delta_hi |   boot_p |   boot_p_holm |
|:-----------------|:-----------------|------:|------:|--------:|-----------:|-----------:|---------:|--------------:|
| VL_full|early    | VO_full|early    | 0.529 | 0.546 |  -0.017 |     -0.059 |      0.023 |    0.432 |         1     |
| VL_full|late     | VO_full|late     | 0.548 | 0.558 |  -0.01  |     -0.057 |      0.038 |    0.65  |         1     |
| VL_full|stack    | VO_full|stack    | 0.545 | 0.558 |  -0.013 |     -0.031 |      0.004 |    0.169 |         1     |
| VL_imaging|early | VO_imaging|early | 0.489 | 0.485 |   0.004 |     -0.069 |      0.075 |    0.962 |         1     |
| V|early          | C|early          | 0.51  | 0.55  |  -0.04  |     -0.136 |      0.055 |    0.404 |         1     |
| T|early          | C|early          | 0.467 | 0.55  |  -0.083 |     -0.183 |      0.019 |    0.103 |         0.824 |
| VL_full|early    | K|early          | 0.529 | 0.499 |   0.03  |     -0.078 |      0.14  |    0.556 |         1     |
| VL_full|early    | K+G|early        | 0.529 | 0.598 |  -0.069 |     -0.121 |     -0.021 |    0.004 |         0.036 |
| VL_full|stack    | K|early          | 0.545 | 0.499 |   0.046 |     -0.045 |      0.138 |    0.311 |         1     |

## Concept validation (Table 2)

| concept         | reference        | kind    |   n |   n_pos |   auc_zero_shot |   auc_lo |   auc_hi |   p_vs_0.5 |   auc_single_prompt |   p_ensemble_vs_single |   auc_probe_V |   auc_probe_V_lo |   auc_probe_V_hi |   auc_probe_C |   auc_probe_C_lo |   auc_probe_C_hi |   auc_probe_R |   auc_probe_R_lo |   auc_probe_R_hi |   auc_probe_F |   auc_probe_F_lo |   auc_probe_F_hi |   spearman_rho |   p |   p_primary |   q_fdr |
|:----------------|:-----------------|:--------|----:|--------:|----------------:|---------:|---------:|-----------:|--------------------:|-----------------------:|--------------:|-----------------:|-----------------:|--------------:|-----------------:|-----------------:|--------------:|-----------------:|-----------------:|--------------:|-----------------:|-----------------:|---------------:|----:|------------:|--------:|
| ground_glass    | gg_any           | binary  | 144 |      53 |           0.67  |    0.582 |    0.758 |      0.001 |               0.705 |                  0.061 |         0.857 |             0.79 |            0.924 |         0.766 |            0.685 |            0.847 |         0.803 |            0.727 |            0.879 |         0.646 |            0.553 |            0.739 |        nan     | nan |       0.001 |   0.001 |
| ground_glass    | gg_ordinal       | ordinal | 144 |     nan |         nan     |  nan     |  nan     |    nan     |             nan     |                nan     |       nan     |           nan    |          nan     |       nan     |          nan     |          nan     |       nan     |          nan     |          nan     |       nan     |          nan     |          nan     |          0.301 |   0 |       0     |   0     |
| large_mass      | tumour_volume_ml | ordinal | 144 |     nan |         nan     |  nan     |  nan     |    nan     |             nan     |                nan     |       nan     |           nan    |          nan     |       nan     |          nan     |          nan     |       nan     |          nan     |          nan     |       nan     |          nan     |          nan     |          0.717 |   0 |       0     |   0     |
| pleural_contact | pleural_invasion | binary  | 144 |      39 |           0.492 |    0.382 |    0.602 |      0.886 |               0.425 |                  0.052 |         0.641 |             0.54 |            0.743 |         0.67  |            0.563 |            0.778 |         0.64  |            0.535 |            0.745 |         0.505 |            0.391 |            0.619 |        nan     | nan |       0.886 |   0.886 |

## Multivariable Cox (Table 6)

| risk_model    | variable          |    HR |   HR_lo |   HR_hi |     p |   model_c_index |
|:--------------|:------------------|------:|--------:|--------:|------:|----------------:|
| VL_full|early | age               | 1.038 |   1.001 |   1.078 | 0.045 |           0.631 |
| VL_full|early | male              | 1.317 |   0.647 |   2.68  | 0.448 |           0.631 |
| VL_full|early | stage_advanced    | 1.972 |   0.981 |   3.965 | 0.057 |           0.631 |
| VL_full|early | adjuvant          | 1.265 |   0.61  |   2.621 | 0.528 |           0.631 |
| VL_full|early | adeno             | 0.911 |   0.462 |   1.796 | 0.787 |           0.631 |
| VL_full|early | risk_score_per_SD | 0.878 |   0.653 |   1.179 | 0.387 |           0.631 |
| VO_full|early | age               | 1.037 |   0.999 |   1.076 | 0.055 |           0.629 |
| VO_full|early | male              | 1.255 |   0.615 |   2.561 | 0.533 |           0.629 |
| VO_full|early | stage_advanced    | 1.918 |   0.956 |   3.848 | 0.067 |           0.629 |
| VO_full|early | adjuvant          | 1.228 |   0.592 |   2.547 | 0.582 |           0.629 |
| VO_full|early | adeno             | 1.016 |   0.508 |   2.031 | 0.964 |           0.629 |
| VO_full|early | risk_score_per_SD | 0.988 |   0.725 |   1.346 | 0.939 |           0.629 |
| VL_full|stack | age               | 1.043 |   1.003 |   1.085 | 0.035 |           0.627 |
| VL_full|stack | male              | 1.434 |   0.669 |   3.077 | 0.354 |           0.627 |
| VL_full|stack | stage_advanced    | 1.975 |   0.977 |   3.994 | 0.058 |           0.627 |
| VL_full|stack | adjuvant          | 1.283 |   0.613 |   2.683 | 0.509 |           0.627 |
| VL_full|stack | adeno             | 0.935 |   0.485 |   1.803 | 0.841 |           0.627 |
| VL_full|stack | risk_score_per_SD | 0.853 |   0.601 |   1.212 | 0.376 |           0.627 |

## aim1

```
{
 "n_radiogenomic": 117,
 "concept_x_pathway_pairs": 780,
 "concept_x_pathway_sig_q<0.1": 12,
 "perm_null_mean_sig": 0.468,
 "perm_p_global": 0.01098901098901099,
 "top_pairs": [
  {
   "imaging": "R_glrlm_LongRunHighGrayLevelEmphasis",
   "pathway": "G_MCP_NEUTROPHILS",
   "rho": -0.3722444514379055,
   "p": 3.584644617158086e-05,
   "q": 0.014354322153414801,
   "block": "R"
  },
  {
   "imaging": "T_pleural_contact",
   "pathway": "G_HEME_METABOLISM",
   "rho": -0.3715625889793043,
   "p": 3.7141629500440865e-05,
   "q": 0.028970471010343876,
   "block": "T"
  },
  {
   "imaging": "R_glrlm_LongRunHighGrayLevelEmphasis",
   "pathway": "G_BILE_ACID_METABOLISM",
   "rho": -0.36064529664763445,
   "p": 6.486531032405917e-05,
   "q": 0.014354322153414801,
   "block": "R"
  },
  {
   "imaging": "R_glrlm_LongRunHighGrayLevelEmphasis",
   "pathway": "G_MCP_MYELOID_DENDRITIC_CELLS",
   "rho": -0.35252729796570487,
   "p": 9.693641980613718e-05,
   "q": 0.014354322153414801,
   "block": "R"
  },
  {
   "imaging": "R_firstorder_90Percentile",
   "pathway": "G_G2M_CHECKPOINT",
   "rho": 0.35062716360203205,
   "p": 0.00010632831224751704,
   "q": 0.014354322153414801,
   "block": "R"
  },
  {
   "imaging": "T_air_bronchogram",
   "pathway": "G_TNFA_SIGNALING_VIA_NFKB",
   "rho": 0.3490910998216667,
   "p": 0.000114532828423971,
   "q": 0.03718563848967197,
   "block": "T"
  },
  {
   "imaging": "T_pleural_contact",
   "pathway": "G_MITOTIC_SPINDLE",
   "rho": 0.34445293650436837,
   "p": 0.00014302168649873835,
   "q": 0.03718563848967197,
   "block": "T"
  },
  {
   "imaging": "R_firstorder_90Percentile",
   "pathway": "G_ANDROGEN_RESPONSE",
   "rho": -0.343928426920829,
   "p": 0.0001466281403466795,
   "q": 0.01494186591612403,
   "block": "R"
  },
  {
   "imaging": "R_glrlm_LongRunHighGrayLevelEmphasis",
   "pathway": "G_G2M_CHECKPOINT",
   "rho": 0.34129838600908147,
   "p": 0.0001660207324013781,
   "q": 0.01494186591612403,
   "block": "R"
  },
  {
   "imaging": "T_pleural_contact",
   "pathway": "G_MCP_MYELOID_DENDRITIC_CELLS",
   "rho": -0.33617380781617195,
   "p": 0.00021081863781360536,
   "q": 0.041109634373653045,
   "block": "T"
  },
  {
   "imaging": "R_glszm_LargeAreaHighGrayLevelEmphasis",
   "pathway": "G_MCP_MYELOID_DENDRITIC_CELLS",
   "rho": -0.3337760452283825,
   "p": 0.00023541678177623526,
   "q": 0.01816072316559529,
   "block": "R"
  },
  {
   "imaging": "T_pleural_contact",
   "pathway": "G_COAGULATION",
   "rho": -0.3291297636709676,
   "p": 0.00029080871085573125,
   "q": 0.04207779148405283,
   "block": "T"
  },
  {
   "imaging": "R_glszm_HighGrayLevelZoneEmphasis",
   "pathway": "G_MCP_NEUTROPHILS",
   "rho": -0.3282905483373046,
   "p": 0.00030201513613454357,
   "q": 0.020122299570623524,
   "block": "R"
  },
  {
   "imaging": "T_pleural_contact",
   "pathway": "G_INTERFERON_ALPHA_RESPONSE",
   "rho": -0.32674699156288867,
   "p": 0.0003236753191080987,
   "q": 0.04207779148405283,
   "block": "T"
  },
  {
   "imaging": "R_glszm_HighGrayLevelZoneEmphasis",
   "pathway": "G_G2M_CHECKPOINT",
   "rho": 0.32595273419352905,
   "p": 0.00033537165951039204,
   "q": 0.020122299570623524,
   "block": "R"
  }
 ],
 "radiomics_features_in_map": 9,
 "radiomics_x_pathway_sig_q<0.1": 32,
 "radiomics_perm_null_mean_sig": 0.407,
 "radiomics_perm_p_global": 0.000999000999000999
}
```

## explainability

```
{
 "rfs_interpretable_model": {
  "blocks": [
   "R",
   "T",
   "G",
   "K"
  ],
  "n": 117,
  "n_features": 120,
  "harrell_c": [
   0.5866989117291415,
   0.5003620886055072,
   0.6692789133218391
  ]
 },
 "rfs_shap_block_share": {
  "G": 0.735582851380281,
  "K": 0.029403886134840386,
  "R": 0.14086506140501667,
  "T": 0.09414820107986183
 },
 "rfs_top_features": {
  "G_G2M_CHECKPOINT": 1.0445676188356343,
  "G_KRAS_SIGNALING_DN": 0.5352858995304886,
  "G_MCP_CD8_T_CELLS": 0.4484198995514014,
  "G_BILE_ACID_METABOLISM": 0.42095791276047273,
  "G_SPERMATOGENESIS": 0.4191433998276341,
  "G_MITOTIC_SPINDLE": 0.359184696957642,
  "R_shape_Sphericity": 0.32169708767123134,
  "G_MCP_NK_CELLS": 0.3033788618176677,
  "G_HYPOXIA": 0.3000286835450082,
  "G_ANDROGEN_RESPONSE": 0.2878292799489192,
  "G_PROTEIN_SECRETION": 0.2798842272742259,
  "G_NOTCH_SIGNALING": 0.2652917921166346,
  "G_TGF_BETA_SIGNALING": 0.24808650728948642,
  "G_CHOLESTEROL_HOMEOSTASIS": 0.24280897245979352,
  "G_APICAL_SURFACE": 0.19127614904557227
 },
 "egfr_interpretable_model": {
  "blocks": [
   "R",
   "T",
   "K"
  ],
  "n": 117,
  "auc_mean_repeats": 0.48034227567067533,
  "auc_sd_repeats": 0.03514594122910243,
  "auc_pooled": 0.49814986123959304,
  "auc_delong_lo": 0.36951540111985826,
  "auc_delong_hi": 0.6267843213593278,
  "auc_boot_lo": 0.37462997224791866,
  "auc_boot_hi": 0.6198080481036078,
  "auprc": 0.19838088800156112,
  "balanced_acc@0.5": 0.4814986123959297,
  "cal_intercept": -1.179346504039495,
  "cal_slope": -0.06418186381554185,
  "brier": 0.24385769264629886,
  "ece": 0.20692708015954334
 },
 "egfr_shap_block_share": {
  "K": 0.146455379736617,
  "R": 0.42229011252779575,
  "T": 0.43125450773558727
 },
 "egfr_top_features": {
  "R_shape_Maximum3DDiameter": 0.16224656295088455,
  "T_spiculation": 0.12000223380659875,
  "R_shape_Flatness": 0.11566685723168785,
  "K_adeno": 0.10364541262755206,
  "T_calcification": 0.10127129377973912,
  "R_glrlm_RunLengthNonUniformity": 0.08430960731897713,
  "T_malignancy": 0.08033357013315395,
  "R_shape_Elongation": 0.05981661254097224,
  "T_lobulation": 0.05935930166821276,
  "T_cavitation": 0.05918955648737719,
  "T_ground_glass": 0.04342754508361057,
  "R_glszm_HighGrayLevelZoneEmphasis": 0.04288046802678201,
  "K_age": 0.041337490469467573,
  "R_firstorder_90Percentile": 0.0411500547267611,
  "T_necrosis_heterogeneity": 0.037421643587914846
 }
}
```

## egfr_permutation

```
{
 "VL_full": {
  "observed_auc": 0.8362573099415205,
  "null_mean": 0.4957145467836257,
  "null_95pct": 0.6265716374269003,
  "p_perm": 0.004975124378109453,
  "B": 200
 },
 "VO_full": {
  "observed_auc": 0.8296783625730995,
  "null_mean": 0.4969188596491228,
  "null_95pct": 0.6180190058479531,
  "p_perm": 0.004975124378109453,
  "B": 200
 }
}
```

## rfs_permutation

```
{
 "VL_full": {
  "observed_c": 0.5291414752116083,
  "null_mean": 0.5016402660217654,
  "null_95pct": 0.6017170495767835,
  "p_perm": 0.26865671641791045,
  "B": 200
 },
 "VO_full": {
  "observed_c": 0.5458282950423217,
  "null_mean": 0.5026185006045949,
  "null_95pct": 0.5853567110036274,
  "p_perm": 0.22885572139303484,
  "B": 200
 }
}
```