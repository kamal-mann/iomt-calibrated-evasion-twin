# Paper 2: verdicts for H1-H4 and H8 (PROTOCOL.md §3)

Seeds [42, 43, 44, 45, 46]; bootstrap 10000 resamples (seed 20261125); macro-F1 recomputation check: max |diff| 9.69e-05.

| Hypothesis | Verdict | Detail |
|---|---|---|
| H1 adv-FT clean cost ≤ 1 pt | NOT SUPPORTED | trace_moe 0.19 pt [0.14, 0.24]; bilstm_dnn -5.50 pt [-5.63, -5.36]; transformer 0.16 pt [0.10, 0.22]; tfsage_lite -0.52 pt [-0.59, -0.45] |
| H2 AUC-robustness > +0.02 | NOT SUPPORTED | vs bilstm_dnn +0.1051 [+0.1029, +0.1071]; vs transformer -0.0102 [-0.0116, -0.0089]; vs tfsage_lite -0.0080 [-0.0095, -0.0066] |
| H3 worst-case macro-F1 > +0.03 | NOT SUPPORTED | vs bilstm_dnn +0.1381 [+0.1355, +0.1406]; vs transformer -0.0024 [-0.0044, -0.0006]; vs tfsage_lite -0.0412 [-0.0433, -0.0391] |
| H4 lower ASR at ε = 0.25 | SUPPORTED (preliminary) | vs bilstm_dnn Holm p 0.371, mean diff -6.21 pt; vs transformer Holm p 0.371, mean diff -3.01 pt; vs tfsage_lite Holm p 0.653, mean diff -0.93 pt |
| H8 dense expert closes ≥ 50% of the gap | NOT APPLICABLE | gap ≤ 0 on 3/5 seeds; closed ≥ 0.5 on 2/5 |

## Fine-tuned models: 19-class macro-F1 (%) and ASR (%) under APGD 200×10, mean over seeds

| Model | F1 ε=0.0 | F1 ε=0.05 | F1 ε=0.1 | F1 ε=0.25 | F1 ε=0.5 | ASR ε=0.25 | ASR ε=0.5 |
|---|---|---|---|---|---|---|---|
| trace_moe | 80.06 | 79.46 | 78.81 | 54.66 | 21.43 | 8.25 | 40.35 |
| bilstm_dnn | 71.72 | 69.36 | 67.50 | 46.24 | 7.62 | 12.86 | 27.19 |
| transformer | 79.51 | 78.74 | 77.93 | 57.75 | 21.67 | 11.44 | 52.95 |
| tfsage_lite | 80.28 | 79.76 | 79.18 | 53.81 | 25.54 | 9.13 | 48.10 |

## ESA4: share of attack windows whose top expert changed under attack (TRACE-MoE, ε = 0.25)

| Seed | Evaded | Not evaded | Agreement with N1 |
|---|---|---|---|
| 42 | 0.147 | 0.477 | 1.0000 |
| 43 | 0.261 | 0.222 | 1.0000 |
| 44 | 0.123 | 0.308 | 1.0000 |
| 45 | 0.169 | 0.292 | 1.0000 |
| 46 | 0.322 | 0.368 | 1.0000 |
