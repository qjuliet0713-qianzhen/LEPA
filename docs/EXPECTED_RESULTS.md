# Expected results

The locked five-seed results below are the paper values (mean ± sample standard
deviation, in percent). Small differences can arise from CUDA kernels, package
versions, or a newly generated LLM cache.

| Dataset | Stage-I AUC | Stage-I AP | LEPA AUC | LEPA AP |
|---|---:|---:|---:|---:|
| Cora | 78.84 ± 0.41 | 33.98 ± 0.66 | 80.96 ± 0.75 | 34.51 ± 0.57 |
| Pubmed | 82.42 ± 0.32 | 39.06 ± 0.25 | 82.48 ± 0.32 | 40.21 ± 0.20 |
| History | 80.12 ± 0.10 | 41.77 ± 0.15 | 81.25 ± 0.12 | 43.93 ± 0.40 |
| ogbn-Arxiv | 84.75 ± 0.05 | 50.46 ± 0.07 | 87.21 ± 1.02 | 54.19 ± 0.03 |

Evaluation labels are used only by `python -m lepa evaluate`. They do not enter
acquisition, alignment, checkpoint selection, or conservative readout.
