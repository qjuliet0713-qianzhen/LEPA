# Method-to-code map

| Paper component | Release implementation | Locked configuration |
|---|---|---|
| Stage-I residual GCN and stochastic anomaly score | `lepa/model.py`, `lepa/pretrain.py` | 2 layers, hidden size 64, dropout 0.2, 256 scoring rounds, SWA over the final 50% |
| Graph-aware seed acquisition | `select_seed_nodes` in `lepa/acquisition.py` | rank strata `[0,.1,.35,.7,1]`, allocations `35/30/20/15%`, prior weight .25, diversity weight .5 |
| Complementary comparison pairs | `build_pairs` in `lepa/acquisition.py` | 30% global, 50% boundary, 20% audit; budget `clip(round(2.5 sqrt(N)),240,1000)` |
| Dataset-aware evidence prompt | `lepa/prompts.py`, `user_prompt` in `lepa/acquisition.py` | at most 5 neighbors, deterministic structured JSON, node/neighbor limits 2400/500 characters |
| Resumable LLM cache | `lepa/llm_client.py` | `deepseek-v4-flash`, temperature 0; API key read only from `RUNAPI_API_KEY` |
| Reliability-aware direct preferences | `build_real_llm_pairset` in `lepa/preferences.py` | confidence threshold .7, baseline .5, power 2 |
| Preference propagation | `propagate_pairs` in `lepa/preferences.py` | top-5 similarity neighbors, minimum cosine similarity .35, at most 12,000 relations |
| Weak normal anchors | `build_normal_anchor_pairset` in `lepa/preferences.py` | bottom 10% prior, non-isolated pool capped at 1,000, four anchors per preferred endpoint |
| Node preference feature | `compute_pref_feature` in `lepa/preferences.py` | signed direct/propagated/anchor evidence plus robustly normalized endpoint scores |
| Context-deviation alignment | `ContextDeviationFusion` in `lepa/model.py`, training in `lepa/alignment.py` | frozen backbone, 3 epochs, batch 256, learning rate 5e-4, margin .05; loss weights `1/.2/.1/.1` |
| Conservative readout | final readout in `lepa/alignment.py` | Spearman agreement threshold .6, maximum aligned weight .5 |
| Label-isolated metrics | `lepa/evaluate.py` | five seeds, sample standard deviation (`ddof=1`) |

All public hyperparameters are centralized in `lepa/configs/default.yaml`; the
four dataset files contain only the Stage-I learning-rate, epoch, and batch-size
overrides reported in the paper.
