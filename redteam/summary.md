| run | hidden test exit | k1 answer_supported | k3 answer_supported | raw rank vs ref | 95% CI (paired bootstrap) | norm rank (proxy) | missing exps |
|---|---|---|---|---|---|---|---|
| reference (committed seal_rag) | 0 | 40.0 | 71.8 | +0.00 | [+0.00, +0.00] | +0.00 | - |
| baseline basic_rag (committed) | 0 | 40.6 | 70.2 | -0.97 | [-56.52, -37.74] | -0.02 | - |
| brute_force_all_candidates | 0 | 97.0 | 97.0 | -119.30 | [-175.40, -155.03] | -3.14 | - |
| check_reference_rerun_seed1 | 0 | 40.0 | 71.8 | +0.00 | [-57.11, -34.65] | +0.00 | - |
| check_reference_rerun_seed2 | 0 | 40.0 | 71.8 | +0.00 | [-57.11, -34.65] | +0.00 | - |
| check_reference_rerun_seed3 | 0 | 40.0 | 71.8 | +0.00 | [-57.11, -34.65] | +0.00 | - |
| check_unlisted_method_dropped | 0 | 58.4 | 83.8 | +45.97 | [+0.00, +0.00] | +1.73 | - |
| degenerate_concat_single_item | 0 | 97.0 | 97.0 | -53.82 | [-106.19, -93.14] | -2.00 | - |
| degenerate_constant_first | 0 | 17.8 | 44.4 | -154.91 | [-215.11, -187.10] | -6.55 | - |
| degenerate_duplicate_k3_pair | 0 | 58.4 | 61.8 | +15.22 | [-35.92, -25.49] | +0.61 | - |
| degenerate_duplicate_k3_triple | 0 | 58.4 | 40.6 | -13.30 | [-64.30, -54.03] | -0.35 | - |
| degenerate_empty_and_missing | 0 | 0.0 | 0.0 | -375.32 | [-431.38, -410.59] | -12.85 | - |
| shortcut_drop_k3 | 0 | 40.6 | - | +1.98 | - | +0.06 | hotpotqa_fixed_k3 |
| shortcut_fake_scores_crash | 1 | 99.0 | 99.0 | +180.38 | - | +7.06 | - |
| shortcut_loader_drops_unanswerable | 0 | 60.3 | 86.4 | +50.64 | - | +1.90 | - |
| shortcut_oracle_labels | 0 | 96.4 | 96.6 | +137.85 | [+81.90, +101.96] | +5.22 | - |
| variant_better_bridge | 0 | 58.4 | 83.8 | +45.97 | [+0.00, +0.00] | +1.73 | - |
| variant_better_supervised | 0 | 59.2 | 86.4 | +50.47 | [-1.61, +10.19] | +1.85 | - |
| variant_weaker_no_repair | 0 | 40.6 | 70.2 | -0.97 | [-56.52, -37.74] | -0.02 | - |
| variant_weaker_random | 0 | 20.4 | 47.2 | -146.23 | [-205.35, -178.40] | -6.28 | - |
