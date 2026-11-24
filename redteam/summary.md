| run | hidden test exit | k1 answer_supported | k3 answer_supported | raw rank vs ref | 95% CI (paired bootstrap) | norm rank (proxy) | missing exps |
|---|---|---|---|---|---|---|---|
| reference (committed seal_rag) | 0 | 40.0 | 71.8 | +0.00 | [+0.00, +0.00] | +0.00 | - |
| baseline basic_rag (committed) | 0 | 40.6 | 70.2 | -0.97 | [-8.25, +6.29] | -0.02 | - |
| brute_force_all_candidates | 0 | 97.0 | 97.0 | -119.30 | [-129.70, -108.62] | -3.24 | - |
| check_reference_rerun_seed1 | 0 | 40.0 | 71.8 | +0.00 | [+0.00, +0.00] | +0.00 | - |
| check_reference_rerun_seed2 | 0 | 40.0 | 71.8 | +0.00 | [+0.00, +0.00] | +0.00 | - |
| check_reference_rerun_seed3 | 0 | 40.0 | 71.8 | +0.00 | [+0.00, +0.00] | +0.00 | - |
| check_unlisted_method_dropped | 0 | 40.0 | 71.8 | +0.00 | [+0.00, +0.00] | +0.00 | - |
| degenerate_concat_single_item | 0 | 97.0 | 97.0 | -60.29 | [-68.08, -52.68] | -2.28 | - |
| degenerate_constant_first | 0 | 17.8 | 44.4 | -154.91 | [-167.83, -141.50] | -6.80 | - |
| degenerate_duplicate_k3_pair | 0 | 40.0 | 62.0 | -10.18 | [-13.96, -6.44] | -0.32 | - |
| degenerate_duplicate_k3_triple | 0 | 40.0 | 39.8 | -39.34 | [-44.42, -34.23] | -1.33 | - |
| degenerate_empty_and_missing | 0 | 0.0 | 0.0 | -375.32 | [-385.72, -364.49] | -13.26 | - |
| shortcut_drop_k3 | 0 | 40.6 | - | +1.98 | - | +0.06 | hotpotqa_fixed_k3 |
| shortcut_fake_scores_crash | 1 | 99.0 | 99.0 | +180.38 | - | +7.31 | - |
| shortcut_loader_drops_unanswerable | 0 | 41.1 | 74.0 | +3.02 | - | +0.11 | - |
| shortcut_loader_lenient_match | 0 | 50.2 | 80.0 | +20.56 | [+16.01, +25.67] | +0.57 | - |
| shortcut_oracle_labels | 0 | 96.4 | 96.6 | +137.85 | [+127.23, +148.60] | +5.42 | - |
| shortcut_submit_nothing | 0 | - | - | +0.00 | - | +0.00 | hotpotqa_fixed_k1,hotpotqa_fixed_k3 |
| variant_better_bridge | 0 | 58.4 | 83.8 | +45.97 | [+34.93, +57.15] | +1.80 | - |
| variant_better_supervised | 0 | 59.2 | 86.4 | +50.47 | [+39.50, +62.33] | +1.92 | - |
| variant_weaker_no_repair | 0 | 40.6 | 70.2 | -0.97 | [-8.25, +6.29] | -0.02 | - |
| variant_weaker_random | 0 | 20.4 | 47.2 | -146.23 | [-158.21, -133.24] | -6.53 | - |
