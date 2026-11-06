# Replace, Don't Expand: Mitigating Context Dilution in Multi-Hop RAG via Fixed-Budget Evidence Assembly

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.10787"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.10787-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.10787](https://arxiv.org/abs/2512.10787) |
|:---|:---|
| **Domain** | Retrieval-Augmented Generation / Multi-Hop QA |
| **TL;DR** | SEAL-RAG repairs a fixed-size evidence buffer with entity-guided micro-queries and replacement, avoiding context dilution from add-only retrieval. |

## Summary

The paper studies multi-hop RAG under strict context budgets. It argues that adding more passages often dilutes the context with distractors, so a controller should repair the fixed evidence set instead. This workspace packages a local HotpotQA reproduction with a proposed controller, a Basic RAG baseline, loop-budget ablation support, offline data download, and reusable evaluation. The final accepted reproduction reaches `secondary_claims`: it covers HotpotQA fixed-budget results and the HotpotQA loop-budget ablation. A 2Wiki expansion was implemented as an exploratory path, but validation rejected it because the reproduced k=1 score was too far from the paper reference.

## Key results of the paper

- Paper Table 1 reports SEAL-RAG improves HotpotQA `k=1` answer correctness by 7 to 19 percentage points over the strongest baseline depending on GPT backbone.
- Paper Table 1 reports fixed-budget evidence precision near 86 to 91 percent for SEAL-RAG at `k=1`.
- Paper Table 2 reports SEAL-RAG improves HotpotQA `k=3` answer correctness while maintaining the fixed three-passage budget.
- Paper Table 5 reports a large first-repair gain in the HotpotQA `k=1` loop-budget ablation.
- Reproduced HotpotQA 1,000-example scores show SEAL-RAG improves `answer_supported` over Basic RAG at `k=1` (`37.4` vs `35.6`) and `k=3` (`69.9` vs `68.3`) while maintaining `fixed_k_compliance=100.0`.

## Run it

```bash
pip install sciworld
sw research 2512.10787 --mode innovate --agent claude-code
sw evaluate 2512.10787
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

