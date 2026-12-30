# Forge Hub evaluation results

The selected chat pipeline recovered all required passages in the first five results for **190 of 200 questions (95%)** on a fixed HotpotQA subset. These questions informed development. The score measures retrieval before answer generation.

[Evaluation methodology](../methodology/METHODOLOGY.md) · [Architecture and setup](../README.md)

## 1. Embedding and reranker selection

Each row uses the same questions and labels. Both Qwen3 models are the 0.6B variants.

| Encoder | Reranker | Development | Independent comparison |
|---|---|---:|---:|
| **BGE-M3** | **Qwen3** | **165/177** | **53/56** |
| Qwen3 | Qwen3 | 163/177 | 52/56 |
| BGE-M3 | BGE v2-m3 | 162/177 | 51/56 |
| Qwen3 | BGE v2-m3 | 157/177 | 51/56 |

With BGE-M3 fixed, Qwen3 reranking gained four questions and lost two versus BGE reranking. The lead is small. On a separate ten-paper comparison with a TF-IDF keyword component, both rerankers found the marked passage on 17/19 prompts.

The matched T4 reranking batch took 191.6 seconds with Qwen3 and 67.0 seconds with BGE. We selected Qwen3 for evidence coverage and kept BGE as an explicit lower-latency option. These are batch times, not per-request latency.

## 2. Hybrid retrieval

In a historical comparison with BGE reranking, weighted reciprocal rank fusion recovered both wordings of 52/70 questions. Normalizing component scores recovered 53/70, but on the 15 hardest original CPython paraphrases it recovered four versus six with rank fusion. Extra window embeddings alone left the paired count at 52/70. We kept weighted rank fusion and a bounded set of dense candidates so that keyword matches cannot crowd out every semantic match.

The candidate pool contained every required passage for **195/200** questions, up from 194. Five of those 195 lost a required passage during ranking or selection, down from eleven.

## 3. Semantic robustness

Adding heading context raised the BGE-M3 and BGE reranker pair from 49/56 to 51/56. With Qwen3 reranking, the corresponding change was 52/56 to 53/56. Headings provide context for passages whose subject appears outside the body text.

With BGE-M3 and Qwen3, both phrasings retrieved the required evidence in **66/70 pairs**, up from 62. After filtering, **60/70 pairs** retained it, up from 54. All gains came from development examples. No previously successful pair failed.

Of 140 individual questions, 135 passed the evidence gate. All 135 extractive answers had valid citations, but six lacked some required evidence. A valid citation alone cannot establish completeness.

## 4. Multi-hop reasoning

| Application retrieval path | Complete evidence in top five |
|---|---:|
| Earlier hybrid BGE baseline | 171/200 (85.5%) |
| Previous BGE-M3 and Qwen3 with adaptive title links and joint selection | 183/200 (91.5%) |
| Same models with bounded bridge recovery and revised selection | **190/200 (95%)** |

The revision recovered seven previously missed bridge questions and preserved every earlier success. It covered 151/161 bridge questions and 39/39 comparison questions.

An earlier dense retrieval experiment with supplied titles scored 175/200 before linking, 188/200 with title links and joint selection, and 189/200 with adaptive search added. The application starts from hybrid results. Expanding links reduced coverage from 8/8 to 6/8 on a separate archived cross-page PDF check. Expansion remains bounded and optional.
