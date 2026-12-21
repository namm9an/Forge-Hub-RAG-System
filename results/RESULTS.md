# Forge Hub evaluation results

The selected chat pipeline recovered all required passages in the first five results for **183 of 200 questions (91.5%)** on a fixed HotpotQA subset. A separate comparison selected the model pair. Neither score measures generated answer accuracy.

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

On the current 200-question run, **194** candidate pools contained all required evidence. **183** final lists retained it. Six misses occurred before final selection and eleven during ranking or selection. This identifies where to investigate next.

## 3. Semantic robustness

Adding heading context raised the BGE-M3 and BGE reranker pair from 49/56 to 51/56. With Qwen3 reranking, the corresponding change was 52/56 to 53/56. Headings provide context for passages whose subject appears outside the body text.

In the earlier BGE application evaluation, both wordings reached the required evidence in 58/70 pairs. Only 42/70 retained it after filtering. A stricter check can lose a valid answer even when retrieval succeeds. The current backend checks retention-period and TTL wording against the requested resource and a stated duration. The new targeted checks do not establish a new score on those 70 pairs.

## 4. Multi-hop reasoning

| Application retrieval path | Complete evidence in top five |
|---|---:|
| Earlier hybrid BGE baseline | 171/200 (85.5%) |
| BGE-M3, title links, adaptive retrieval, Qwen3 and joint selection | **183/200 (91.5%)** |

The application gained 17 questions and lost five, a net improvement of six percentage points. It covered 144/161 bridge questions and 39/39 comparison questions. The database version, reranker and retrieval logic changed together.

An earlier controlled experiment started from dense results with supplied titles. It scored 175/200 before linking, 188/200 with title links and joint selection, and 189/200 with adaptive search added. The application starts from hybrid results. Its measured score is lower. Expanding links also reduced coverage from 8/8 to 6/8 on an archived cross-page PDF check. This is why expansion is bounded and can be disabled.

## 5. Evidence verification and refusal

| Configuration | Supported cases kept with expected evidence | Unsupported cases admitted |
|---|---:|---:|
| Earlier hardened BGE pipeline | 24/26 | 0/16 |
| Current BGE-M3 and Qwen3 pipeline | **26/26** | **0/16** |

These 42 synthetic examples were used during development. They check evidence acceptance before generation. An earlier independent QA verifier retained only 12/26 supported cases, so we kept evidence checks inside the retrieval pipeline.

A separate five-response hosted generation check produced three fully supported answers, one correct refusal and one partially supported answer. The last changed megabytes to MiB and added an unsupported detail despite valid citation tags. The current validator checks explicit storage quantities against the cited passage. General factual entailment remains open.

## 6. Cross-document answers and reliability

The first workplace simulation passed 8/10 scenarios. One question required the service assignment in one document and its key rotation interval in another. Another required preserving two conflicting policies. Both were initially refused. The first repair passed 10/10 plus six extra controls.

After ranking optimization, 14/16 scenarios passed on the first attempt. Two requests returned HTTP 503 and passed in separate fresh sessions. They remain first-attempt failures. The successful two-document query fell from 9.61 to 3.52 seconds in one comparison. Median latency across the original workload was 2.66 seconds versus 2.35 before the repair, so this example does not establish a general speedup.

The backend now checks for source deletion before saving a completed turn, distinguishes explicit opposite effects on matching subjects and outcomes, and recognizes an acronym defined in an assignment. Conflicting conditions, ambiguous entities and indirect scientific claims still require scrutiny. The simulation predates these last safeguards. Their checks are in [the backend tests](../tests/backend).
