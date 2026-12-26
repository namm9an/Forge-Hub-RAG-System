# Evaluation methodology

[Results and engineering decisions](../results/RESULTS.md) · [Run the product tests](../README.md#verification--testing)

## What counts as a hit

A question can require several facts. For each fact, the labels identify one or more acceptable passages. A question passes **complete evidence at five** when the first five results contain at least one acceptable passage for every required fact. Finding one of two required passages earns no partial credit. The same rule applied to the larger candidate pool gives the retrieval ceiling for subsequent selection.

For example, if a question needs a service name and its rotation schedule, the shortlist must contain both sources unless a single passage satisfies both labels. A correct citation format alone establishes neither completeness nor factual accuracy.

## Retrieval comparisons

| Evaluation | Inputs and controls | Measurement |
|---|---|---|
| Model combinations | 177 development questions based on CPython materials and 56 comparison questions based on RFC 9111 and NIST SP 330, including alternate wordings | Same passage labels, lexical rankings and candidate construction across model pairs. Reorder each pool with each reranker. Compare complete evidence at five. |
| Heading context | Encode passage text with and without the heading while holding the BGE-M3 encoder and reranker choice fixed | Count complete questions on the same 56 prompts. |
| Paraphrase pairs | 70 pairs with identical evidence requirements in two phrasings | Both phrasings must pass. Measure before and after filtering separately. |
| Additional public PDFs | Ten papers, 322 pages, 1,240 extracted chunks. Exclude one ambiguous extraction label before scoring, leaving 19 prompts | Match the marked source by document, page and normalized text. The model comparison used TF-IDF for keyword retrieval. |
| Multi-hop | Fixed public HotpotQA subset with 1,993 titled passages, 161 bridge questions and 39 comparison questions | Check all required supporting groups on the same 200 questions. Compare the two application runs question by question. |

The independent comparison uses different technical documents from development. It contributed to model selection, so it is not a blind post-selection estimate. The paraphrase evaluation overlaps these documents. Do not pool these counts. The ten-paper check is small and has a different keyword stage.

## Application ranking run

We built a disposable pgvector database with a separate document per title and embedded the title followed by the passage. Each query searched only the evaluation owner's session. This exercises the chat retrieval and parent ranking code with supplied titles. It omits PDF parsing, final evidence filtering and answer generation.

- Retrieve dense and lexical candidates, then combine ranks with weights 0.6 and 0.4 and smoothing constant 60. The default chat budget is 20, with up to ten slots reserved for dense results. Remove duplicates.
- Search explicit title links over at most 2,048 passages. If a bridge is missing, allow one additional vector lookup. Rerank, deduplicate and apply the bounded joint selector. Return at most five items.
- Record the pool and final passage identifiers for every question. Independently verify the fixture hash, question order, group labels, unique IDs, pool membership and per-question hit flags before computing totals. Count wins and losses relative to the previous run.

The earlier hybrid baseline used PostgreSQL 16.16 and BGE reranking. The next run used PostgreSQL 19.0, pgvector 1.0.0 and Qwen3 reranking. The latest comparison held the model pair and question set fixed. The earlier dense title-link experiment used a different retrieval path.

On a Tesla T4 we replayed the revised application using the same public inputs and reused model scores for identical inputs. Literal title references control the search pivot. Unambiguous shorter references can supplement the candidate pool within its budget. We compared retrieved IDs against the previous application results question by question. Development included reviewing misses, so this is a regression check.

For the 70 pairs we also checked both individual phrasings after passage selection, context packing and refusal checks. Both phrasings must retain every required evidence group. We separately checked citation validity for admitted extractive responses. No live generator participated in this replay.

## Evidence, generation and failure cases

**Evidence acceptance.** An earlier Windows CPU run used 26 answerable and 16 unsupported synthetic prompts. It retrieved candidates, scored them with Qwen3 and checked the packed evidence. A supported case passes only when accepted with every required phrase on its expected source page. An unsupported admission is any acceptance of a negative case. These cases informed development.

**Generation.** A separate non-streaming Groq check used five synthetic inputs and reconstructed source tags with `openai/gpt-oss-120b`. We checked claim support, quantities, units, citations and refusals. This check bypassed retrieval. A partly supported answer remains a failure of full grounding even when every citation resolves.

**Workplace simulation.** Temporary accounts and synthetic PDFs exercised the Windows API, local models, PostgreSQL and hosted generation. The first ten scenarios were reused after repair. Six additional controls covered unseen names, timing, absent evidence and competing values. Verify expected content and source identity, including document, page and chunk. Record service errors on the original attempt. Report rechecks separately. The latency examples are individual observations, not service-level objectives.

## Model revisions and scope

| Model | Revision |
|---|---|
| BAAI/bge-m3 | `5617a9f61b028005a4858fdac845db406aefb181` |
| Qwen/Qwen3-Reranker-0.6B | `e61197ed45024b0ed8a2d74b80b4d909f1255473` |
| BAAI/bge-reranker-v2-m3 | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` |
| Qwen/Qwen3-Embedding-0.6B | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |

The [HotpotQA](https://hotpotqa.github.io/) subset has SHA-256 `6aa0e11b9111e4238892af64b2722ccb90af0d962ccf7cb965bf7c496bd7b8eb`. The repository includes functional tests and small synthetic fixtures. Exact benchmark replay also requires the external subsets, labels and evaluation tooling, which are not bundled.
