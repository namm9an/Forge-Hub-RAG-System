# Forge Hub RAG results

The historical baseline indexes PDFs with MPNet embeddings and PostgreSQL full-text search. Weighted reciprocal rank fusion combines dense and lexical ranks. FlashRank reranks the deduplicated union of the top 10 fused and top 10 dense candidates. The evidence gate selects passages for cited generation or returns a refusal.

## Technical PDF retrieval (MPNet and FlashRank)

| Dataset | Answerable questions | Recall@5 | MRR |
| :--- | ---: | ---: | ---: |
| Labeled questions from the CPython 3.11.9 documentation PDFs | 150 | **72.5%** | **0.663** |
| Independent technical holdout | 50 | **68.0%** | **0.478** |

The holdout uses passages from the GNU sed manual, RFC 9111, and NIST SP 330. The two technical cohorts also supplied 25 unanswerable questions for live generation. Forge Hub refused all 25. [CPython PDF archive](https://www.python.org/ftp/python/doc/3.11.9/python-3.11.9-docs-pdf-a4.zip)

## Encoder and reranker comparison

We rebuilt the index after correcting chunk boundaries that could emit a duplicate suffix. We compared five configurations on 130 CPython development questions and 33 questions from two other PDFs, [RFC 9111](https://www.rfc-editor.org/rfc/rfc9111) and [NIST SP 330](https://doi.org/10.6028/NIST.SP.330-2019). These two documents also appeared in the earlier technical holdout. The 33 questions cover a subset of that collection.

| Encoder | Candidate pool | Reranker | CPython evidence Recall@5 | CPython MRR | Other PDFs evidence Recall@5 | Other PDFs MRR |
|---|---|---|---:|---:|---:|---:|
| MPNet | Hybrid | FlashRank | 83.46% | 0.7040 | 69.70% | 0.4672 |
| MPNet | Hybrid | BGE | 86.54% | 0.7955 | 66.67% | 0.5952 |
| MPNet | Dense 20 | BGE | 87.31% | 0.8064 | 66.67% | 0.5997 |
| BGE-M3 | Dense 20 | BGE | **88.85%** | **0.8087** | 78.79% | 0.6140 |
| BGE-M3 | Hybrid | BGE | **88.85%** | 0.8035 | **81.82%** | **0.6377** |

Hybrid pools combine the ten highest weighted RRF results with the ten highest dense results and remove duplicates. Dense 20 takes the twenty closest embeddings. We scored the same questions with a 512-token reranker input limit. BGE denotes `BAAI/bge-reranker-v2-m3`.

For question $q$, let $G_q$ be its required evidence spans and $C_q$ the spans covered by the first five ranked passages. Evidence Recall@5 averages $|G_q \cap C_q| / |G_q|$ across questions. Overlapping chunks containing the same span count once. MRR uses the full ranked shortlist before application-level duplicate suppression. These are offline retrieval measurements. The earlier technical results use chunk labels and a different cohort.

The hybrid BGE pair found evidence in the first five for **27/33** questions, compared with **23/33** for the MPNet and FlashRank baseline. It gained seven and lost three. The improvement came from RFC 9111 (9 to 14 hits out of 18), while NIST moved from 14 to 13 out of 15. The exploratory paired difference in evidence Recall@5 was +12.12 percentage points (95% bootstrap interval −6.06 to +30.30, 10,000 resamples, seed 6585). On CPython the difference was +5.38 points (95% interval +0.77 to +10.77).

The reranker-only comparison raised first-place hits from 10 to 17 on the 33 questions but reduced top-five hits by one. Forge Hub now defaults to [both BGE models](../scripts/DB_SETUP.md#model-selection-and-upgrades) with hybrid retrieval. FlashRank still scores evidence for refusals and provides fallback ranking. The comparison measures retrieval only. The earlier refusal and generation results apply to the baseline.

## Paired technical questions

We compared the same BGE hybrid pipeline with and without technical search terms on 70 pairs of questions. Each pair asks for the same evidence in two ways. A success requires **every required passage group** in the top five. A pair succeeds only when both versions succeed.

| Search input | Direct | Reworded | Both |
|---|---:|---:|---:|
| Original wording | 66/70 | 58/70 | 54/70 |
| Original wording with technical search terms | 66/70 | 62/70 | 58/70 |

Four reworded questions improved and none regressed on this set. The remaining eight pairs where only the direct version succeeded illustrate the limits of the vocabulary rules. The questions informed development, so this is a regression check. It does not establish general accuracy or test generated answers.

The local replay rebuilt BGE-M3 vectors for 539 passages from the CPython, RFC 9111 and NIST collections. We used the same corrected labels and saved PostgreSQL keyword orders in both runs. We used half precision for local GPU inference and normalized the vectors in single precision. Of 149 distinct ranking inputs, 134 reused a saved BGE order with the same question, model revision and candidate set. The other 15 were scored again. The benchmark stops before answer filtering and generation. The original fixtures and raw rankings remain local.

## Full document checks

The local API indexed five complete PDFs across three sessions, covering 257 pages and 820 chunks. We tested 26 questions with history disabled and the BGE threshold set to 0.55. The API used cached vectors matched to the extracted text. We reran the affected questions after adjusting search terms and comparison handling. These are development checks on a small sample.

| Check | Result |
|---|---|
| Direct technical questions | 8/8 retrieved the expected page and phrases |
| Reworded versions | 6/8 met the same criterion |
| Unsupported questions | 5/5 refused with no sources |
| Comparisons of two papers | 2/2 cited both papers and distinguished an alternative explanation from a contradiction. 1/2 matched both predefined pages |
| Two control questions | 2/2 retrieved the expected passages without a conflict warning |
| Additional model-size question | 0/1 matched the specified page |

The two rewording misses involved grouping tasks by difficulty and excluding draws from a win rate. Manual review found the same claim on another page for the missed comparison and the additional model-size question. We retained the original page labels. These checks measure retrieved evidence and refusals. They do not measure the accuracy of generated answers or general scientific contradiction detection.

A separate integration test uses two documents with different return periods. It requires both citations, an ambiguous answer and exclusion of a third document from a different session.

### Local generation check

With a local Qwen3.5 0.8B model and a synthetic two-page PDF, one regular response and one streamed response contained the correct fact and exact citation. A third, unsupported question was refused. All three exchanges were saved. Earlier attempts missed citations or refused a supported question. The successful run used revised instructions and rephrased one question. This checks the response paths with one local model. Hosted providers were outside this test.

## BGE evidence checks

With BGE-M3 and BGE reranker v2-m3, the local API indexed synthetic PDFs in
PostgreSQL and returned extracts or refused. All 48 requests used the BGE
reranker. FlashRank supplied the evidence scores. These checks measure
retrieval and refusal behavior without a generation provider.

| Synthetic cases | Evidence recovered | Unsupported questions refused |
|---|---:|---:|
| Threshold development, 20 answerable and 10 unsupported | 23 of 26 labeled facts | 10 of 10 |
| Fresh check, six questions with two wordings each and six unsupported | 11 of 12 questions with the required source and fact | 6 of 6 |

On the development cases, increasing the dense threshold from 0.35 to 0.55
raised average context precision from 43.08% to 85% and refusals from nine
to ten. It also cost one recovered fact. The fresh check used 0.55 without
retuning. One paraphrase about free admission produced a false refusal.
These small samples do not establish a general refusal rate.

## Public benchmarks (MPNet and FlashRank)

| Benchmark and evaluated scope | Top-five evidence-page hit rate | Evidence-page Recall@5 | Page MRR@5 |
| :--- | ---: | ---: | ---: |
| FinanceBench, 150 questions across 84 complete filings and 12,013 pages in one index | 24.7% | 22.3% | 0.162 |
| MMLongBench-Doc, 19 questions across three complete PDFs and 169 pages, indexed per document | 56.3% | 37.0% | 0.263 |

- **FinanceBench** used revision `cc39aeb4afdf33909ee1412188bf89035950c2eb`. Live generation produced 16 correct, fully supported answers out of 81 evaluated questions. [FinanceBench dataset](https://huggingface.co/datasets/PatronusAI/financebench)
- **MMLongBench-Doc** used revision `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384`. Live generation produced four correct, fully supported answers out of 16 answerable questions and correctly refused all three unanswerable questions. Retrieval metrics use the 16 answerable questions. [MMLongBench-Doc dataset and repository](https://github.com/mayubo2333/MMLongBench-Doc)

## Baseline methodology

- Index the source PDFs using the application parser, 350-token chunk limit, `all-mpnet-base-v2`, PostgreSQL 16, and pgvector. Use RRF with `k=60` and dense/sparse weights `0.6/0.4`, followed by FlashRank TinyBERT at 512 tokens.
- Score technical questions against labeled chunks and public benchmarks against labeled PDF pages. Recall@5 averages the fraction of required chunks or pages found in the first five retrieved chunks. Hit rate counts questions with at least one matching page. MRR averages the inverse rank of the first relevant result, with misses scored as zero.
- Generate live answers from admitted evidence using Groq GPT-OSS 120B and the configured Gemini fallback. Judge answer correctness against the reference and check support for each claim against the cited evidence. Count refusals in the answerable-question denominator.

Groq rate limits capped live FinanceBench coverage at 81 of the 150 retrieval questions.

## Reproduce

Run these commands from the repository root with the backend dependencies installed and `FORGE_HUB_TEST_DATABASE_URL` pointing to a disposable loopback pgvector database.

```bash
python -m pytest -q -c apps/backend/pyproject.toml -p tests.backend.conftest tests/rag_eval --ignore=tests/rag_eval/test_regression.py --run-postgres
python -m pytest -q -c apps/backend/pyproject.toml tests/rag_eval/test_regression.py
python tests/rag_eval/financebench_eval.py --full-documents --output tests/rag_eval/results/financebench.json
```

The FinanceBench evaluation fetches inputs from the pinned revision and writes its output locally. To run the technical retrieval regression, provide the local `golden.jsonl`, `golden_labels.json`, and `baseline.json` under `tests/rag_eval/`.
