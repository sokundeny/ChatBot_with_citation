# Retrieval evaluation: TF-IDF, BM25, dense and hybrid search

Run of 2026-12-22, saved in `reports/results/2026-12-22_083815_files.json`.

## Summary

- **Dense and hybrid search are clearly better than TF-IDF and BM25** at ranking the right passage
  (MRR@10 0.508 and 0.494, against 0.359 and 0.394).
- **Hybrid is not better than dense alone** on these questions (p = 0.67).
- **BM25 scores higher than TF-IDF**, but the difference is not statistically significant with 56 questions.

## Setup

**Collection.** 355 quantum physics papers from arXiv, split into 13,991 chunks of at most 200 words.
Every method searches the same chunks.

**Questions.** 56 questions, each written for one chunk of a different paper; that chunk is the only right answer.
32 are *keyword* questions, using the paper's own terms. 24 are *paraphrase* questions, using other words.

**Methods.**

| Method | How it ranks chunks |
| --- | --- |
| TF-IDF | Cosine similarity of TF-IDF vectors; tf = count / chunk length, idf = ln(1 + N / df) |
| BM25 | Okapi BM25 with k1 = 1.5, b = 0.75 |
| Dense | Cosine similarity of `BAAI/bge-small-en-v1.5` embeddings, compared with every chunk |
| Hybrid | Reciprocal Rank Fusion of the top 50 BM25 and top 50 dense results, k = 60, equal weights |

TF-IDF and BM25 use the same tokens (stop words removed, Snowball stemming). No parameter was tuned on these questions.

**Metrics.** Each question has one right chunk, so Hit@k is the same as Recall@k, and Precision@k is Hit@k / k.

| Metric | Meaning |
| --- | --- |
| Hit@k | Share of questions whose right chunk is in the top k; the chatbot reads the top 6 |
| MRR@10 | Average of 1 / rank of the right chunk, 0 if it is not in the top 10 |
| nDCG@10 | Average of 1 / log2(rank + 1), 0 if it is not in the top 10 |
| Paper@k | Share of questions with any chunk of the right paper in the top k |

## Results

All 56 questions (best value in bold):

| Method | Hit@1 | Hit@3 | Hit@6 | Hit@10 | MRR@10 | nDCG@10 | Paper@1 | Paper@6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF | 0.286 | 0.429 | 0.500 | 0.536 | 0.359 | 0.401 | 0.804 | 0.946 |
| BM25 | 0.286 | 0.464 | 0.571 | 0.607 | 0.394 | 0.446 | 0.857 | 0.946 |
| Dense | **0.393** | 0.554 | **0.643** | **0.786** | **0.508** | **0.573** | **0.893** | 0.964 |
| Hybrid | **0.393** | **0.571** | **0.643** | 0.750 | 0.494 | 0.555 | 0.875 | **0.982** |

By question type:

| Method | Keyword Hit@6 | Keyword MRR@10 | Paraphrase Hit@6 | Paraphrase MRR@10 |
| --- | --- | --- | --- | --- |
| TF-IDF | 0.594 | 0.468 | 0.375 | 0.212 |
| BM25 | 0.719 | 0.497 | 0.375 | 0.258 |
| Dense | **0.781** | **0.652** | **0.458** | 0.315 |
| Hybrid | **0.781** | 0.627 | **0.458** | **0.317** |

## Are the differences real?

Paired tests over the 56 questions (`scripts/compare_methods.py`). The confidence interval comes from a paired
bootstrap and p from a paired randomization test. "Better / worse" counts the questions where the second method
ranked the right chunk higher / lower.

| Comparison | MRR@10 difference | 95% interval | p | Better / worse | Significant? |
| --- | --- | --- | --- | --- | --- |
| TF-IDF → BM25 | +0.036 | −0.027 to +0.102 | 0.287 | 13 / 4 | No |
| TF-IDF → Dense | +0.149 | +0.051 to +0.249 | 0.005 | 26 / 6 | Yes |
| BM25 → Dense | +0.113 | +0.038 to +0.192 | 0.006 | 23 / 7 | Yes |
| BM25 → Hybrid | +0.099 | +0.049 to +0.155 | < 0.001 | 22 / 3 | Yes |
| Dense → Hybrid | −0.014 | −0.074 to +0.047 | 0.671 | 13 / 14 | No |

The three significant results stay significant after a Bonferroni correction for five comparisons (p < 0.01).
On Hit@6 only TF-IDF → Dense has p below 0.05 (0.022), and it does not survive that correction.

## Discussion

- **TF-IDF and BM25.** Both match words only. BM25's gain in Hit@6 is all on keyword questions (0.594 to 0.719);
  on paraphrase questions both are at 0.375. A likely reason is that BM25 limits the effect of repeated words and
  normalizes chunk length differently, but this was not tested separately.
- **Dense.** It compares meaning, so it can find a chunk that uses other words. In q41 the right chunk moves from
  rank 10 with BM25 to rank 1. It is also ahead on keyword questions, so its advantage is not only paraphrases.
- **Hybrid.** Fusion both helps and hurts. In q05 neither search has the chunk in its top 10, but hybrid puts it at
  rank 8. In q18 dense has it at rank 2, BM25 does not have it in its top 10, and hybrid drops it out of the top 10.
  Equal weights let the weaker BM25 list push down good dense results.
- **Right paper, wrong passage.** Every method finds the right paper in the top 6 for about 95% of questions or more,
  but the exact chunk for only 50% to 64%. Choosing the passage inside a paper is the harder part here.

## Limits

- 56 questions is a small set: one question changes Hit@k by 1.8 percentage points.
- Only one chunk counts as right. Neighbouring chunks overlap, and another chunk may also answer the question, so
  Hit@k is probably too low for all methods.
- The questions were written after reading the chunks, so they may share more words with them than real users' questions.
- This measures search only, not the quality of the chatbot's answers or citations.

## Run it again

```powershell
python scripts/index_tfidf.py --build
python scripts/evaluate.py
python scripts/compare_methods.py
```
