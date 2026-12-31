# Detailed AMTC experiments

[← Project overview](../README.md)

Experimental detail for the final manuscript and the historical experiments. Saved results are reported, not independently retrained.

## Final manuscript: official Arabic ASTC experiment

The paper's primary Arabic evaluation uses the [Arabic Sentiment Twitter Corpus (ASTC) originally distributed on Kaggle by mksaad](https://www.kaggle.com/datasets/mksaad/arabic-sentiment-twitter-corpus). The notebooks load the ASAS AI mirror of this dataset. The evaluation preserves the official ASTC test file and uses a fixed split seed of 42 and training seeds 42, 123, and 2026.

**Source notebook:** [AMTC_Arabic_Official_3Seeds.ipynb](../AMTC_Arabic_Official_3Seeds.ipynb). The original code and saved run outputs include the full official test and the deduplicated secondary evaluation. The notebook also contains a small smoke test; use the full run for manuscript results. The [V4.1 development notebook](../AMTC_Arabic_V4_1_Verified_Full_OOV_Drive.ipynb) remains separately available.

| Partition | Rows |
| --- | ---: |
| Raw official training file | 45,275 |
| Cleaned training/development pool | 25,664 |
| Model training | 19,503 |
| Validation | 2,053 |
| Calibration fit | 1,027 |
| Classification threshold tuning | 1,027 |
| Router fit | 1,027 |
| Routing tuning | 1,027 |
| Official test (primary) | 11,520 |
| Official deduplicated test (secondary) | 8,585 |

The training file was cleaned of conflicting labels, duplicated and near-duplicated texts, then exact and near overlap with the official test; the primary test file stays intact. Model selection is performed on development data, not test. The paper compares the morphology LSTM, character LSTM, MARBERT and two adaptive routing modes. Nominal tuning budgets are 20% (AMTC-E) and 45% (AMTC-P), not guaranteed test invocation caps.

**Official test results** (mean ± sample SD across three training seeds):

| Model | Macro F1 (%) | MARBERT calls (%) |
| --- | ---: | ---: |
| Character LSTM | 60.12 ± 1.52 | 0 |
| Morphological LSTM | 65.19 ± 0.98 | 0 |
| MARBERT | 73.53 ± 0.10 | 100 |
| AMTC-E | 68.40 ± 1.05 | 19.41 ± 1.74 |
| AMTC-P | 70.63 ± 0.61 | 39.86 ± 2.74 |

The official Arabic timing summary reports 5.37 ms/text for AMTC-E, 5.81 for AMTC-P and 2.70 for MARBERT on Tesla T4. Reduced calls do not imply a speedup.

### Archived evidence and validation

The original aggregate result files are available in the joint project's companion repository at a pinned commit: [per-seed metrics](https://github.com/sanabelgazzar49-lab/AMTC-Sentiment-Analysis/blob/18d5617b460683705d1e5efabece6c0f3f0af91e/ALL_SEEDS_metrics.csv), [mean/SD summary](https://github.com/sanabelgazzar49-lab/AMTC-Sentiment-Analysis/blob/18d5617b460683705d1e5efabece6c0f3f0af91e/SUMMARY_mean_std.csv), [latency](https://github.com/sanabelgazzar49-lab/AMTC-Sentiment-Analysis/blob/18d5617b460683705d1e5efabece6c0f3f0af91e/SUMMARY_latency.csv), [cleaning log](https://github.com/sanabelgazzar49-lab/AMTC-Sentiment-Analysis/blob/18d5617b460683705d1e5efabece6c0f3f0af91e/cleaning_log.csv), and [overlap audit](https://github.com/sanabelgazzar49-lab/AMTC-Sentiment-Analysis/blob/18d5617b460683705d1e5efabece6c0f3f0af91e/overlap.json). They are referenced rather than duplicated here.

Save the first two CSVs locally and run:

```bash
python verify_official_arabic.py ALL_SEEDS_metrics.csv SUMMARY_mean_std.csv
```

This read-only checker recomputes accuracy and Macro F1 from per-seed confusion matrices, verifies all 12 model/cohort rows and the three seeds in Tables VII–VIII, and checks mean/sample SD and routing rates. It passed 212 numeric assertions on the archived CSVs and rejects a deliberately altered metric. This verifies the consistency of the stored results. For end-to-end reproduction, use the experiment-specific training notebook, source data, split artifacts and matching checkpoints.

The [side-by-side Arabic comparison](../README.md#arabic-v41-development-experiment-vs-official-three-seed-evaluation) in the project overview summarizes the two cohorts. Additional development experiments are documented separately below, with their own evaluation cohorts.


## English experiments

Research code for binary Twitter sentiment classification using adaptive, selective Transformer inference. The objective is to study the trade-off between classification performance and inference cost, not to claim the highest standalone classification score.

## Method

A word-level LSTM provides the first prediction. A complementary character-level LSTM is invoked for higher-risk examples; BERT is used when routing policies warrant escalation. Platt scaling and decision thresholds are fitted on separate development splits. The two operating modes, AMTC-E and AMTC-P, target BERT routing budgets of 20% and 50% on the tuning split; these are not hard guarantees on unseen domains.

The experiments compare original and general preprocessing, with and without WordNet-based out-of-vocabulary recovery. Fixed-policy and retuned-policy results are distinguished. The BERT epoch is chosen on validation data from epochs 2–4; both preprocessing variants selected epoch 4. Epochs 3–4 continue the earlier training schedule rather than representing independently trained runs.

## Data and evaluation

- **Sentiment140:** original 1.6 million weakly labeled English tweets; 1,574,062 retained after preprocessing and filtering. The internal test has 88,174 examples. Training corpus distribution: [Kaggle — Sentiment140 training CSV](https://www.kaggle.com/datasets/kazanova/sentiment140); the notebook reads the saved CSV from Google Drive. [Stanford — original archive and official manual test](https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip). See the English data sources section below.
- **TweetEval sentiment:** external official test split; neutral texts excluded and exact overlap audited. Primary external evaluation: 6,345 binary examples.
- **Official Sentiment140 manual benchmark:** separate 359-example binary subset of the 498 official examples; 358 after exact overlap removal and 352 after normalized-overlap exclusion.

The seven internal subsets are mutually disjoint according to exact and grouped hashes in the notebook's saved audit.

| Split                           | Rows      |
| ------------------------------- | --------- |
| Train                           | 1,279,580 |
| Validation                      | 73,764    |
| Calibration fit                 | 29,471    |
| Classification threshold tuning | 29,468    |
| Routing fit                     | 29,581    |
| Routing tuning                  | 44,024    |
| Internal test                   | 88,174    |

## Selected reported results

Values below are transcribed from the completed notebook outputs, not newly reproduced. Each row specifies its dataset and arm; different rows must not be treated as a controlled cross-cohort comparison.

| Evaluation                             | Arm / preprocessing | System          | Macro F1 | BERT invocation |
| -------------------------------------- | ------------------- | --------------- | -------- | --------------- |
| Sentiment140 internal (88,174)         | E0 / original       | AMTC-E          | 86.0693% | 20.0218%        |
| Sentiment140 internal (88,174)         | E0 / original       | AMTC-P          | 87.0620% | 48.4757%        |
| TweetEval exact-decontaminated (6,345) | E0 / original       | AMTC-E          | 67.6315% | 36.9740%        |
| TweetEval exact-decontaminated (6,345) | E2 / general        | AMTC-E          | 69.3820% | 40.0630%        |
| TweetEval exact-decontaminated (6,345) | E2 / general        | AMTC-P          | 71.7847% | 83.7510%        |
| TweetEval exact-decontaminated (6,345) | General             | BERT standalone | 71.8376% | 100%            |
| Official Sentiment140 binary (359)     | E0 / original       | AMTC-E          | 84.6563% | 20.8914%        |
| Official Sentiment140 binary (359)     | Original            | BERT standalone | 84.9066% | 100%            |
| Official Sentiment140 binary (359)     | E2 / general        | AMTC-E          | 86.5920% | 20.6128%        |
| Official Sentiment140 binary (359)     | General             | BERT standalone | 85.4746% | 100%            |

On the external resource benchmark, the original E0 AMTC-E achieved a reported 2.208× speedup versus BERT (0.3230 vs 0.7133 ms/text) on the same benchmark sample and device. External rates exceed the tuning budgets under domain shift. OOV recovery can raise latency and may reduce external performance. The small official benchmark has substantial statistical uncertainty.

## Source notebook

[datatw_ai_english.ipynb](../datatw_ai_english.ipynb) contains the final source for model training, calibration, routing, WordNet recovery, internal and external evaluation, paired statistics, resource benchmarks, figures, official frozen-model benchmark, and supplementary error analysis.

The public edition removes stored notebook outputs (which include raw tweet examples), the author's Drive cleanup cell, and three local file-download/export cells. The research logic is otherwise retained. The original notebook should be retained with the restricted complete archive. The public copy was checked structurally, not retrained.

## Reproduction

The notebook was designed for Google Colab with GPU, seed 42. The saved run reports NVIDIA A100-SXM4-40GB with AMP, Python 3.13.18, PyTorch 2.14.1+cu130, Transformers 4.57.3, Tokenizers 0.22.1 and Datasets 3.6.0.

**Do not use Run All against your existing project directories.** The exact replay needs the authentic V2 artifacts and original source data under:

```
/content/drive/MyDrive/AMTC_English_Independent_Seed42_v2/
  full_split_manifest.csv
  preprocessing_audit.csv
  original/protocol.json
  general/protocol.json
  inputs/training.1600000.processed.noemoticon.csv
```

The notebook checks compatibility before training and saves results to the separate Exact_E234 folder. Use copies in an isolated workspace, not the only copy of existing weights. The original code can replace checkpoint and cache files. For an exact replay, do not regenerate a new split. The complete original V2 provenance and compatible environment are prerequisites; this public package does not include them.

For frozen inference, the official benchmark section can be executed independently after restoring all matching model, tokenizer, calibration, routing, manifest and source-data prerequisites. The error-analysis section reads saved predictions and official benchmark results; it does not retrain or repeat inference.

## Restricted artifacts

The supplied English FINAL archive inventory contains 259 files, including both preprocessing variants, BERT epoch checkpoints, LSTM weights, optimizer states, calibrators, routers, tokenizers, predictions, metrics and research figures. It does not contain the notebook or raw training CSV. Preserve the complete archive unchanged; include the original notebook, authentic V2 prerequisites, the separate official benchmark ZIP and the comprehensive error-analysis ZIP in the restricted collection if available and authorized. Raw tweet data and row-level predictions are not included in this public distribution.

The complete archives and weights are not part of this public source repository. The reported inventory includes 345 English and 384 Arabic files. Checkpoint contents have not been independently byte-verified. Use restricted storage for authorized artifacts; do not commit passwords or raw tweets. Obtain permission before redistributing third-party data. No code license has been selected; authors should agree on one before granting reuse rights.

## Interpretation limits

Binary sentiment only (not neutral classification); one random seed; historical preprocessing behavior deliberately retained, including an acknowledged limitation; no guarantee of robustness to future domains, no claim of bitwise reproducibility or separation from all pretrained-model exposure. Evaluate model performance and actual computational cost jointly.

## References

- Go, A., Bhayani, R., & Huang, L. (2009). *Twitter Sentiment Classification using Distant Supervision*. Stanford CS224N project report.
- Barbieri, F., Camacho-Collados, J., Neves, L., & Espinosa-Anke, L. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*. Findings of EMNLP. [https://aclanthology.org/2020.findings-emnlp.148/](https://aclanthology.org/2020.findings-emnlp.148/)
- [NLTK WordNet](https://www.nltk.org/howto/wordnet.html).

## Arabic development experiments — V4.1

The supplied V4.1 notebook reproduces the historical V2 experiment and tests whether conservative word-level lexical recovery helps a frozen model and cascade. This is a reproduction on a previously observed historical holdout, not a fresh confirmation or external validation.

## Dataset

ASTC, originally distributed on Kaggle by mksaad and loaded programmatically from the ASAS AI mirror. Raw rows: 56,795; retained after label/text filtering, duplicate and conflicting-label removal, and near-duplicate cleaning: 34,161 (17,771 negative and 16,390 positive). The supplied train/test subsets were combined for cleaning and the seven research splits; this is not a score on the mirror's original official test.

| Split                           | Number of examples |
| ------------------------------- | ------------------ |
| Training                        | 24,401             |
| Validation                      | 2,440              |
| Calibration fit                 | 1,220              |
| Classification threshold tuning | 1,220              |
| Routing fit                     | 1,220              |
| Routing tuning                  | 1,220              |
| Test                            | 2,440              |

The saved before/after integrity audit reports zero cross-split overlaps within its defined hash and near-duplicate checks.

## Models and protocol

- Six tokenizers: word, character, BPE, WordPiece, unigram, and Arabic morphology (CAMeL Tools).
- 24 LSTM trials (four per tokenizer, up to five epochs) and four Transformer trials (two per MARBERT and ARBERT, two epochs each), seed 42.
- Morphology LSTM selected first on validation; character LSTM selected for complementary error recovery; MARBERT selected as the Transformer.
- Selected Transformer settings: batch 16, learning rate 2e-5, maximum length 128, freeze 8, two epochs.
- Separate probability calibration, decision-threshold tuning, router fitting, and budget-constrained routing optimization. Nominal Transformer budgets: 20% and 45% for efficiency and performance.
- Conservative orthography and Arabic WordNet via Open Multilingual Wordnet recovery using frozen weights, with matched controls, fixed policy and retuned policy. The Transformer gets original text.

## Saved results (historical internal test, n=2,440)

| System / arm            | Accuracy | Macro F1 | Macro precision | Macro recall | ROC AUC | Transformer routed |
| ----------------------- | -------- | -------- | --------------- | ------------ | ------- | ------------------ |
| MARBERT calibrated      | 73.73%   | 73.58%   | 73.79%          | 73.55%       | 0.8035  | 100%               |
| AMTC-E original         | 68.32%   | 67.81%   | 68.73%          | 67.92%       | 0.7229  | 18.85%             |
| AMTC-P original         | 70.70%   | 70.41%   | 70.89%          | 70.42%       | 0.7558  | 43.03%             |
| Unigram LSTM calibrated | 65.00%   | 64.93%   | 64.94%          | 64.92%       | 0.6866  | 0%                 |

| OOV treatment           | Macro F1 | Transformer calls |
| ----------------------- | -------- | ----------------- |
| AMTC-E fixed recovery   | 67.71%   | 17.95%            |
| AMTC-E retuned recovery | 67.70%   | 17.87%            |
| AMTC-P fixed recovery   | 70.37%   | 42.75%            |
| AMTC-P retuned recovery | 70.37%   | 42.75%            |

Word OOV on test fell from 22.176% to 20.706%, with 244 modified texts. This did not produce an F1 improvement in the tested cascade; paired comparisons do not demonstrate a significant improvement. The efficiency original cascade saved 81.15% of Transformer calls, but runtime was **slower** on the recorded resource benchmark: 4.898 ms/text vs 2.824 ms/text for Transformer-only. Morphological tokenization and routing overhead must be considered. Less Transformer usage does not guarantee lower latency.

## Running and artifacts

[AMTC_Arabic_V4_1_Verified_Full_OOV_Drive.ipynb](../AMTC_Arabic_V4_1_Verified_Full_OOV_Drive.ipynb) is a public source copy with all research code unchanged and saved display outputs removed.

The notebook is designed for Colab with GPU; it sets up dependencies including CAMeL Tools and lexical resources. It defaults to full training, not smoke-test mode. For any new training, use an isolated Drive directory and a new RUN_ID so that the original checkpoints cannot be overwritten or removed by training housekeeping. The recorded run's output path was `AMTC_Arabic_Research/seed42_v41_full_oov_comparison/amtc_arabic_v41_full_baseline`. Completed trials can be reused with hash verification; interrupted trials restart rather than restoring an optimizer state. Do not invoke training when only existing results are required.

The notebook reports saved baseline metrics, predictions, model selection, routing and leakage audits, paired tests, OOV intervention comparisons, latency summaries and figures. The final OOV integrity-check cell is present but has no saved output in the supplied notebook. The previous integrity gate reports passing baseline checks. The Arabic archive inventory was reported by the author; its contents have not been independently byte-verified. Verify its manifest before release.

The metrics for the official Arabic three-seed evaluation are reported in the final-manuscript section above.

## Historical comparative analysis (English final and Arabic V4.1)

These are saved, within-language internal test results from different corpora, not a head-to-head benchmark between languages.

| Language / version     | System             | Macro F1 | Transformer calls |
| ---------------------- | ------------------ | -------- | ----------------- |
| English Exact E234, E0 | AMTC-E             | 86.0693% | 20.0218%          |
| English Exact E234, E0 | AMTC-P             | 87.0620% | 48.4757%          |
| Arabic V4.1, original  | AMTC-E             | 67.81%   | 18.85%            |
| Arabic V4.1, original  | AMTC-P             | 70.41%   | 43.03%            |
| Arabic V4.1            | MARBERT calibrated | 73.58%   | 100%              |

English internal test n = 88,174; Arabic historical test n = 2,440. English and Arabic have differing performance-mode nominal budgets (50% versus 45%). English external and official benchmark results are documented separately in the English experiments section. The Arabic V4.1 notebook has no independent external test.

Do not equate a reduction in Transformer invocations with acceleration: the recorded English E0 AMTC-E benchmark achieves 2.208x speedup on its external benchmark sample, whereas Arabic V4.1 efficiency mode is slower than its standalone Transformer on its own recorded resource benchmark. These benchmarks have different data, configurations and hardware contexts.

The historical results are transcribed from submitted notebooks, not freshly rerun. The paper's official Arabic three-seed results are documented and checked separately at the top of this page.

## English data sources

The AMTC English project does not redistribute raw tweets or training datasets in the public repository.

| Dataset           | Source                                                                                                                                                                                                | Usage                                                                                 |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Sentiment140 | [Kaggle — Sentiment140 training CSV](https://www.kaggle.com/datasets/kazanova/sentiment140) · [Stanford — original archive and official manual test](https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip) | Training corpus and internal holdout from the saved CSV; separate official manual test downloaded from Stanford |
| TweetEval         | [https://github.com/cardiffnlp/tweeteval](https://github.com/cardiffnlp/tweeteval) and [https://huggingface.co/datasets/cardiffnlp/tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) | Official sentiment test only; binary polar subset, overlap audited                    |
| Princeton WordNet | [https://www.nltk.org/howto/wordnet.html](https://www.nltk.org/howto/wordnet.html)                                                                                                                    | Controlled lexical recovery experiments                                               |

Sentiment140 uses weak emoticon-derived labels in its 1.6M training corpus; the official test is separately manually labeled. TweetEval has three sentiment classes; this study excludes neutral for a binary evaluation. Obtain the data directly from the original sources and review applicable data-use and redistribution terms. The original source CSV must be used for exact replay, with matching archived manifests and protocols.

## Arabic data sources

- **Original data source:** [Arabic Sentiment Twitter Corpus (ASTC), mksaad, Kaggle](https://www.kaggle.com/datasets/mksaad/arabic-sentiment-twitter-corpus).
- Programmatic access: [ASAS AI Hugging Face mirror](https://huggingface.co/datasets/asas-ai/Arabic_Sentiment_Twitter_Corpus), whose dataset card explicitly identifies this Kaggle distribution as its source.
- The Hugging Face mirror identifies its license as CDLA-Sharing-1.0; review the upstream terms and platform rules before any redistribution.
- Arabic WordNet through Open Multilingual Wordnet: [https://www.nltk.org/howto/wordnet.html](https://www.nltk.org/howto/wordnet.html)
- CAMeL Tools: [https://github.com/CAMeL-Lab/camel_tools](https://github.com/CAMeL-Lab/camel_tools)
- Transformer candidates: [https://huggingface.co/UBC-NLP/MARBERT](https://huggingface.co/UBC-NLP/MARBERT) and [https://huggingface.co/UBC-NLP/ARBERT](https://huggingface.co/UBC-NLP/ARBERT)

The raw tweets and row-level predictions are not redistributed in this public source package.
