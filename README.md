<div align="center">

# AMTC
### Adaptive Multi-Tokenization Cascade
**Resource-aware sentiment analysis for English and Arabic**

A selective-inference architecture that reserves expensive Transformer computation for examples that need it.

[Authors](#authors-and-affiliations) · [Methodology](#how-amtc-works) · [Research insight](#research-highlights) · [Results](#experimental-results) · [Code](#research-code-and-reproducibility) · [Data](#datasets-and-sources)

</div>

## Authors and affiliations

| Author | Affiliation | Contact |
|---|---|---|
| **Ahmad Natsheh** | Palestine Ahliya University | [ahmadnatshehk@gmail.com](mailto:ahmadnatshehk@gmail.com) · [@AhmadNatsheh2](https://github.com/AhmadNatsheh2) |
| **Sanabel Aljazzar** | Palestine Ahliya University | [sanabelgazzar49@gmail.com](mailto:sanabelgazzar49@gmail.com) · [@sanabelgazzar49-lab](https://github.com/sanabelgazzar49-lab) |
| **Marwa Abu Ghabosh** | Palestine Ahliya University | [22317052@paluniv.edu.ps](mailto:22317052@paluniv.edu.ps) · [@22317052-creator](https://github.com/22317052-creator) |
| **Dr. Jamal Zraqou** | University of Petra | [jamal.zraqou@uop.edu.jo](mailto:jamal.zraqou@uop.edu.jo) |

**Palestine Ahliya University:** M.Sc. Students’ Research Club, Faculty of Postgraduate Studies, Bethlehem, Palestine.

**University of Petra:** Department of Computer Science, Faculty of Information Technology, Amman, Jordan.

**Related project repository:** [AMTC-Sentiment-Analysis — Sanabel Aljazzar](https://github.com/sanabelgazzar49-lab/AMTC-Sentiment-Analysis).

## Project overview

Transformer models such as BERT and MARBERT are effective for sentiment classification, but applying them to every text may consume unnecessary computation. **AMTC investigates whether a lightweight, adaptive cascade can retain useful classification performance while reducing reliance on the Transformer.**

Rather than adopting a single tokenization strategy or running every model on every input, AMTC combines complementary LSTM models with different tokenizers and selects the prediction stage according to confidence, agreement and input-quality risk. The project investigates both English and Arabic Twitter sentiment, where morphological variation and out-of-vocabulary (OOV) words pose different challenges.

**Research contributions**

- A three-stage cascade with selective escalation instead of always-on Transformer inference.
- Complementary word/character or morphology/character tokenizations, selected and evaluated experimentally.
- Separate development partitions for model selection, calibration, decision thresholds and routing, with overlap audits.
- Two operating points: efficiency-oriented **AMTC-E** and performance-oriented **AMTC-P**.
- Evaluation of classification quality, Transformer invocation, actual inference latency, external generalization (English), and controlled OOV recovery.

## Supplementary research report

[Download the expanded final supplementary PDF (11 pages)](docs/AMTC_Supplementary_File_Final_Edit.pdf) — research overview, original code excerpts, measured results, validation curves, error analysis, and the original supporting tables.

## Research highlights

> **The central idea is not merely to classify a tweet, but to decide how much computation that particular tweet deserves.** AMTC turns inference into a selective decision process, using complementary evidence before allocating Transformer computation.

| English — internal Sentiment140 | Arabic — official ASTC (three-seed mean) |
|---|---|
| **87.06% Macro F1**, AMTC-P versus 87.22% BERT | **70.63% Macro F1**, AMTC-P versus 65.19% morphology LSTM |
| Only 0.16 percentage points below BERT; **51.52%** of BERT calls avoided | +5.44 percentage points over morphology LSTM; **60.14%** of MARBERT calls avoided |
| AMTC-E: 86.07% Macro F1, 79.98% of BERT calls avoided | AMTC-E: 68.40% Macro F1, 80.59% of MARBERT calls avoided |

![Measured classification quality vs Transformer invocation on three held-out cohorts](assets/research/operating-points.svg)

*Each point is an observed configuration, not an interpolated performance curve. English uses seed 42; Arabic is averaged across seeds 42, 123 and 2026.*

### The key algorithmic decisions

- **Complementarity:** select a primary LSTM by validation performance and a second LSTM for its ability to recover primary-model errors.
- **Quality-sensitive routing:** combine calibrated uncertainty with tokenization quality (unknown-token proportion, token fertility and truncation).
- **Budget-aware selection:** tune routing thresholds on development data with distinct efficiency and performance objectives.
- **Selective execution:** invoke the second model only for its selected subset, then run the expensive Transformer only for the further selected subset.

This implementation is more than an ensemble that runs all models and averages their outputs. The following original lines from the Arabic official notebook evaluate candidate routing policies under a computation budget:

```python
g3 = g2 & cand & (not two_stage); r2, r3 = float(g2.mean()), float(g3.mean())
f = fast_f1(yy, np.where(g3, c, np.where(g2, b, a))); excess = max(0, r2 - MAX_SECOND_RATE) + max(0, r3 - budget)
key = (-excess, f, -r3, -r2)
```

The policy prioritizes smaller budget excess, then higher Macro F1, followed by fewer model calls.

**Explore the research:** [Algorithm, original code excerpts, training curves, ablations and interpretation](docs/RESEARCH_INSIGHTS.md) · [Recreate figures from aggregate evidence](analysis/render_research_figures.py) · [Machine-readable figure data](analysis/research_evidence.json).

## How AMTC works

![AMTC selective-inference architecture](assets/amtc-architecture.png)

*Conceptual illustration of the implemented cascade; specific routing rules and thresholds are fitted separately for each language.*

1. **Stage A — lightweight LSTM:** obtains a calibrated prediction using the primary tokenization. Low-risk examples can exit immediately.
2. **Stage B — complementary LSTM:** examines examples escalated from the first stage using a different tokenization. Predictions, model agreement and risk inform the routing decision.
3. **Stage C — Transformer:** handles selected difficult examples with BERT (English) or MARBERT (Arabic), instead of processing every text.
4. **Operating point:** routing thresholds are determined on development data under target Transformer-use budgets. Actual test or external invocation rates can differ.

| Component | English | Arabic |
|---|---|---|
| Primary lightweight model | Word LSTM | Morphology LSTM |
| Complementary lightweight model | Character LSTM | Character LSTM |
| Transformer | BERT | MARBERT |
| Nominal efficiency / performance budgets | 20% / 50% | 20% / 45% |
| Lexical experiment | WordNet OOV recovery | Arabic WordNet / conservative orthography |

## Experimental results

The following are the manuscript results for the English internal benchmark (seed 42) and the official Arabic ASTC test (mean across seeds 42, 123 and 2026). The two languages use different corpora.

| Language & evaluation cohort | System | Macro F1 | Transformer usage | Calls avoided vs Transformer-only |
|---|---|---:|---:|---:|
| English — Sentiment140 (88,174) | AMTC-E, E0 | **86.07%** | 20.02% | 79.98% |
| English — Sentiment140 (88,174) | AMTC-P, E0 | **87.06%** | 48.48% | 51.52% |
| Arabic — official ASTC (11,520) | Morphological LSTM | 65.19% | 0% | 100% |
| Arabic — official ASTC (11,520) | AMTC-E | 68.40% | 19.41% | 80.59% |
| Arabic — official ASTC (11,520) | AMTC-P | **70.63%** | 39.86% | 60.14% |
| Arabic — official ASTC (11,520) | MARBERT | 73.53% | 100% | 0% |

[Official Arabic per-seed metrics and evaluation protocol](docs/EXPERIMENTS.md#final-manuscript-official-arabic-astc-experiment).

**Key interpretation:** fewer Transformer calls do not automatically mean a faster system. In the recorded English external resource benchmark, E0 AMTC-E achieved 2.208× speedup (0.3230 versus 0.7133 ms/text). The official Arabic timing benchmark reports 5.37 ms/text for AMTC-E and 2.70 ms/text for MARBERT on Tesla T4, highlighting the cost of tokenization and routing.

### Observed computational cost

![Measured runtime — English external and Arabic official timing benchmarks](assets/research/latency.svg)

The English and Arabic timing experiments are separate; interpret each relative to its own Transformer baseline.

### English: classification and generalization

<p align="center">
<img src="assets/english-internal-confusion-matrix.png" width="48%" alt="Sentiment140 internal confusion matrix for E0 AMTC-E">
<img src="assets/english-tweeteval-confusion-matrix.png" width="48%" alt="Strict-decontaminated TweetEval confusion matrix for E0 AMTC-E">
</p>

*Original notebook figures: internal Sentiment140 test (left) and strictly decontaminated external TweetEval test (right).*

On the exact-decontaminated external TweetEval binary set, AMTC-E E0 achieved 67.63% Macro F1; the general-preprocessing AMTC-P E2 achieved 71.78%, compared with 71.84% for standalone general BERT, while invoking BERT for 83.75% of texts. Domain shift increased routing demand. The separate, small official Sentiment140 benchmark is described in the [detailed experiments](docs/EXPERIMENTS.md).

### Arabic: V4.1 development experiment vs. official three-seed evaluation

Both notebooks are retained as part of the research workflow.

| Evaluation detail | [V4.1 development experiment](AMTC_Arabic_V4_1_Verified_Full_OOV_Drive.ipynb) | [Official Arabic experiment (manuscript)](AMTC_Arabic_Official_3Seeds.ipynb) |
|---|---:|---:|
| Evaluation cohort | Internal holdout | Separate official ASTC test |
| Test examples | 2,440 | 11,520 |
| Training seeds | 42 | 42, 123, 2026 |
| Model-training examples | 24,401 | 19,503 |
| AMTC-E Macro F1 | 67.81% | 68.40% ± 1.05 pp |
| AMTC-E MARBERT calls | 18.85% | 19.41% |
| AMTC-P Macro F1 | 70.41% | 70.63% ± 0.61 pp |
| AMTC-P MARBERT calls | 43.03% | 39.86% |
| Standalone MARBERT Macro F1 | 73.58% | 73.53% ± 0.10 pp |

The official results report mean ± sample standard deviation across three training seeds. V4.1 reports a single seed on a different test cohort. Differences between columns describe the two experimental settings, not a controlled performance improvement. Use the official three-seed results when citing the manuscript.

### Official Arabic: model-selection curves and experimental robustness

![Actual Arabic full-run Transformer model selection curves](assets/research/arabic-training-curves.svg)

*Recorded validation Macro F1 and training loss from four full-run Transformer trials. The two plotted epochs are real notebook log entries, not synthetic learning curves.*

![Official Arabic three-seed evaluation and routing ablation](assets/research/arabic-seeds-ablation.svg)

*The three-seed test and routing ablations isolate what the selective cascade contributes. Quality-aware, confidence-only and learned-risk routing yield very similar Macro F1 on this cohort; the Transformer-free version is lower.*

### Arabic: additional tokenization and routing experiments

The following figures document the V4.1 development experiment (2,440 test examples). See [development results](docs/EXPERIMENTS.md#arabic-development-experiments--v41) for its separate evaluation protocol.

<p align="center">
<img src="assets/arabic-model-comparison.png" width="96%" alt="Arabic ASTC model comparison on common test split">
</p>

*Original V4.1 notebook figure: common historical test split, comparing the cascade, individual LSTMs and Transformer baselines.*

<p align="center">
<img src="assets/arabic-routing-tradeoff.png" width="48%" alt="Routing trade-off on Arabic routing validation data, not test">
<img src="assets/arabic-oov-recovery.png" width="48%" alt="Arabic AMTC with and without lexical recovery on historical test">
</p>

*Original V4.1 notebook figures: routing validation trade-off (left, not test) and controlled lexical recovery (right). Recovery lowered word OOV but did not improve Macro F1 in this test.*

Additional original figures: [English BERT epoch selection](assets/english-bert-epoch-validation.png) · [Arabic equal-budget tokenizer trials](assets/arabic-tokenizer-comparison.png).

## Experimental design and validity

The notebooks distinguish training, model validation, calibration fitting, classification threshold tuning, router fitting, routing tuning and testing. Comparisons include model baselines, adaptive routing policies, resource benchmarking and paired analyses. English uses independent external evaluation and an official manually labelled benchmark. The official Arabic evaluation preserves the separate ASTC test file; the training experiments use seeds 42, 123 and 2026.

See the **[complete technical documentation](docs/EXPERIMENTS.md)** for split counts, model configuration, exact results by evaluation arm, OOV interventions, source references, and reproduction requirements.

## Research code and reproducibility

### AI-assisted development (vibe coding)

The research code was developed using an AI-assisted coding workflow (vibe coding). **ChatGPT (OpenAI)** was the primary coding assistant throughout the project; **Claude (Anthropic)** was used to assist implementation of the final Arabic ASTC official-test experiment with three training seeds. The authors are responsible for the experimental design, interpretation and reporting. The reported metrics are based on saved experimental outputs, rather than values generated by the coding assistants.

### Research notebooks

| Notebook | Contents |
|---|---|
| [English — datatw_ai_english.ipynb](datatw_ai_english.ipynb) | Training, BERT epoch selection, calibration, routing, OOV experiments, internal and external evaluation, error and efficiency analysis |
| [Arabic official experiment — AMTC_Arabic_Official_3Seeds.ipynb](AMTC_Arabic_Official_3Seeds.ipynb) | Official ASTC train/test protocol, six-tokenizer selection, calibration, adaptive routing, three training seeds, statistical analysis and saved aggregate results |
| [Arabic development experiment — AMTC_Arabic_V4_1_Verified_Full_OOV_Drive.ipynb](AMTC_Arabic_V4_1_Verified_Full_OOV_Drive.ipynb) | Six tokenizers, 24 LSTM trials, four Transformer trials, model selection, OOV comparison, statistical and resource evaluation |

The notebooks are intended for Google Colab with a GPU. English and V4.1 use training seed 42; the official Arabic notebook uses split seed 42 and training seeds 42, 123 and 2026. The English public copy retains the research code cells, with four local administrative cells omitted. The V4.1 public copy retains its original research code cells. Stored outputs were cleared from those two public copies; their selected aggregate figures are preserved separately. The official Arabic notebook retains its original code and saved execution outputs, including the three-seed aggregate results.

**Reproduce in an isolated workspace.** Use the training notebook, recorded splits, original data and archived checkpoints corresponding to the experiment being reproduced. Do not Run All against the only copy of the original artifacts. The public source has been checked against the supplied originals, but not retrained or independently reproduced. Complete model weights and experimental archives are not included in this public repository.

## Datasets and sources

| Dataset / evaluation | Purpose | Data source | Loading method in notebook |
|---|---|---|---|
| Sentiment140 (1.6M tweets) | English training and internal test | [Kaggle — Sentiment140 (kazanova)](https://www.kaggle.com/datasets/kazanova/sentiment140) | Reads the saved training CSV from Google Drive |
| Sentiment140 official manual test | English independent official benchmark | [Stanford original archive](https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip) | Downloads the original official test CSV from the Stanford archive |
| TweetEval sentiment | External English evaluation | [Cardiff NLP benchmark](https://github.com/cardiffnlp/tweeteval) | Loads the official test split from [Hugging Face](https://huggingface.co/datasets/cardiffnlp/tweet_eval) |
| Arabic Sentiment Twitter Corpus (ASTC, 56,795 tweets) | Arabic training and official test; V4.1 development experiment | [Kaggle — ASTC (mksaad)](https://www.kaggle.com/datasets/mksaad/arabic-sentiment-twitter-corpus) | Loads the [ASAS AI mirror](https://huggingface.co/datasets/asas-ai/Arabic_Sentiment_Twitter_Corpus), which identifies Kaggle as its data source |

The original source of the Arabic corpus is the Kaggle ASTC dataset; the notebooks retrieve its ASAS AI mirror, whose dataset card cites the original Kaggle distribution. The English dataset retains 1,574,062 examples. The official Arabic evaluation uses a cleaned 25,664-example training/development pool, a primary official test of 11,520 examples, and a secondary deduplicated test of 8,585 examples. The research performs binary sentiment classification; neutral samples are excluded where applicable. Data and raw tweet-level predictions are not redistributed here. Consult original data-use terms.

Additional resources: [WordNet](https://www.nltk.org/howto/wordnet.html) · [CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools) · [MARBERT](https://huggingface.co/UBC-NLP/MARBERT) · [ARBERT](https://huggingface.co/UBC-NLP/ARBERT).

## Research scope

Results are reported from the archived experimental outputs. Claims apply to the specific evaluation cohorts, configurations and hardware described in the [experimental documentation](docs/EXPERIMENTS.md). The project studies efficiency–quality trade-offs, not unconditional superiority over all Transformer systems. No code reuse license has been selected by the authors.

**References and full protocol:** [Detailed experimental documentation](docs/EXPERIMENTS.md).
