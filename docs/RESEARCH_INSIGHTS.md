# AMTC — Research insights and algorithmic design

[Project overview](../README.md) · [Experimental protocol](EXPERIMENTS.md) · [Aggregate evidence](../analysis/research_evidence.json)

## The central research question

**Can a sentiment classifier decide how much computation a text deserves?** AMTC treats computation allocation as part of prediction. Instead of replacing BERT or MARBERT, it uses inexpensive recurrent models to solve easier cases and invokes the Transformer for a selected subset.

The contribution of this project is the integration and empirical evaluation of complementary tokenizations, calibrated selective inference, development-set routing policy selection and cost-aware evaluation. The following engineering details are implemented in the research notebooks, not proposed post hoc.

## 1. Select complementary models, not merely the two highest scores

On Arabic development data the first model is selected by validation Macro F1. The second is selected by its ability to correct errors made by the first, breaking ties by validation Macro F1. The original notebook selects a morphology LSTM and then a character LSTM from six tokenizer families. The code considers error complementarity rather than treating the second model as just an additional vote.

**Original code excerpt:** [Arabic official notebook, model selection](../AMTC_Arabic_Official_3Seeds.ipynb), code cell 5.

```python
yv = data['y']['val']; A = max(KINDS, key=lambda k: best[k]['val_f1']); wrong = (prob[A] >= .5) != yv
B = max([k for k in KINDS if k != A], key=lambda k: (float(np.mean(wrong & ((prob[k] >= .5) == yv))), best[k]['val_f1']))
```

The full selection phase evaluates six tokenizer families × four LSTM configurations and two Transformers × two configurations. The saved full-run validation traces show why the MARBERT configuration with batch 16, max length 128 and eight frozen layers was selected.

![Recorded Arabic validation and training loss curves](../assets/research/arabic-training-curves.svg)

The curves contain only the two recorded epochs per candidate; they do not represent held-out test performance. The source is the official notebook's full-run saved output, excluding its smoke test.

## 2. Make risk depend on input quality as well as confidence

For the official Arabic experiment, the quality vector is:
- **Unknown-token fraction:** proportion of tokenizer IDs equal to the unknown token.
- **Token fertility:** tokens per whitespace-delimited word.
- **Truncation fraction:** tokens lost to the model's maximum sequence length.

For the quality-aware router, the score is the maximum of calibrated classification uncertainty, unknown-token fraction, truncation fraction and a clipped penalty for increased token fertility. The maximum operator means that a high input-quality risk can trigger escalation even when classification uncertainty is relatively low.

**Original code excerpt:** [Arabic official notebook, calibration, routing and testing](../AMTC_Arabic_Official_3Seeds.ipynb), code cell 6.

```python
def uncertainty(p, t): return 1 - np.where(p >= t, p, 1 - p)
def risk(R, k, p, q, method):            # k = 'A' أو 'B'
    u = uncertainty(p, R['th'][k])
    if method == 'confidence': return u
    if method == 'quality': return np.maximum.reduce([u, q[:, 0], q[:, 2], .5*np.clip(q[:, 1]/R['tok'][k]['fert_ref'] - 1, 0, 1)])
    r = R['router'][k]
    return np.full(len(p), r) if isinstance(r, float) else r.predict_proba(np.column_stack([u, np.abs(p - R['th'][k]), q]))[:, 1]
```

The notebook separately fits calibration, class thresholds, learned-risk predictors and routing policies. The quality-aware method is evaluated against confidence-only routing, learned-risk routing, and a Transformer-free cascade.

## 3. Allocate computation under an explicit budget

The policy search operates on the separate routing-tuning split, not the official test. It evaluates combinations of thresholds and, where enabled, unknown-token thresholds. In Arabic, the policy-selection key first minimizes total budget excess, then maximizes Macro F1, then favors fewer Transformer and second-stage calls.

**Original Arabic code excerpt:** from `tune_policy` in code cell 6.

```python
g3 = g2 & cand & (not two_stage); r2, r3 = float(g2.mean()), float(g3.mean())
f = fast_f1(yy, np.where(g3, c, np.where(g2, b, a))); excess = max(0, r2 - MAX_SECOND_RATE) + max(0, r3 - budget)
key = (-excess, f, -r3, -r2)
```

The two modes retain different decision settings: AMTC-E prioritizes efficiency and AMTC-P prioritizes performance. Test-time usage is measured, not assumed to equal development budgets. Arabic accepts the least-excess policy if necessary; the English search filters feasible candidates to meet the specified tuning budget. Their routing details are language-specific.

### Actual inference: nested subsets, not three full-model predictions

The following lines from the English notebook's `predict_cascade_runtime` demonstrate that only indices selected by Stage A are passed to Stage B, and only the subset of those indices selected by Stage B is passed to BERT. The Arabic official notebook implements the same selective-call structure with its own routing rules.

**Original code excerpt:** [English notebook, frozen inference](../datatw_ai_english.ipynb), function `predict_cascade_runtime`.

```python
go2=risk_runtime(rt,'word',pa,qa,policy['method'])>float(policy['t1'])
idx2=np.flatnonzero(go2)
if len(idx2):
    pb,qb,_=predict_lstm_runtime(rt,'char',[lstm_corpus[i] for i in idx2])
    b=pb>=rt['TH']['char']; pred[idx2]=b; prob[idx2]=pb; stage[idx2]=2
    go3=(a[idx2]!=b)|(risk_runtime(rt,'char',pb,qb,policy['method'])>float(policy['t2']))
    if policy.get('oov_threshold') is not None: go3 |= qa[idx2,0]>float(policy['oov_threshold'])
    idx3=idx2[go3]
    if len(idx3):
        pc,_=predict_bert_runtime(rt,[bert_corpus[i] for i in idx3])
        pred[idx3]=pc>=rt['TH'][T]; prob[idx3]=pc; stage[idx3]=3
```

## 4. What the measured operating points establish

![Macro F1 and Transformer calls by evaluated cohort](../assets/research/operating-points.svg)

| Held-out cohort | AMTC mode | Macro F1 | Full Transformer F1 | Difference (pp) | Transformer calls avoided |
|---|---|---:|---:|---:|---:|
| English Sentiment140 internal | E | 86.07% | 87.22% | −1.15 | 79.98% |
| English Sentiment140 internal | P | 87.06% | 87.22% | −0.16 | 51.52% |
| Arabic official ASTC | E | 68.40% | 73.53% | −5.13 | 80.59% |
| Arabic official ASTC | P | 70.63% | 73.53% | −2.90 | 60.14% |

These are within-cohort comparisons. In the official Arabic test, AMTC-P improves Macro F1 by **5.44 percentage points** over the morphology LSTM (65.19%), using MARBERT for 39.86% of texts. English uses one training seed; Arabic reports means over three seeds. Differences are descriptive, not proof of statistical equivalence.

The external English test demonstrates why a development-tuned budget is not a universal cap. In the original pipeline AMTC-E routes 36.97% of TweetEval inputs, compared with 20.02% internally. This is observed under distribution shift, not a claim that the router detects every unknown domain.

## 5. Evidence from three seeds and ablation experiments

![Arabic three-seed results and routing ablation](../assets/research/arabic-seeds-ablation.svg)

The full official ASTC evaluation repeats training at seeds 42, 123 and 2026. Removing MARBERT lowers Macro F1 to 64.77% in the two-stage LSTM-only cascade. Confidence-only routing (68.32%) and learned-risk routing (68.43%) are close to the quality-aware efficiency mode (68.40%). Thus, these runs support the value of selective heavy-model invocation but do not establish a clear F1 advantage of the quality-aware risk score over the alternative risk estimators.

## 6. Computational efficiency must be measured

![Actual inference timing](../assets/research/latency.svg)

The reported English external timing benchmark shows a 2.208× speedup for AMTC-E against BERT on the recorded benchmark. Arabic AMTC-E, however, is slower than standalone MARBERT in the recorded official timing experiment, despite avoiding approximately 80.59% of MARBERT calls on the full test. The result motivates future optimization of morphology, batching and orchestration rather than assuming savings in Transformer calls are identical to savings in runtime.

## Recreate the figures without retraining

The new plotting script is a **post-experiment visualization utility**, not a replacement research or training notebook. It reads only aggregate results, including the final paper's English metrics, Arabic official archived summaries and the official full-run model-selection logs; no tweet text or checkpoint is needed.

```bash
python -m pip install matplotlib
python analysis/render_research_figures.py
```

- [Machine-readable evidence and provenance](../analysis/research_evidence.json)
- [Figure-generation source](../analysis/render_research_figures.py)
- [Official Arabic verification procedure](EXPERIMENTS.md#archived-evidence-and-validation)
- [English research notebook](../datatw_ai_english.ipynb)
- [Arabic official three-seed notebook](../AMTC_Arabic_Official_3Seeds.ipynb)
- [Earlier V4.1 development notebook](../AMTC_Arabic_V4_1_Verified_Full_OOV_Drive.ipynb)

No original weights, training code, or research metrics were modified for this documentation enhancement.
