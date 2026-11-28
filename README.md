# Star Coders | Amazon ML Challenge 2026

**Finding the same business across millions of noisy records.**

We built a business entity-resolution system that connects a reference business to all its matching records in two independent sources. Records can disagree on spelling, script, legal suffixes, word order, and address format; some have no address at all. Our solution combines multilingual neural retrieval, text-similarity features, XGBoost models, graph evidence, and a cross-encoder before making the final matching decisions.

**Team:** Adyanth Mallur, Aditya Patil, Akshay Gudur, and Advika Raj.

| Outcome | Result | Evidence |
| --- | --- | --- |
| Documented final public leaderboard F0.5 | **0.984248** (98.42% expressed as a percentage) | [Final methodology and calibration results](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/final-submission/Documentation_template.md) |
| R12 local fold-4 macro F0.5 | **0.990388** on 220,507 businesses | [Saved run metrics](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/reports/r12_run_logs/metrics.json) |
| R12 local pair precision / recall | **99.87% / 97.39%** | Same saved run |
| Competition placement | Approximately **top 600 on the public leaderboard**; eligible for the **top-1,000 code submission round** | Team-reported outcome; final private rank was not verified |

F0.5 is the competition's matching score, **not classification accuracy**. The public leaderboard and local validation evaluate different data. The private leaderboard result is not established by the numbers above.

## Start here

This README describes the whole project. Experiment implementations and evidence are preserved across branches:

| What you want | Where to go |
| --- | --- |
| Understand the dataset | [Full dataset inspection](reports/dataset_profile.md) |
| Inspect the final approach and France cutoff | [Final methodology](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/final-submission/Documentation_template.md) and [decision code](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/final-submission/scripts/r14/final_decision.py) |
| Reproduce the main neural experiment | [`r12` L4 guide](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/docs/README_r12.md) |
| Inspect completed R12 logs, metrics, and submission provenance | [R12 run archive](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/tree/r12/reports/r12_run_logs) |
| Run the earlier CPU baseline | [Baseline guide](code/business_entity_resolution/README.md) and quick start below |
| Inspect follow-up experiments | [`r15`](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/tree/r15), [`r14`](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/tree/r14), and [`codex/r16-fast-ce-fusion`](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/tree/codex/r16-fast-ce-fusion) |

The default `main` branch contains the earlier baseline and initial XGBoost work. **Later neural runners and final decision scripts live on the linked branches.** Use the appropriate checkout before running their commands. The included CatBoost checkpoint in `models/baseline_full_corpus/` is the CPU baseline, not the final neural model.

## 1. The task

Source 1 is the deduplicated reference list. For every Source 1 business, predict zero, one, or multiple matching IDs from Sources 2 and 3. Two differently written records may describe the same business, while two nearly identical names may describe different businesses.

For example, `Acme Pvt Ltd` and `ACME Private Limited` could be the same business, but the address and competing records are needed to distinguish two branches with the same name. This example illustrates the task; it is not a dataset record.

| Input field | Meaning |
| --- | --- |
| `entity_id` | Record identifier, prefixed with `S1-`, `S2-`, or `S3-` |
| `business_name` | Noisy name, potentially in another script |
| `business_address` | Complete, partial, differently formatted, or missing address |
| `country` | Country used to scope retrieval |

The ground truth maps `source1_entity_id` to a comma-separated `matched_entity_ids` list. An empty list is a valid business with no matches. These businesses remain in evaluation and output generation.

## 2. Dataset analysis: what shaped the model

We scanned all six source files and the training ground truth. The [inspection report](reports/dataset_profile.md) contains the complete counts and methodology.

| Split | Source 1 businesses | Source 2 records | Source 3 records | Countries |
| --- | ---: | ---: | ---: | --- |
| Train | 2,206,821 | 5,034,616 | 5,285,603 | India, US |
| Test | 1,732,544 | 4,887,273 | 5,082,316 | France, India, US |

Labels contain **7,638,365 true pairs**, averaging **3.461 matches per business**. There are **123,247 businesses with no matches**, or **5.58%** of training Source 1.

| Finding | Evidence | Design decision |
| --- | --- | --- |
| Exhaustive comparison is infeasible | About **22.8 trillion train** and **17.3 trillion test** comparisons without filtering | Retrieve a small candidate set before expensive scoring |
| Exact name matching misses most true pairs | **4.86%** raw name equality; **21.75%** after normalization, in the sampled true pairs | Combine normalization, fuzzy matching, and multilingual embeddings |
| Whole-address equality is unreliable | **2.34%** raw address equality; **8.45%** normalized equality, in the same sample | Compare address components, tokens, and numbers |
| Missing fields are asymmetric | No blank Source 1 addresses; **344,883 training target addresses** and **265,506 test target addresses** were blank | Model missingness explicitly; drop target addresses during CE augmentation |
| Test includes an unseen country | **259,452 French Source 1 businesses**, about **15% of test**, with no French training labels | Preserve France at inference and report country-transfer uncertainty |
| Similar names create competing claims | Several businesses can look plausible for a target | Add competition features and exclusive target ownership |

The equality percentages describe a **2,000-business reservoir sample, seed 42, containing 6,971 true pairs**, not the full dataset. Blank-field counts come from full scans.

## 3. Preprocessing

We retain raw name/address text for neural models and build separate normalized fields for lexical retrieval and tree features. This preserves the original script for the multilingual encoder.

1. **Read TSVs explicitly as tab-separated strings.** Preserve identifiers, numeric-looking address components, and missing fields rather than relying on automatic type inference.
2. **Normalize names.** Transliterate the lexical view, lowercase, normalize punctuation and whitespace, repair common OCR substitutions such as `F0rt`, and standardize abbreviations.
3. **Keep full and core names.** The full version retains legal forms; the core removes suffixes and filler tokens such as `Private`, `Limited`, `LLP`, or `SARL`.
4. **Normalize addresses.** Canonicalize road types, directions, state names, and regional abbreviations; remove literal null markers and unnecessary leading zeros while retaining useful numeric evidence.
5. **Learn a transliteration map from eligible training pairs.** Consistent token alignments improve comparisons of Indic names. Folds 3 and 4 are excluded from this supervised normalization step.
6. **Cache records as Parquet.** Bounded windows and reusable caches avoid repeatedly parsing millions of strings. Stable indices identify records; Source 3 target indices follow Source 2. Independently prepared runs must align predictions by entity ID before combining them.

Implementation: [normalization](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/code/business_entity_resolution/src/er_v2/normalize.py), [preparation](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/code/business_entity_resolution/src/er_v2/prepare.py), and [supervised transliteration](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/code/business_entity_resolution/src/er_v2/translit.py).

## 4. How the model works

```mermaid
flowchart TD
    A[Raw names, addresses and countries] --> B[Raw text plus normalized lexical fields]
    B --> C[Country-scoped lexical and phonetic blocking]
    B --> D[Fine-tuned multilingual E5 encoder]
    D --> E[Neural neighbour search]
    C --> F[Candidate union]
    E --> F
    F --> G[Stage 1: pair scoring and pruning]
    E --> H[Keep top neural rescue candidates]
    G --> I[Stage 2: record competition]
    H --> I
    I --> J[Stage 3: graph and sibling evidence]
    J --> K[Cross-encoder scores]
    J --> L[Final XGBoost fusion]
    K --> L
    L --> M[Thresholds and exclusive target assignment]
    M --> N[Matching TSV, candidate TSV and validation]
```

### Retrieve plausible matches

**Lexical blocking** uses country-scoped name tokens, adjacent token pairs, compact name prefixes, address words, numeric address keys, and phonetic variants. Rare shared keys rank candidates; overly frequent keys are capped to prevent unbounded joins on generic words.

**Neural retrieval** uses a fine-tuned `intfloat/multilingual-e5-small` encoder with **384-dimensional embeddings**. Training pulls a business and a matching record together while separating a difficult non-match. The R12 L4 run used exhaustive tiled GPU neighbour search at the stored fp16 precision, returning **24 neighbours** within the country. Earlier desktop runs used a bounded FAISS shortlist followed by cosine reranking.

Lexical and neural candidates are united. **Top-8 neural rescue candidates** survive initial tree pruning even if their first-stage score is low. This protects matches with unfamiliar spelling or missing addresses. A classifier cannot recover an absent pair unless another candidate-generation step adds it.

### Score pairs with complementary evidence

| Evidence | Examples |
| --- | --- |
| Name agreement | Edit similarity, token-sort/set similarity, Jaro-Winkler, directional token alignment, phonetic overlap, compact-name similarity |
| Address agreement | Token overlap, house-number/postcode agreement or conflict, numeric overlap, field presence |
| Neural similarity | Encoder cosine and candidate-relative ranks/gaps |
| Competition | Other businesses claiming the target; same-name candidates distinguished by address |
| Graph support | Two-hop support through already confident sibling matches |
| Cross-encoder | A transformer reads both records together with explicit name/address boundaries |

**Stage 1** scores individual pairs and reduces the workload. **Stage 2** adds competitive context: a pair that looks good alone may be weaker than another business's claim. **Stage 3** adds sibling support and can introduce graph candidates. The **cross-encoder** evaluates the remaining pairs jointly, beyond comparing independent embeddings.

Final fusion averages **two XGBoost classifiers**, one pair-weighted and one business-balanced, combining lexical, neural, graph, and CE evidence. R12 selected this ensemble at weight **1.0** against its graph reference, with a cutoff of **0.7190439701**.

### Turn scores into matching sets

The output is a set of matches per business, not a single best candidate. We tune the cutoff for per-business F0.5 and assign each eligible target to its highest-scoring business. A business can keep multiple targets or none; a target belongs to at most one business.

The final-submission branch adds a **France-only cutoff of 0.90**, retaining the approximately **0.719** cutoff for US/India. France has no labeled validation set: this setting was chosen using public leaderboard probes. It is public-feedback calibration, not independently validated French or private-leaderboard performance.

## 5. What changed, and what actually helped

The largest gains came from better evidence. Increasing a cap or adding a classifier did not automatically help. Adjacent versions often changed several things; their score differences are **not isolated causal ablations**.

| Change | Reason | Observed outcome |
| --- | --- | --- |
| Transliteration, canonical names, phonetic keys | Recover spelling/script variants | Improved lexical coverage and became part of the later pipeline |
| Neural retrieval and top-8 rescue | Lexical blocking omitted true matches | Final write-up records candidate-oracle improvement from about **0.979 to 0.9987**; public score rose from **0.954 at R8 to 0.975 at R10** |
| R11 competition and look-alike features | Distinguish similar names using other claims and address evidence | R10/R11 stage-2 fold-4 **0.987001 -> 0.987234**; reported public **0.975 -> 0.977** |
| Graph support and CE fusion | Improve decisions after retrieval coverage became strong | Within R12, stage 2 scored about **0.9879**, graph **0.988421**, and final fusion **0.990388** on fold 4 |
| Keep all CE positives instead of the first four | The Source-2-first cap dropped Source 3 matches and valid variants | Restored **106,025 positive pairs** in the audited 250,000-business sample; a coverage correction, not a separately measured accuracy increment |
| Target-only address dropout, 10% | Match naturally missing target addresses | Preserved Source 1 and the field separator; completed CE validation loss decreased across three epochs |
| Exclude split-size-dependent count/IDF features from classifiers | Different file sizes made absolute frequencies a shortcut | An earlier run reported about **0.8 leaderboard percentage points lost** despite better holdout. These features remain excluded; retrieval can still use rarity weighting |
| Keep neural `k=24`, rescue `k=8` | Avoid spending compute on a nearly saturated candidate set | Completed R12 oracle reached **0.999082 F0.5**; rejection of retrieved true matches became the larger bottleneck |
| Raise encoder cap from 1M to 2M | Use L4 capacity | Cap was non-binding: the completed run had **832,483 triples**. Raising it did not create more eligible examples |
| CE batch 64, length bucketing, bounded caches, OOM batch reduction | Increase throughput within GPU/RAM limits | Engineering improvements supporting the completed run; not separate accuracy gains |
| France cutoff `0.719 -> 0.85 -> 0.90` | Reduce overconfident French look-alike matches | Final branch records public **0.983713 -> 0.984124 -> 0.984248**; no labeled France holdout or private gain was established |

**Measured R12 training.** The CE sampled up to **250,000 businesses**, increased from the earlier 180,000 profile, producing **2,096,022 pairs per epoch**. Fold-9 validation loss decreased **0.054948 -> 0.043568 -> 0.042299** across three epochs. This is a training diagnostic, not entity-matching F0.5. The final pair/business fusion models used depths **8 / 7**, learning rate **0.04**, regularization **5 / 8**, and early stopping.

**Experiments that retained R12.** R15 added cross-source donor and alternative-margin features; R16-fast added business-presence prediction; R15-rescue targeted missing-address pairs; R16 CE fusion used existing R14 CE-A, swapped-order CE-A, CE-B, and graph scores. The completed runs shared during development fell back to R12 because the proposals failed the improvement gate. A fallback's validation PASS means its file is valid, not that a new model improved. Their full logs and weights are not all committed; branch names alone do not establish results.

Details: [R12 review and positive-coverage audit](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/reports/r12_accuracy_review.md), [completed logs](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/tree/r12/reports/r12_run_logs), and [final experiment summary](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/final-submission/Documentation_template.md).

## 6. Evaluation and results

For a business with `TP` correct matches, `FP` incorrect matches, and `FN` missed matches:

```text
F0.5 = 1.25 * TP / (1.25 * TP + FP + 0.25 * FN)
```

Compute the score per Source 1 business, then average. A correct empty prediction for a true singleton scores 1. False positives are penalized more than false negatives, so lowering a cutoff can hurt even when recall rises. Pair precision/recall are aggregate metrics; they are not the per-business macro score.

| Version / evaluation | Local macro F0.5 | Public leaderboard F0.5 |
| --- | ---: | ---: |
| Early CPU CatBoost, 904-business holdout | 0.9255 | Not established for this checkpoint |
| R10 stage 2 | 0.987001 | 0.975, team-reported |
| R11 stage 2 | 0.987234 | 0.977, team-reported |
| R12 graph reference | 0.988421 | No separate score in saved run |
| R12 selected CE fusion | **0.990388** | **0.983713** in final write-up; initially reported as approximately 0.984 |
| Final France-adjusted decisions | US/India decisions retained from R12 | **0.984248**, documented in final-submission write-up |

The CPU baseline used a smaller holdout and a different pipeline. It is project history, not a controlled comparison with the later 220,507-business evaluation.

| Completed R12 fold-4 measure | Result |
| --- | ---: |
| Businesses evaluated | 220,507 |
| Macro F0.5 | 0.990387533 |
| Pair precision | 0.998661580 |
| Pair recall | 0.973913283 |
| India macro F0.5 | 0.991566657 |
| US macro F0.5 | 0.989603450 |
| Candidate oracle macro F0.5 | 0.999081939 |
| Candidate oracle pair recall | 0.997051727 |

The oracle assumes perfect decisions over retrieved candidates: it is a ceiling, not an achieved model score. Saved VM metrics have `amazon_score: null` because evaluation preceded submission; later public scores are recorded separately in the final write-up.

### Validation protocol and limits

Business-level partitions keep each business's pairs together. Later folds use a hash of the fixed Source 1 row index. Independently normalized runs must align IDs and verify fold membership before score fusion.

| Component | Training partitions | Selection / reporting |
| --- | --- | --- |
| Stage-1 XGBoost | Complementary 0/8 and 1/9 groups | Cross-fitted predictions for downstream training |
| Neural bi-encoder | 0/1/8/9 | Excludes downstream training folds and 3/4 |
| Cross-encoder | 0/1/8 | Early stopping on 9 |
| Stage 2 | 2/5 | Fold 3 tuning |
| Graph | 6/7 | Fold 3 tuning |
| Final R12 CE fusion | 6/7 | 3A early stopping/proposal selection; 3B gate |
| Local reporting | No fold-4 fitting | Fold 4 after freezing the choice |

A new final layer must improve 3B macro F0.5 by at least **0.0005**, have a positive approximate one-sided 95% lower bound, and avoid a labeled-country regression greater than **0.002**. Otherwise it retains the completed reference predictions.

Earlier layers used fold 3, and several experiments inspected fold 4. These are **not pristine, fully nested holdout estimates**. Public cutoff calibration cannot establish private generalization. We do not claim a verified private rank or 0.99 public score.

## 7. Reproduction

### Supply organizer data

Raw challenge records are not included in Git. Obtain the permitted student-resource archive and arrange it as follows:

```text
student_resource/
  dataset/
    train/
      train_source1.tsv
      train_source2.tsv
      train_source3.tsv
      train_ground_truth.tsv
    test/
      test_source1.tsv
      test_source2.tsv
      test_source3.tsv
  utils/
    validate_submission.py
```

### Earlier CPU baseline from main

This path uses the included CatBoost model and SQLite FTS5; it does not reproduce the final neural submission.

```bash
git clone https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge.git
cd Star_Coders_Amazon_ML_Challenge
bash scripts/setup.sh
.venv/bin/python -u scripts/run_full_inference.py \
  --dataset /absolute/path/to/student_resource/dataset --workers 12
```

Use Python 3.12 on Linux, macOS, or WSL2 for this POSIX-locking baseline. The [baseline guide](code/business_entity_resolution/README.md) covers retraining, checkpoints, validation, and packaging. `.venv/bin/python scripts/status.py` reports its progress.

### Main neural experiment on an NVIDIA GPU

Use a separate R12 checkout to preserve existing checkpoints:

```bash
git clone --branch r12 --single-branch \
  https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge.git \
  Star_Coders_r12
cd Star_Coders_r12
```

Follow the [R12 environment/run guide](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/docs/README_r12.md). Once its dependencies are installed, inspect the plan without starting training:

```bash
python scripts/run_r10.py \
  --work work/r12 --output output/r12 \
  --dataset /absolute/path/to/student_resource/dataset \
  --validator /absolute/path/to/student_resource/utils/validate_submission.py \
  --device cuda --threads 30 --ann gpu-exact --r11-features \
  --encoder-pairs 2000000 --ce-train-businesses 250000 --plan
```

`run_r10.py` and `selected: r10` are inherited implementation names used inside R12; they do not mean that the archived run is a separate R10 submission.

The completed run used **GCP g2-standard-32: 32 vCPUs, 128 GB RAM, NVIDIA L4 24 GB, Ubuntu 24.04, Python 3.12, and a 200 GB persistent disk**. Runtime was approximately **12.5 hours** through validation. The [run archive](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/reports/r12_run_logs/README.md) records dependencies and timings. The neural path downloads pretrained E5 weights; no external business records or lookup APIs are used.

The VM launcher schedules shutdown one hour after its chosen job limit; inspect it before using a paid machine. Resume checks code, data, settings, dependency versions, and completed artifact fingerprints. Interrupted stages restart rather than resuming a partial neural epoch.

### Apply the final decision layer

From a `final-submission` checkout with the compatible environment and **completed R12 scores/artifacts**, run:

```bash
export PYTHONPATH=code/business_entity_resolution/src
python scripts/r14/final_decision.py \
  --work /absolute/path/to/completed/work/r12 \
  --france-threshold 0.90 --output output/final
```

The script applies the documented France-adjusted decisions without retraining. Neural weights, full caches, score exports, and all teammates' artifacts are not bundled on `main`. Training requires the organizer data and compute; applying this decision layer requires completed R12 artifacts. The archived original R12 submission predates the France cutoff adjustment.

## 8. Outputs and verification

| Output | Contents |
| --- | --- |
| `matching_results.tsv` | One row per test Source 1 business, with comma-separated selected Source 2/3 IDs or an empty list; this is scored |
| `candidate_pairs.tsv` | Exact candidates passed to the final matcher, not all early blocking hits; every selected match must be included |
| Run/selection/metrics metadata | Versions, parameters, partitions, frozen thresholds, results, and artifact identity |

Validate generated files with organizer ID checks enabled:

```bash
python /absolute/path/to/student_resource/utils/validate_submission.py \
  --matching output/final/matching_results.tsv \
  --candidate output/final/candidate_pairs.tsv \
  --test-dir /absolute/path/to/student_resource/dataset/test --check-ids
```

Also check match membership in candidates and exclusive target ownership. Validator PASS establishes structural correctness, not prediction quality. The original R12 output passed with **1,732,544 rows**, including **99,787 empty** and **1,632,757 nonempty** lists. Those counts refer to the original file, not the France-adjusted submission.

On neural branches, run the regression suite with:

```bash
export PYTHONPATH=code/business_entity_resolution/src
python -m unittest discover -s tests_v2
```

The R12 review includes an offline tiny-model pipeline test, fold isolation, missing-address augmentation, CE context consistency, and scoring-order/OOM retry checks. Synthetic tests verify behavior; GPU throughput and matching performance come from completed runs.

## 9. Lessons and remaining challenges

**Retrieval came first; decisions came next.** Neural retrieval rescued pairs omitted by lexical blocking. After candidate recall reached about 99.7%, rejecting retrieved true matches became the larger problem.

**Missing addresses remain difficult.** The R10/R11 review found that 72.5% of retrieved-but-rejected true matches lacked target addresses. A later R12 fold-4 audit shared during development found about 82% (14,495 of 17,674). These describe different runs/partitions, not all records. Without an address, similar business names are harder to distinguish.

**Context can help or shift.** Competitor ranks and sibling evidence improve decisions, but corpus counts, incomplete fold-specific competitor populations, or misaligned record indices can create misleading signals. The reported train/test adversarial AUCs around 0.65-0.69 indicate residual distinguishability, not proof that distribution shift disappeared.

**Compute must add useful evidence.** A non-binding pair cap changes nothing; another model on the same evidence can produce negligible gains. The gate retained R12 when follow-up evidence was insufficient.

**Country transfer remains unresolved.** France appears only at test time. Public probes improved the recorded public score, but there is no labeled French holdout or verified private result. Further work would examine address-aware multilingual disambiguation, hard negatives for generic names, joint target-record reasoning, and a fresh validation design.

## Project layout

```text
code/business_entity_resolution/
  src/er_baseline/       # Earlier SQLite retrieval and CatBoost solution
  src/er_v2/             # Lexical/neural retrieval, trees, graph and CE modules*
models/                 # Included historical baseline checkpoints
reports/                # Dataset analysis and available experiment evidence
docs/                   # Version-specific guides*
scripts/                # Profiling, training, inference and validation runners*
tests/                  # Baseline workflow tests
tests_v2/               # Neural/cascade regression tests*
```

`*` Contents vary by branch. Use the links above for the complete version you want to inspect; historical model files are not interchangeable between experiment families.

### Key references

- [Dataset scan and sampled difficulty analysis](reports/dataset_profile.md)
- [R10/R11 findings and R12 review](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/r12/reports/r12_accuracy_review.md)
- [R12 logs, thresholds, and original submission hash](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/tree/r12/reports/r12_run_logs)
- [Final methodology, score progression, and France probes](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/final-submission/Documentation_template.md)
- [R14 follow-up experiments](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/tree/r14/scripts/r14)
- [R16 pre-fusion experiment and input requirements](https://github.com/Aditya-1209/Star_Coders_Amazon_ML_Challenge/blob/codex/r16-fast-ce-fusion/docs/README_r16_fast_ce_fusion.md)
