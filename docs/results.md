# Benchmark Results

This report documents the evaluation of **BioCLIP 2** (top 1 transformer block unfrozen + CLAM-MB pooling) and **DINOv3** (frozen + patch cross-attention) on the frozen `gbif_cv_pheno_v1` benchmark against a three-rung **no-pixel baseline ladder**.

![In-Distribution & OOD Generalization with Paired Bootstrap Deltas](figs/ood_generalization_and_delta.png)

---

## Metric Choice: Why PR-AUC Normalized Excess?

Class prevalences shift across evaluation splits—for example, `Flowering` ranges from 54.3% (`test_geo_1`) to 69.0% (`test_species`), and `Flower_Budding` ranges from 13.2% (`test_geo_2`) to 20.6% (`test_species`). Because raw PR-AUC has a no-skill floor equal to class prevalence $p$, raw PR-AUC cannot be compared cleanly across splits or against within-species subsets.

I therefore lead with **PR-AUC Normalized Excess**:

$$\text{PR-Norm-Excess} = \frac{\text{PR-AUC} - p}{1 - p}$$

A prevalence-only classifier scores 0.0 and a perfect classifier scores 1.0, putting every split and class on a common scale. Raw PR-AUC is included in the collapsible appendix below.

---

## 1. No-Pixel Baseline Ladder vs. Vision Finalists

To check how much visual models add beyond taxonomic priors and seasonal/geographic cues, I compare both vision finalists against three increasingly strong **no-pixel** baselines fitted strictly on `train`:

1. **Global Prior (`baseline_global`):** constant training-set prevalence per class.
2. **Species Prior (`baseline_species`):** empirical Bayes hierarchical taxonomic backoff (`species → genus → family → order → class → global`, see [`queries/datasets/inat_pheno_107k/baselines/species.sql`](../queries/datasets/inat_pheno_107k/baselines/species.sql) and [`queries/common/macros/taxonomy_priors.sql`](../queries/common/macros/taxonomy_priors.sql)), shrinking sparse taxon counts toward parent-rank priors.
3. **Metadata GBM (`baseline_gbm`):** LightGBM trained on day-of-year, coordinates, ecoregions, and taxonomy (no pixels).

I report both **Pooled** scores (3-seed mean ± std for vision models) and **Within-Species** scores (evaluated on the primary registered checkpoint `seed=42`, averaging per-`taxonID` scores across all taxa with at least **5 positives and 5 negatives** in that split: 55–77 qualifying taxa per class in `test`, 51–83 across `test_geo_1`–`4`, and 39–53 of the 87 species in `test_species`). Any constant-per-species predictor scores 0.0 within species by construction.

### Macro PR-AUC Normalized Excess

| Model | Pooled `test` | Pooled `geo_ood` (mean 1–4) | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global Prior (no pixels) | 0.000 | 0.000 | 0.000 | 0.000\* | 0.000\* | 0.000\* |
| Species Prior (no pixels) | 0.482 | 0.449 | 0.125 | 0.000\* | 0.000\* | 0.000\* |
| Metadata GBM (no pixels) | 0.706 | 0.606 | 0.226 | 0.662 | 0.533 | 0.257 |
| DINOv3 (frozen, Cross-Attn) | 0.795 ± 0.004 | 0.753 ± 0.003 | 0.699 ± 0.005 | 0.784 | 0.748 | 0.638 |
| **BioCLIP 2 (1-block, CLAM-MB)** | **0.828 ± 0.001** | **0.788 ± 0.001** | **0.705 ± 0.009** | **0.815** | **0.784** | **0.667** |

*\*By definition, constant-per-species predictors have zero ranking skill within any single species.*

**Key findings:**
- **Pixels dominate metadata:** Both vision models outperform the Metadata GBM by **+0.089 to +0.182** on seen-species splits (`test`, `geo_ood`) and by **+0.473 to +0.479** on unseen species (`test_species`), where metadata shortcuts degrade sharply (0.226).
- **Within-species ranking holds up on unseen taxa:** On pooled `test_species`, BioCLIP 2 and DINOv3 are virtually tied (0.705 vs. 0.699, with higher seed variance ±0.009), yet strictly *within* unseen species (`ws_test_species`), BioCLIP 2 retains a **+0.029** margin (0.667 vs. 0.638)—similar to its +0.031 margin on `ws_test` and +0.036 on `ws_geo_ood`. This suggests BioCLIP 2 is not merely leaning on seen-species priors; post-hoc calibration analysis (Section 4) further shows that DINOv3 maintains tighter pooled ECE on `test_species` (`0.0228` vs. `0.0404`) while BioCLIP 2 retains a slight edge in locked Macro F1 (`0.7225` vs. `0.7201`).

<details>
<summary><strong>Per-Class PR-AUC Normalized Excess (Flowering, Fruiting, Flower Budding)</strong></summary>

#### Flowering
| Model | Pooled `test` | Pooled `geo_ood` | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Species Prior | 0.750 | 0.714 | 0.248 | 0.000 | 0.000 | 0.000 |
| Metadata GBM | 0.887 | 0.826 | 0.317 | 0.744 | 0.667 | 0.223 |
| DINOv3 (frozen) | 0.971 | 0.961 | **0.951** | 0.913 | 0.921 | 0.824 |
| **BioCLIP 2 (1-block)** | **0.979** | **0.969** | 0.948 | **0.939** | **0.941** | **0.865** |

#### Fruiting
| Model | Pooled `test` | Pooled `geo_ood` | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Species Prior | 0.512 | 0.461 | 0.056 | 0.000 | 0.000 | 0.000 |
| Metadata GBM | 0.815 | 0.704 | 0.280 | 0.786 | 0.601 | 0.391 |
| DINOv3 (frozen) | 0.891 | 0.862 | 0.769 | 0.853 | 0.818 | 0.679 |
| **BioCLIP 2 (1-block)** | **0.923** | **0.896** | **0.785** | **0.898** | **0.837** | **0.703** |

#### Flower Budding (rarest & hardest class)
| Model | Pooled `test` | Pooled `geo_ood` | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Species Prior | 0.183 | 0.173 | 0.072 | 0.000 | 0.000 | 0.000 |
| Metadata GBM | 0.416 | 0.288 | 0.082 | 0.456 | 0.332 | 0.156 |
| DINOv3 (frozen) | 0.522 | 0.436 | 0.379 | 0.585 | 0.506 | 0.410 |
| **BioCLIP 2 (1-block)** | **0.581** | **0.500** | **0.382** | **0.609** | **0.573** | **0.433** |

</details>

<details>
<summary><strong>Raw Macro PR-AUC (Appendix)</strong></summary>

| Model | Pooled `test` | Pooled `geo_ood` | Pooled `test_species` | Within-Sp. `test` | Within-Sp. `geo_ood` | Within-Sp. `test_species` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global Prior | 0.326 | 0.321 | 0.360 | 0.000\* | 0.000\* | 0.000\* |
| Species Prior | 0.609 | 0.590 | 0.420 | 0.000\* | 0.000\* | 0.000\* |
| Metadata GBM | 0.771 | 0.700 | 0.491 | 0.777 | 0.706 | 0.544 |
| DINOv3 (frozen) | 0.832 ± 0.003 | 0.801 ± 0.003 | 0.768 ± 0.004 | 0.848 | 0.829 | 0.735 |
| **BioCLIP 2 (1-block)** | **0.858 ± 0.001** | **0.829 ± 0.000** | **0.773 ± 0.007** | **0.870** | **0.852** | **0.758** |

</details>

![Per-class PR-AUC Normalized Excess Heatmap](figs/pr_norm_excess_per_class_heatmap.png)

---

## 2. Observer-Level Cluster Bootstrap (95% CIs & Paired Deltas)

Because iNaturalist observations from the same observer (`recordedBy`) are correlated (shared camera, framing, locality, and date), row-level bootstrapping underestimates test-set variance. I therefore compute **paired observer-level cluster bootstrap 95% confidence intervals** ($B = 1{,}000$ resamples of `recordedBy` clusters with replacement, using identical cluster draws for both models on the primary registered checkpoint `seed=42`).

| Split | BioCLIP 2 (`norm_excess` [95% CI]) | DINOv3 (`norm_excess` [95% CI]) | Paired $\Delta$ (`BioCLIP 2 − DINOv3`) [95% CI] | Significant ($\alpha = 0.05$)? |
| --- | --- | --- | --- | --- |
| `test` (ID) | 0.8298 [0.8162, 0.8428] | 0.7945 [0.7780, 0.8091] | **+0.0353 [+0.0258, +0.0458]** | **Yes** |
| `test_geo_1` | 0.8161 [0.8003, 0.8330] | 0.7829 [0.7681, 0.7985] | **+0.0333 [+0.0187, +0.0470]** | **Yes** |
| `test_geo_2` | 0.7947 [0.7755, 0.8134] | 0.7599 [0.7452, 0.7760] | **+0.0348 [+0.0228, +0.0466]** | **Yes** |
| `test_geo_3` | 0.7998 [0.7828, 0.8164] | 0.7652 [0.7487, 0.7807] | **+0.0347 [+0.0246, +0.0458]** | **Yes** |
| `test_geo_4` | 0.7482 [0.7330, 0.7638] | 0.7202 [0.7042, 0.7349] | **+0.0280 [+0.0183, +0.0380]** | **Yes** |
| `test_species` | 0.6962 [0.6691, 0.7177] | 0.7012 [0.6818, 0.7209] | -0.0050 [-0.0215, +0.0126] | No (statistical tie) |

- **5 of 6 splits are statistically significant wins for BioCLIP 2**, led by `Flower_Budding` (+0.038 to +0.070, all significant) and `Fruiting` (+0.028 to +0.043, all significant).
- **Pairing removes shared observer variance:** On `test_geo_2`–`test_geo_4`, unpaired CIs slightly touch, yet the paired $\Delta$ CIs remain cleanly above zero (+0.018 lower bound).
- **Pooled `test_species` is a statistical tie** across all three classes, reflecting higher taxonomic variance across only 87 sampled unseen species (bootstrap `std` = 0.0125 vs. 0.0069 on `test`).

---

## 3. Backbone Selection & Aggregator Ablations (`val`)

Controlled runs on the full training set (100%, effective batch size 1,024 images, `lr = 5e-5`, 3 seeds) established the two finalists:

| Configuration | Total Params | Trainable Params | `val` Macro PR-AUC (3 seeds) | Notes |
| --- | ---: | ---: | ---: | --- |
| **BioCLIP 2 (1 block unfrozen) + CLAM-MB** | 305.1M | 13.8M | **0.8646 ± 0.0009** | Best overall (`Budding` 0.652, `Flowering` 0.989, `Fruiting` 0.953) |
| BioCLIP 2 (2 blocks unfrozen) + CLAM-MB | 305.1M | 26.4M | 0.8620 ± 0.0015 | 1.9× trainable params; early-stops sooner without gain |
| **DINOv3 (frozen) + Cross-Attention** | 86.7M | 1.07M | **0.8375 ± 0.0019** | 3.5× smaller total backbone; strong compact finalist |

**Aggregator × pretraining ablation (`val`, 50% train, 3 seeds):** Pairing frozen **DINOv3** with patch-token **Cross-Attention** reached **0.8145** macro PR-AUC vs. **0.7223** with CLS-token **CLAM-MB** (**+0.092** overall, **+0.188** on `Flower_Budding`), indicating that DINOv3's spatial patch tokens preserve fine-grained cues (like small flower buds) that its CLS token discards.

![Backbone and Architecture Comparison](figs/pr_auc_opt2a_backbone_arch_comparison.png)

![BioCLIP 2 Unfreezing Depth Sweep](figs/pr_auc_opt2b_bioclip2_unfreezing_sweep.png)

---

## 4. Post-Hoc Calibration & Locked-Threshold Operating Points

Because both finalists were trained with `pos_weight` in `BCEWithLogitsLoss`, raw logits carry an additive shift proportional to $+\ln(w_c)$ on rarer classes (`Fruiting`, `Flower_Budding`), inflating raw probabilities above true prevalence (`Flower_Budding` mean raw prob `0.306` vs. `0.148` true prevalence on `val`). Per-class **Platt scaling** ($\hat{p}_c = \sigma(a_c z_c + b_c)$ with $a_c > 0$, preserving exact ROC-AUC / PR-AUC) and **plateau-centered F1 thresholds** (median of thresholds within `±0.002` of peak `val` F1) were fit strictly on `val` (`scripts/fit_calibration.py`) and locked in [`artifacts/calibration/`](../artifacts/calibration/):

| Model (`run_id`) | Class | Scale ($a$) | Bias ($b$) | Locked Thresh ($\tau$) |
| --- | --- | ---: | ---: | ---: |
| **BioCLIP 2 v2** (`13a2c0e3`) | `Flowering` | 1.0932 | +0.2201 | 0.435 |
| | `Fruiting` | 1.0358 | -1.0543 | 0.510 |
| | `Flower_Budding` | 0.9598 | -1.6029 | 0.330 |
| **DINOv3 v1** (`6b00e7f8`) | `Flowering` | 0.9456 | +0.4045 | 0.455 |
| | `Fruiting` | 0.8683 | -1.3796 | 0.535 |
| | `Flower_Budding` | 0.7946 | -1.5381 | 0.275 |

**Held-out evaluation using `val`-locked calibration & thresholds (zero refitting):**

| Split | BioCLIP 2 Brier (Raw → Cal) ↓ | BioCLIP 2 ECE-15 (Raw → Cal) ↓ | BioCLIP 2 Macro F1 (0.5 → Lock) ↑ | DINOv3 Brier (Raw → Cal) ↓ | DINOv3 ECE-15 (Raw → Cal) ↓ | DINOv3 Macro F1 (0.5 → Lock) ↑ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `val` *(fit)* | `0.0666 → 0.0498` | `0.0735 → 0.0095` | `0.8057 → 0.8167` (+0.0110) | `0.0814 → 0.0592` | `0.0828 → 0.0069` | `0.7696 → 0.7890` (+0.0194) |
| **`test`** | `0.0663 → 0.0511` | `0.0694 → 0.0106` | `0.8034 → 0.8144` (+0.0110) | `0.0823 → 0.0607` | `0.0792 → 0.0120` | `0.7628 → 0.7853` (+0.0224) |
| `test_geo_1` | `0.0722 → 0.0533` | `0.0801 → 0.0117` | `0.7888 → 0.8063` (+0.0175) | `0.0873 → 0.0637` | `0.0881 → 0.0097` | `0.7524 → 0.7692` (+0.0168) |
| `test_geo_2` | `0.0717 → 0.0536` | `0.0763 → 0.0120` | `0.7818 → 0.7905` (+0.0087) | `0.0877 → 0.0631` | `0.0875 → 0.0133` | `0.7447 → 0.7620` (+0.0173) |
| `test_geo_3` | `0.0756 → 0.0565` | `0.0790 → 0.0142` | `0.7842 → 0.7925` (+0.0083) | `0.0893 → 0.0654` | `0.0861 → 0.0145` | `0.7526 → 0.7650` (+0.0124) |
| `test_geo_4` | `0.0905 → 0.0830` | `0.0572 → 0.0404` | `0.7663 → 0.7540` (-0.0123) | `0.1063 → 0.0923` | `0.0697 → 0.0378` | `0.7359 → 0.7249` (-0.0111) |
| `test_species` | `0.1106 → 0.0900` | `0.0869 → 0.0404` | `0.7197 → 0.7225` (+0.0028) | `0.1155 → 0.0880` | `0.1045 → 0.0228` | `0.7186 → 0.7201` (+0.0015) |

- **Platt scaling vs. temperature scaling:** 1-parameter temperature scaling cannot remove the additive `pos_weight` logit shift (`Flower_Budding` `val` ECE stayed at `0.161–0.169`), whereas Platt scaling reduced `val` `Flower_Budding` ECE by **12.5×** on BioCLIP 2 (`0.1588 → 0.0127`) and **24×** on DINOv3 (`0.1580 → 0.0065`).
- **All 7 splits improve on Brier and ECE:** On `test` and `test_geo_1`–`test_geo_3`, macro ECE drops ~6–8× to `~0.010–0.014` and locked Macro F1 improves by `+0.008` to `+0.022`.
- **OOD prior shift on `test_geo_4`:** `Flower_Budding` prevalence jumps from `14.8%` (`val`) to `19.9%` (`test_geo_4`), so the uncalibrated high-recall `0.5` cutoff accidentally benefited on `test_geo_4` F1 even though calibrated probabilities remain strictly better on both Brier (`0.0905 → 0.0830`) and ECE (`0.0572 → 0.0404`).

---

## 5. Dataset Split Card & Leakage Verification

Generated from `datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb` (`dataset.all_splits` + `dataset.photo_observations`, pre-reconciliation; 31 unavailable photos across all 8 splits were dropped during download reconciliation, yielding 173,675 unique reconciled photos).

| Split | Obs | Photos | Photos/Obs | Observers | Species | L3 Ecoregions | Flowering % | Fruiting % | Budding % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 50,886 | 82,138 | 1.61 | 4,800 | 1,139 | 10 | 60.4% | 22.7% | 14.4% |
| `val` | 11,947 | 19,464 | 1.63 | 1,203 | 835 | 8 | 60.4% | 22.2% | 14.8% |
| `test` | 7,301 | 11,564 | 1.58 | 670 | 719 | 8 | 60.2% | 23.1% | 14.6% |
| `test_geo_1` | 7,300 | 10,661 | 1.46 | 1,855 | 679 | 9 | 54.3% | 25.1% | 13.9% |
| `test_geo_2` | 7,300 | 12,429 | 1.70 | 1,736 | 685 | 10 | 56.0% | 22.9% | 13.2% |
| `test_geo_3` | 7,300 | 12,780 | 1.75 | 1,465 | 678 | 8 | 59.0% | 21.0% | 15.6% |
| `test_geo_4` | 7,300 | 12,276 | 1.68 | 1,694 | 638 | 8 | 57.8% | 26.5% | 19.9% |
| `test_species` | 7,300 | 12,397 | 1.70 | 2,354 | 87 | 8 | 69.0% | 18.4% | 20.6% |

### Zero-Leakage Overlap Verification vs. `train`

| Split | Shared Observers w/ `train` | Shared Species w/ `train` | Shared L3 Ecoregions w/ `train` |
| --- | ---: | ---: | ---: |
| `val` | **0** | 786 | 8 |
| `test` | **0** | 692 | 8 |
| `test_geo_1` | **0** | 637 | 9 |
| `test_geo_2` | **0** | 640 | 10 |
| `test_geo_3` | **0** | 610 | 8 |
| `test_geo_4` | **0** | 562 | 8 |
| `test_species` | 1,379 | **0** | 8 |

- `val`, `test`, and all four geographic OOD splits (`test_geo_1`–`test_geo_4`) have **0 shared observers** with `train`.
- `test_species` has **0 shared species** with `train` (87 sampled species from 26 held-out genera / 97 excluded species within the `< 400 km` core footprint; see [docs/dataset.md](dataset.md)).

---

## Reproducibility

All summary CSVs in [`results/`](../results/) and figures in [`docs/figs/`](figs/) are generated from `data/model_evaluations.duckdb`, `data/eval_predictions/*.parquet`, and `datasets/gbif_cv_pheno/gbif_cv_pheno_v1.duckdb` via [`queries/datasets/inat_pheno_107k/reporting/`](../queries/datasets/inat_pheno_107k/reporting/) and [`notebooks/metrics/`](../notebooks/metrics/):

- [`queries/datasets/inat_pheno_107k/reporting/01_eval_macros_and_views.sql`](../queries/datasets/inat_pheno_107k/reporting/01_eval_macros_and_views.sql) & [`02_export_results.sql`](../queries/datasets/inat_pheno_107k/reporting/02_export_results.sql): DuckDB macros, `ws.*` / `lift.*` / `results.*` views, and CSV exports (`results/pr_*.csv`).
- [`queries/datasets/inat_pheno_107k/reporting/dataset_split_card.sql`](../queries/datasets/inat_pheno_107k/reporting/dataset_split_card.sql): split summary card, train-overlap leakage audit, and license counts.
- [`backbone_comparisons.ipynb`](../notebooks/metrics/backbone_comparisons.ipynb): `val` backbone × aggregator & unfreezing sweep plots.
- [`within_species_pr_auc.ipynb`](../notebooks/metrics/within_species_pr_auc.ipynb) & [`per_class_breakdown.ipynb`](../notebooks/metrics/per_class_breakdown.ipynb): within-species evaluation table (`within_species_evaluation`) and per-class heatmap.
- [`recordedBy_bootstrap.ipynb`](../notebooks/metrics/recordedBy_bootstrap.ipynb): paired observer-cluster bootstrap CIs (`boot.results`, `results/bootstrap_macro_ci.csv`).
- [`fig0_mil_attention_example.ipynb`](../notebooks/metrics/fig0_mil_attention_example.ipynb): Multi-photo bag & `CLAM-MB` attention examples (`docs/figs/mil_bag_attention_example.png`).
- [`fig1_ood_results.ipynb`](../notebooks/metrics/fig1_ood_results.ipynb): Figure 1 (`docs/figs/ood_generalization_and_delta.png`).
- [`scripts/fit_calibration.py`](../scripts/fit_calibration.py) & [`notebooks/calibration/calibration.ipynb`](../notebooks/calibration/calibration.ipynb): `val`-only Platt calibration fitting, plateau-centered threshold locking, held-out OOD calibration audit, and versioned [`artifacts/calibration/`](../artifacts/calibration/) JSON exports.
