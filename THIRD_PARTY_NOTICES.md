# Third-Party Notices

This file describes third-party datasets, images, code, and pretrained models used by `plant-phenology`.

Original source code in this GitHub repository is licensed under the [MIT License](LICENSE). That license does not replace or modify the terms governing third-party data, photographs, submodules, or pretrained model weights.

## Distribution Summary

- **This GitHub repository (`etiennegodin/plant-phenology`):** Redistributes **no** raw photographs and **no** `.pth` model weights. Third-party DINOv3 code is referenced via a Git submodule pointer (`external/dinov3`) rather than vendored files.
- **Companion Hugging Face Hub releases:** Reconciled dataset shards + per-photo attribution ([`etiennegodin/inat-plant-phenology-cc-by-nc-107k`](https://huggingface.co/datasets/etiennegodin/inat-plant-phenology-cc-by-nc-107k)) and trained `v1` checkpoints ([`etiennegodin/plant-phenology-bioclip2`](https://huggingface.co/etiennegodin/plant-phenology-bioclip2), [`etiennegodin/plant-phenology-dinov3`](https://huggingface.co/etiennegodin/plant-phenology-dinov3)) are published separately for **non-commercial research and educational use**, subject to the contributor and upstream backbone licenses below.

---

## 1. Source Observations & Photographs (iNaturalist via GBIF)

The `v1` benchmark (`106,634` observations / `173,675` reconciled photos) is curated from [iNaturalist Research-grade Observations](https://doi.org/10.15468/ab3s5x) accessed via GBIF Occurrence Download [`0000707-261110092616502`](https://doi.org/10.15468/dl.0000707-261110092616502) (10 November 2026).

Individual observations and photographs retain their original contributor licenses:

- **Observation-level licenses (`106,634` GBIF occurrence records):**
  - [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): `97,655` (`91.6%`)
  - [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): `5,026` (`4.7%`)
  - [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): `3,953` (`3.7%`)

- **Per-photo licenses (`173,675` reconciled images in `photo_attribution.parquet`):**

  | License | Photos | Share |
  | :--- | ---: | ---: |
  | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | 156,131 | 89.90% |
  | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 8,992 | 5.18% |
  | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | 5,902 | 3.40% |
  | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) | 1,685 | 0.97% |
  | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | 441 | 0.25% |
  | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 349 | 0.20% |
  | [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) | 175 | 0.10% |

- **Attribution & terms:** Per-photo creator, rights holder, observation URL, image URL, and license URL metadata are distributed alongside the Hugging Face dataset in `photo_attribution.parquet` (keyed on `photo_id`). Because `91.1%` of photos (`91.6%` of observations) carry Non-Commercial (`-NC`) restrictions and `1.1%` carry No-Derivatives (`-ND`) terms, the `v1` dataset and models trained on it are restricted to **non-commercial research and educational use**, and users redistributing or displaying individual images must consult `photo_attribution.parquet` and comply with each image's license.
- **GBIF citation:**
  > GBIF.org (10 November 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.0000707-261110092616502 (Dataset: iNaturalist Research-grade Observations, https://doi.org/10.15468/ab3s5x)

---

## 2. BioCLIP 2

BioCLIP 2 is a third-party pretrained vision-language foundation model developed by the Imageomics Institute. Upstream code and weights are released under the [MIT License](https://huggingface.co/imageomics/bioclip-2).

- **Materials used:** Pretrained ViT-L/14 vision-tower weights (`OpenCLIP` model identifier `hf-hub:imageomics/bioclip-2`; text tower discarded).
- **Redistributed in this GitHub repository:** No.
- **Redistributed on Hugging Face Hub:** Yes — fine-tuned vision-tower + CLAM-MB MIL weights are published in [`etiennegodin/plant-phenology-bioclip2`](https://huggingface.co/etiennegodin/plant-phenology-bioclip2) (`model.pth`, release `v2`, MLflow run `13a2c0e39013484599814efb261dcc52`) under `CC-BY-NC-4.0` due to the non-commercial training corpus.

---

## 3. DINOv3

DINOv3 is a third-party self-supervised vision foundation model released by Meta Platforms. Use and distribution of DINOv3 code, weights, and derivative works are governed by Meta's **[DINOv3 License](external/dinov3/LICENSE.md)** (Last Updated: August 19, 2025).

- **Materials used:** Model architecture code (`facebookresearch/dinov3` Git submodule at `external/dinov3`, commit `6876159`) and frozen ViT-B/16 pretrained weights (`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` / `facebook/dinov3-vitb16-pretrain-lvd1689m`).
- **Redistributed in this GitHub repository:** No (`external/dinov3` is a Git submodule reference, and `.pth` checkpoints are not tracked in Git).
- **Redistributed on Hugging Face Hub:** Yes — frozen `dinov3_vitb16` encoder weights are bundled with the trained Patch Cross-Attention head inside `model.pth` in [`etiennegodin/plant-phenology-dinov3`](https://huggingface.co/etiennegodin/plant-phenology-dinov3) (`v1`, MLflow run `6b00e7f8cb8d4768a2c845f0f03e0c71`), governed jointly by Meta's [DINOv3 License](external/dinov3/LICENSE.md) (including Section 1.b redistribution and publication-acknowledgment terms) and non-commercial `CC-BY-NC-4.0` training-data restrictions.
