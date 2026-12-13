# Model card: Task A cloud segmentation (U-Net)

The main Task A model, with the two baselines it is compared to. Data: see [data_card.md](data_card.md).

## What it does

Given one 15-min SEVIRI slot over the study area, the model returns for every pixel the probability that
the operational EUMETSAT Cloud Mask (CLM) calls it **cloudy**; a pixel is cloudy when the probability is at
least the cut-off chosen on the validation day.

- **Input:** 14 features per pixel on the 3 km grid: the 11 SEVIRI channels, the solar zenith angle,
  IR10.8 − IR12.0 and IR3.9 − IR10.8. Features are standardised with means and standard deviations computed
  on the training days only (NaN → 0, i.e. the training mean).
- **Output:** a cloud-probability image of the same size, and a binary mask.
- **Works on any image size** (fully convolutional; inputs are reflect-padded to a multiple of 8).

## Intended use

A **proof of concept**: a demonstration of an end-to-end, honestly evaluated EO segmentation pipeline.
**Not** an operational product and not a replacement for the CLM: it was trained to imitate the CLM, on
two weeks of data from one region and one season.

## Architecture and training

| | |
|---|---|
| Architecture | U-Net, 3 down-sampling levels, 32 → 64 → 128 → 256 channels, 1.9 M parameters |
| Training data | random 64 × 64 crops from 8 training days (768 slots), 6400 crops per epoch, random flips and 90° rotations |
| Loss | binary cross-entropy on labelled pixels only (*no data* pixels ignored) |
| Optimiser | AdamW, learning rate 1e-3 with cosine decay to ~0 over 30 epochs, weight decay 1e-4, mixed precision |
| Model selection | weights of the epoch with the lowest loss on the validation day (3 Sep) |
| Cut-off | probability cut-off with the best IoU on the validation day (0.28-0.33 depending on the seed) |
| Seeds | 42, 7, 2025; results are mean ± standard deviation over the three |
| Compute | ~160 s per run on an NVIDIA RTX 3060 Ti; inference of one slot well under a second on GPU |
| Settings | `configs/seg.yaml`; code `src/bora/models/unet.py`, `src/bora/train/unet.py` |

## Evaluation

- **Test set:** 8-10 Aug 2025 (288 slots), never used for any choice. Days are separated from training days
  by an unused gap day, so near-duplicate neighbouring slots cannot leak.
- **Metric:** IoU of the cloudy class, overall and by illumination (day: solar zenith ≤ 80°; night ≥ 90°;
  twilight in between). Reported next to an "always cloudy" reference, because 83 % of test pixels are cloudy.

| IoU of the cloudy class (test) | all | day | twilight | night |
|---|---|---|---|---|
| "Always cloudy" (reference) | 0.830 | 0.787 | 0.806 | 0.875 |
| Threshold on IR10.8 (291 K) | 0.911 | 0.893 | 0.865 | 0.931 |
| Gradient boosting (per pixel), 3 seeds | 0.942 ± 0.001 | 0.929 ± 0.001 | 0.925 ± 0.002 | 0.955 ± 0.001 |
| **U-Net, 3 seeds** | **0.955 ± 0.001** | **0.936 ± 0.001** | **0.950 ± 0.000** | **0.972 ± 0.000** |

On the validation day (clearer, 45 % cloudy): U-Net 0.851 ± 0.002, gradient boosting 0.828 ± 0.002,
threshold 0.696. The worst single test slot for the U-Net still has IoU 0.89.

## Where it fails

From the error analysis (`bora-seg-errors`, README section *Error analysis*):

- **Afternoon convection** (12-18 UTC): errors roughly double compared with night, as fringes around many small,
  growing clouds and broken edges.
- **Northern Senegal coast** (~15-16°N): a persistent false-alarm hot spot on coastal (mixed land/sea)
  pixels; Saharan dust is a possible cause, not verified.
- **Broken low cloud over the ocean**: the hardest scenes, where all three methods disagree with each other.
- **Twilight**: part of the error there is in the labels: the CLM's cloud cover jumps around a solar zenith
  angle of ~80° while the scene does not, and no model trained on the CLM can follow that switch.

## Limitations

- **It learns the CLM, including its mistakes.** "Error" means disagreement with the CLM, not with reality.
  A real accuracy assessment would need independent references (e.g. lidar or radar cloud profiles).
- **Narrow training distribution:** two weeks of peak monsoon, one ~1100 × 560 km area. Expect worse results
  in the dry season (dust, clear skies), at other latitudes, or for other viewing geometries.
- **Seeds measure training variability, not data variability.** The ± values do not cover a change of season
  or year; there is one test period.
- **Single slot, no time context.** The model does not use previous images, which could help with fast
  changes and with the twilight switch.
- **Only SEVIRI on Meteosat Second Generation.** MTG FCI has different channels and resolution; the pipeline
  would need retraining, not just reuse.

## Baselines in brief

- **Threshold on IR10.8:** cloudy if colder than 291 K (chosen on validation). Fails at dawn over cold clear
  land and misses warm low clouds over the ocean.
- **Gradient boosting** (`HistGradientBoostingClassifier`, ~100 trees, 2 M training pixels, early stopping on
  the validation day): the same 14 features, one pixel at a time. Most informative feature: IR9.7.
