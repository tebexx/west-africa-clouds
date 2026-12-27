# Bora: machine learning on Meteosat data over West Africa

> **🚧 Work in progress.** Done: the data pipeline and cloud segmentation, with full evaluation.
> Next: 0-60 min nowcasting, then a containerised inference API.

Bora turns raw Meteosat SEVIRI images of the Senegal coast, where Sahelian storms leave Africa for the
Atlantic, into an analysis-ready data cube, and trains and compares models on it.

- **Data pipeline:** ~360 GB of raw satellite files streamed into a 1.6 GB Zarr cube, 1344/1344 time slots.
- **Cloud segmentation:** a U-Net reaches IoU **0.955 ± 0.001** on held-out days, against 0.942 for gradient
  boosting, 0.911 for a physical threshold and 0.830 for "always cloudy". Labels are EUMETSAT's operational
  Cloud Mask, so this measures agreement with that product, not with ground truth.

![Cloud segmentation error maps: threshold, gradient boosting and U-Net](docs/figures/task_a_error_maps.png)

*Where each model disagrees with the EUMETSAT Cloud Mask on two test slots
([details](#where-the-models-disagree-with-the-cloud-mask)). Contains modified EUMETSAT Meteosat data 2025.*

## Status

| Phase | Content | Status |
|---|---|---|
| 0 | Repo, CI, single-file download | ✅ done |
| 1 | Ingestion + Zarr data cube | ✅ done: 1344/1344 timesteps, 1.6 GB |
| 2 | Task A: cloud segmentation | ✅ done: U-Net test IoU 0.955 ± 0.001 (3 seeds) |
| 3 | Task B: nowcasting 0-60 min | ⏳ next |
| 4 | FastAPI service, Docker | ⚪ planned |
| 5 | Final documentation | ⚪ planned |

## Data

| Collection | ID | Cadence | Size / product |
|---|---|---|---|
| SEVIRI L1.5 High Rate, 0° | `EO:EUM:DAT:MSG:HRSEVIRI` | 15 min | ~180 MB zipped, ~270 MB `.nat` |
| Cloud Mask, 0° | `EO:EUM:DAT:MSG:CLM` | 15 min | ~3.4 MB (GRIB) |

Area: 11-16°N, 20-10°W (Senegal, Gambia, western Mali and ~1/3 eastern tropical Atlantic),
reprojected to a 3 km Lambert Azimuthal Equal-Area grid (`configs/area.yaml`).
Periods: two weeks at the peak of the 2025 West African monsoon (`configs/data.yaml`).

### Why the Senegal coast

- **Satellite is the only observing system**: weather radars are almost absent over the Sahel and
  there are none over the ocean, so satellite nowcasting fills a real gap.
- **Land-to-sea transition**: Sahelian mesoscale convective systems travel westward with African
  Easterly Waves and cross the coastline here; their diurnal cycle changes from land to ocean.
- **Atlantic hurricane nursery**: many Atlantic hurricanes grow from these waves (e.g. Erin, Aug 2025).
- **Near the SEVIRI sub-satellite point**: ~3 km, nearly square pixels, little viewing distortion.
- **Known hard cases for error analysis**: sun glint on the ocean, marine stratocumulus, Saharan dust.

## Design decisions

- **Download only the Native file** inside each product zip (`eumdac` entry download), not the archive.
- **Stream, crop, discard**: a full-disk SEVIRI Native file is ~270 MB, but our area is <1% of the disk.
  Two weeks at 15 min is ~360 GB raw against ~4 GB once cropped (360×185 px × 11 channels × float32,
  less after Zarr compression), so raw files are deleted right after they are added to the cube (`download.keep_raw`).
- **One Zarr chunk per timestep**: the build is parallel (3 worker processes) and resumable
  (slots already written are skipped), and a run that is interrupted is simply started again.
- **Temporal split by whole days**, not random (see [Evaluation design](#evaluation-design)).

## Data cube (Phase 1)

`bora-build-cube` searched the Data Store, then downloaded, cropped and deleted 1344 SEVIRI + Cloud Mask
products in 9 h (unattended, Windows scheduled task, 3 workers). Data Store errors (HTTP 500,
truncated downloads) were retried automatically: 0 slots failed.

| | |
|---|---|
| Timesteps | 1344 / 1344 (2 × 7 days, every 15 min) |
| Grid | 188 × 366 px, 3 km LAEA |
| Channels | 11 SEVIRI channels (HRV excluded) + Cloud Mask + solar zenith + scan time |
| Size | ~360 GB of raw files streamed → 1.6 GB cube; never more than ~0.4 GB of raw files on disk |
| Missing SEVIRI values | 0 % |
| Cloud Mask *no data* | 0.13 % |
| Cloudy pixels | 74.6 % (peak monsoon) |

Check: [`notebooks/01_cube_check.ipynb`](notebooks/01_cube_check.ipynb) shows IR10.8 with the aligned
Cloud Mask, the cloud and deep-convection cover of every slot, and the IR10.8 temperature distributions
of cloudy vs clear pixels (100 % of pixels colder than 233 K are flagged cloudy).

```bash
bora-build-cube --dry-run        # what would be downloaded
bora-build-cube                  # build / resume the cube (hours)
bora-cube-summary                # what the cube contains
bora-quicklook --time 2025-08-08T21:15   # map of one slot
```

## Task A: cloud segmentation (Phase 2)

**Question:** from the 11 SEVIRI channels of one 15-min slot, which pixels are cloudy?
**Labels:** the operational EUMETSAT Cloud Mask (CLM), class *cloudy* vs *clear* (water or land).

Details: [data card](docs/data_card.md) · [model card](docs/model_card.md).

> **Honesty note.** The labels are themselves the output of an algorithm (mostly per-pixel threshold tests),
> not ground truth. The models therefore learn to *emulate* the CLM, and "error" below means "disagreement
> with the CLM". The value of this task is the pipeline and the evaluation, not beating the CLM.

### Evaluation design

![Temporal split](docs/figures/task_a_split.png)

- **Split by whole UTC days, never by random pixels.** Two slots 15 min apart are almost the same image,
  so a random split would put near-copies of the test pixels in the training set and inflate every score.
- **A gap day** (unused) separates the training days from the test and validation days, so that a weather
  system crossing midnight cannot be seen on both sides.
- **Train:** 4-6 Aug and 28 Aug-1 Sep (8 days, 768 slots). **Test:** 8-10 Aug, which includes the
  tropical wave that later became Hurricane Erin. **Validation:** 3 Sep, a much clearer day (45 % cloudy
  against 77 % in training), on purpose: model choices must also hold when the weather changes.
- **The validation day is used for every choice:** the IR10.8 threshold, the probability cut-off of each
  model, early stopping. No choice was made on the test days. The U-Net was scored on them twice, before and
  after the [learning-rate change](#a-training-lesson-the-learning-rate-schedule), which was prompted by its noisy validation curve.
- **Metric: IoU of the cloudy class** (intersection over union), with F1, precision, recall and accuracy in
  `metrics.json`. Accuracy alone would mislead: with 83 % of test pixels cloudy, a model that answers
  "cloudy" everywhere is 83 % accurate. That **"always cloudy" reference** is reported next to every score.
- **Scores by illumination** (solar zenith angle): day (≤ 80°), twilight, night (≥ 90°), because the visible
  channels carry no signal at night.
- **Learned models are trained with 3 seeds** (42, 7, 2025) and reported as mean ± standard deviation, to
  separate real differences from training noise.

### Models

| Model | What it sees | Size / cost |
|---|---|---|
| Threshold on IR10.8 | one channel, one pixel: cloudy if colder than T; T = 291 K chosen on validation | 1 number |
| Gradient boosting (scikit-learn `HistGradientBoostingClassifier`) | 14 features of one pixel: 11 channels, solar zenith, IR10.8−IR12.0, IR3.9−IR10.8 | ~100 trees, 2 M training pixels, ~7 s on CPU |
| U-Net (PyTorch) | the same 14 features on 64 × 64 crops, so each pixel's neighbourhood too | 1.9 M parameters, ~160 s on an RTX 3060 Ti |

### Results on the test days

| IoU of the cloudy class | all | day | twilight | night |
|---|---|---|---|---|
| "Always cloudy" (reference) | 0.830 | 0.787 | 0.806 | 0.875 |
| Threshold on IR10.8 (291 K) | 0.911 | 0.893 | 0.865 | 0.931 |
| Gradient boosting, 3 seeds | 0.942 ± 0.001 | 0.929 ± 0.001 | 0.925 ± 0.002 | 0.955 ± 0.001 |
| **U-Net, 3 seeds** | **0.955 ± 0.001** | **0.936 ± 0.001** | **0.950 ± 0.000** | **0.972 ± 0.000** |

![Error by model and illumination](docs/figures/task_a_results.png)

- **Each step removes a large share of the remaining errors.** Error (1 − IoU) goes 8.9 % → 5.8 % → 4.5 %
  (−35 %, then −22 %).
- **The U-Net gain over gradient boosting (0.013 IoU) is about 10× the seed-to-seed spread (0.001)**, and it
  holds in every illumination group and on the validation day too (0.828 → 0.851). It is largest at
  night (−38 % errors) and at twilight (−33 %), smallest by day (−10 %).
- **Why context helps:** a pixel at the edge of a cloud, or under thin cirrus, is ambiguous on its own; its
  neighbours tell the U-Net whether it belongs to a cloud. The gradient-boosting model only sees one pixel.
- **Gradient-boosting feature importance** (drop in validation IoU when a feature is shuffled):
  IR9.7 (0.45) ≫ IR12.0 (0.11), VIS0.6 (0.10), IR8.7, IR10.8. Shuffling one IR channel while its correlated
  neighbours stay intact underestimates their shared role, so this ranks unique, not total, information.
- Validation-day scores are lower for every model (U-Net 0.851): with fewer, thinner clouds, edges and
  broken clouds weigh more. Full tables: `outputs/task_a/summary.md`, built by `bora-seg-summary`.

### Where the models disagree with the Cloud Mask

![Error maps on two test slots](docs/figures/task_a_error_maps.png)

Orange: called cloudy but clear in the CLM; magenta: called clear but cloudy.
- **Night, 10 Aug 03:08 UTC (bottom row).** Clear land cools below the 291 K threshold at night, so the threshold
  paints large false alarms (8.6 % of pixels); gradient boosting halves them using channel differences;
  the U-Net keeps only thin rims (2.2 %).
- **Afternoon, 9 Aug 14:07 UTC (top row).** Errors are concentrated on the edges of the broken convection
  over Senegal and Gambia, where the label itself is least certain; the three models make similar mistakes
  there, and the U-Net has the fewest false alarms (3.0 %).

### Error analysis: when, where, and the worst cases

`bora-seg-errors` scores every model on each of the 288 test slots separately and counts, for every pixel,
how often it is wrong. Per-slot numbers: `outputs/task_a/error_analysis/per_slot.csv`.

![Error by hour of the day](docs/figures/task_a_error_by_hour.png)

- **Dawn is the threshold's weak point.** Its error peaks at 06-07 UTC (15 %), almost all false alarms:
  clear land is coldest just before sunrise and drops below 291 K. Gradient boosting halves the peak;
  the U-Net hardly shows it, because channel differences and neighbouring pixels separate cold ground from cloud.
- **Afternoons are hard for every model** (12-18 UTC, U-Net error 6-8 % against 2-4 % at night). This is when
  convection is most active over land: many small, growing clouds and long, broken edges.
- **A spike at about 18:30 UTC on all three days is mostly in the labels.** In that slot the CLM's cloud
  cover drops at once (e.g. 9 Aug: 83 % → 80 %) while the scene barely changes, and every model jumps to
  false alarms. It happens when the mean solar zenith angle crosses ~80°, which is consistent with the CLM
  switching between its daytime and twilight tests. The models, trained on the CLM, cannot predict a
  change of algorithm, so part of the twilight "error" is label noise, not model error.

![Error frequency maps](docs/figures/task_a_error_frequency.png)

- **The threshold's false alarms follow the terrain** (south-east, towards the Guinea highlands, where nights
  are coldest) and **its misses sit over the ocean north-west**, where low marine clouds are warmer than 291 K.
- **The learned models share one hot spot: the northern Senegal coast** (~15-16°N). Coastal pixels mix sea and
  land, whose temperature and reflectance differ strongly, and this coast is also where Saharan dust often leaves the continent in summer,
  a known source of confusion for cloud masks. We have not verified the dust explanation on these days.
- U-Net false alarms on land: 2.5 % of slots per pixel (gradient boosting 4.2 %, threshold 6.7 %).

![The three worst test slots for the U-Net](docs/figures/task_a_worst_slots.png)

The three slots where the U-Net disagrees most with the CLM (at least 6 h apart, to show different events):

1. **8 Aug 17:07 UTC (IoU 0.89).** Over the ocean north-west the three models disagree with each other: the
   threshold misses the warm low clouds, gradient boosting calls the whole area cloudy, the U-Net falls in
   between. The CLM sees a broken, low cloud field here; this is the hardest kind of scene for every method.
2. **10 Aug 16:22 UTC (IoU 0.90).** Afternoon convection over land: errors are a fringe around hundreds of
   small clouds. Here the U-Net's spatial context helps the most (false alarms 3.9 % vs 4.7 % and 6.1 %).
3. **9 Aug 18:38 UTC (IoU 0.91).** Just after the CLM's twilight switch: all models report cloud over the
   ocean where the CLM now says clear (false alarms 8.1 % for both learned models). This is the label effect
   described above.

Even in the worst slot the U-Net keeps an IoU of 0.89: there are no catastrophic failures in the test days.

### A training lesson: the learning-rate schedule

![Constant vs cosine learning rate](docs/figures/task_a_lr_schedule.png)

The first U-Net run used a constant learning rate: the validation loss jumped from epoch to epoch, early
stopping kept a lucky epoch, and the U-Net only tied gradient boosting (test IoU 0.945 vs 0.942).
With a **cosine decay** (large steps first, small at the end) the weights settle, the best epoch moves to the
end of training (24-29 of 30), and the same architecture wins clearly (0.955). The training procedure mattered
as much as the architecture, and a single run would not have shown it.

### Reproduce

```bash
bora-seg-train-all     # threshold, then gradient boosting and U-Net for every seed (~15 min with a GPU)
bora-seg-summary       # mean ± std table → outputs/task_a/summary.md
bora-seg-figures       # the figures above → docs/figures/
bora-seg-errors        # error analysis: per-slot table, error maps by hour and place, worst slots
mlflow ui --backend-store-uri sqlite:///mlflow.db   # every run, with parameters and curves
```

## How to reproduce

```bash
# Python 3.11. Linux/WSL recommended for the geospatial stack.
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ,data,ml,nowcast,viz,service for the full stack
cp .env.example .env               # fill in your EUMETSAT Data Store API key/secret
make test
make smoke                         # downloads one SEVIRI and one CLM file
```

## License

Code: [MIT](LICENSE). Data: EUMETSAT, subject to the
[EUMETSAT data policy](https://user.eumetsat.int/resources/user-guides/data-registration-and-licensing).

- The Cloud Mask is a *Core* product (CC-BY-4.0). SEVIRI Level 1.5 is *Recommended* data: downloading it
  requires accepting the licence for Meteosat level 1 data in the EUMETSAT User Portal
  (profile → *My data licences*). Without it the Data Store returns `403 GeneralLicense required`.
- That licence forbids redistributing the original numerical data, so this repository never publishes raw
  files or the data cube: only code, metrics and figures.
- Figures carry the attribution "Contains modified EUMETSAT Meteosat data [year]".
