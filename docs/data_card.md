# Data card: Bora data cube

What the data are, where they come from, how they were processed, what they may and may not be
used for. Covers the cube built in Phase 1 and used by Task A (cloud segmentation).

## Summary

| | |
|---|---|
| Content | Meteosat SEVIRI images (11 channels) and the operational Cloud Mask, every 15 min |
| Area | Senegal / Gambia coast and the adjacent eastern tropical Atlantic, 11-16°N, 20-10°W |
| Periods | 4-10 Aug 2025 and 28 Aug-3 Sep 2025 (UTC), peak of the West African monsoon |
| Timesteps | 1344 (2 × 7 days × 96), all present |
| Grid | 188 × 366 pixels, 3 km, Lambert Azimuthal Equal Area centred on 13.5°N 15°W |
| Format | one Zarr store, one chunk per timestep; ~1.6 GB compressed |
| Built by | `bora-build-cube` (`configs/data.yaml`, `configs/area.yaml`) |
| Not in this repository | the cube itself and the raw files (licence: see below) |

## Sources

| Collection | Data Store ID | What is used |
|---|---|---|
| SEVIRI Level 1.5 High Rate, 0° service | `EO:EUM:DAT:MSG:HRSEVIRI` | the Native (`.nat`) file of each product |
| Cloud Mask (CLM), 0° service | `EO:EUM:DAT:MSG:CLM` | the GRIB file of each product |

Both are distributed by the EUMETSAT Data Store and were downloaded with `eumdac`. Collection IDs were
checked against the public catalogue before use.

## Variables

| Variable | Dimensions | Units / values |
|---|---|---|
| `seviri` | time, channel, y, x | VIS0.6, VIS0.8, NIR1.6: reflectance (%); IR3.9 to IR13.4 (8 channels): brightness temperature (K) |
| `cloud_mask` | time, y, x | 0 clear water, 1 clear land, 2 cloudy, 3 no data |
| `solar_zenith` | time, y, x | degrees, computed from the scan time and pixel position (> 90° = night) |
| `scan_time` | time | actual scan time of the area (the nominal slot + ~7 min) |
| `present` | time | whether the slot was written (all true) |
| `lat`, `lon` | y, x | degrees (WGS84), pixel centres |

The HRV (high-resolution visible) channel is not used: it has a different grid and no night signal.

## Processing

1. **Download** only the needed file inside each product, with retries (Data Store HTTP 500 errors and
   truncated downloads happened and were retried automatically).
2. **Calibrate** SEVIRI with `satpy` (`seviri_l1b_native` reader): reflectance for solar channels,
   brightness temperature for thermal channels.
3. **Reproject** SEVIRI and the Cloud Mask to the same 3 km grid with **nearest-neighbour** resampling
   (`pyresample`, radius 6 km). Nearest neighbour keeps measured values unsmoothed and is the only valid
   choice for class labels.
4. **Write** the slot into the Zarr cube and **delete the raw files** (~360 GB streamed in total, never more
   than ~0.4 GB on disk at once).

## Quality

- Missing SEVIRI values: 0 %. Cloud Mask *no data*: 0.13 % of pixels (ignored in training and scoring).
- Alignment check (`notebooks/01_cube_check.ipynb`): every pixel colder than 233 K in IR10.8 is labelled
  cloudy; median IR10.8 is 293 K for clear and 269 K for cloudy pixels.
- Cloudy pixels: 74.6 % overall; 45 % on the validation day (3 Sep), 83 % on the test days (8-10 Aug).

## Known limitations and biases

- **Two weeks, one season, one region.** Everything is monsoon conditions over a coast. Dry-season scenes
  (Saharan dust, clear skies, marine stratocumulus) are absent; nothing here supports claims about them.
- **Cloudy-heavy.** Three pixels out of four are cloudy, so accuracy alone is misleading (see the model card).
- **The labels are an algorithm, not ground truth.** The Cloud Mask is produced by threshold tests on the
  same SEVIRI channels. Its errors (thin cirrus, low cloud at night, dust, coasts) are inherited by any model
  trained on it.
- **The Cloud Mask changes behaviour at twilight.** Around a mean solar zenith angle of ~80° its cloud cover
  jumps between consecutive slots while the scene barely changes (Task A error analysis, README). This is
  consistent with a switch between daytime and twilight tests; treat twilight labels as noisier.
- **Nearest-neighbour regridding** keeps the native ~3 km footprint; coastlines and cloud edges are
  mixed pixels at this resolution.

## Licence and attribution

- Cloud Mask: EUMETSAT *Core* data (CC-BY-4.0).
- SEVIRI Level 1.5: EUMETSAT *Recommended* data. Access requires accepting the Meteosat level 1 licence in
  the EUMETSAT User Portal. That licence forbids redistributing the original numerical data, so this
  repository publishes code, metrics and figures only, never raw files or the cube.
- Every figure derived from these data carries "Contains modified EUMETSAT Meteosat data 2025".
- Policy: [EUMETSAT data policy](https://user.eumetsat.int/resources/user-guides/data-registration-and-licensing).
