# Bora: ML nowcasting of West African storms from Meteosat data

> Cloud segmentation and 0-60 min IR nowcasting over the Senegal coast, where Sahelian storms
> leave Africa for the Atlantic, from raw Meteosat SEVIRI data to a containerised inference API.

*(Hero GIF: nowcast vs observation on a convective event. Coming in Phase 3.)*

## Status

| Phase | Content | Status |
|---|---|---|
| 0 | Repo, CI, single-file download | ✅ done |
| 1 | Ingestion + Zarr data cube | 🟡 reader, grid, cube, pipeline done; full download next |
| 2 | Task A: cloud segmentation | ⚪ |
| 3 | Task B: nowcasting 0-60 min | ⚪ |
| 4 | FastAPI service, Docker, MLflow | ⚪ |
| 5 | Documentation | ⚪ |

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
- **Temporal split**, not random (see Phase 2).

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

Code: MIT. Data: EUMETSAT, subject to the
[EUMETSAT data policy](https://user.eumetsat.int/resources/user-guides/data-registration-and-licensing).

- The Cloud Mask is a *Core* product (CC-BY-4.0). SEVIRI Level 1.5 is *Recommended* data: downloading it
  requires accepting the licence for Meteosat level 1 data in the EUMETSAT User Portal
  (profile → *My data licences*). Without it the Data Store returns `403 GeneralLicense required`.
- That licence forbids redistributing the original numerical data, so this repository never publishes raw
  files or the data cube: only code, metrics and figures.
- Figures carry the attribution "Contains modified EUMETSAT Meteosat data [year]".
