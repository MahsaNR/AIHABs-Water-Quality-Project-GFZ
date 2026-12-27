# AIHABs: Satellite-Based Water-Quality Monitoring with Machine Learning

Python workflow for estimating chlorophyll, nitrate, total nitrogen and phosphorus in inland waters in Spain from Sentinel-2 and Landsat time series, using Google Earth Engine and machine learning.

This repository presents my contribution to **AIHABs (AI-powered Forecast for Harmful Algal Blooms)**, a European research project coordinated by Technological University Dublin. I worked on it as a Geospatial Data Scientist at the GFZ Helmholtz Centre for Geosciences in Potsdam, Germany, from April 2022 to March 2024.

## At a glance

| | |
|---|---|
| **Goal** | Estimate water-quality parameters related to algal blooms from satellite data |
| **Study area** | Inland waters in Spain, including the Minho river |
| **Satellite data** | Sentinel-2, Landsat 8/9 and harmonised Sentinel-2/Landsat time series |
| **Reference data** | Hydrochemical measurements |
| **Water quality indices** | NDWI, NDVI, EVI, FAI, AFAI and ABDI |
| **Target variables** | Chlorophyll, nitrate, total nitrogen and phosphorus |
| **Main tools** | Google Earth Engine, Jupyter Notebooks and Python (xarray, Rasterio, GDAL, GeoPandas, NumPy, pandas, scikit-learn, Matplotlib) |
| **Results** | R² above 0.9; data-extraction time reduced by 50% |

## Why it matters

Harmful algal blooms can degrade water quality and put people, animals and ecosystems at risk. Field sampling is accurate, but it covers only selected places and dates. Satellite time series add regular observations over large areas, which makes them a valuable complement to field measurements.

## Workflow

```mermaid
flowchart TD
    A[Sentinel-2 and Landsat 8/9 time series] --> B[Cloud handling and normalisation]
    B --> C["Water quality indices<br/>NDWI, NDVI, EVI,<br/>FAI, AFAI, ABDI"]
    C --> D[Extraction of satellite values at sampling points]
    E[Hydrochemical measurements] --> F[Combined dataset]
    D --> F
    F --> G[Model development and tuning]
    G --> H[Validation]
    H --> I["Estimated parameters:<br/>Chlorophyll<br/>Nitrate<br/>Total nitrogen<br/>Phosphorus"]
```

1. **Data access:** retrieve Sentinel-2, Landsat 8/9 and harmonised time series through Google Earth Engine.
2. **Preprocessing:** handle clouds and normalise the imagery.
3. **Spectral indices:** calculate six water quality indices, listed below.
4. **Data extraction:** extract satellite values at the points of interest with an automated Python workflow, using Earth Engine functions such as `normalizedDifference`, `reduceRegions` and `sampleRegions`.
5. **Data integration:** combine the extracted values with hydrochemical measurements.
6. **Modelling:** develop, tune and validate machine learning models for chlorophyll, nitrate, total nitrogen and phosphorus.

### Water quality indices

All six spectral indices were used as water quality indicators.

| Index | Full name |
|---|---|
| NDWI | Normalized Difference Water Index |
| NDVI | Normalized Difference Vegetation Index |
| EVI | Enhanced Vegetation Index |
| FAI | Floating Algae Index |
| AFAI | Adjusted Floating Algae Index |
| ABDI | Algal Bloom Detection Index |

## Results

- Achieved **R² above 0.9**, using around 200 satellite image time series combined with hydrochemical data
- Reduced the processing time for surface-water data extraction by **50%** through automation

## My contribution

- Accessed and preprocessed the satellite time series and calculated spectral indices
- Designed and built the Python workflow for extracting satellite values at points of interest
- Developed, tuned and validated the predictive models
- Coordinated technical work and data exchange with partner institutions

The most demanding part was building the extraction workflow, which turns large image time series into consistent values at individual sampling points.

## Tools

**Platforms and data:** Google Earth Engine, Jupyter Notebooks, Sentinel-2, Landsat 8/9

**Python libraries**

| Library | Purpose |
|---|---|
| earthengine-api | Access to Google Earth Engine from Python |
| xarray | Multi-dimensional satellite image time series |
| Rasterio, GDAL | Reading and processing raster data |
| GeoPandas | Sampling points and other vector data |
| NumPy, pandas | Numerical calculations and tabular data |
| scikit-learn | Model development, tuning and validation |
| Matplotlib | Plots and visualisation of results |

## Getting started

Download or clone this repository, then install the main libraries:

```bash
pip install notebook earthengine-api xarray rasterio geopandas numpy pandas scikit-learn matplotlib
```

GDAL is easiest to install with conda:

```bash
conda install -c conda-forge gdal
```

Accessing the satellite data requires a Google Earth Engine account and a registered Google Cloud project:

```python
import ee

ee.Authenticate()
ee.Initialize(project="your-project-id")
```

## Data availability

Sentinel-2 and Landsat imagery is openly available, including through the [Earth Engine Data Catalog](https://developers.google.com/earth-engine/datasets). The hydrochemical measurements are not included in this repository, so the modelling steps cannot be fully reproduced without them.

## Funding

AIHABs received funding from the European Union's Horizon 2020 research and innovation programme under grant agreement No. 869178 (AquaticPollutants), and from the German Federal Ministry of Education and Research under funding ID 03F0901A.

## Author

**Mahsa Nakhostinrouhi**
Earth observation data scientist, PhD in Remote Sensing and GIS
GitHub: [MahsaNR](https://github.com/MahsaNR)
