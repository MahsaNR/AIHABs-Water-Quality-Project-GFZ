"""Shared Google Earth Engine functions for notebooks 3 to 8."""

import ee
import geemap
import matplotlib.pyplot as plt
import pandas as pd


def mask_s2_clouds(image):
    """Mask clouds and cirrus with the QA60 band and scale to reflectance."""
    qa = image.select("QA60")
    mask = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
    return (
        image.updateMask(mask)
        .divide(10000)
        .select("B.*")
        .copyProperties(image, ["system:time_start"])
    )


def load_sentinel2(area, start, end, max_cloud, collection="COPERNICUS/S2_SR"):
    """Load Sentinel-2 images, mask clouds, clip and resample to 10 m."""
    dataset = (
        ee.ImageCollection(collection)
        .filterBounds(area)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .map(mask_s2_clouds)
        .map(lambda image: image.clip(area))
    )
    projection = dataset.first().select("B2").projection()
    return dataset.map(lambda image: image.resample("bilinear").reproject(projection))


def apply_scale_factors(image):
    """Convert Landsat Collection 2 Level 2 values to reflectance and Kelvin."""
    optical = image.select("SR_B.").multiply(0.0000275).add(-0.2)
    thermal = image.select("ST_B.*").multiply(0.00341802).add(149.0)
    return image.addBands(optical, None, True).addBands(thermal, None, True)


def add_indices(image, ndwi, ndvi):
    """Add NDWI and NDVI, each calculated from the two given bands."""
    return image.addBands([
        image.normalizedDifference(ndwi).rename("ndwi"),
        image.normalizedDifference(ndvi).rename("ndvi"),
    ])


def mean_per_image(dataset, area):
    """Return the mean of every band over the area, for each image."""
    def add_mean(image, results):
        mean = image.reduceRegion(reducer=ee.Reducer.mean(), geometry=area.geometry())
        return ee.List(results).add(mean)

    return dataset.iterate(add_mean, ee.List([])).getInfo()


def image_dates(dataset):
    """Return the acquisition date of each image."""
    times = ee.List(dataset.aggregate_array("system:time_start"))
    return times.map(lambda t: ee.Date(t).format("YYYY-MM-dd")).getInfo()


def sample_points(dataset, points, columns, csv_file, scale):
    """Sample every image at the points, save a CSV file and add readable dates."""
    samples = (
        dataset.select(columns)
        .map(lambda image: image.sampleRegions(collection=points, scale=scale))
        .flatten()
    )
    geemap.ee_to_csv(samples, filename=csv_file)
    data = pd.read_csv(csv_file)
    # Both Sentinel-2 and Landsat image IDs contain the date as YYYYMMDD
    date = data["system:index"].str.extract(r"(20\d{6})")[0]
    data["Date"] = pd.to_datetime(date, format="%Y%m%d").dt.strftime("%B-%Y")
    return data


def plot_time_series(dates, means, bands, ylabel):
    """Plot the mean value of one or more bands over time."""
    plt.figure(figsize=(50, 25))
    for band in bands:
        plt.plot(dates, [image[band] for image in means], marker="o", label=band.replace("B", "Band-"))
    plt.ylabel(ylabel, fontsize=45)
    plt.xlabel("Image acquisition date", fontsize=45)
    plt.xticks(rotation=70, fontsize=30)
    plt.yticks(fontsize=35)
    plt.legend(loc="best", prop={"size": 30})
    plt.show()


def plot_point(data, point, columns, title, ylabel):
    """Plot a time series of several columns for one sampling point."""
    values = data[data["Name"] == point]
    plt.figure(figsize=(70, 40))
    for column, label in columns.items():
        plt.plot(values["Date"], values[column], marker="o", linewidth=5, label=label)
    plt.title(title, fontsize=65)
    plt.ylabel(ylabel, fontsize=55)
    plt.xlabel("Image acquisition date", fontsize=55)
    plt.xticks(rotation=70, fontsize=45)
    plt.yticks(fontsize=45)
    plt.legend(loc="upper right", prop={"size": 40})
    plt.show()
