"""
extraction.py  (optional)
-------------------------
Build the wide monthly input table for one or more farm polygons from public
data on Microsoft Planetary Computer (no API key needed):

  Sentinel-2 L2A  -> NDVI, BSI   (SCL cloud/shadow mask, monthly median,
                                  stored as (index + 1) * 100)
  Sentinel-1 RTC  -> VH, VV (dB), RVI = 4*VH / (VV + VH) on linear power

Extra dependencies:  pip install pystac-client planetary-computer odc-stac geopandas

The production pipeline used a private openEO backend with Gaussian cloud
gap-filling; this module is a public, simpler equivalent. Check that the
value ranges you get match the ones the bundles were trained on (see
README "Data schema") before reusing trained bundles on extracted data.
"""
import numpy as np
import pandas as pd

S2 = "sentinel-2-l2a"
S1 = "sentinel-1-rtc"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
SCL_BAD = [0, 1, 3, 8, 9, 10]  # no-data, saturated, shadow, cloud med/high, cirrus


def _client():
    import planetary_computer
    import pystac_client

    return pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)


def _monthly(da, months):
    s = da.to_series() if hasattr(da, "to_series") else da
    s.index = pd.to_datetime(s.index).to_period("M").astype(str)
    s = s.groupby(level=0).median()
    return s.reindex(months)


def extract_farm(geometry, start, end, resolution=10):
    """Monthly NDVI/BSI/VH/VV/RVI for one polygon (GeoJSON-like dict, EPSG:4326).

    Returns a one-row dict {"YYYY-MM_<INDEX>": value}."""
    from odc.stac import load
    from shapely.geometry import shape

    geom = shape(geometry)
    months = [str(p) for p in pd.period_range(start, end, freq="M")]
    cat = _client()
    out = {}

    items = cat.search(collections=[S2], intersects=geometry, datetime=f"{start}/{end}",
                       query={"eo:cloud_cover": {"lt": 60}}).item_collection()
    if len(items):
        ds = load(items, bands=["B02", "B04", "B08", "B11", "SCL"], bbox=geom.bounds,
                  resolution=resolution, crs="EPSG:3857", groupby="solar_day")
        ok = ~ds["SCL"].isin(SCL_BAD)
        b, r, n, s = (ds[k].where(ok).astype("float32") / 10000.0 for k in ("B02", "B04", "B08", "B11"))
        ndvi = ((n - r) / (n + r)).mean(["x", "y"])
        bsi = (((s + r) - (n + b)) / ((s + r) + (n + b))).mean(["x", "y"])
        for name, da in (("NDVI", ndvi), ("BSI", bsi)):
            vals = _monthly(da.compute(), months)
            out.update({f"{m}_{name}": (v + 1.0) * 100.0 for m, v in vals.items()})

    items = cat.search(collections=[S1], intersects=geometry, datetime=f"{start}/{end}").item_collection()
    if len(items):
        ds = load(items, bands=["vh", "vv"], bbox=geom.bounds, resolution=resolution,
                  crs="EPSG:3857", groupby="solar_day")
        vh, vv = ds["vh"].mean(["x", "y"]).compute(), ds["vv"].mean(["x", "y"]).compute()
        rvi = 4 * vh / (vv + vh)
        for name, da in (("VH", 10 * np.log10(vh)), ("VV", 10 * np.log10(vv)), ("RVI", rvi)):
            vals = _monthly(da, months)
            out.update({f"{m}_{name}": float(v) for m, v in vals.items()})
    return out


def extract_farms(gdf, start, end, id_col="farm_id"):
    """GeoDataFrame of polygons -> wide DataFrame ready for BlendPredictor.run()."""
    gdf = gdf.to_crs(4326)
    rows = []
    for _, r in gdf.iterrows():
        rec = {id_col: r[id_col]}
        rec.update(extract_farm(r.geometry.__geo_interface__, start, end))
        rows.append(rec)
    return pd.DataFrame(rows)
