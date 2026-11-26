"""Download a Sentinel-1 time series, a Sentinel-2 RGB composite and AlphaEarth Foundations
embeddings on one 10 m grid, to build a despeckling scene with a multitemporal reference.

* SAR: every Sentinel-1 IW GRD acquisition (linear backscatter, COPERNICUS/S1_GRD_FLOAT)
  of the most frequent relative orbit over the point, so that all images share the same
  viewing geometry. Averaging several dates gives a nearly speckle-free reference.
* Optical: Sentinel-2 surface-reflectance median of the leaf-on season (RGB in [0, 1]).
* AEF: the 64 annual embedding bands of the same year.

Run in an environment with earthengine-api, after `earthengine authenticate`:

    python experiments/sentinel1/download_scene.py --project <gcp-project> --year 2017 \
        --lon 12.124295 --lat 47.889921 --name village

Writes data/<name>_s1_<year>.npz (see `despeckling.datasets.load_sentinel1_scene`).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

SCALE = 10.0


def utm_epsg(lon: float, lat: float) -> str:
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def grid(center_xy, size, crs):
    x0 = center_xy[0] - size * SCALE / 2
    y0 = center_xy[1] + size * SCALE / 2
    return {
        "dimensions": {"width": size, "height": size},
        "affineTransform": {"scaleX": SCALE, "shearX": 0, "translateX": x0,
                            "shearY": 0, "scaleY": -SCALE, "translateY": y0},
        "crsCode": crs,
    }, [x0, SCALE, 0.0, y0, 0.0, -SCALE]


def fetch(image, bands, grid_spec) -> np.ndarray:
    import ee

    arr = ee.data.computePixels({"expression": image.select(bands), "fileFormat": "NUMPY_NDARRAY", "grid": grid_spec})
    return np.stack([arr[b] for b in bands], axis=-1).astype(np.float32)


def main() -> None:
    import ee

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True)
    parser.add_argument("--year", type=int, default=2017)
    parser.add_argument("--lon", type=float, default=12.124295)
    parser.add_argument("--lat", type=float, default=47.889921)
    parser.add_argument("--size", type=int, default=256, help="pixels (10 m) per side")
    parser.add_argument("--polarization", default="VV", choices=["VV", "VH"])
    parser.add_argument("--name", default="village")
    args = parser.parse_args()

    ee.Initialize(project=args.project)
    point = ee.Geometry.Point([args.lon, args.lat])
    crs = utm_epsg(args.lon, args.lat)
    center_xy = point.transform(crs, 1).coordinates().getInfo()
    grid_spec, transform = grid(center_xy, args.size, crs)
    region = ee.Geometry.Rectangle([transform[0], transform[3] - args.size * SCALE,
                                    transform[0] + args.size * SCALE, transform[3]], crs, False)

    # --- Sentinel-1: all acquisitions of the dominant relative orbit covering the whole tile
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD_FLOAT")
          .filterBounds(point)
          .filterDate(f"{args.year}-01-01", f"{args.year + 1}-01-01")
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", args.polarization))
          .filter(ee.Filter.contains(".geo", region)))
    orbits = s1.aggregate_array("relativeOrbitNumber_start").getInfo()
    if not orbits:
        raise SystemExit("No Sentinel-1 acquisition found.")
    orbit, count = Counter(orbits).most_common(1)[0]
    s1 = s1.filter(ee.Filter.eq("relativeOrbitNumber_start", orbit)).sort("system:time_start")
    info = s1.toList(s1.size())
    n = s1.size().getInfo()
    print(f"relative orbit {orbit}: {n} acquisitions in {args.year} (orbits found: {dict(Counter(orbits))})")

    stack, dates = [], []
    for k in range(n):
        img = ee.Image(info.get(k))
        dates.append(ee.Date(img.get("system:time_start")).format("YYYY-MM-dd").getInfo())
        stack.append(fetch(img, [args.polarization], grid_spec)[..., 0])
        print(f"  {k + 1}/{n} {dates[-1]}", flush=True)
    stack = np.stack(stack)                                   # (T, H, W), linear sigma0
    pass_direction = ee.Image(info.get(0)).get("orbitProperties_pass").getInfo()

    # --- Sentinel-2 RGB, leaf-on median of the same year
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterBounds(point)
          .filterDate(f"{args.year}-05-01", f"{args.year}-09-30")
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
          .median())
    rgb = np.clip(fetch(s2, ["B4", "B3", "B2"], grid_spec) / 3000.0, 0, 1)

    # --- AlphaEarth Foundations embeddings of the same year
    aef = (ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
           .filterBounds(point)
           .filter(ee.Filter.calendarRange(args.year, args.year, "year"))
           .mosaic())
    embeddings = fetch(aef, [f"A{i:02d}" for i in range(64)], grid_spec)

    out = Path(__file__).resolve().parents[2] / "data" / f"{args.name}_s1_{args.year}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, sar_stack=stack, dates=np.array(dates), polarization=args.polarization,
                        relative_orbit=orbit, pass_direction=pass_direction, eo=rgb, embeddings=embeddings,
                        transform=np.array(transform), crs=crs, center_lonlat=np.array([args.lon, args.lat]),
                        year=args.year)
    print(f"saved {out}: sar_stack {stack.shape}, eo {rgb.shape}, embeddings {embeddings.shape}")


if __name__ == "__main__":
    main()
