"""Download AlphaEarth Foundations embeddings and a Sentinel-2 RGB composite around the
Village scene (GNLM clip T1, TerraSAR-X spotlight, Rosenheim, 27 January 2008).

Run in an environment with earthengine-api (e.g. the `gee` conda env), after
`earthengine authenticate`:

    python experiments/village/download_aef.py --project <gcp-project> [--year 2017]

Writes data/village_aef_<year>.npz with
    embeddings  (H, W, 64) float32, 10 m grid (UTM 33N)
    s2_rgb      (H, W, 3)  float32 in [0, 1], same grid (used to register the clip)
    transform   [x0, dx, 0, y0, 0, dy] of the grid (EPSG:32633)
The grid is north-up. Registration to the SAR geometry of clip T1 is a separate step
(experiments/village/register_aef.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CENTER = (12.124295, 47.889921)  # lon, lat of the village (found by matching the optical guide)
CRS = "EPSG:32633"                 # UTM 33N
SCALE = 10.0                        # m, native AEF resolution
SIZE = 256                          # pixels -> 2.56 km x 2.56 km around the village


def fetch(image, center_xy, size, scale, bands):
    """Download `bands` of an ee.Image on a north-up grid centred on `center_xy` (UTM)."""
    import ee

    x0 = center_xy[0] - size * scale / 2
    y0 = center_xy[1] + size * scale / 2
    request = {
        "expression": image.select(bands),
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": size, "height": size},
            "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": x0,
                                "shearY": 0, "scaleY": -scale, "translateY": y0},
            "crsCode": CRS,
        },
    }
    arr = ee.data.computePixels(request)
    stacked = np.stack([arr[b] for b in bands], axis=-1).astype(np.float32)
    return stacked, [x0, scale, 0.0, y0, 0.0, -scale]


def main() -> None:
    import ee

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    parser.add_argument("--year", type=int, default=2017, help="AEF year (first available: 2017)")
    parser.add_argument("--out", default=None, help="output .npz (default data/village_aef_<year>.npz)")
    args = parser.parse_args()

    ee.Initialize(project=args.project)
    point = ee.Geometry.Point(list(CENTER))
    center_xy = point.transform(CRS, 1).coordinates().getInfo()

    collection = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterBounds(point)
    years = sorted(set(collection.aggregate_array("system:time_start")
                       .map(lambda t: ee.Date(t).get("year")).getInfo()))
    print("AEF years available:", years)
    if args.year not in years:
        raise SystemExit(f"Year {args.year} not available.")

    aef = collection.filter(ee.Filter.calendarRange(args.year, args.year, "year")).mosaic()
    bands = [f"A{i:02d}" for i in range(64)]
    embeddings, transform = fetch(aef, center_xy, SIZE, SCALE, bands)

    # Sentinel-2 RGB, cloud-filtered median over the leaf-on season of the same year
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterBounds(point)
          .filterDate(f"{args.year}-05-01", f"{args.year}-09-30")
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
          .median())
    rgb, _ = fetch(s2, center_xy, SIZE, SCALE, ["B4", "B3", "B2"])
    rgb = np.clip(rgb / 3000.0, 0, 1)

    out = Path(args.out) if args.out else Path(__file__).resolve().parents[2] / "data" / f"village_aef_{args.year}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, embeddings=embeddings, s2_rgb=rgb, transform=np.array(transform),
                        crs=CRS, center_lonlat=np.array(CENTER), year=args.year)
    print(f"saved {out}: embeddings {embeddings.shape}, s2_rgb {rgb.shape}")


if __name__ == "__main__":
    main()
