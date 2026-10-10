from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba
import netCDF4
import numpy as np
from pyproj import CRS, Transformer
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

EARTH_RADIUS = 6371007.181
SOURCE_LEFT = -20015109.354
SOURCE_TOP = 10007554.677
SOURCE_PIXEL_SIZE = 11119.50519667
SOURCE_CRS = CRS.from_proj4(
    "+proj=sinu +lon_0=0 +R=6371007.181 +x_0=0 +y_0=0 +units=m +no_defs"
)
DISPLAY_CRS = CRS.from_proj4(
    "+proj=robin +lon_0=0 +R=6371007.181 +x_0=0 +y_0=0 +units=m +no_defs"
)
DISPLAY_WIDTH = 1828
DISPLAY_HEIGHT = 914
NO_DATA_COLOR = "#e8edf2"


def _display_bounds() -> tuple[float, float, float, float]:
    transformer = Transformer.from_crs(
        CRS.from_epsg(4326), DISPLAY_CRS, always_xy=True
    )
    longitude = np.concatenate(
        [
            np.linspace(-180, 180, 1441),
            np.full(721, -180.0),
            np.full(721, 180.0),
        ]
    )
    latitude = np.concatenate(
        [
            np.zeros(1441),
            np.linspace(-90, 90, 721),
            np.linspace(-90, 90, 721),
        ]
    )
    x, y = transformer.transform(longitude, latitude)
    return float(np.nanmin(x)), float(np.nanmin(y)), float(np.nanmax(x)), float(np.nanmax(y))


def _reproject_for_display(
    input_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    with netCDF4.Dataset(input_path) as dataset:
        aod = np.asarray(
            dataset["annual_mean_AOD"][:].filled(np.nan), dtype=np.float32
        )
        native_count = np.asarray(
            dataset["contributing_native_pixel_count"][:], dtype=np.float32
        )

    rows, columns = aod.shape
    y_centres = SOURCE_TOP - (
        np.arange(rows, dtype=np.float64) + 0.5
    ) * SOURCE_PIXEL_SIZE
    x_centres = SOURCE_LEFT + (
        np.arange(columns, dtype=np.float64) + 0.5
    ) * SOURCE_PIXEL_SIZE
    latitude = y_centres / EARTH_RADIUS
    x_limit = math.pi * EARTH_RADIUS * np.cos(latitude)
    earth_domain = np.abs(x_centres[np.newaxis, :]) <= x_limit[:, np.newaxis]

    coverage = np.where(np.isfinite(aod), native_count / 144.0, 0.0).astype(
        np.float32
    )
    numerator = np.where(np.isfinite(aod), aod * coverage, 0.0).astype(np.float32)
    no_data = np.float32(-9999.0)
    coverage[~earth_domain] = no_data
    numerator[~earth_domain] = no_data

    source_transform = from_bounds(
        SOURCE_LEFT,
        SOURCE_TOP - rows * SOURCE_PIXEL_SIZE,
        SOURCE_LEFT + columns * SOURCE_PIXEL_SIZE,
        SOURCE_TOP,
        columns,
        rows,
    )
    bounds = _display_bounds()
    display_transform = from_bounds(
        *bounds, DISPLAY_WIDTH, DISPLAY_HEIGHT
    )
    display_coverage = np.full(
        (DISPLAY_HEIGHT, DISPLAY_WIDTH), no_data, dtype=np.float32
    )
    display_numerator = np.full(
        (DISPLAY_HEIGHT, DISPLAY_WIDTH), no_data, dtype=np.float32
    )
    for source, destination in (
        (coverage, display_coverage),
        (numerator, display_numerator),
    ):
        reproject(
            source=source,
            destination=destination,
            src_transform=source_transform,
            src_crs=SOURCE_CRS,
            src_nodata=float(no_data),
            dst_transform=display_transform,
            dst_crs=DISPLAY_CRS,
            dst_nodata=float(no_data),
            resampling=Resampling.average,
            num_threads=4,
        )

    domain = (display_coverage != no_data) & (display_numerator != no_data)
    valid = domain & (display_coverage > 0)
    display_aod = np.full_like(display_numerator, np.nan)
    np.divide(
        display_numerator,
        display_coverage,
        out=display_aod,
        where=valid,
    )
    display_coverage = np.where(
        display_coverage == no_data,
        0,
        np.clip(display_coverage, 0, 1),
    )
    return display_aod, display_coverage, domain, bounds


def _plot_graticule(axes, bounds) -> None:
    transformer = Transformer.from_crs(
        CRS.from_epsg(4326), DISPLAY_CRS, always_xy=True
    )
    for longitude in range(-120, 181, 60):
        latitude = np.linspace(-89.8, 89.8, 721)
        x, y = transformer.transform(np.full_like(latitude, longitude), latitude)
        axes.plot(x, y, color="white", linewidth=0.55, alpha=0.46, zorder=3)
    for latitude in range(-60, 61, 30):
        longitude = np.linspace(-180, 180, 1441)
        x, y = transformer.transform(longitude, np.full_like(longitude, latitude))
        axes.plot(x, y, color="white", linewidth=0.55, alpha=0.46, zorder=3)

    latitude = np.linspace(-90, 90, 721)
    for longitude in (-180, 180):
        x, y = transformer.transform(np.full_like(latitude, longitude), latitude)
        axes.plot(x, y, color="#607080", linewidth=0.75, zorder=4)
    longitude = np.linspace(-180, 180, 1441)
    for latitude_value in (-90, 90):
        x, y = transformer.transform(
            longitude, np.full_like(longitude, latitude_value)
        )
        axes.plot(x, y, color="#607080", linewidth=0.75, zorder=4)
    axes.set_xlim(bounds[0], bounds[2])
    axes.set_ylim(bounds[1], bounds[3])


def render(input_path: Path, output_path: Path, maximum: float) -> None:
    with netCDF4.Dataset(input_path) as source:
        if "IMS is not used" not in getattr(source, "eligibility_rule", ""):
            raise ValueError("Expected an annual-mean product without IMS screening.")
    aod, coverage, domain, bounds = _reproject_for_display(input_path)
    colormap = plt.get_cmap("viridis")
    rgba = colormap(Normalize(0, maximum, clip=True)(np.nan_to_num(aod, nan=0.0)))

    # Reprojected valid-area fraction controls edge opacity. The 2% floor removes
    # sub-display-pixel reprojection noise without changing the annual-mean data.
    alpha = np.clip((coverage - 0.02) / 0.48, 0, 1)
    no_data_rgba = np.asarray(to_rgba(NO_DATA_COLOR))
    rgba[domain & (coverage <= 0.02)] = no_data_rgba
    rgba[..., 3] = np.where(
        domain,
        np.maximum(alpha, rgba[..., 3] * (coverage <= 0.02)),
        0,
    )

    figure = plt.figure(figsize=(10, 6.25), dpi=160, facecolor="white")
    # Centre the title above the map.
    figure.text(
        0.5, 0.965, "SEDLA 2020 · Annual mean AOD",
        ha="center", va="center", fontsize=15, weight="bold", color="#17222c",
    )
    axes = figure.add_axes((0.020, 0.155, 0.960, 0.760), facecolor=NO_DATA_COLOR)
    axes.imshow(
        rgba,
        extent=(bounds[0], bounds[2], bounds[1], bounds[3]),
        origin="upper",
        interpolation="antialiased",
        aspect="equal",
        zorder=2,
    )
    _plot_graticule(axes, bounds)
    axes.set_axis_off()

    scalar = plt.cm.ScalarMappable(
        norm=Normalize(0, maximum, clip=True), cmap=colormap
    )
    colorbar_axes = figure.add_axes((0.315, 0.090, 0.370, 0.029))
    colorbar = figure.colorbar(
        scalar, cax=colorbar_axes, orientation="horizontal", extend="max"
    )
    colorbar.set_ticks(np.linspace(0, maximum, 7))
    colorbar.ax.tick_params(labelsize=9, colors="#17222c", pad=3)
    colorbar.outline.set_linewidth(0.6)
    colorbar.outline.set_edgecolor("#17222c")
    colorbar.set_label("AOD at 550 nm", fontsize=10, color="#17222c", labelpad=6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=160,
        facecolor="white",
        metadata={
            "Title": "SEDLA 2020 all-valid annual mean AOD",
            "Description": (
                "Area-weighted Robinson reprojection; edge opacity represents "
                "valid-area support."
            ),
            "Software": "SEDLA TPDC thumbnail builder",
        },
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("SEDLA.2020.AllValid.AnnualMeanAOD.001.nc"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../thumbnail/SEDLA.2020.AllValid.AnnualMeanAOD.001.png"),
    )
    parser.add_argument("--vmax", type=float, default=0.6)
    arguments = parser.parse_args()
    if arguments.vmax <= 0:
        raise ValueError("--vmax must be positive")
    render(arguments.input, arguments.output, arguments.vmax)


if __name__ == "__main__":
    main()
