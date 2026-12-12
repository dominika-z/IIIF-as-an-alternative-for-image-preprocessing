"""
Eksperyment: dostęp do danych rastrowych - IIIF (Cantaloupe) vs lokalny GDAL.

Porównuje, ile czasu i danych kosztuje dostarczenie kafli w zadanym GSD
(10/20/30/50 cm) z surowego zdjęcia (np. 5 cm/px). Model detekcji NIE bierze
udziału w pomiarze - inferencja na CPU trwała ~245 s z ~249 s i przykrywała
cały efekt, który chcemy zmierzyć.

Co jest mierzone:
    - czas dostarczenia kafla jako tablicy BGR (per kafel, nie tylko suma)
      * IIIF: żądanie HTTP + dekodowanie PNG
      * GDAL: gdal.Translate (wycięcie + resampling) + konwersja do numpy
    - bajty przesłane przez sieć (IIIF: rozmiar odpowiedzi HTTP)
    - szacunek surowego regionu, który trzeba by przetworzyć bez resamplingu
      po stronie serwera (tile_w * tile_h * 3 B, bez kompresji)
    - rozmiar pliku źródłowego i szacunek miejsca na pochodne wersje GSD
    - kontrola jakości: różnica obrazów IIIF vs GDAL (MAE, opcjonalnie SSIM)

Uruchomienie:
    python run_experiment.py          # szybki test (jedno GSD, 1 powtórzenie)
    python run_experiment.py --full   # pełna macierz GSD, 5 powtórzeń

Ograniczenia, które trzeba opisać w metodologii:
    - Cantaloupe na localhost nie ma opóźnień sieciowych. Transfer jest więc
      mierzony w bajtach, a nie w sekundach przesyłu.
    - Zimny i ciepły cache: skrypt nie restartuje Cantaloupe. Żeby zmierzyć
      zimny start, zrestartuj serwer ręcznie przed uruchomieniem.
"""

import argparse
import asyncio
import csv
import os
import statistics
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

import cv2
import httpx
import numpy as np
from osgeo import gdal

from detection import tile_grid
from gsd import gsd_scale, native_overlap, native_region_size

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    ssim = None  # pip install scikit-image, jeśli chcesz SSIM obok MAE

gdal.UseExceptions()

# --------------------------------------------------------------------------
# Konfiguracja
# --------------------------------------------------------------------------
CANTALOUPE_BASE_URL = "http://localhost:8182/iiif/2"
MODEL_INPUT_SIZE = 800            # rozmiar kafla po resamplingu (px)
OVERLAP_AT_TARGET_PX = 100        # overlap liczony w pikselach obrazu po resamplingu
GDAL_RESAMPLE_ALG = "cubic"       # najbliższy odpowiednik bicubic w Cantaloupe (Java2D)
HTTP_TIMEOUT_S = 300.0            # duże regiony (np. 8000x8000 px) mogą trwać dłużej niż domyślne 5 s
RESULTS_DIR = "results"

QUICK = {"target_gsds": [30], "repetitions": 1, "area_native_px": 9600}
FULL = {"target_gsds": [10, 20, 30, 50], "repetitions": 5, "area_native_px": 19200}


@dataclass
class TestImage:
    name: str             # identyfikator w Cantaloupe (bez .tif)
    file_path: str        # ścieżka lokalna dla GDAL
    native_gsd_cm: float  # natywne GSD - IIIF nie przekazuje go w info.json


TEST_IMAGES = [
    TestImage(
        name="302_1467_processed",
        file_path=r"C:\aszkola\INZYNIERKA\webfoto\images\302_1467_processed.tif",
        native_gsd_cm=5.0,
    ),
]

TILE_FIELDS = [
    "image_name", "method", "target_gsd_cm", "repetition", "tile_x", "tile_y",
    "ok", "fetch_time_s", "bytes_transferred", "raw_region_bytes_est",
]
SUMMARY_FIELDS = [
    "image_name", "method", "target_gsd_cm", "repetition", "n_tiles", "n_failed",
    "total_fetch_s", "median_tile_s", "max_tile_s", "bytes_transferred_total",
    "raw_region_mb_est_total", "source_file_mb", "derived_version_est_mb",
]
QUALITY_FIELDS = [
    "image_name", "target_gsd_cm", "tile_x", "tile_y", "mae", "max_abs_diff", "ssim",
]


# --------------------------------------------------------------------------
# Dostarczanie kafla - dwie metody
# --------------------------------------------------------------------------
def get_image_dimensions(file_path: str) -> tuple[int, int]:
    """Czyta wymiary z nagłówka pliku, bez wczytywania obrazu do pamięci."""
    dataset = gdal.Open(file_path, gdal.GA_ReadOnly)
    if dataset is None:
        raise FileNotFoundError(f"Nie udało się otworzyć pliku: {file_path}")
    return dataset.RasterXSize, dataset.RasterYSize


async def fetch_tile_iiif(client: httpx.AsyncClient, image_name: str,
                          tile_x: int, tile_y: int, tile_w: int, tile_h: int,
                          size: int) -> tuple[np.ndarray | None, int]:
    """Zwraca (kafel BGR albo None, liczba bajtów odpowiedzi HTTP)."""
    url = (
        f"{CANTALOUPE_BASE_URL}/{image_name}.tif/"
        f"{tile_x},{tile_y},{tile_w},{tile_h}/!{size},{size}/0/default.png"
    )
    response = await client.get(url)
    if response.status_code != 200:
        print(f"IIIF: kafel {tile_x},{tile_y} - status {response.status_code}")
        return None, len(response.content)

    buffer = np.frombuffer(response.content, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR), len(response.content)


def fetch_tile_gdal(dataset: gdal.Dataset, tile_x: int, tile_y: int,
                    tile_w: int, tile_h: int, size: int) -> np.ndarray | None:
    """Wycina okno i resampluje do size x size. Zwraca kafel BGR (uint8)."""
    mem_path = f"/vsimem/tile_{tile_x}_{tile_y}.tif"
    try:
        result = gdal.Translate(
            mem_path, dataset,
            srcWin=[tile_x, tile_y, tile_w, tile_h],
            width=size, height=size,
            resampleAlg=GDAL_RESAMPLE_ALG,
            format="GTiff",
        )
        if result.RasterCount < 3:
            return None
        r = result.GetRasterBand(1).ReadAsArray()
        g = result.GetRasterBand(2).ReadAsArray()
        b = result.GetRasterBand(3).ReadAsArray()
        result = None  # zamyka dataset in-memory przed Unlink
        return np.dstack([b, g, r]).astype(np.uint8)
    finally:
        gdal.Unlink(mem_path)


# --------------------------------------------------------------------------
# Pomiar
# --------------------------------------------------------------------------
async def run_method(method: str, image: TestImage, dataset: gdal.Dataset,
                     client: httpx.AsyncClient, tiles: list[tuple],
                     gsd_cm: float, repetition: int) -> list[dict]:
    """Jeden przebieg jednej metody po wszystkich kaflach. Zwraca wiersze per kafel."""
    rows = []
    for tile_x, tile_y, tile_w, tile_h in tiles:
        transferred = 0
        start = perf_counter()
        if method == "iiif":
            img, transferred = await fetch_tile_iiif(
                client, image.name, tile_x, tile_y, tile_w, tile_h, MODEL_INPUT_SIZE)
        else:
            img = fetch_tile_gdal(dataset, tile_x, tile_y, tile_w, tile_h, MODEL_INPUT_SIZE)
        elapsed = perf_counter() - start

        rows.append({
            "image_name": image.name, "method": method, "target_gsd_cm": gsd_cm,
            "repetition": repetition, "tile_x": tile_x, "tile_y": tile_y,
            "ok": img is not None, "fetch_time_s": round(elapsed, 5),
            "bytes_transferred": transferred,
            "raw_region_bytes_est": tile_w * tile_h * 3,
        })
    return rows


def summarize(rows: list[dict], image: TestImage, method: str, gsd_cm: float,
              repetition: int, source_mb: float, derived_mb: float) -> dict:
    times = [r["fetch_time_s"] for r in rows if r["ok"]]
    return {
        "image_name": image.name, "method": method, "target_gsd_cm": gsd_cm,
        "repetition": repetition, "n_tiles": len(rows),
        "n_failed": sum(1 for r in rows if not r["ok"]),
        "total_fetch_s": round(sum(times), 4),
        "median_tile_s": round(statistics.median(times), 5) if times else "",
        "max_tile_s": round(max(times), 5) if times else "",
        "bytes_transferred_total": sum(r["bytes_transferred"] for r in rows),
        "raw_region_mb_est_total": round(sum(r["raw_region_bytes_est"] for r in rows) / 1e6, 1),
        "source_file_mb": round(source_mb, 1),
        "derived_version_est_mb": round(derived_mb, 1),
    }


async def quality_check(image: TestImage, dataset: gdal.Dataset, client: httpx.AsyncClient,
                        tiles: list[tuple], gsd_cm: float, out_dir: str) -> list[dict]:
    """Porównuje kafel IIIF z kaflem GDAL dla tych samych regionów (poza pomiarem czasu)."""
    rows = []
    for index, (tile_x, tile_y, tile_w, tile_h) in enumerate(tiles):
        iiif_img, _ = await fetch_tile_iiif(
            client, image.name, tile_x, tile_y, tile_w, tile_h, MODEL_INPUT_SIZE)
        gdal_img = fetch_tile_gdal(dataset, tile_x, tile_y, tile_w, tile_h, MODEL_INPUT_SIZE)

        row = {"image_name": image.name, "target_gsd_cm": gsd_cm,
               "tile_x": tile_x, "tile_y": tile_y, "mae": "", "max_abs_diff": "", "ssim": ""}

        if iiif_img is not None and gdal_img is not None and iiif_img.shape == gdal_img.shape:
            diff = np.abs(iiif_img.astype(np.int16) - gdal_img.astype(np.int16))
            row["mae"] = round(float(diff.mean()), 3)
            row["max_abs_diff"] = int(diff.max())
            if ssim is not None:
                row["ssim"] = round(float(ssim(iiif_img, gdal_img, channel_axis=2)), 4)

            if index == 0:  # pierwszy kafel zapisujemy do oględzin wizualnych
                cv2.imwrite(os.path.join(out_dir, f"example_{gsd_cm:g}cm_iiif.png"), iiif_img)
                cv2.imwrite(os.path.join(out_dir, f"example_{gsd_cm:g}cm_gdal.png"), gdal_img)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Główna pętla
# --------------------------------------------------------------------------
async def main(config: dict) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = {kind: os.path.join(RESULTS_DIR, f"run_{stamp}_{kind}.csv")
             for kind in ("tiles", "summary", "quality")}

    with open(paths["tiles"], "w", newline="") as f_tiles, \
         open(paths["summary"], "w", newline="") as f_summary, \
         open(paths["quality"], "w", newline="") as f_quality:

        w_tiles = csv.DictWriter(f_tiles, fieldnames=TILE_FIELDS)
        w_summary = csv.DictWriter(f_summary, fieldnames=SUMMARY_FIELDS)
        w_quality = csv.DictWriter(f_quality, fieldnames=QUALITY_FIELDS)
        for writer in (w_tiles, w_summary, w_quality):
            writer.writeheader()

        for image in TEST_IMAGES:
            width, height = get_image_dimensions(image.file_path)
            dataset = gdal.Open(image.file_path, gdal.GA_ReadOnly)
            source_mb = os.path.getsize(image.file_path) / 1e6
            area_w = min(config["area_native_px"], width)
            area_h = min(config["area_native_px"], height)
            print(f"[{image.name}] obraz {width}x{height}, testowany obszar {area_w}x{area_h}")

            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_S) as client:
                # Rozgrzewka: pierwsze żądanie do JVM/Cantaloupe i pierwszy odczyt pliku
                # nie mogą wpaść do pomiaru.
                await client.get(f"{CANTALOUPE_BASE_URL}/{image.name}.tif/0,0,100,100/!100,100/0/default.png")
                fetch_tile_gdal(dataset, 0, 0, 100, 100, 100)

                for gsd_cm in config["target_gsds"]:
                    scale = gsd_scale(image.native_gsd_cm, gsd_cm)
                    tile_size = native_region_size(MODEL_INPUT_SIZE, image.native_gsd_cm, gsd_cm)
                    overlap = native_overlap(OVERLAP_AT_TARGET_PX, image.native_gsd_cm, gsd_cm)
                    # Szacunek pochodnej wersji GSD bez kompresji (górna granica)
                    derived_mb = (width / scale) * (height / scale) * 3 / 1e6

                    try:
                        tiles = list(tile_grid(0, 0, area_w, area_h, tile_size, overlap))
                    except ValueError as error:
                        print(f"  GSD {gsd_cm} cm pominięte: {error}")
                        continue
                    print(f"  GSD {gsd_cm} cm: skala {scale:g}x, region {tile_size}px, "
                          f"overlap {overlap}px, kafli: {len(tiles)}")

                    for row in await quality_check(image, dataset, client, tiles, gsd_cm, RESULTS_DIR):
                        w_quality.writerow(row)
                    f_quality.flush()

                    for repetition in range(1, config["repetitions"] + 1):
                        # Naprzemienna kolejność, żeby żadna metoda nie była zawsze "druga"
                        order = ["iiif", "gdal"] if repetition % 2 == 1 else ["gdal", "iiif"]
                        for method in order:
                            print(f"    powtórzenie {repetition}/{config['repetitions']}: {method}")
                            rows = await run_method(method, image, dataset, client,
                                                    tiles, gsd_cm, repetition)
                            w_tiles.writerows(rows)
                            w_summary.writerow(summarize(rows, image, method, gsd_cm,
                                                         repetition, source_mb, derived_mb))
                            f_tiles.flush()
                            f_summary.flush()

    print("Gotowe:")
    for kind, path in paths.items():
        print(f"  {kind}: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="pełna macierz GSD i 5 powtórzeń (domyślnie szybki test)")
    args = parser.parse_args()
    asyncio.run(main(FULL if args.full else QUICK))