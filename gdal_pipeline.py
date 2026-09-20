"""
Uwaga o uczciwości porównania:
- Plik wejściowy powinien być w formacie z piramidą (np. TIFF z tiling+overviews),
  żeby GDAL też mógł czytać fragmenty bez dekodowania całego pliku - inaczej
  porównanie byłoby nieuczciwe (Cantaloupe korzysta z piramidy, offline nie).
- Dataset otwieramy RAZ przed pętlą (gdal.Open), nie przy każdym kaflu -
  analogicznie do tego, że serwer Cantaloupe też trzyma plik otwarty między
  żądaniami.
"""


from osgeo import gdal
from measure import new_metrics, measure_block, finalize_metrics
from detection import tile_grid, detect_on_tile, deduplicate_detections
import numpy as np
from db import save_detections

gdal.UseExceptions()

DEFAULT_RESAMPLE_ALG = "cubic" #bilinear??

def open_dataset(path: str) -> gdal.Dataset:
    #Openeing rastser file one time, to use in a tiles loop 
    return gdal.Open(path, gdal.GA_ReadOnly)

def fetch_tile_offline(
    dataset: gdal.Dataset,
    tile_x: int, tile_y: int, tile_w: int, tile_h: int,
    model_input_size: int,
    resample_alg: str = DEFAULT_RESAMPLE_ALG) -> np.ndarray :

    mem_path = f"/vsimem/tile_{tile_x}_{tile_y}.tif"

    try: 
        result = gdal.Translate (
            mem_path, 
            dataset, 
            srcWin=[tile_x, tile_y, tile_w, tile_h],
            width = model_input_size,
            height = model_input_size,
            resampleAlg = resample_alg,
            format="GTiff"
        )
        if result is None:
            return None

        band_count = result.RasterCount
        if band_count < 3:
            return None

        #Gdal returns bandarryas in RGB. OpenCV needs BGR 
        r = result.GetRasterBand(1).ReadAsArray()
        g = result.GetRasterBand(2).ReadAsArray()
        b = result.GetRasterBand(3).ReadAsArray()

        img_bgr = np.dstack([b, g, r]).astype(np.uint8)
        result = None
        return img_bgr

    finally:
        gdal.Unlink(mem_path)


def run_gdal_pipeline(
    image_path: str,
    x: int, y: int, w: int, h: int,
    processor,
    db_path: str,
    image_id: str,
    tile_size: int = 800,
    model_input_size: int = 800,
    resample_alg: str = DEFAULT_RESAMPLE_ALG,
    overlap: int = 100,
    iou_threshold: float = 0.3) -> dict:

    all_detections = []
    metrics = new_metrics()
 
    dataset = open_dataset(image_path)
    if dataset is None:
        raise FileNotFoundError(f"The file could not be opened: {image_path}")

    for tile_x, tile_y, tile_w, tile_h in tile_grid(x, y, w, h, tile_size, overlap):

        try:
            with measure_block(metrics, "fetch_time"):
                img = fetch_tile_offline(dataset, tile_x, tile_y, tile_w, tile_h,
                                         model_input_size, resample_alg)

            if img is None:
                metrics["tiles_failed"] += 1
                continue

            with measure_block(metrics, "detect_time"):
                tile_detections = detect_on_tile(img, processor, image_id,
                                                tile_x, tile_y, tile_w, tile_h)

            print(f"Przetworzony kafel GDAL {tile_x}, {tile_y}; liczba wykryć: {len(tile_detections)}")
            all_detections.extend(tile_detections)
            metrics["tiles_processed"] += 1
                
        except Exception as e:
            print(f"Wyjątek podczas przetwarzania kafla offline "
                  f"{tile_x},{tile_y}: {e}")
            metrics["tiles_failed"] += 1
            continue
 
    deduplicated = deduplicate_detections(all_detections, iou_threshold)
    if db_path is not None:
        save_detections(db_path, image_id, deduplicated) 
    return {"detections": deduplicated, "metrics": finalize_metrics(metrics)}
            




