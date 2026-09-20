import asyncio
import csv
import os 
from dataclasses import dataclass
from osgeo import gdal
import sys

from gsd import native_region_size, native_overlap
from iiif_pipeline import run_iiif_pipeline
from gdal_pipeline import run_gdal_pipeline
from db import init_db, clear_detections_for_image

RESULTS_CSV = "results/experiment_results.csv"
REPETITIONS = 1

NATIVE_GSD_CM = 5.0
TARGET_GSD_CM = 30.0
MODEL_INPUT_SIZE = 800 
OVERLAP_AT_TARGET_GSD_PX = 100 

TILE_SIZE_NATIVE = native_region_size(MODEL_INPUT_SIZE, NATIVE_GSD_CM, TARGET_GSD_CM)
OVERLAP_NATIVE = native_overlap(OVERLAP_AT_TARGET_GSD_PX, NATIVE_GSD_CM, TARGET_GSD_CM)

print(
    f"GSD: {NATIVE_GSD_CM}cm -> {TARGET_GSD_CM}cm "
    f"(scale {TARGET_GSD_CM / NATIVE_GSD_CM}x): "
    f"tile_size_native={TILE_SIZE_NATIVE}px, overlap_native={OVERLAP_NATIVE}px"
)


DB_PATH_IIIF = "iiif_detections.db"
DB_PATH_OFFLINE = "gdal_detections.db"

@dataclass
class TestImage:
    name: str # image if for Cantaloupe
    file_path: str


TEST_IMAGES = [
    TestImage(name="302_1467_processed", file_path=r"C:\aszkola\INZYNIERKA\webfoto\images\302_1467_processed.tif")]

def get_image_dimensions(file_path: str) -> tuple[int, int]:
    dataset = gdal.Open(file_path, gdal.GA_ReadOnly)
    if dataset is None:
        raise FileNotFoundError(f"File: {file_path} could not be opened")
    return dataset.RasterXSize, dataset.RasterYSize

def write_result_row(writer, image_name: str, method: str, repetition: int,
                      metrics: dict, n_detections: int) -> None:
    writer.writerow({
        "image_name": image_name,
        "method": method,
        "repetition": repetition,
        "fetch_time_s": round(metrics["fetch_time"], 4),
        "detect_time_s": round(metrics["detect_time"], 4),
        "total_time_s": round(metrics["total_time"], 4),
        "memory_delta_mb": round(metrics["memory_delta_mb"], 2),
        "tiles_processed": metrics["tiles_processed"],
        "tiles_failed": metrics["tiles_failed"],
        "n_detections": n_detections,
    })

async def run_all(processor) -> None:
    init_db(DB_PATH_IIIF)
    init_db(DB_PATH_OFFLINE)

    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
 
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_name", "method", "repetition",
            "fetch_time_s", "detect_time_s", "total_time_s",
            "memory_delta_mb", "tiles_processed", "tiles_failed",
            "n_detections",
        ])
        writer.writeheader()
 
        for test_image in TEST_IMAGES:
            width, height = TILE_SIZE_NATIVE*2,  TILE_SIZE_NATIVE*2
            #width, height = get_image_dimensions(test_image.file_path)

            clear_detections_for_image(DB_PATH_IIIF, test_image.name)
            clear_detections_for_image(DB_PATH_OFFLINE, test_image.name)
            

            for repetition in range(1, REPETITIONS + 1):
                should_save = (repetition ==1)
                print(f"[{test_image.name}] IIIF, powtórzenie {repetition}/{REPETITIONS}")
                iiif_result = await run_iiif_pipeline(
                    test_image.name,
                    0, 0, width, height,
                    processor,
                    DB_PATH_IIIF if should_save else None,
                    tile_size=TILE_SIZE_NATIVE,
                    model_input_size=MODEL_INPUT_SIZE,
                    overlap=OVERLAP_NATIVE,
                )
                write_result_row(
                    writer, test_image.name, "iiif", repetition,
                    iiif_result["metrics"], len(iiif_result["detections"]),
                )
 
                print(f"[{test_image.name}] offline, powtórzenie {repetition}/{REPETITIONS}")
                offline_result = run_gdal_pipeline(
                    test_image.file_path,
                    0, 0, width, height,
                    processor,
                    DB_PATH_OFFLINE if should_save else None,
                    test_image.name,
                    tile_size=TILE_SIZE_NATIVE,
                    model_input_size=MODEL_INPUT_SIZE,
                    overlap=OVERLAP_NATIVE,
                )
                write_result_row(
                    writer, test_image.name, "offline", repetition,
                    offline_result["metrics"], len(offline_result["detections"]),
                )
 
    print(f"Gotowe. Wyniki zapisane w {RESULTS_CSV}")
 
 
if __name__ == "__main__":
    sciezka_modelu = r"C:\aszkola\INZYNIERKA\aerialwaste-model"
    if sciezka_modelu not in sys.path:
        sys.path.append(sciezka_modelu)

    from utils.image_processor import ImageProcessor
 
    SCIEZKA_MODELU = r"C:\aszkola\INZYNIERKA\aerialwaste-model\weights\checkpoint.pth"
    MODEL_NAME = "architecture.resnet50_fpn"
    processor = ImageProcessor(cats=["suspicious_site"], state_dict_path=SCIEZKA_MODELU, model=MODEL_NAME)

    asyncio.run(run_all(processor))
 
