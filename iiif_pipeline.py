import httpx
import cv2
import numpy as np
from db import save_detections

from detection import detect_on_tile, tile_grid, deduplicate_detections
from measure import measure_block, new_metrics, finalize_metrics

CANTALOUPE_BASE_URL = "http://localhost:8182/iiif/2"

async def fetch_tile_iiif(client: httpx.AsyncClient, image: str,
                          tile_x: int, tile_y: int, tile_w: int, tile_h:int,
                          model_input_size:int) -> np.ndarray | None:

    iiif_url = (
    f"{CANTALOUPE_BASE_URL}/{image}.tif/"
    f"{tile_x},{tile_y},{tile_w},{tile_h}/"
    f"!{model_input_size},{model_input_size}/0/default.png")

    response = await client.get(iiif_url)
    if response.status_code != 200:
        print(f"Request failed for tile {tile_x}, {tile_y}: status {response.status_code}")
        return None

    image_bytes =np.frombuffer(response.content, dtype =np.uint8)

    return cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

async def run_iiif_pipeline(
    image: str, 
    x: int, y: int, w: int, h: int,
    processor, 
    db_path: str,
    tile_size: int = 800,
    model_input_size: int = 800,
    overlap: int = 100,
    iou_threshold: float = 0.3) -> dict:

    all_detections = []
    metrics = new_metrics()

    async with httpx.AsyncClient() as client:
        for tile_x, tile_y, tile_w, tile_h in tile_grid(x, y, w, h, tile_size, overlap):
            try:
                with measure_block(metrics, "fetch_time"):
                    img = await fetch_tile_iiif(client, image, tile_x, tile_y, 
                                                tile_w, tile_h, model_input_size)


                if img is None:
                    metrics["tiles_failed"] += 1
                    continue

                with measure_block(metrics, "detect_time"):
                    tile_detections = detect_on_tile(img, processor, image,
                                                    tile_x, tile_y, tile_w, tile_h)
                    
                print(f"Przetworzony kafel IIIF {tile_x}, {tile_y}; liczba wykryć: {len(tile_detections)}")
                all_detections.extend(tile_detections)
                metrics["tiles_processed"] += 1     

            except Exception as e:
                print(f"Wyjątek podczas przetwarzania kafla IIIF {tile_x},{tile_y}: {e}")
                metrics["tiles_failed"] += 1
                continue

    deduplicated = deduplicate_detections(all_detections, iou_threshold)
    if db_path is not None:
        save_detections(db_path, image, deduplicated) 
    return {"detections": deduplicated, "metrics": finalize_metrics(metrics)}
                

    






