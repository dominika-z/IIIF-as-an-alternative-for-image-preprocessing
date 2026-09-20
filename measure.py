"""
Wspólny moduł pomiarowy dla eksperymentu porównawczego IIIF vs offline.

Używany identycznie przez obie ścieżki (iiif_pipeline.py i offline_pipeline.py),
żeby porównanie było uczciwe - te same metryki, mierzone tak samo.
"""

import time
import os
from contextlib import contextmanager

import psutil


@contextmanager
def measure_block(metrics: dict, key: str):
    """
    Context manager mierzący czas wykonania bloku kodu (w sekundach)
    i dopisujący (kumulująco) wynik do metrics[key].

    Przykład:
        metrics = {}
        with measure_block(metrics, "fetch_time"):
            ... pobieranie kafla ...
        with measure_block(metrics, "detect_time"):
            ... detekcja modelu ...
        # metrics == {"fetch_time": 0.42, "detect_time": 1.13}
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        metrics[key] = metrics.get(key, 0.0) + elapsed


def current_memory_mb() -> float:
    """Aktualne zużycie pamięci (RSS) tego procesu, w MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def new_metrics() -> dict:
    """Pusty słownik metryk z zainicjalizowanym pomiarem pamięci startowej."""
    return {
        "fetch_time": 0.0,
        "detect_time": 0.0,
        "tiles_processed": 0,
        "tiles_failed": 0,
        "memory_start_mb": current_memory_mb(),
    }


def finalize_metrics(metrics: dict) -> dict:
    """Dodaje pomiar pamięci końcowej i deltę - wywołać na końcu całego przebiegu."""
    metrics["memory_end_mb"] = current_memory_mb()
    metrics["memory_delta_mb"] = metrics["memory_end_mb"] - metrics["memory_start_mb"]
    metrics["total_time"] = metrics["fetch_time"] + metrics["detect_time"]
    return metrics