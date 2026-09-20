import sqlite3

def init_db(db_path: str) -> None:
    """
    Tworzy tabelę `detections` w podanym pliku bazy, jeśli jeszcze nie istnieje.
    Bezpieczne do wielokrotnego wywołania (IF NOT EXISTS) - można to odpalać
    na starcie każdego skryptu bez obawy o nadpisanie istniejących danych.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id TEXT NOT NULL,
            x INTEGER NOT NULL,
            y INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            confidence REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_detections_image_id
        ON detections(image_id)
    """)
    conn.commit()
    conn.close()

def save_detections(db_path: str, image_id: str, detections: list[dict]) -> None:
    """Zapisuje JEDNORAZOWO całą listę wykryć (już po deduplikacji)
    do wskazanego pliku bazy."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executemany(
        """INSERT INTO detections (image_id, x, y, width, height, confidence)
           VALUES (?, ?, ?, ?, ?, ?)""",
        [
            (image_id, d["x"], d["y"], d["width"], d["height"], d["confidence"])
            for d in detections
        ],
    )
    conn.commit()
    conn.close()

def clear_detections_for_image(db_path: str, image_id: str) -> None:
    """
    Usuwa wszystkie istniejące wykrycia dla danego obrazu z podanej bazy.
    Przydatne przed ponownym uruchomieniem eksperymentu na tym samym
    zdjęciu - żeby stare wyniki (np. z poprzedniej wersji kodu) nie zostały
    w bazie razem z nowymi, tworząc mylące duplikaty w viewerze.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM detections WHERE image_id = ?", (image_id,))
    conn.commit()
    conn.close()

