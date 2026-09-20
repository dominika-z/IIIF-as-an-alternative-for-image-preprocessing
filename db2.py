import sqlite3

DB_PATH = "../det_gdal_with_duplicates.db"
#https://docs.python.org/3/library/sqlite3.html


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # pozwala odczytywać wiersze jako dict-podobne obiekty
    return conn

def init_db():
    conn = get_conn()
    cur = conn.cursor() # do wykonywania zapytań sql i brania wyników

    cur.execute("""CREATE TABLE IF NOT EXISTS images(
                    id TEXT PRIMARY KEY,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    processed INTEGER DEFAULT 0)""")

    cur.execute("""CREATE TABLE IF NOT EXISTS detections(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id TEXT NOT NULL,
                    preprocessing_type TEXT NOT NULL,
                    x INTEGER NOT NULL,
                    y INTEGER NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT DEFAULT 'pending')""")

    conn.commit()
    conn.close()

def add_detection(image_id, type, x, y, w, h, confidence):
    conn = get_conn()
    cur = conn.cursor() 

    cur.execute("""INSERT INTO detections(image_id, preprocessing_type, x, y, width, height, confidence) VALUES (?, ?, ?, ?, ?, ?, ?)""",(image_id,type, x, y, w, h, confidence))

    conn.commit()
    conn.close()

def get_detections(image_id):
    conn = get_conn()
    cur = conn.cursor() 

    cur.execute("SELECT * FROM detections WHERE image_id = ?", (image_id,))
    rows =[dict(row) for row in cur.fetchall()] #fetches all the rows of a query result - all rows as a list of tuples

    conn.commit()
    conn.close()
    return rows

def update_detection_status(detection_id, status):
    conn = get_conn()
    cur = conn.cursor() 

    cur.execute("UPDATE detections SET status =? WHERE id =?", (status, detection_id))

    conn.commit()
    conn.close()

def is_image_processed(image_id):
    conn = get_conn()
    cur = conn.cursor() 

    cur.execute("SELECT processed FROM images WHERE id =?", (image_id,))
    row = cur.fetchone()

    conn.commit()
    conn.close()

    return bool(row and row["processed"])

def mark_image_processed(image_id, width, height):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""INSERT INTO images(id, width, height, processed) VALUES (?, ?, ?, 1)
                   ON CONFLICT(id) DO UPDATE SET processed = 1""", (image_id, width, height))
    
    conn.commit()
    conn.close()



