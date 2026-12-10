import sqlite3
from datetime import datetime

DB_PATH = "campusvoice.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT,
            title TEXT,
            description TEXT NOT NULL,
            location TEXT,
            image_path TEXT,
            predicted_category TEXT,
            predicted_priority TEXT,
            final_category TEXT,
            final_priority TEXT,
            department TEXT DEFAULT 'Unassigned',
            status TEXT DEFAULT 'Pending',
            resolution TEXT DEFAULT '',
            verified INTEGER DEFAULT 0,
            upvotes INTEGER DEFAULT 0,
            created_at TEXT
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint_id INTEGER,
            text TEXT,
            predicted_category TEXT,
            category_confidence REAL,
            predicted_priority TEXT,
            priority_confidence REAL,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def add_complaint(student_name, title, description, location, image_path,
                  pred_cat, pred_pri, cat_conf, pri_conf):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_conn()
    c = conn.cursor()
    c.execute("""
        INSERT INTO complaints
        (student_name, title, description, location, image_path,
         predicted_category, predicted_priority, final_category, final_priority, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (student_name, title, description, location, image_path,
          pred_cat, pred_pri, pred_cat, pred_pri, now))
    complaint_id = c.lastrowid

    c.execute("""
        INSERT INTO prediction_logs
        (complaint_id, text, predicted_category, category_confidence,
         predicted_priority, priority_confidence, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (complaint_id, description, pred_cat, cat_conf, pred_pri, pri_conf, now))

    conn.commit()
    conn.close()
    return complaint_id


def get_all_complaints():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM complaints ORDER BY upvotes DESC, id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def upvote(complaint_id):
    conn = get_conn()
    conn.execute("UPDATE complaints SET upvotes = upvotes + 1 WHERE id = ?", (complaint_id,))
    conn.commit()
    conn.close()


def admin_update(complaint_id, final_category, final_priority, department,
                 status, resolution, verified):
    conn = get_conn()
    conn.execute("""
        UPDATE complaints
        SET final_category = ?, final_priority = ?, department = ?,
            status = ?, resolution = ?, verified = ?
        WHERE id = ?
    """, (final_category, final_priority, department, status, resolution,
          1 if verified else 0, complaint_id))
    conn.commit()
    conn.close()


def get_verified_complaints():
    """Retraining ke liye: sirf admin-verified complaints."""
    conn = get_conn()
    rows = conn.execute("SELECT * FROM complaints WHERE verified = 1").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_prediction_logs():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM prediction_logs ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    init_db()
    print("Database ready! campusvoice.db ban gaya.")