import csv
import os
import sqlite3
from datetime import datetime

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATABASE_PATH = os.path.join(APP_ROOT, "app.db")
UPLOADS_DIR = os.path.join(APP_ROOT, "uploads")


def export_dataset(output_path: str) -> None:
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                h.user_id,
                h.filename,
                c.corrected_text,
                c.created_at
            FROM corrections c
            JOIN history h ON h.id = c.history_id
            ORDER BY c.id ASC
            """
        ).fetchall()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_path", "text", "created_at"])
        for row in rows:
            image_path = os.path.join(UPLOADS_DIR, str(row["user_id"]), row["filename"])
            writer.writerow([image_path, row["corrected_text"], row["created_at"]])


if __name__ == "__main__":
    output_dir = os.path.join(APP_ROOT, "datasets")
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_csv = os.path.join(output_dir, f"trocr_dataset_{timestamp}.csv")
    export_dataset(output_csv)
    print(f"Saved dataset to: {output_csv}")
