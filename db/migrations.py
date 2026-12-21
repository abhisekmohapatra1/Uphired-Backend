"""Upgrade databases created before the application workspace."""
from sqlalchemy import inspect, text

from agents.matching import canonical_url


def upgrade_sqlite(connection):
    schema = inspect(connection)
    if "applications" not in schema.get_table_names():
        return
    columns = {column["name"] for column in schema.get_columns("applications")}
    if "job_url" not in columns or "url" in columns:
        return

    connection.exec_driver_sql("""
        ALTER TABLE applications ADD COLUMN title VARCHAR(255)
    """)
    connection.exec_driver_sql("ALTER TABLE applications ADD COLUMN url VARCHAR(2000)")
    connection.exec_driver_sql("ALTER TABLE applications ADD COLUMN location VARCHAR(255) DEFAULT ''")
    connection.exec_driver_sql("ALTER TABLE applications ADD COLUMN notes TEXT DEFAULT ''")
    connection.exec_driver_sql("ALTER TABLE applications ADD COLUMN follow_up DATE")
    connection.exec_driver_sql("ALTER TABLE applications ADD COLUMN version INTEGER NOT NULL DEFAULT 1")

    rows = connection.execute(text("""
        SELECT id, user_id, job_title, job_url, company, status
        FROM applications WHERE user_id IN (SELECT id FROM users)
        ORDER BY CASE WHEN status = 'applied' THEN 0 ELSE 1 END, id DESC
    """)).mappings().all()
    seen = set()
    for row in rows:
        url = canonical_url((row["job_url"] or "").strip())
        key = (row["user_id"], url)
        if not url or key in seen:
            continue
        seen.add(key)
        stage = row["status"]
        if stage not in {"saved", "applied", "interview", "offer", "rejected", "withdrawn"}:
            stage = "saved"
        connection.execute(text("""
            UPDATE applications SET title = :title, url = :url, company = :company,
                status = :status, created_at = COALESCE(created_at, CURRENT_TIMESTAMP),
                updated_at = COALESCE(updated_at, created_at, CURRENT_TIMESTAMP)
            WHERE id = :id
        """), {
            "id": row["id"], "title": row["job_title"] or "Untitled listing",
            "url": url, "company": row["company"] or "Unknown company", "status": stage,
        })

    # Older duplicate or unusable rows remain in place for historical reference.
    connection.exec_driver_sql("CREATE UNIQUE INDEX uq_application_owner_url ON applications (user_id, url)")
    connection.exec_driver_sql("CREATE INDEX IF NOT EXISTS ix_applications_user_id ON applications (user_id)")
