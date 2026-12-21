import unittest

from sqlalchemy import create_engine, select
from sqlalchemy.exc import IntegrityError

from db.migrations import upgrade_sqlite
from db.models import Application, Base


class LegacyApplicationMigrationTests(unittest.TestCase):
    def test_legacy_rows_are_upgraded_once_and_new_saves_still_work(self):
        with create_engine("sqlite://").begin() as connection:
            Base.metadata.tables["users"].create(connection)
            connection.exec_driver_sql("INSERT INTO users (id, email, hashed_password) VALUES (5, 'fixture@example.com', 'unused')")
            connection.exec_driver_sql("""
                CREATE TABLE applications (
                    id INTEGER PRIMARY KEY, user_id INTEGER, job_title VARCHAR(255),
                    company VARCHAR(255), job_url VARCHAR(500), source VARCHAR(50),
                    status VARCHAR(50), created_at DATETIME, updated_at DATETIME
                )
            """)
            connection.exec_driver_sql("""
                INSERT INTO applications (id, user_id, job_title, job_url, status) VALUES
                    (1, 5, 'Engineer', 'https://example.com/role?utm_source=old', 'failed'),
                    (2, 5, 'Engineer', 'https://example.com/role', 'applied'),
                    (3, 5, 'Invalid listing', '', 'failed')
            """)
            upgrade_sqlite(connection)
            upgrade_sqlite(connection)
            rows = connection.execute(select(Application.__table__).where(Application.url.is_not(None))).mappings().all()
            self.assertEqual([(row["id"], row["status"], row["version"], row["follow_up"]) for row in rows], [(2, "applied", 1, None)])
            self.assertEqual(connection.exec_driver_sql("SELECT count(*) FROM applications").scalar_one(), 3)
            connection.execute(Application.__table__.insert().values(
                user_id=5, title="New role", company="Example", url="https://example.com/new",
            ))
            with self.assertRaises(IntegrityError):
                connection.execute(Application.__table__.insert().values(
                    user_id=5, title="Duplicate", company="Example", url="https://example.com/role",
                ))
