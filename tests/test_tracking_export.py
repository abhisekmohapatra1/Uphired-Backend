"""Export keeps Unicode and filters, including applications entered after applying."""
import csv
import io
import unittest
from tests import test_system


class TrackingExportTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = test_system.ApiTests.asyncSetUp
    asyncTearDown = test_system.ApiTests.asyncTearDown
    create = test_system.ApiTests.create

    async def test_manual_application_and_filtered_excel_export(self):
        response = await self.create(title="LLM Engineer", status="applied", notes="=unsafe formula", follow_up="2020-01-01", company="Caf\u00e9 Labs")
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["status"], "applied")
        await self.create(url="https://example.com/other", status="saved")
        public = await self.client.get("/api/applications/export", headers=self.auth)
        self.assertNotIn("unsafe formula", public.text)
        self.assertNotIn("notes", public.text.splitlines()[0])
        exported = await self.client.get("/api/applications/export?include_notes=true&status=applied&overdue=true&q=Caf", headers=self.auth)
        self.assertTrue(exported.content.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.DictReader(io.StringIO(exported.content.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["company"], "Caf\u00e9 Labs")
        self.assertEqual(rows[0]["notes"], "'=unsafe formula")
        self.assertIn("updated_at", rows[0])
