import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app

ROOT = Path(__file__).resolve().parents[1]


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_home_and_samples(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(len(self.client.get("/api/notices").json()["samples"]), 3)
        self.assertTrue(self.client.get("/samples/Orchid").content.startswith(b"%PDF-"))
        self.assertEqual(self.client.get("/samples/README.md").status_code, 404)

    def test_builtin(self):
        response = self.client.post(
            "/api/ask", data={"question": "What is the stipend?", "sample": "Orchid"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("20,000", response.json()["answer"])
        self.assertEqual(response.json()["page"], 2)

    def test_upload(self):
        files = {
            "pdf": (
                "MyNotice.pdf",
                (ROOT / "samples" / "Lakeview.pdf").read_bytes(),
                "application/pdf",
            )
        }
        self.assertEqual(
            self.client.post("/api/inspect", files=files).json()["pages"], 2
        )
        response = self.client.post(
            "/api/ask", data={"question": "What is the deadline?"}, files=files
        )
        self.assertEqual(response.json()["file"], "MyNotice.pdf")
        self.assertEqual(response.json()["page"], 2)
        response = self.client.post(
            "/api/ask", data={"question": "Stipend?", "sample": "Orchid"}, files=files
        )
        self.assertEqual(response.status_code, 400)

    def test_bad_requests(self):
        self.assertEqual(
            self.client.post(
                "/api/inspect", files={"pdf": ("no.pdf", b"oops")}
            ).status_code,
            400,
        )
        for data in [
            {"question": "Deadline?"},
            {"sample": "Lakeview", "question": " "},
            {"sample": "Lakeview", "question": "Deadline?", "mode": "wrong"},
        ]:
            self.assertEqual(self.client.post("/api/ask", data=data).status_code, 400)

    @patch("app.has_models", return_value=False)
    def test_neural_not_installed(self, _available):
        result = self.client.post(
            "/api/ask",
            data={"question": "Stipend?", "sample": "Orchid", "mode": "neural"},
        )
        self.assertEqual(result.status_code, 503)
        self.assertIn("requirements-neural.txt", result.json()["detail"])
