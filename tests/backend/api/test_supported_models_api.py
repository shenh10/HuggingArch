"""What the curated list answers: the model-list endpoint, and /analyze.

`GET /supported-models` is what the model-id input on every page reads, and
the curated file is its `built-in` half; that is one request and it belongs
in the release gate, which is why it is the test with no marker here. The
/analyze walk below it is the per-model check — it catches errors that only
surface at the API-response-builder boundary (diagrams, block_graph, dtype
attaching, etc.), which analyzer-level smoke tests don't exercise, and it
costs one analysis per supported model, so it is `regression`.

Both use FastAPI's TestClient, so no external HTTP server is needed.
"""
import sys
import unittest

import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from backend.api import app


_SUPPORTED_LIST = PROJECT_ROOT / "backend" / "arch" / "supported_models.txt"


def _load_supported_ids() -> list:
    ids = []
    with open(_SUPPORTED_LIST) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ids.append(line)
    return ids


def test_the_endpoint_offers_every_curated_id_as_built_in() -> None:
    """The curated file is the `built-in` half of what /supported-models
    offers. The rest of the payload is wider on purpose — repo snapshots and
    a local model_info cache come back as `cached`, locally registered models
    as `custom` — so the list is compared against its own source, not
    against the whole response."""
    response = TestClient(app).get("/supported-models")
    assert response.status_code == 200, response.text
    payload = response.json()
    built_in = [item["model_id"] for item in payload["items"]
                if item["source"] == "built-in"]
    assert built_in == sorted(set(_load_supported_ids()))
    assert payload["model_ids"] == [item["model_id"] for item in payload["items"]]


@pytest.mark.regression  # every supported model
class TestSupportedModelsAnalyze(unittest.TestCase):
    """For every curated supported model, /analyze must return success=True
    with a non-zero param total. Specifically validates that response-builder
    code paths (block_graph, diagrams, dtype propagation, group accounting)
    survive the parameterized-compound-op refactor."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_analyze_each_supported_model(self):
        model_ids = _load_supported_ids()
        self.assertGreater(len(model_ids), 0, "supported_models.txt is empty")
        for model_id in model_ids:
            with self.subTest(model_id=model_id):
                resp = self.client.post(
                    "/analyze",
                    json={"model_id": model_id, "batch_size": 1, "seq_len": 1},
                )
                self.assertEqual(
                    resp.status_code, 200,
                    f"{model_id}: HTTP {resp.status_code}: {resp.text[:500]}",
                )
                data = resp.json()
                self.assertTrue(
                    data.get("success"),
                    f"{model_id}: analyze failed: {data.get('message')}",
                )
                # Sanity: payload contains the structures the frontend renders.
                self.assertIn("dashboard", data, f"{model_id}: missing dashboard")
                self.assertIn("block_graph", data, f"{model_id}: missing block_graph")
                self.assertGreater(
                    data["dashboard"].get("total_params", 0), 0,
                    f"{model_id}: total_params <= 0",
                )


if __name__ == "__main__":
    unittest.main()
