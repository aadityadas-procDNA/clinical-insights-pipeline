"""The download manifest must cover every file and be well-formed."""
import json

from clinical_insights.data.download import FILES
from clinical_insights.paths import MANIFEST


def test_every_file_has_a_recorded_sha256():
    manifest = json.loads(MANIFEST.read_text())
    for rel, url, _ in FILES:
        assert rel in manifest, f"{rel} missing from data/manifest.json"
        assert manifest[rel]["url"] == url
        assert len(manifest[rel]["sha256"]) == 64
