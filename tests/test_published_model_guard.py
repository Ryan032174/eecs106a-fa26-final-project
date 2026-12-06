"""Published model exception preserves archive restrictions and integrity checks."""
import hashlib
import importlib.util
import json
from pathlib import Path


def test_catalog_exception_rejects_modified_uncatalogued_and_outside_archives(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/check_commit.py"
    spec = importlib.util.spec_from_file_location("published_guard", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)
    policy = Path("trained_models/ppo/policy.zip")
    policy.parent.mkdir(parents=True)
    policy.write_bytes(b"example checkpoint")
    Path("trained_models/catalog.json").write_text(json.dumps(dict(files={"ppo/policy.zip": dict(
        bytes=policy.stat().st_size, sha256=hashlib.sha256(policy.read_bytes()).hexdigest())})))
    assert module.published_model(policy)
    policy.write_bytes(b"modified checkpoint")
    assert not module.published_model(policy)
    assert not module.published_model(Path("trained_models/ppo/not_catalogued.zip"))
    assert not module.published_model(Path("ppo/models/policy.zip"))
