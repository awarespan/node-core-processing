import hashlib
import json
import subprocess

from ml_pipeline.training.sync_epoch_archives import sync_archives


def _manifest(run, commit, checkpoint):
    return {
        "schema": 1, "run": run, "epoch": 1, "source_commit": commit,
        "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "checkpoint_bytes": len(checkpoint), "validation": {"accuracy": 0.9},
        "test_evaluated": False, "deployment": "research_only_not_deployed",
    }


def test_sync_fetches_checkpoint_only_for_exactly_approved_run(tmp_path):
    staging = tmp_path / "spool"
    rights = tmp_path / "rights.json"
    approved_bytes = b"approved checkpoint bytes"
    pending_bytes = b"unapproved checkpoint bytes"
    approved_commit, pending_commit = "a" * 40, "b" * 40
    rights.write_text(json.dumps({"approved-run": approved_commit}))
    commands, published = [], []

    def fake_rsync(command, *, check, timeout):
        commands.append(command)
        if "--include=**/epochs/epoch-*/epoch.json" in command:
            for run, commit, data in (("approved-run", approved_commit, approved_bytes),
                                      ("pending-run", pending_commit, pending_bytes)):
                folder = staging / run / "epochs" / "epoch-0001"
                folder.mkdir(parents=True)
                (folder / "epoch.json").write_text(json.dumps(_manifest(run, commit, data)))
        else:
            assert command[-2].endswith("/approved-run/epochs/epoch-0001/checkpoint.pt")
            (staging / "approved-run/epochs/epoch-0001/checkpoint.pt").write_bytes(approved_bytes)
        return subprocess.CompletedProcess(command, 0)

    def fake_publish(path, *, rights_confirmed):
        assert rights_confirmed is True
        info = json.loads((path / "epoch.json").read_text())
        published.append(info["run"])
        return {"tag": "test-release", "status": "published_verified",
                "sha256": info["checkpoint_sha256"]}

    result = sync_archives(
        "ubuntu@example:awarespan/runs/", tmp_path / "key", staging, rights,
        run_command=fake_rsync, publisher=fake_publish, min_free_bytes=0,
    )

    assert len(commands) == 2
    assert "--include=**/epochs/epoch-*/checkpoint.pt" not in commands[0]
    assert commands[1][-2].endswith("/approved-run/epochs/epoch-0001/checkpoint.pt")
    assert (staging / "approved-run/epochs/epoch-0001/checkpoint.pt").read_bytes() == approved_bytes
    assert not (staging / "pending-run/epochs/epoch-0001/checkpoint.pt").exists()
    assert published == ["approved-run"]
    assert result == {"published": 1, "already_published": 0,
                      "checkpoint_downloads": 1, "pending_runs": ["pending-run"]}


def test_manifest_rejects_path_mismatch(tmp_path):
    import pytest
    from ml_pipeline.training.sync_epoch_archives import inspect_manifest
    folder = tmp_path / "wrong-run" / "epochs" / "epoch-0001"
    folder.mkdir(parents=True)
    (folder / "epoch.json").write_text(json.dumps(_manifest("approved-run", "a" * 40, b"x")))
    with pytest.raises(ValueError, match="metadata or provenance"):
        inspect_manifest(folder)
