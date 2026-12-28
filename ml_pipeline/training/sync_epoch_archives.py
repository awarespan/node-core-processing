"""Pull Oracle epoch manifests; fetch weights only for rights-approved runs."""
import argparse
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from .epoch_archive import inspect, publish


def inspect_manifest(path):
    path = Path(path)
    report = path / "epoch.json"
    if (path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink()
        or report.is_symlink() or not report.is_file()):
        raise ValueError("Missing or unsafe epoch manifest")
    info = json.loads(report.read_text())
    if (info.get("deployment") != "research_only_not_deployed"
        or info.get("test_evaluated") is not False
        or not isinstance(info.get("run"), str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,45}", info["run"])
        or not isinstance(info.get("source_commit"), str)
        or not re.fullmatch(r"[0-9a-f]{40}", info["source_commit"])
        or type(info.get("epoch")) is not int or not 1 <= info["epoch"] <= 9999
        or type(info.get("checkpoint_bytes")) is not int or info["checkpoint_bytes"] <= 0
        or not isinstance(info.get("checkpoint_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", info["checkpoint_sha256"])
        or path.name != f"epoch-{info['epoch']:04d}"
        or path.parent.name != "epochs" or path.parent.parent.name != info["run"]):
        raise ValueError("Epoch archive failed metadata or provenance checks")
    return info


def sync_archives(source, key, staging, rights_file, *, run_command=None,
                  publisher=None, min_free_bytes=4 * 1024**3):
    run_command = run_command or subprocess.run
    publisher = publisher or publish
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(staging).free < min_free_bytes:
        raise RuntimeError("Pi archive staging disk reserve reached")
    rights_path = Path(rights_file)
    approved = json.loads(rights_path.read_text()) if rights_path.is_file() else {}
    ssh = "ssh -o BatchMode=yes -o ConnectTimeout=10 -i " + shlex.quote(str(key))

    # Metadata for every run is small; unapproved checkpoint bytes remain on Oracle.
    run_command(["rsync", "-a", "--prune-empty-dirs", "--max-size=512m", "-e", ssh,
        "--exclude=.stage-*", "--include=*/", "--include=**/epochs/epoch-*/epoch.json",
        "--exclude=*", source, str(staging) + "/"], check=True, timeout=180)
    failed = published = already_published = checkpoint_downloads = 0
    pending_runs = set()
    for path in sorted(staging.glob("*/epochs/epoch-*")):
        try:
            info = inspect_manifest(path)
            receipt = path / "published.json"
            if receipt.is_symlink():
                raise ValueError("Unsafe publication receipt")
            if receipt.exists():
                saved = json.loads(receipt.read_text())
                if saved.get("sha256") == info["checkpoint_sha256"]:
                    already_published += 1
                    continue
                raise ValueError("Publication receipt does not match checkpoint manifest")
            if approved.get(info["run"]) != info["source_commit"]:
                pending_runs.add(info["run"])
                continue
            checkpoint = path / "checkpoint.pt"
            if not checkpoint.exists():
                remote = source.rstrip("/") + f"/{info['run']}/epochs/epoch-{info['epoch']:04d}/checkpoint.pt"
                run_command(["rsync", "-a", "--max-size=512m", "-e", ssh,
                    remote, str(path) + "/"], check=True, timeout=180)
                checkpoint_downloads += 1
            checked = inspect(path)
            result = publisher(path, rights_confirmed=True)
            if result.get("sha256") != checked["checkpoint_sha256"]:
                raise ValueError("Publisher result does not match verified checkpoint")
            temp = receipt.with_suffix(".tmp")
            temp.write_text(json.dumps(result) + "\n")
            temp.replace(receipt)
            published += 1
            print(json.dumps(result), flush=True)
        except Exception as exc:
            failed += 1
            print(f"Pending retry: {path.name}: {type(exc).__name__}: {exc}", flush=True)
    for run in sorted(pending_runs):
        print(f"Awaiting artifact rights review: {run}", flush=True)
    if failed:
        raise RuntimeError(f"{failed} epoch archive(s) need retry")
    return {"published": published, "already_published": already_published,
            "checkpoint_downloads": checkpoint_downloads, "pending_runs": sorted(pending_runs)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--staging", type=Path, required=True)
    p.add_argument("--rights-file", type=Path, required=True,
                   help="Local JSON mapping exact run names to approved source commit hashes")
    a = p.parse_args()
    print(json.dumps(sync_archives(a.source, a.key, a.staging, a.rights_file)), flush=True)


if __name__ == "__main__":
    main()
