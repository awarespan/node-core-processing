"""Immutable, resumable epoch archives and private research releases.

The cloud trainer never needs GitHub credentials. Run publish on an authorized
worker. Checkpoints stay local until their distribution rights are confirmed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

REPO = "awarespan/model-registry"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive_epoch(run, latest, epoch, config, metrics):
    parent = run / "epochs"
    parent.mkdir(exist_ok=True)
    target = parent / f"epoch-{epoch:04d}"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        # latest.pt is atomically replaced, never modified in place.
        os.link(latest, stage / "checkpoint.pt")
        checkpoint = stage / "checkpoint.pt"
        info = {"schema":1, "run":run.name, "epoch":epoch,
                "source_commit":config["source_commit"],
                "checkpoint_sha256":digest(checkpoint),
                "checkpoint_bytes":checkpoint.stat().st_size,
                "validation":metrics, "test_evaluated":False,
                "deployment":"research_only_not_deployed"}
        with (stage / "epoch.json").open("w") as f:
            json.dump(info,f,indent=2,allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.rename(stage,target)
        fd=os.open(parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return target


def inspect(path):
    report = path / "epoch.json"
    checkpoint = path / "checkpoint.pt"
    if any(p.is_symlink() or not p.is_file() for p in (report,checkpoint)):
        raise ValueError("Missing or unsafe epoch files")
    info=json.loads(report.read_text())
    if (info["deployment"]!="research_only_not_deployed" or info["test_evaluated"] is not False
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,45}",info["run"])
        or not re.fullmatch(r"[0-9a-f]{40}",info["source_commit"])
        or not isinstance(info["epoch"],int) or not 1<=info["epoch"]<=9999
        or checkpoint.stat().st_size!=info["checkpoint_bytes"]
        or digest(checkpoint)!=info["checkpoint_sha256"]):
        raise ValueError("Epoch archive failed integrity or provenance checks")
    return info


def gh(*args, check=True):
    return subprocess.run(["gh",*args,"-R",REPO],text=True,capture_output=True,
                          check=check,timeout=120)


def publish(path, rights_confirmed=False, dry_run=False):
    info=inspect(path)
    tag=f"research-{info['run']}-{info['source_commit'][:8]}-e{info['epoch']:04d}"
    if dry_run:
        return {"tag":tag,"status":"verified_dry_run","sha256":info["checkpoint_sha256"]}
    if not rights_confirmed:
        raise ValueError("Artifact distribution rights must be confirmed before publishing")
    private=subprocess.run(["gh","repo","view",REPO,"--json","isPrivate","--jq",".isPrivate"],text=True,capture_output=True,check=True,timeout=30)
    if private.stdout.strip()!="true":
        raise RuntimeError("Registry must remain private")
    files=[path/"epoch.json",path/"checkpoint.pt"]
    def view():
        return gh("release","view",tag,"--json","isDraft,isPrerelease,assets",check=False)
    r=view()
    if r.returncode:
        # A competing publisher or transient API error must not overwrite a release.
        gh("release","create",tag,"--draft","--prerelease","--latest=false",
           "--title",tag,"--notes","Research epoch snapshot only. Not approved for deployment.")
        r=view()
        r.check_returncode()
    state=json.loads(r.stdout)
    if not state["isPrerelease"]:
        raise RuntimeError("Existing release is not a research prerelease")
    assets={a["name"]:a["size"] for a in state["assets"]}
    expected={p.name:p.stat().st_size for p in files}
    if not set(assets)<=set(expected):
        raise RuntimeError("Unexpected existing assets")
    if state["isDraft"]:
        for p in files:
            if p.name not in assets:
                gh("release","upload",tag,str(p))
    # Download exact bytes and verify, including on retries. Never clobber assets.
    with tempfile.TemporaryDirectory(prefix="epoch-verify-") as tmp:
        gh("release","download",tag,"--dir",tmp,"--pattern","epoch.json","--pattern","checkpoint.pt")
        for p in files:
            if digest(Path(tmp)/p.name)!=digest(p):
                raise RuntimeError("Remote asset checksum mismatch; left unchanged")
    if state["isDraft"]:
        gh("release","edit",tag,"--draft=false","--prerelease","--latest=false")
    final=json.loads(gh("release","view",tag,"--json","isDraft,isPrerelease,assets").stdout)
    if final["isDraft"] or not final["isPrerelease"] or {a["name"]:a["size"] for a in final["assets"]}!=expected:
        raise RuntimeError("Final release verification failed")
    return {"tag":tag,"status":"published_verified","sha256":info["checkpoint_sha256"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--rights-confirmed",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    print(json.dumps(publish(a.path,a.rights_confirmed,a.dry_run)),flush=True)


if __name__=="__main__":
    main()
