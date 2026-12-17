"""Publish verified research snapshots to the canonical private model registry."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .temporal_pilot import sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--registry-checkout",type=Path,required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--rights-confirmed",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    run=args.run_dir.resolve()
    report=run/"progress.json"
    candidate=run/"candidate.pt"
    info=json.loads(report.read_text())
    if info["status"] not in {"paused","completed","early_stopped"}:
        p.error("Only completed epoch snapshots may be published")
    if info["deployment"]!="research_only_not_deployed" or sha256(candidate)!=info["candidate_sha256"]:
        p.error("Candidate checksum or provenance mismatch")
    repo=args.registry_checkout.resolve()
    remote=subprocess.check_output(["git","-C",str(repo),"remote","get-url","origin"],text=True).strip()
    if remote not in {"https://github.com/awarespan/model-registry.git","https://github.com/awarespan/model-registry","git@github.com:awarespan/model-registry.git"}:
        p.error("Noncanonical model registry")
    if not args.rights_confirmed and not args.dry_run:
        p.error("Explicit artifact distribution permission is required")
    cmd=[sys.executable,str(repo/"scripts/publish.py"),"--tag",args.tag,
         "--source-commit",info["config"]["source_commit"]]
    if args.rights_confirmed:
        cmd.append("--rights-confirmed")
    if args.dry_run:
        cmd.append("--dry-run")
    cmd.extend(str(x) for x in (candidate, report, run/"latest.pt"))
    subprocess.run(cmd,cwd=repo,check=True)

if __name__=="__main__":
    main()
