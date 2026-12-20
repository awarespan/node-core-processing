"""Pull finished Oracle epoch archives and publish explicitly approved snapshots."""
import argparse
import json
import shutil
import subprocess
import shlex
from pathlib import Path
from .epoch_archive import inspect, publish


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True)
    p.add_argument("--key",type=Path,required=True)
    p.add_argument("--staging",type=Path,required=True)
    p.add_argument("--rights-file",type=Path,required=True,
                   help="Local JSON mapping exact run names to approved source commit hashes")
    a=p.parse_args()
    a.staging.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(a.staging).free<4*1024**3:
        raise RuntimeError("Pi archive staging disk reserve reached")
    approved=json.loads(a.rights_file.read_text()) if a.rights_file.is_file() else {}
    # No remote script execution, no GitHub credentials on Oracle, no deletes.
    subprocess.run(["rsync","-a","--prune-empty-dirs","--max-size=512m",
        "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10 -i "+shlex.quote(str(a.key)),
        "--exclude=.stage-*","--include=*/","--include=**/epochs/epoch-*/epoch.json",
        "--include=**/epochs/epoch-*/checkpoint.pt","--exclude=*",
        a.source,str(a.staging)+"/"],check=True,timeout=180)
    failed=0
    for path in sorted(a.staging.glob("*/epochs/epoch-*")):
        receipt=path/"published.json"
        try:
            info=inspect(path)
            if receipt.exists():
                saved=json.loads(receipt.read_text())
                if saved.get("sha256")==info["checkpoint_sha256"]:
                    continue
                raise ValueError("Publication receipt does not match checkpoint")
            if approved.get(info["run"])!=info["source_commit"]:
                print(f"Awaiting artifact rights review: {info['run']} epoch {info['epoch']}",flush=True)
                continue
            result=publish(path,rights_confirmed=True)
            temp=receipt.with_suffix(".tmp")
            temp.write_text(json.dumps(result)+"\n")
            temp.replace(receipt)
            print(json.dumps(result),flush=True)
        except Exception as exc:
            failed+=1
            print(f"Pending retry: {path.name}: {type(exc).__name__}: {exc}",flush=True)
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    main()
