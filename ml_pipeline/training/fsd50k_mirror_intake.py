"""Bounded FSD50K mirror intake: development data only; never promote artifacts."""
import argparse, concurrent.futures, hashlib, json, os, re, shutil, urllib.request
from pathlib import Path
from urllib.parse import quote

BASE="https://huggingface.co"
REPO="philgzl/fsd50k"
LIMIT=4_000_000_000

def fetch_json(url):
    with urllib.request.urlopen(url,timeout=60) as r:
        return json.loads(r.read(4_000_000))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    ref=fetch_json(f"{BASE}/api/datasets/{REPO}")["sha"]
    if not re.fullmatch(r"[a-f0-9]{40}",ref): raise ValueError("Invalid revision")
    tree=fetch_json(f"{BASE}/api/datasets/{REPO}/tree/{ref}?recursive=true")
    files=[x for x in tree if x["type"]=="file" and (re.fullmatch(r"data/dev-[0-9-]+\.parquet",x["path"]) or x["path"].startswith(("ground_truth/","metadata/")) or x["path"]=="README.md")]
    total=sum(x["size"] for x in files)
    if not files or not any(x["path"].startswith("data/dev-") for x in files) or total>LIMIT or shutil.disk_usage(root).free<total+12*1024**3:
        raise ValueError("Invalid inventory or insufficient disk")
    print(json.dumps({"revision":ref,"files":len(files),"bytes":total}),flush=True)
    (root/"intake_manifest.json").write_text(json.dumps({"source":REPO,"revision":ref,"files":files,"status":"research_intake_only","license":"per clip; preserve attribution; no model publication yet"},indent=2))
    def download(x):
        name=x["path"];size=x["size"]
        target=(root/name).resolve()
        if not target.is_relative_to(root): raise ValueError("Unsafe path")
        target.parent.mkdir(parents=True,exist_ok=True)
        part=target.with_suffix(target.suffix+".part")
        lfs=x.get("lfs")
        h=hashlib.sha256() if lfs else hashlib.sha1()
        if not lfs: h.update(("blob %d\0"%size).encode())
        count=0
        with urllib.request.urlopen(f"{BASE}/datasets/{REPO}/resolve/{ref}/{quote(name)}",timeout=90) as r,part.open("wb") as out:
            while block:=r.read(1024*1024):
                count+=len(block)
                if count>size: raise ValueError("Size overrun")
                h.update(block);out.write(block)
        expected=lfs["oid"] if lfs else x["oid"]
        if count!=size or h.hexdigest()!=expected: raise ValueError("Checksum mismatch: "+name)
        os.replace(part,target)
        print("Verified",name,count,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,files))
    print(json.dumps({"status":"download_verified","files":len(files),"bytes":total}),flush=True)

if __name__=="__main__":main()
