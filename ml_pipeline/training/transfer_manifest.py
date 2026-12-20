"""Verify exact research inputs for a resumable transfer, without copying raw media."""
import argparse,csv,hashlib,json,re
from pathlib import Path
from . import acquire_airtlab as a
from .prepare_temporal_data import audit

def safe(root,relative):
    p=root/relative
    if not p.resolve().is_relative_to(root) or not p.is_file() or p.is_symlink():
        raise ValueError("Invalid transfer member: "+str(relative))
    return p
def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def record(root,path):
    file=safe(root,path)
    return {"path":str(path),"bytes":file.stat().st_size,"sha256":digest(file)}
def build(root,audio=False):
    human_index=Path("manifests/full-airtlab.csv")
    human_root=Path("raw/airtlab/violence-detection-dataset")
    rows=list(csv.DictReader(safe(root,human_index).open()))
    result=audit(root/human_root,rows,"human")
    paths=[human_index,Path("weights/mobilenet_v3_small-047dcff4.pth")]
    if not a.verify_encoder(safe(root,paths[1])): raise ValueError("Encoder mismatch")
    paths.extend(human_root/r["path"] for r in rows)
    if audio:
        base=Path("raw/esc50-research")
        manifest=base/"manifest.json"
        data=json.loads(safe(root,manifest).read_text())
        if data["repo"]!="karolpiczak/ESC-50" or len(data["rows"])!=320:
            raise ValueError("Incomplete audio manifest")
        paths.extend([manifest,base/"LICENSE",base/"meta/esc50.csv",Path("weights/yamnet.tflite"),Path("weights/yamnet_label_list.txt")])
        for r in data["rows"]:
            p=base/"audio"/r["name"]
            if not a.verify(safe(root,p),r): raise ValueError("Audio manifest mismatch")
            paths.append(p)
    files=[record(root,p) for p in sorted(set(paths))]
    return {"schema":1,"human_audit":result,"audio_included":audio,"count":len(files),"bytes":sum(f["bytes"] for f in files),"files":files,"rights":"Research only, transfer subject to source permission; no Git redistribution."}
def verify(root,manifest):
    paths=set()
    for f in manifest["files"]:
        rel=Path(f["path"])
        if rel.is_absolute() or ".." in rel.parts or rel in paths or not re.fullmatch("[a-f0-9]{64}",f["sha256"]):
            raise ValueError("Invalid manifest")
        paths.add(rel)
        if record(root,rel)!=f: raise ValueError("Transfer mismatch: "+str(rel))
    if len(paths)!=manifest["count"] or sum(f["bytes"] for f in manifest["files"])!=manifest["bytes"]:
        raise ValueError("Manifest totals mismatch")
    return {"status":"verified","files":len(paths),"bytes":manifest["bytes"]}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("build","verify"));p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--include-audio",action="store_true")
    args=p.parse_args();root=args.root.resolve()
    if args.mode=="build":
        if args.manifest.exists(): p.error("Use new manifest path")
        manifest=build(root,args.include_audio)
        args.manifest.write_text(json.dumps(manifest,indent=2)+"\n")
        args.manifest.with_suffix(".files.txt").write_text("\n".join(f["path"] for f in manifest["files"])+"\n")
    else: manifest=json.loads(args.manifest.read_text())
    print(json.dumps(verify(root,manifest)),flush=True)
if __name__=="__main__": main()
