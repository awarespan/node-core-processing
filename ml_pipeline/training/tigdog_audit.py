"""Read only small TigDog metadata; never infer aggression from motion labels."""
import argparse,hashlib,json,tarfile
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);args=p.parse_args()
    root=args.root
    manifest=json.loads((root/"manifest.json").read_text())
    for row in manifest["files"]:
        f=root/row["name"]
        if f.stat().st_size!=row["bytes"] or hashlib.sha256(f.read_bytes()).hexdigest()!=row["sha256"]: raise ValueError("Metadata mismatch")
    archive=json.loads((root/"dog-archive-manifest.json").read_text())
    f=root/"dog.tar.gz"
    if f.stat().st_size!=archive["bytes"]: raise ValueError("Dog archive size mismatch")
    with f.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=archive["sha256_local"]: raise ValueError("Dog archive hash mismatch")
    with tarfile.open(root/"behaviors.tar.gz","r:gz") as tar:
        members=[m for m in tar.getmembers() if m.isfile()]
        labels=[m for m in members if m.name.lower().endswith(".m") and "dog" in m.name.lower()]
        definitions=[{"name":m.name,"text":tar.extractfile(m).read(20000).decode("utf8","replace")} for m in labels]
        shots=[m.name for m in members if m.name.lower().endswith(".mat") and "dog" in m.name.lower()]
    print(json.dumps({"archive_verified":True,"annotated_dog_files":len(shots),"label_definitions":definitions,"aggression_training_ready":False,"reason":"Movement annotations do not label aggressive behavior or intent. Use for ordinary-motion research only after individual rights review."},indent=2))
if __name__=="__main__": main()
