#!/usr/bin/env python3
"""Extract, deduplicate and regroup the CC0 Dog Emotion image candidate."""
import csv,hashlib,json,os,pathlib,random
from collections import Counter,defaultdict
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
ROOT=pathlib.Path("/mnt/awarespan-training-data/datasets/external/dog-emotion-kaggle-cc0-candidate")
OUT=pathlib.Path("/mnt/awarespan-training-data/datasets/registered/dog-emotion-weak-proxy-v3")
CLASSES=("angry","happy","relaxed","sad")
TARGET={"angry":"angry","happy":"not_angry","relaxed":"not_angry","sad":"uncertain"}
def digest(b): return hashlib.sha256(b).hexdigest()
def dhash(b):
    im=Image.open(__import__("io").BytesIO(b)).convert("L").resize((9,8))
    a=np.asarray(im,dtype=np.uint8)
    h=0
    for v in (a[:,1:]>a[:,:-1]).ravel(): h=(h<<1)|int(v)
    return h
class UF:
    def __init__(self,n): self.p=list(range(n))
    def find(self,x):
        while self.p[x]!=x: self.p[x]=self.p[self.p[x]]; x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b: self.p[b]=a
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw=OUT/"raw"; raw.mkdir(exist_ok=True)
    rows=[]
    for split in ("train","test"):
        table=pq.read_table(ROOT/f"{split}-00000-of-00001.parquet")
        for row in table.to_pylist():
            label=row["emotion"].lower(); assert label in CLASSES
            blob=row["image"]["bytes"]; name=pathlib.Path(row["image"]["path"]).name
            dest=raw/split/label/name; dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists(): dest.write_bytes(blob)
            rows.append({"filename":name,"source_split":split,"label":label,"raw_path":str(dest),
                         "sha256":digest(blob),"dhash":dhash(blob)})
    assert len(rows)==4000
    print("EXTRACTED",len(rows),Counter(r["label"] for r in rows),flush=True)
    uf=UF(len(rows)); bysha={}
    for i,r in enumerate(rows):
        if r["sha256"] in bysha: uf.union(i,bysha[r["sha256"]])
        else: bysha[r["sha256"]]=i
    hashes=[r["dhash"] for r in rows]
    # Near-duplicate grouping: 64-bit dHash Hamming distance <= 3.
    for i in range(len(rows)):
        hi=hashes[i]
        for j in range(i+1,len(rows)):
            if (hi^hashes[j]).bit_count()<=3: uf.union(i,j)
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[uf.find(i)].append(i)
    print("GROUPS",len(groups),"DUPLICATE_MEMBERS",sum(len(v)-1 for v in groups.values()),flush=True)
    conflict_gids={g for g,ix in groups.items() if len({rows[i]["label"] for i in ix})>1}
    groups={g:ix for g,ix in groups.items() if g not in conflict_gids}
    print("CONFLICTING_LABEL_GROUPS_EXCLUDED",len(conflict_gids),flush=True)
    unique_groups={}
    for gid,ix in groups.items():
        seen=set(); unique_groups[gid]=[]
        for i in ix:
            if rows[i]["sha256"] not in seen:
                seen.add(rows[i]["sha256"]); unique_groups[gid].append(i)
    rng=random.Random(20261219)
    labels=list(CLASSES); total=Counter(rows[i]["label"] for ix in unique_groups.values() for i in ix)
    ratios={"train":.70,"validation":.15,"test":.15}
    target={s:{c:total[c]*ratios[s] for c in labels} for s in ratios}
    gc={gid:Counter(rows[i]["label"] for i in ix) for gid,ix in unique_groups.items()}
    order=list(unique_groups); rng.shuffle(order); order.sort(key=lambda g:len(unique_groups[g]),reverse=True)
    counts={s:Counter() for s in ratios}; assigned={}
    for gid in order:
        v=gc[gid]; best=None; bestscore=None
        for split in ratios:
            score=0.0
            for s in ratios:
                for c in labels:
                    n=counts[s][c]+(v[c] if s==split else 0)
                    score+=((n-target[s][c])**2)/max(1.0,target[s][c])
            if bestscore is None or score<bestscore: best,bestscore=split,score
        assigned[gid]=best; counts[best].update(v)
    meta_rows=[]
    for gid,ix in unique_groups.items():
        split=assigned[gid]
        for i in ix:
            r=rows[i]; target_label=TARGET[r["label"]]
            src=pathlib.Path(r["raw_path"]); dest=OUT/"images"/split/target_label/(r["sha256"][:16]+".jpg")
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists(): os.link(src,dest)
            meta_rows.append({"image":str(dest.relative_to(OUT)),"source_split":r["source_split"],
                "source_label":r["label"],"target_label":target_label,"group_id":str(gid),
                "sha256":r["sha256"],"dhash64":f"{r['dhash']:016x}"})
    with (OUT/"metadata.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(meta_rows[0])); w.writeheader(); w.writerows(meta_rows)
    split_counts={s:{c:len(list((OUT/"images"/s/c).glob("*.jpg"))) for c in ("angry","not_angry","uncertain")} for s in ratios}
    assert all(all(split_counts[s][c]>0 for c in split_counts[s]) for s in ratios)
    assert all(len({assigned[uf.find(i)] for i in ix})==1 for ix in groups.values())
    print("SPLIT_COUNTS",split_counts,flush=True)
    manifest={"dataset_id":"dog-emotion-weak-proxy-v3","status":"WEAK_PROXY_REQUIRES_VISUAL_REVIEW",
        "original_source":"Kaggle Daniel Shan Balico Dog Emotion Image Classification Dataset",
        "original_source_url":"https://www.kaggle.com/datasets/danielshanbalico/dog-emotion",
        "original_declared_license":"CC0: Public Domain","mirror_source":"Hugging Face Dewa/Dog_Emotion_Dataset_v2",
        "mirror_url":"https://huggingface.co/datasets/Dewa/Dog_Emotion_Dataset_v2",
        "mirror_declared_license":"creativeml-openrail-m","license_note":"Mirror license metadata differs; CreativeML OpenRAIL-M states Data is not licensed by that model license. Original Kaggle CC0 declaration is the asserted data source; do not redistribute mirror files.",
        "source_image_provenance":"Images collected from online sources; per-image original URLs/rights are not supplied in the dataset.",
        "labels":"Author-manually-annotated dog facial emotion labels; not ethological threat-behaviour labels.",
        "source_class_counts":dict(total),"target_mapping":TARGET,
        "split_policy":"New 70/15/15 group split; exact SHA-256 and 64-bit dHash Hamming<=3 groups kept intact across splits.",
        "split_counts":split_counts,"unique_images":len(meta_rows),"conflicting_label_groups_excluded":len(conflict_gids),"duplicate_groups":len(groups),"duplicate_members":sum(len(v)-1 for v in groups.values()),
        "uncertainty_policy":"angry→angry weak signal; happy/relaxed→not_angry; sad→uncertain/abstain.",
        "research_scope":"Non-commercial AWARESPAN research on standalone Oracle VM only. Not a threat-behaviour model; no production use.",
        "test_split_reserved":True,"deployment_eligible":False}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (OUT/"README.md").write_text("# Dog emotion weak proxy\n\nImage-only, weakly labelled research candidate. Angry is a possible signal, not proof of threat. Happy/relaxed map to not_angry; sad maps to uncertain/abstain. No production use.\n")
    print(json.dumps(manifest,indent=2),flush=True)
if __name__=="__main__": main()
