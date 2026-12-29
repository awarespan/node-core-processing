#!/usr/bin/env python3
"""Build a CC-BY-filtered Open Images V6 one-class weapon dataset."""
import argparse, csv, hashlib, json, math, os, pathlib, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from PIL import Image
LICENSE="https://creativecommons.org/licenses/by/2.0/"
SPLITS=("train","validation","test")
def jlines(p):
    return { (r:=json.loads(x))["ImageID"]:r for x in p.read_text().splitlines() if x.strip() }
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
    return h.hexdigest()
def overlap(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    aa=(a[2]-a[0])*(a[3]-a[1]); bb=(b[2]-b[0])*(b[3]-b[1])
    return inter/max(1e-12,aa+bb-inter)
def boxes_for(csvpath, ids, target_ids):
    rows={}
    with csvpath.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["ImageID"] not in ids or r["LabelName"] not in target_ids: continue
            if r.get("IsGroupOf","0")=="1" or r.get("IsDepiction","0")=="1": continue
            try: b=tuple(float(r[k]) for k in ("XMin","YMin","XMax","YMax"))
            except ValueError: continue
            if not all(math.isfinite(x) for x in b) or not (0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1): continue
            rows.setdefault(r["ImageID"],[]).append((b,r["LabelName"]=="/m/083kb"))
    out={}
    for iid,rr in rows.items():
        child=[b for b,parent in rr if not parent]; parent=[b for b,p in rr if p]
        keep=child+[b for b in parent if not any(overlap(b,c)>=.85 for c in child)]
        dedup=[]
        for b in keep:
            if not any(overlap(b,x)>=.97 for x in dedup): dedup.append(b)
        out[iid]=dedup
    return out
def fetch(job):
    iid,meta,dest=job
    if dest.exists() and dest.stat().st_size:
        try:
            with Image.open(dest) as im: im.verify()
            return iid,True,"cached"
        except Exception: dest.unlink(missing_ok=True)
    err="no usable source URL"
    urls=[(f"https://open-images-dataset.s3.amazonaws.com/{meta.get('Subset')}/{iid}.jpg",False),(meta.get("Thumbnail300KURL"),True),(meta.get("OriginalURL"),True)]
    for url,apply_rotation in urls:
        if not url: continue
        for attempt in range(3):
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"AWARESPAN-research/1.0"})
                with urllib.request.urlopen(req,timeout=25) as r: raw=r.read()
                with Image.open(BytesIO(raw)) as im:
                    im.load(); rot=(meta.get("Rotation") or 0) if apply_rotation else 0
                    try: rot=float(rot)
                    except (ValueError,TypeError): rot=0
                    if not math.isfinite(rot): rot=0
                    if rot: im=im.rotate(rot,expand=True)
                    tmp=dest.with_suffix(".jpg.part")
                    im.convert("RGB").save(tmp,"JPEG",quality=94,optimize=True)
                    os.replace(tmp,dest)
                return iid,True,"downloaded"
            except Exception as e:
                err=f"{type(e).__name__}: {e}"
                code=getattr(e,"code",None)
                retry=getattr(e,"headers",{}).get("Retry-After") if code==429 else None
                try: delay=max(5.0,float(retry)) if retry else (5.0 if code==429 else 0.5)
                except (TypeError,ValueError): delay=5.0
                time.sleep(delay*(attempt+1))
    return iid,False,err
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=pathlib.Path,default=pathlib.Path("/mnt/awarespan-training-data/datasets/external/open-images-v6-weapon-intake"))
    ap.add_argument("--output",type=pathlib.Path,default=pathlib.Path("/mnt/awarespan-training-data/datasets/registered/weapon-open-images-v6-ccby20-v2"))
    ap.add_argument("--workers",type=int,default=12); ap.add_argument("--no-download",action="store_true")
    a=ap.parse_args(); m=a.root/"image-metadata"; a.output.mkdir(parents=True,exist_ok=True)
    classes={k:v for k,v in csv.reader((a.root/"class-descriptions-boxable.csv").open())}
    tids={k for k,v in classes.items() if v in {"Dagger","Handgun","Kitchen knife","Knife","Rifle","Shotgun","Sword","Weapon"}}
    all_attr=[]; failed={}; counts={}
    for split in SPLITS:
        pos=jlines(m/f"{split}-weapon-image-metadata-ccby20.jsonl")
        neg=jlines(m/f"{split}-weapon-negative-metadata-ccby20.jsonl")
        meta={**pos,**neg}
        assert all(r.get("License")==LICENSE for r in meta.values())
        ids=set(meta); boxes=boxes_for(a.root/f"{split}-annotations-bbox.csv",set(pos),tids)
        imdir=a.output/"images"/split; lbdir=a.output/"labels"/split
        imdir.mkdir(parents=True,exist_ok=True); lbdir.mkdir(parents=True,exist_ok=True)
        for iid in sorted(ids):
            bxs=boxes.get(iid,[])
            lines=[]
            for x1,y1,x2,y2 in bxs:
                lines.append(f"0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}")
            (lbdir/f"{iid}.txt").write_text("\n".join(lines)+("\n" if lines else ""))
            r=meta[iid]
            all_attr.append({"split":split,"image_id":iid,"license":r["License"],
                "author":r.get("Author",""),"author_profile_url":r.get("AuthorProfileURL",""),
                "title":r.get("Title",""),"landing_url":r.get("OriginalLandingURL",""),
                "original_url":r.get("OriginalURL",""),"thumbnail_url":r.get("Thumbnail300KURL",""),
                "rotation":r.get("Rotation",""),"positive_boxes":len(lines)})
        if not a.no_download:
            jobs=[(iid,meta[iid],imdir/f"{iid}.jpg") for iid in sorted(ids)]
            with ThreadPoolExecutor(max_workers=max(1,min(a.workers,24))) as pool:
                futures=[pool.submit(fetch,j) for j in jobs]
                ok=0
                for f in as_completed(futures):
                    iid,success,msg=f.result()
                    if success: ok+=1
                    else: failed[f"{split}/{iid}"]=msg
            print(f"{split} image files verified {ok}/{len(jobs)}",flush=True)
        kept=[i for i in ids if a.no_download or (imdir/f"{i}.jpg").exists()]
        for i in ids-set(kept): (lbdir/f"{i}.txt").unlink(missing_ok=True)
        counts[split]={"selected":len(ids),"images_kept":len(kept),
            "positive_images":sum(bool(boxes.get(i)) for i in kept),
            "negative_images":sum(not bool(boxes.get(i)) for i in kept),
            "boxes":sum(len(boxes.get(i,[])) for i in kept)}
        print(split,counts[split],flush=True)
    attr=a.output/"attribution.jsonl"
    with attr.open("w",encoding="utf-8") as f:
        for r in all_attr: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    (a.output/"data.yaml").write_text(f"path: {a.output}\ntrain: images/train\nval: images/validation\ntest: images/test\nnames:\n  0: weapon\n")
    manifest={"dataset_id":"weapon-open-images-v6-ccby20-v1","source":"Google Open Images V6",
        "source_url":"https://storage.googleapis.com/openimages/web/download_v6.html",
        "image_pixel_source":"Official CVDF public S3 mirror s3://open-images-dataset/{train,validation,test}; CVDF pixels align to Open Images annotations.",
        "annotation_license":"CC BY 4.0","image_license_filter":LICENSE,"classes":["weapon"],
        "source_classes_mapped":sorted(classes[k] for k in tids),"splits":counts,
        "test_split_reserved":True,"attribution_file":str(attr),"attribution_sha256":digest(attr),
        "failures":failed,"status":"ACQUIRED_REQUIRES_VISUAL_QA" if not a.no_download else "LABELS_ONLY",
        "commercial_use_authorized":False,"research_scope":"Standalone AWARESPAN Oracle VM only; no redistribution or production deployment."}
    (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2),flush=True)
    return 0 if not failed else 2
if __name__=="__main__":
    raise SystemExit(main())
