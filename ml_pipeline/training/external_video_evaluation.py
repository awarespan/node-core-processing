"""Locked, external-source-only evaluation for an existing AWARESPAN video model."""
from __future__ import annotations
import argparse, csv, hashlib, json, random, re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REQ={"path","label","source_id","split","variant","sha256"}
HEX=re.compile(r"^[0-9a-f]{64}$")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def read_csv(path, required):
    with Path(path).open(newline="",encoding="utf-8-sig") as f:
        r=csv.DictReader(f)
        if not r.fieldnames or not required.issubset(r.fieldnames):
            raise ValueError(f"Missing CSV columns: {sorted(required-set(r.fieldnames or []))}")
        return list(r)


def load_reference_hashes(path):
    rows = read_csv(path, {"sha256"})
    hashes = set()
    for line_number, row in enumerate(rows, 2):
        value = row["sha256"].strip().lower()
        if not HEX.fullmatch(value):
            raise ValueError(f"Invalid reference SHA-256 at line {line_number}")
        hashes.add(value)
    return hashes


def validate_rows(rows, root, source_id, label_map, labels, reference_hashes):
    root=Path(root).resolve(strict=True)
    if not source_id or source_id=="airtlab_2020": raise ValueError("External source_id required")
    if not rows: raise ValueError("External manifest is empty")
    seen=set(); result=[]
    for n,r in enumerate(rows,2):
        if r["source_id"].strip()!=source_id: raise ValueError(f"Unexpected source at line {n}")
        if r["split"].strip()!="external_test": raise ValueError("Only external_test split is allowed")
        if r["variant"].strip().lower()!="blurred": raise ValueError("Only blurred media is allowed")
        raw=r["label"].strip()
        if raw not in label_map or label_map[raw] not in labels: raise ValueError(f"Unmapped label at line {n}")
        rel=Path(r["path"])
        if rel.is_absolute() or ".." in rel.parts or not str(rel): raise ValueError(f"Unsafe path at line {n}")
        p=root
        for component in rel.parts:
            p=p/component
            if p.is_symlink(): raise ValueError(f"Symlink not allowed at line {n}")
        p=p.resolve(strict=True)
        if root not in p.parents or not p.is_file(): raise ValueError(f"Path escapes dataset root at line {n}")
        if p.suffix.lower() not in {".mp4",".mov",".avi",".mkv"}: raise ValueError(f"Unsupported video at line {n}")
        expected=r["sha256"].strip().lower()
        if not HEX.fullmatch(expected) or sha(p)!=expected: raise ValueError(f"SHA-256 mismatch at line {n}")
        if expected in reference_hashes: raise ValueError(f"External media overlaps AIRT-Lab at line {n}")
        if expected in seen: raise ValueError(f"Duplicate external media at line {n}")
        seen.add(expected)
        result.append({"path":p,"clip_id":r.get("clip_id","").strip() or rel.stem,
            "source_group_id":r.get("source_group_id","").strip() or None,
            "participant_id":r.get("participant_id","").strip() or None,
            "label":label_map[raw],"label_index":labels.index(label_map[raw]),
            "sha256":expected})
    if {x["label"] for x in result}!=set(labels): raise ValueError("Both checkpoint classes need external test support")
    return result


def metrics(yt,yp,labels):
    if not yt or len(yt)!=len(yp): raise ValueError("Non-empty equal metric arrays required")
    n=len(labels); cm=[[0]*n for _ in range(n)]
    for a,p in zip(yt,yp): cm[a][p]+=1
    pc={}; ps=[]; rs=[]; fs=[]
    for i,name in enumerate(labels):
        tp=cm[i][i]; fp=sum(cm[j][i] for j in range(n) if j!=i); fn=sum(cm[i][j] for j in range(n) if j!=i)
        if sum(cm[i])==0: raise ValueError(f"No support for class {name}")
        pr=tp/(tp+fp) if tp+fp else 0.; re=tp/(tp+fn); f=2*pr*re/(pr+re) if pr+re else 0.
        pc[name]={"support":sum(cm[i]),"precision":pr,"recall":re,"f1":f}; ps.append(pr);rs.append(re);fs.append(f)
    return {"n":len(yt),"accuracy":sum(cm[i][i] for i in range(n))/len(yt),
        "balanced_accuracy":sum(rs)/n,"macro_precision":sum(ps)/n,"macro_recall":sum(rs)/n,
        "macro_f1":sum(fs)/n,"confusion_matrix":cm,"per_class":pc}


def grouped_metrics(rows, logits, labels):
    if not rows or not all(r["source_group_id"] for r in rows): return None
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r["source_group_id"]].append(i)
    yt=[];yp=[]
    for group,idx in groups.items():
        labs={rows[i]["label_index"] for i in idx}
        if len(labs)!=1: return {"status":"not_computed","reason":"group contains multiple labels"}
        avg=[sum(logits[i][c] for i in idx)/len(idx) for c in range(len(labels))]
        yt.append(next(iter(labs))); yp.append(max(range(len(avg)),key=avg.__getitem__))
    out=metrics(yt,yp,labels);out["source_groups"]=len(groups);return out


def participant_bootstrap(rows,yt,yp,labels,seed=20261226,reps=500):
    if not rows or not all(r.get("participant_id") for r in rows): return None
    clusters=defaultdict(list)
    for i,r in enumerate(rows): clusters[r["participant_id"]].append(i)
    names=sorted(clusters)
    if len(names)<5: return {"status":"not_computed","reason":"fewer than five participants"}
    rng=random.Random(seed); scores=[]
    for _ in range(reps):
        ids=[rng.choice(names) for _ in names]; ix=[i for name in ids for i in clusters[name]]
        try: scores.append(metrics([yt[i] for i in ix],[yp[i] for i in ix],labels)["balanced_accuracy"])
        except ValueError: pass
    if len(scores)<max(50,reps//2): return {"status":"not_computed","valid_replicates":len(scores)}
    scores.sort();return {"status":"computed","participants":len(names),"replicates":len(scores),
        "balanced_accuracy_ci95":[scores[int(.025*(len(scores)-1))],scores[int(.975*(len(scores)-1))]],"seed":seed}


def run(args):
    import numpy as np
    import torch
    from ml_pipeline.training.temporal_pilot import build_model,load_clip
    cp=Path(args.checkpoint).resolve(strict=True); enc=Path(args.encoder_weights).resolve(strict=True)
    mf=Path(args.manifest_csv).resolve(strict=True); lm=Path(args.label_map_json).resolve(strict=True)
    ref=Path(args.reference_manifest).resolve(strict=True); out=Path(args.output).absolute()
    if out.exists() or out.is_symlink(): raise FileExistsError(f"Report already exists: {out}")
    ck=torch.load(cp,map_location="cpu",weights_only=True); labels=ck["labels"]
    if len(labels)!=2: raise ValueError("Only two-class checkpoint supported")
    cfg=ck.get("config",{}); eh=sha(enc)
    if cfg.get("encoder_sha256") and cfg["encoder_sha256"]!=eh: raise ValueError("Encoder SHA differs from training")
    mapping=json.loads(lm.read_text())
    if not isinstance(mapping,dict) or not mapping: raise ValueError("Explicit label map JSON required")
    if any(v not in labels for v in mapping.values()): raise ValueError("Label map targets invalid class")
    refs=load_reference_hashes(ref)
    rows=validate_rows(read_csv(mf,REQ),args.dataset_root,args.expected_source_id,mapping,labels,refs)
    torch.set_num_threads(args.threads)
    model=build_model(frames=int(ck["frames"]),classes=len(labels),weights_path=enc)
    model.load_state_dict(ck["state_dict"],strict=True);model.eval()
    logits=[];yt=[];pred=[]
    with torch.inference_mode():
        for r in rows:
            score=model(load_clip(r["path"],int(ck["frames"]),int(ck["size"])).unsqueeze(0)).float().cpu()[0]
            prob=torch.softmax(score,dim=0).numpy(); values=score.numpy().astype(float).tolist()
            p=int(np.argmax(prob)); y=r["label_index"]; logits.append(values);yt.append(y)
            pred.append({"clip_id":r["clip_id"],"source_group_id":r["source_group_id"],
                "participant_id":r["participant_id"],"actual":labels[y],"predicted":labels[p],
                "confidence":float(prob[p]),"sha256":r["sha256"]})
    yp=[max(range(len(labels)),key=x.__getitem__) for x in logits]
    report={"status":"external_source_evaluation_completed","evaluation_only":True,
        "threshold_policy":"argmax; no threshold tuning","source_id":args.expected_source_id,
        "split":"external_test","variant":"blurred","media_count":len(rows),"labels":labels,"label_map":mapping,
        "model":{"checkpoint_sha256":sha(cp),"encoder_sha256":eh,"training_source_commit":cfg.get("source_commit"),
            "trainer_sha256":cfg.get("trainer_sha256"),"frames":ck["frames"],"size":ck["size"]},
        "manifest_sha256":sha(mf),"reference_manifest_sha256":sha(ref),
        "metrics":{"clip":metrics(yt,yp,labels),"source_group":grouped_metrics(rows,logits,labels),
            "participant_cluster_bootstrap":participant_bootstrap(rows,yt,yp,labels,args.seed,args.bootstrap_replicates)},
        "predictions":pred,"evaluated_at_utc":datetime.now(timezone.utc).isoformat(),
        "limitations":["Does not establish CCTV or spontaneous real-world generalization.",
            "No training, checkpoint selection or threshold tuning was done on this source.",
            "Research-only checkpoint; not approved for deployment."]}
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix(out.suffix+".tmp")
    if tmp.exists() or tmp.is_symlink(): raise FileExistsError(f"Temporary report already exists: {tmp}")
    with tmp.open("x",encoding="utf-8") as stream:
        stream.write(json.dumps(report,indent=2,sort_keys=True)+"\n")
    tmp.replace(out)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root","manifest-csv","label-map-json","expected-source-id","checkpoint",
                 "encoder-weights","reference-manifest","output"): p.add_argument("--"+name,required=True)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--seed",type=int,default=20261226)
    p.add_argument("--bootstrap-replicates",type=int,default=500)
    a=p.parse_args(argv)
    if a.threads<1 or a.bootstrap_replicates<100: p.error("threads must be positive; bootstrap needs at least 100 replicates")
    r=run(a);print(json.dumps({"status":r["status"],"media_count":r["media_count"],"metrics":r["metrics"]},indent=2));return 0


if __name__=="__main__": raise SystemExit(main())
