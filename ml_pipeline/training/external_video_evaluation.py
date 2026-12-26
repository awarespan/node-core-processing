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


def validate_rows(rows, root, source_id, label_map, labels, reference_hashes, expected_variant="blurred"):
    root=Path(root).resolve(strict=True)
    if not source_id or source_id=="airtlab_2020": raise ValueError("External source_id required")
    if not rows: raise ValueError("External manifest is empty")
    seen_clip_ids=set(); seen_full_media=set(); seen_hash_paths={}; seen_windows=set()
    identity_by_hash={}; result=[]; window_mode=None
    for n,r in enumerate(rows,2):
        if r["source_id"].strip()!=source_id: raise ValueError(f"Unexpected source at line {n}")
        if r["split"].strip()!="external_test": raise ValueError("Only external_test split is allowed")
        if r["variant"].strip().lower()!=expected_variant.lower():
            raise ValueError(
                f"Unexpected media variant at line {n}: expected {expected_variant!r}"
            )
        has_start=bool(r.get("start_ms","").strip())
        has_end=bool(r.get("end_ms","").strip())
        if has_start != has_end:
            raise ValueError(f"Both start_ms and end_ms are required for timestamped windows at line {n}")
        is_window=has_start and has_end
        if window_mode is None: window_mode=is_window
        elif window_mode != is_window:
            raise ValueError("A manifest cannot mix whole-video rows and timestamped-window rows")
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
        prior_path=seen_hash_paths.get(expected)
        if prior_path is not None and prior_path != p:
            raise ValueError(f"Duplicate external media content at different paths at line {n}")
        seen_hash_paths[expected]=p
        identity=(r.get("source_group_id","").strip(),r.get("participant_id","").strip())
        prior_identity=identity_by_hash.get(expected)
        if prior_identity is not None and prior_identity != identity:
            raise ValueError(f"Inconsistent source/participant identity for repeated video at line {n}")
        identity_by_hash[expected]=identity
        clip_id=r.get("clip_id","").strip() or rel.stem
        if clip_id in seen_clip_ids: raise ValueError(f"Duplicate clip_id at line {n}")
        seen_clip_ids.add(clip_id)
        item={"path":p,"clip_id":clip_id,
            "source_group_id":r.get("source_group_id","").strip() or None,
            "participant_id":r.get("participant_id","").strip() or None,
            "label":label_map[raw],"label_index":labels.index(label_map[raw]),
            "sha256":expected}
        if is_window:
            try:
                start_ms=int(r["start_ms"]); end_ms=int(r["end_ms"])
            except (TypeError,ValueError) as exc:
                raise ValueError(f"Invalid window timestamps at line {n}") from exc
            if start_ms<0 or end_ms<=start_ms:
                raise ValueError(f"Invalid window interval at line {n}")
            if not item["source_group_id"]:
                raise ValueError(f"Timestamped windows require source_group_id at line {n}")
            window_key=(expected,start_ms,end_ms)
            if window_key in seen_windows:
                raise ValueError(f"Duplicate timestamped window at line {n}")
            seen_windows.add(window_key)
            item["start_ms"]=start_ms; item["end_ms"]=end_ms
        else:
            if expected in seen_full_media:
                raise ValueError(f"Duplicate external media at line {n}")
            seen_full_media.add(expected)
        result.append(item)
    if {x["label"] for x in result}!=set(labels): raise ValueError("Both checkpoint classes need external test support")
    return result


def frame_indices_for_window(fps, frame_count, frames, start_ms, end_ms):
    import numpy as np

    if fps <= 0 or frame_count <= 0 or frames <= 0:
        raise ValueError("FPS, frame count and requested frame count must be positive")
    if (
        isinstance(start_ms, bool) or isinstance(end_ms, bool)
        or not isinstance(start_ms, int) or not isinstance(end_ms, int)
        or start_ms < 0 or end_ms <= start_ms
    ):
        raise ValueError("Window timestamps must satisfy integer 0 <= start_ms < end_ms")
    start_frame=int(start_ms*fps/1000.0)
    end_frame=min(frame_count-1,int((end_ms*fps+999.0)/1000.0)-1)
    if start_frame < 0 or end_frame <= start_frame or end_frame-start_frame+1 < frames:
        raise ValueError("Window is too short or outside video bounds")
    return np.linspace(start_frame,end_frame,frames,dtype=int).tolist()


def load_clip_window(path, frames, size, start_ms, end_ms):
    import cv2
    import numpy as np
    import torch

    if isinstance(start_ms, bool) or isinstance(end_ms, bool):
        raise ValueError("Window timestamps must be integer milliseconds")
    if not isinstance(start_ms, int) or not isinstance(end_ms, int) or start_ms < 0 or end_ms <= start_ms:
        raise ValueError("Window timestamps must satisfy 0 <= start_ms < end_ms")
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Video open failed: {Path(path).name}")
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps<=0 or count<=0:
            raise ValueError(f"Video timing metadata unavailable: {Path(path).name}")
        try:
            indices=frame_indices_for_window(fps,count,frames,start_ms,end_ms)
        except ValueError as exc:
            raise ValueError(f"{exc}: {Path(path).name}") from exc
        output=[]
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
            ok,frame=cap.read()
            if not ok: raise ValueError(f"Video decode failed at frame {index}: {Path(path).name}")
            frame=cv2.cvtColor(cv2.resize(frame,(size,size)),cv2.COLOR_BGR2RGB)
            output.append(frame)
    finally:
        cap.release()
    x=torch.from_numpy(np.stack(output)).permute(0,3,1,2).float()/255
    mean=torch.tensor([.485,.456,.406]).view(1,3,1,1)
    std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
    return (x-mean)/std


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


def grouped_metrics(rows, logits, labels, group_field="source_group_id"):
    if group_field not in {"source_group_id", "participant_id"}:
        raise ValueError("Unsupported grouping field")
    if not rows or not all(r[group_field] for r in rows): return None
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r[group_field]].append(i)
    yt=[];yp=[]
    for group,idx in groups.items():
        labs={rows[i]["label_index"] for i in idx}
        if len(labs)!=1: return {"status":"not_computed","reason":"group contains multiple labels"}
        avg=[sum(logits[i][c] for i in idx)/len(idx) for c in range(len(labels))]
        yt.append(next(iter(labs))); yp.append(max(range(len(avg)),key=avg.__getitem__))
    out=metrics(yt,yp,labels)
    out["source_groups"]=len(groups)
    out["grouping_field"]=group_field
    return out


def identity_metrics(rows, logits, yt, yp, labels, group_unit, seed=20261226, reps=500):
    if group_unit == "participant_id":
        return (
            grouped_metrics(rows, logits, labels, group_field="participant_id"),
            None,
            cluster_bootstrap(rows, yt, yp, labels, "participant_id", seed, reps),
        )
    if group_unit == "source_recording":
        return (
            grouped_metrics(rows, logits, labels, group_field="source_group_id"),
            cluster_bootstrap(rows, yt, yp, labels, "source_group_id", seed, reps),
            None,
        )
    if group_unit in {"clip_only", "unknown"}:
        return None, None, None
    raise ValueError(f"Unsupported identity granularity: {group_unit}")


def cluster_bootstrap(rows, yt, yp, labels, group_field, seed=20261226, reps=500):
    if group_field not in {"source_group_id", "participant_id"}:
        raise ValueError("Unsupported bootstrap cluster field")
    if not rows or not all(row.get(group_field) for row in rows):
        return None
    clusters=defaultdict(list)
    for index,row in enumerate(rows):
        clusters[row[group_field]].append(index)
    names=sorted(clusters)
    if len(names)<5:
        return {"status":"not_computed","reason":"fewer than five independent clusters",
                "cluster_field":group_field,"clusters":len(names)}
    rng=random.Random(seed)
    scores=[]
    for _ in range(reps):
        selected=[rng.choice(names) for _ in names]
        indices=[index for name in selected for index in clusters[name]]
        try:
            scores.append(metrics([yt[i] for i in indices],[yp[i] for i in indices],labels)["balanced_accuracy"])
        except ValueError:
            continue
    if len(scores)<max(50,reps//2):
        return {"status":"not_computed","valid_replicates":len(scores),
                "cluster_field":group_field,"clusters":len(names)}
    scores.sort()
    result = {
        "status":"computed",
        "cluster_field":group_field,
        "clusters":len(names),
        "replicates":len(scores),
        "balanced_accuracy_ci95":[
            scores[int(.025*(len(scores)-1))],
            scores[int(.975*(len(scores)-1))]
        ],
        "seed":seed
    }
    if group_field == "participant_id":
        result["participants"] = len(names)
    return result


def participant_bootstrap(rows,yt,yp,labels,seed=20261226,reps=500):
    """Compatibility wrapper for participant-clustered window metrics."""
    return cluster_bootstrap(rows,yt,yp,labels,"participant_id",seed,reps)


def validate_source_authorization(record, expected_source_id):
    required = (
        "source_id",
        "dataset_doi",
        "dataset_version",
        "dataset_license_spdx",
        "rights_status",
        "file_manifest_verified",
        "media_checksums_verified",
        "evaluation_authorized",
        "owner_research_authorized",
        "commercial_use_authorized",
        "variant",
        "group_unit",
    )
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"Source authorization missing fields: {missing}")
    if record["source_id"] != expected_source_id:
        raise ValueError("Source authorization ID does not match expected source")
    if not isinstance(record["dataset_license_spdx"], str) or not record["dataset_license_spdx"].strip():
        raise ValueError("A dataset license or access-contract identifier must be recorded")
    if record["rights_status"] != "verified":
        raise ValueError("Dataset/file rights have not been fully verified")
    if record["file_manifest_verified"] is not True:
        raise ValueError("Official Dataverse file manifest has not been verified")
    if record["media_checksums_verified"] is not True:
        raise ValueError("Official media checksums have not been verified")
    if record["evaluation_authorized"] is not True:
        raise ValueError("External evaluation is not authorized in the source manifest")
    if record["owner_research_authorized"] is not True:
        raise ValueError("Owner research authorization is not recorded")
    if record["commercial_use_authorized"] is not False:
        raise ValueError("Commercial use must be explicitly unauthorized")
    if not isinstance(record["variant"], str) or not record["variant"].strip():
        raise ValueError("A reviewed source-media variant must be specified")
    if record["group_unit"] not in {
        "participant_id", "source_recording", "clip_only", "unknown"
    }:
        raise ValueError("Unsupported group identity granularity")


def run(args):
    import numpy as np
    import torch
    from ml_pipeline.training.temporal_pilot import build_model,load_clip
    cp=Path(args.checkpoint).resolve(strict=True); enc=Path(args.encoder_weights).resolve(strict=True)
    mf=Path(args.manifest_csv).resolve(strict=True); lm=Path(args.label_map_json).resolve(strict=True)
    ref=Path(args.reference_manifest).resolve(strict=True); out=Path(args.output).absolute()
    auth_path=Path(args.source_authorization_json).resolve(strict=True)
    authorization=json.loads(auth_path.read_text(encoding="utf-8"))
    validate_source_authorization(authorization,args.expected_source_id)
    if out.exists() or out.is_symlink(): raise FileExistsError(f"Report already exists: {out}")
    ck=torch.load(cp,map_location="cpu",weights_only=True); labels=ck["labels"]
    if len(labels)!=2: raise ValueError("Only two-class checkpoint supported")
    cfg=ck.get("config",{}); eh=sha(enc)
    if cfg.get("encoder_sha256") and cfg["encoder_sha256"]!=eh: raise ValueError("Encoder SHA differs from training")
    mapping=json.loads(lm.read_text())
    if not isinstance(mapping,dict) or not mapping: raise ValueError("Explicit label map JSON required")
    if any(v not in labels for v in mapping.values()): raise ValueError("Label map targets invalid class")
    refs=load_reference_hashes(ref)
    rows=validate_rows(
        read_csv(mf,REQ),args.dataset_root,args.expected_source_id,mapping,labels,refs,
        expected_variant=authorization["variant"]
    )
    torch.set_num_threads(args.threads)
    model=build_model(frames=int(ck["frames"]),classes=len(labels),weights_path=enc)
    model.load_state_dict(ck["state_dict"],strict=True);model.eval()
    logits=[];yt=[];pred=[]
    with torch.inference_mode():
        for r in rows:
            if "start_ms" in r:
                clip=load_clip_window(r["path"],int(ck["frames"]),int(ck["size"]),r["start_ms"],r["end_ms"])
            else:
                clip=load_clip(r["path"],int(ck["frames"]),int(ck["size"]))
            score=model(clip.unsqueeze(0)).float().cpu()[0]
            prob=torch.softmax(score,dim=0).numpy(); values=score.numpy().astype(float).tolist()
            p=int(np.argmax(prob)); y=r["label_index"]; logits.append(values);yt.append(y)
            prediction={"clip_id":r["clip_id"],"source_group_id":r["source_group_id"],
                "participant_id":r["participant_id"],"actual":labels[y],"predicted":labels[p],
                "confidence":float(prob[p]),"sha256":r["sha256"]}
            if "start_ms" in r:
                prediction["start_ms"]=r["start_ms"]; prediction["end_ms"]=r["end_ms"]
            pred.append(prediction)
    yp=[max(range(len(labels)),key=x.__getitem__) for x in logits]
    source_group_result, source_recording_bootstrap, participant_result = identity_metrics(
        rows, logits, yt, yp, labels, authorization["group_unit"],
        args.seed, args.bootstrap_replicates
    )
    report={"status":"external_source_evaluation_completed","evaluation_only":True,
        "threshold_policy":"argmax; no threshold tuning","source_id":args.expected_source_id,
        "split":"external_test","variant":authorization["variant"],"media_count":len(rows),
        "evaluation_unit":"temporal_windows" if "start_ms" in rows[0] else "whole_videos",
        "labels":labels,"label_map":mapping,
        "source_rights":{"dataset_doi":authorization["dataset_doi"],
            "dataset_version":authorization["dataset_version"],
            "dataset_license_spdx":authorization["dataset_license_spdx"],
            "file_manifest_verified":authorization["file_manifest_verified"],
            "media_checksums_verified":authorization["media_checksums_verified"],
            "group_unit":authorization["group_unit"]},
        "model":{"checkpoint_sha256":sha(cp),"encoder_sha256":eh,"training_source_commit":cfg.get("source_commit"),
            "trainer_sha256":cfg.get("trainer_sha256"),"frames":ck["frames"],"size":ck["size"]},
        "manifest_sha256":sha(mf),"reference_manifest_sha256":sha(ref),
        "metrics":{"clip":metrics(yt,yp,labels),"source_group":source_group_result,
            "source_recording_cluster_bootstrap":source_recording_bootstrap,
            "participant_cluster_bootstrap":participant_result},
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
    for name in ("dataset-root","manifest-csv","label-map-json","source-authorization-json",
                 "expected-source-id","checkpoint","encoder-weights","reference-manifest","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--seed",type=int,default=20261226)
    p.add_argument("--bootstrap-replicates",type=int,default=500)
    a=p.parse_args(argv)
    if a.threads<1 or a.bootstrap_replicates<100: p.error("threads must be positive; bootstrap needs at least 100 replicates")
    r=run(a);print(json.dumps({"status":r["status"],"media_count":r["media_count"],"metrics":r["metrics"]},indent=2));return 0


if __name__=="__main__": raise SystemExit(main())
