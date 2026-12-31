"""Portable, research-only video trainer. Explicit CUDA, audited data and atomic resume.

A frozen or partially trainable MobileNetV3 backbone feeds a GRU; the
existing Pi-only experiments and deployed model paths remain untouched.
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from .prepare_temporal_data import LABELS, audit, local_file
from .temporal_pilot import build_model, load_clip, sha256
from .temporal_finetune import binary_metrics, score


def atomic_write(path, writer):
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(path, lambda f: f.write((json.dumps(value, indent=2, allow_nan=False)+"\n").encode()))


def save_checkpoint(path, value):
    import torch
    atomic_write(path, lambda f: torch.save(value, f))


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def safe_output(path):
    path = path.resolve()
    if any(p in {"deployed", "shared", "node_runtime", ".git"} for p in path.parts):
        raise ValueError("Research output must not write to a production model or source directory")
    return path


def model_for(config, weights_path=None):
    import torch
    from torch import nn
    base = build_model(frames=config["frames"], weights_path=weights_path)
    depth = config["unfreeze"]
    if depth:
        for layer in list(base.encoder.children())[-depth:]:
            layer.requires_grad_(True)

    class VideoClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.pool, self.gru, self.head = base.encoder, base.pool, base.gru, base.head

        def train(self, mode=True):
            super().train(mode)
            # Keep running statistics frozen even when late convolution weights adapt.
            for module in self.encoder.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
            if not depth:
                self.encoder.eval()
            return self

        def encode(self, x):
            b, t, c, h, w = x.shape
            with torch.set_grad_enabled(torch.is_grad_enabled() and bool(depth)):
                frames = x.reshape(b*t,c,h,w)
                if config.get("cpu_cached_features"):
                    frames = frames.contiguous(memory_format=torch.channels_last)
                z = self.pool(self.encoder(frames)).flatten(1)
            return z.reshape(b,t,576)

        def forward(self, x):
            if x.ndim == 3:
                if depth or not config.get("cpu_cached_features"):
                    raise ValueError("Cached features require a frozen backbone")
                if x.shape[1:] != (config["frames"],576):
                    raise ValueError("Invalid cached feature shape")
                z = x
            else:
                z = self.encode(x)
            z, _ = self.gru(z)
            return self.head(z[:, -1])

    return VideoClassifier()


class Clips:
    def __init__(self, root, rows, config):
        self.root, self.rows, self.config = root, rows, config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return (load_clip(local_file(self.root, r["path"]), self.config["frames"], self.config["size"]),
                self.config["labels"].index(r["label"]), r["source_id"] + ":" + r["group_id"])


def worker_init(_worker_id):
    import cv2
    cv2.setNumThreads(1)


def cpu_capacity():
    """Respect affinity and cgroup quotas rather than just host core count."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, count)


def cpu_training_plan(requested_threads, workers, capacity=None):
    available = cpu_capacity() if capacity is None else capacity
    threads = requested_threads if requested_threads is not None else max(1, available-workers)
    if not 1 <= threads <= available or workers + threads > available:
        raise ValueError("CPU threads plus loader workers must fit available CPU capacity")
    return {"cpu_threads":threads, "cpu_capacity":available}


def cached_features(model, data, config, deadline):
    """Extract deterministic features once; call only on train or validation."""
    import torch
    if config["unfreeze"]:
        raise ValueError("Feature caching requires frozen backbone")
    model.eval()
    features, labels, groups = [], [], []
    extraction_config = dict(config, workers=config["workers"])
    with torch.no_grad():
        for x,y,group in batches(data, extraction_config, 0, False):
            if time.monotonic() >= deadline:
                raise TimeoutError("Time limit during feature extraction")
            z = model.encode(x).detach().cpu()
            features.append(z)
            labels.extend(y.tolist())
            groups.extend(group)
    z = torch.cat(features)
    if not torch.isfinite(z).all():
        raise RuntimeError("Non-finite cached features")
    return [(z[i], labels[i], groups[i]) for i in range(len(groups))]


def batches(dataset, config, epoch, shuffle):
    import torch
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    return torch.utils.data.DataLoader(dataset, batch_size=config["batch"], shuffle=shuffle,
                                        generator=generator, num_workers=config["workers"],
                                        worker_init_fn=worker_init if config["workers"] else None,
                                        prefetch_factor=1 if config["workers"] else None,
                                        pin_memory=config["device"] == "cuda")


def evaluate(model, data, config):
    import torch
    from collections import defaultdict
    model.eval()
    logits, targets, groups = [], [], defaultdict(list)
    with torch.inference_mode():
        for x, y, group in batches(data, config, 0, False):
            scores = model(x.to(config["device"])).float().cpu()
            for i, key in enumerate(group):
                groups[key].append((scores[i], int(y[i])))
            logits.append(scores); targets.append(y)
    all_logits, all_y = torch.cat(logits), torch.cat(targets)
    gs, gy = [], []
    for entries in groups.values():
        if len({v for _, v in entries}) != 1:
            raise ValueError("Group contains conflicting labels")
        gs.append(torch.stack([x for x, _ in entries]).mean(0)); gy.append(entries[0][1])
    return {"clip": binary_metrics(all_logits, all_y),
            "group": binary_metrics(torch.stack(gs), torch.tensor(gy))}


def check_resources(out, config):
    if shutil.disk_usage(out).free < config["reserve_gib"] * 1024**3:
        raise RuntimeError("Disk reserve reached")
    if config["device"] == "cpu" and Path("/proc/meminfo").exists():
        available = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines()
                            if x.startswith("MemAvailable:")))
        if available < 1500000:
            raise RuntimeError("CPU memory safety floor reached")


def fit(model, train, val, config, out, resume=False, max_minutes=30, stop_after=None):
    import torch
    from torch.nn import functional as F
    out = safe_output(out)
    if resume:
        if not (out/"latest.pt").is_file():
            raise ValueError("No checkpoint to resume")
    else:
        out.mkdir(parents=True, exist_ok=False)
    check_resources(out, config)
    device = config["device"]
    amp = device == "cuda" and config["amp"]
    model = model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config["lr"], weight_decay=.02)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best, best_state, best_epoch, stale, first = [], None, None, 0, 0, 1
    latest = out/"latest.pt"
    if resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint configuration/provenance mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best, best_state = state["history"], state["best"], state["best_state"]
        best_epoch, stale, first = state["best_epoch"], state["stale"], state["epoch"]+1
        if config.get("archive_epochs") and not (out/"epochs"/f"epoch-{first-1:04d}").exists():
            from .epoch_archive import archive_epoch
            archive_epoch(out, latest, first-1, config, history[-1]["validation"])
    # A deterministic epoch seed makes restart at the last complete epoch reproducible.
    deadline = time.monotonic() + max_minutes * 60
    status = "completed"
    batch_config = config
    if config.get("cpu_cached_features"):
        started = time.monotonic()
        if (len(train)+len(val))*config["frames"]*576*4 > 512*1024**2:
            raise ValueError("Feature cache exceeds 512 MiB safety limit")
        model.encoder.to(memory_format=torch.channels_last)
        try:
            train = cached_features(model, train, config, deadline)
            val = cached_features(model, val, config, deadline)
        except TimeoutError:
            atomic_json(out/"progress.json", {"status":"paused","completed_epoch":first-1,
                        "history":history,"test_evaluated":False,"phase":"feature_extraction"})
            return {"status":"paused","completed_epoch":first-1}
        # The small GRU is faster with fewer threads; the decoder workers are no longer needed.
        torch.set_num_threads(min(config["cpu_threads"],2))
        batch_config = dict(config, workers=0)
        print(json.dumps({"phase":"features_cached","train":len(train),"val":len(val),
                          "seconds":round(time.monotonic()-started,3)}),flush=True)
    for epoch in range(first, config["epochs"]+1):
        if stale >= config["patience"]:
            status = "early_stopped"
            break
        if time.monotonic() >= deadline or (stop_after is not None and epoch > stop_after):
            status = "paused"
            break
        torch.manual_seed(config["seed"] + epoch)
        if device == "cuda":
            torch.cuda.manual_seed_all(config["seed"]+epoch)
            torch.cuda.reset_peak_memory_stats()
        check_resources(out, config)
        model.train()
        loss_sum, count = 0., 0
        interrupted = False
        for x, y, _ in batches(train, batch_config, epoch, True):
            if time.monotonic() >= deadline:
                interrupted = True
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                pred = model(x)
                loss = F.cross_entropy(pred, y, label_smoothing=.05)
            if not math.isfinite(float(loss.detach())):
                raise RuntimeError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())*len(y); count += len(y)
        if interrupted:
            status = "paused"
            break
        metrics = evaluate(model, val, batch_config)
        if best is None or score(metrics) > score(best):
            best, best_state, best_epoch, stale = metrics, cpu_state(model), epoch, 0
        else:
            stale += 1
        history.append({"epoch":epoch,"train_loss":loss_sum/count,"validation":metrics,
                        "peak_vram_bytes":torch.cuda.max_memory_allocated() if device=="cuda" else None})
        save_checkpoint(latest, {"config":config,"epoch":epoch,"model":cpu_state(model),
                        "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
                        "history":history,"best":best,"best_state":best_state,
                        "best_epoch":best_epoch,"stale":stale})
        if config.get("archive_epochs"):
            from .epoch_archive import archive_epoch
            archive_epoch(out, latest, epoch, config, metrics)
        atomic_json(out/"progress.json", {"status":"running","completed_epoch":epoch,
                   "history":history,"selected_epoch":best_epoch,"test_evaluated":False})
        print(json.dumps(history[-1]),flush=True)
    if best_state is None:
        atomic_json(out/"progress.json", {"status":status,"completed_epoch":0,"test_evaluated":False})
        return {"status":status,"completed_epoch":0}
    candidate = out/"candidate.pt"
    save_checkpoint(candidate, {"state_dict":best_state,"labels":config["labels"],
                   "frames":config["frames"],"size":config["size"],"config":config})
    report = {"status":status,"completed_epoch":history[-1]["epoch"],"selected_epoch":best_epoch,
              "selected_validation":best,"history":history,"candidate_sha256":sha256(candidate),
              "config":config,"test_evaluated":False,"deployment":"research_only_not_deployed"}
    atomic_json(out/"progress.json", report)
    return report


def source_commit():
    return subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()


def data_config(args):
    with args.index.open(newline="",encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with args.authorization_manifest.open(encoding="utf-8") as f:
        owner_authorization = json.load(f)
    result = audit(args.root, rows, args.task, owner_authorization=owner_authorization)
    if not result["training_authorized"]:
        raise ValueError("Owner authorization manifest does not cover every dataset source for research-only use")
    if sha256(args.weights) != args.weights_sha256.lower():
        raise ValueError("Pretrained checksum mismatch")
    return rows, result, owner_authorization, sha256(args.authorization_manifest)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    for name in ("root","index","weights","output"):
        train.add_argument("--"+name,type=Path,required=True)
    train.add_argument("--weights-sha256",required=True)
    train.add_argument("--task",choices=tuple(LABELS),required=True)
    train.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    cpu_mode = train.add_mutually_exclusive_group()
    cpu_mode.add_argument("--allow-cpu-pilot",action="store_true")
    cpu_mode.add_argument("--allow-cpu-training",action="store_true",
                          help="Explicit multicore research training on dedicated CPU compute; frozen backbone only")
    train.add_argument("--cpu-threads",type=int)
    train.add_argument("--approve-research",action="store_true")
    train.add_argument("--authorization-manifest",type=Path,required=True)
    train.add_argument("--resume",action="store_true")
    train.add_argument("--archive-epochs",action="store_true",help="Keep immutable completed epoch checkpoints for the private research registry")
    train.add_argument("--epochs",type=int,default=10)
    train.add_argument("--patience",type=int,default=3)
    train.add_argument("--batch",type=int,default=8)
    train.add_argument("--frames",type=int,choices=(4,8,16),default=8)
    train.add_argument("--size",type=int,choices=(96,128,160,224),default=160)
    train.add_argument("--unfreeze",type=int,choices=range(0,5),default=0)
    train.add_argument("--workers",type=int,choices=range(0,9),default=2)
    train.add_argument("--max-minutes",type=float,default=30)
    train.add_argument("--reserve-gib",type=int,default=10)
    train.add_argument("--lr",type=float,default=.0005)
    train.add_argument("--no-amp",action="store_true")
    ev=sub.add_parser("evaluate")
    for name in ("root","index","candidate","output"):
        ev.add_argument("--"+name,type=Path,required=True)
    ev.add_argument("--candidate-sha256",required=True)
    ev.add_argument("--approve-final-test",action="store_true")
    ev.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=p.parse_args()
    import torch
    if args.device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable; no silent CPU fallback")
    if args.command=="train":
        if not args.approve_research:
            p.error("Review dataset usage permission; --approve-research required")
        if not (1<=args.epochs<=100 and 1<=args.batch<=64 and 1<=args.patience<=args.epochs
                and 0<args.lr<=.01 and 0<args.max_minutes<=720 and args.reserve_gib>=4):
            p.error("Training limits invalid")
        rows, summary, owner_authorization, auth_manifest_sha256 = data_config(args)
        cpu_config = {}
        if args.device=="cpu":
            if args.allow_cpu_training:
                if args.unfreeze or args.epochs>30 or args.batch>16 or args.max_minutes>120:
                    p.error("Dedicated CPU training requires a frozen backbone, <=30 epochs, <=16 batch and <=120 minutes")
                try:
                    cpu_config = cpu_training_plan(args.cpu_threads, args.workers)
                except ValueError as exc:
                    p.error(str(exc))
                cpu_config["cpu_cached_features"] = True
                torch.set_num_threads(cpu_config["cpu_threads"])
                torch.set_num_interop_threads(1)
            else:
                if not args.allow_cpu_pilot or args.epochs>2 or args.batch>4 or summary["clip_count"]>64:
                    p.error("CPU mode requires explicit pilot or dedicated training authorization")
                if args.cpu_threads is not None:
                    p.error("Pi pilot uses one CPU thread")
                torch.set_num_threads(1)
        elif args.allow_cpu_pilot or args.allow_cpu_training or args.cpu_threads is not None:
            p.error("CPU flags require --device cpu")
        config={"task":args.task,"labels":sorted(LABELS[args.task]),"frames":args.frames,
                "size":args.size,"batch":args.batch,"workers":args.workers,"device":args.device,
                "amp":not args.no_amp,"unfreeze":args.unfreeze,"epochs":args.epochs,
                "patience":args.patience,"lr":args.lr,"seed":42,"reserve_gib":args.reserve_gib,
                "index_sha256":sha256(args.index),"encoder_sha256":args.weights_sha256.lower(),
                "source_commit":source_commit(),"dataset_audit":summary,
                "research_authorized":bool(args.approve_research),
                "owner_authorization":owner_authorization,"authorization_manifest_sha256":auth_manifest_sha256,
                "trainer_sha256":sha256(Path(__file__)),
                "data_audit_sha256":sha256(Path(__file__).with_name("prepare_temporal_data.py"))}
        config.update(cpu_config)
        if args.archive_epochs:
            config["archive_epochs"] = True
        torch.manual_seed(config["seed"])
        model=model_for(config,args.weights)
        train_data=Clips(args.root,[r for r in rows if r["split"]=="train"],config)
        val_data=Clips(args.root,[r for r in rows if r["split"]=="val"],config)
        print(json.dumps(fit(model,train_data,val_data,config,args.output,args.resume,args.max_minutes)),flush=True)
    else:
        if not args.approve_final_test:
            p.error("Freeze model before using reserved test data")
        if sha256(args.candidate)!=args.candidate_sha256.lower():
            p.error("Candidate checksum mismatch")
        path=safe_output(args.output)
        if path.exists():
            p.error("Evaluation report already exists; never overwrite")
        candidate=torch.load(args.candidate,map_location="cpu",weights_only=True)
        config=dict(candidate["config"],device=args.device,workers=0)
        with args.index.open(newline="",encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        summary=audit(args.root,rows,config["task"],owner_authorization=config.get("owner_authorization"))
        model=model_for(config);model.load_state_dict(candidate["state_dict"]);model.to(args.device)
        if args.device=="cpu":
            torch.set_num_threads(1)
        data=Clips(args.root,[r for r in rows if r["split"]=="test"],config)
        path.parent.mkdir(parents=True,exist_ok=True)
        result={"candidate_sha256":args.candidate_sha256.lower(),"test_index_sha256":sha256(args.index),
                "dataset_audit":summary,"held_out_test":evaluate(model,data,config),
                "note":"Test results are research evidence, not authorization for production or deterrence."}
        atomic_json(path,result);print(json.dumps(result),flush=True)

if __name__=="__main__":
    cli()
