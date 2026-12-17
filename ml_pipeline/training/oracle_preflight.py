"""Read-only dataset, storage and runtime checks before a paid training run."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from .prepare_temporal_data import audit, LABELS
from .temporal_pilot import sha256

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "index", "weights", "work-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--task", choices=tuple(LABELS), required=True)
    p.add_argument("--weights-sha256", required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--reserve-gib", type=int, default=10)
    args=p.parse_args()
    if args.reserve_gib < 4:
        p.error("Minimum disk reserve is 4 GiB")
    import torch
    import torchvision
    import cv2
    with args.index.open(newline="", encoding="utf-8") as stream:
        result=audit(args.root, list(csv.DictReader(stream)), args.task)
    digest=sha256(args.weights)
    if digest != args.weights_sha256.lower():
        p.error("Encoder checksum mismatch")
    free=shutil.disk_usage(args.work_dir).free
    if free < args.reserve_gib * 1024**3:
        p.error("Insufficient disk headroom")
    hardware=None
    if args.device=="cuda":
        if not torch.cuda.is_available():
            p.error("CUDA unavailable; cannot start paid training")
        x=torch.ones((32,32), device="cuda")
        assert float((x@x)[0,0])==32
        torch.cuda.synchronize()
        hardware={"name":torch.cuda.get_device_name(0),"vram_bytes":torch.cuda.get_device_properties(0).total_memory}
    print(json.dumps({"dataset":result,"index_sha256":sha256(args.index),
         "encoder_sha256":digest,"free_bytes":free,"torch":torch.__version__,
         "torchvision":torchvision.__version__,"opencv":cv2.__version__,
         "cuda_build":torch.version.cuda,"gpu":hardware,"device":args.device,
         "status":"technical_preflight_passed","authorization":"separate review required"}, indent=2))

if __name__=="__main__":
    main()
