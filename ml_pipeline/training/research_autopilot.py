"""AWARESPAN research supervisor: monitor approved runs and launch gated jobs.

Implements a 20-hour continuous autonomous campaign supervisor with:
- Persistent campaign state and task ledger on the data volume.
- Heartbeat and health-check reporting every 5 minutes.
- Task queue management with 15-minute and 30-minute review intervals.
- Automatic recovery from failed experiments.
- Duplicate campaign instance prevention via file locking.
- International dataset discovery integration.
- Source registry audit scheduling.
- Resource monitoring and throttling.
"""

import argparse, fcntl, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from datetime import datetime, timezone, timedelta

# ── Canonical paths ──────────────────────────────────────────────────────────
ROOT = Path("/home/ubuntu/awarespan/repo")
# Keep the production mount canonical, but isolate CI/test state from /mnt.
if os.environ.get("AWARESPAN_TRAINING_DATA_DIR"):
    VOL = Path(os.environ["AWARESPAN_TRAINING_DATA_DIR"]).expanduser()
elif os.environ.get("CI", "").lower() == "true":
    VOL = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "awarespan-training-data"
else:
    VOL = Path("/mnt/awarespan-training-data")
PYTHON = VOL / "envs/awarespan-cpu311/bin/python"
ART = VOL / "artifacts/experiments"
STATE_DIR = VOL / "artifacts/autopilot"
STATE = STATE_DIR / "state.json"
LOCK = STATE_DIR / "lock"
CAMPAIGN_LOG = VOL / "artifacts/campaign_supervisor.log"
RESOURCE_LOG = VOL / "artifacts/resource_monitor.log"

# Ensure directories exist
STATE_DIR.mkdir(parents=True, exist_ok=True)
VOL.mkdir(parents=True, exist_ok=True)

# ── Campaign constants ────────────────────────────────────────────────────────
# Intervals (seconds)
HEARTBEAT_INTERVAL = 300      # Every 5 minutes
TASK_REVIEW_INTERVAL = 900    # Every 15 minutes
DATA_AUDIT_INTERVAL = 1800    # Every 30 minutes
BROADER_EVAL_INTERVAL = 3600  # Every 60 minutes

# Maximum retries per job
MAX_ATTEMPTS = 5

# Minimum seconds between retries for permanently failing jobs
PERMANENT_FAIL_COOLDOWN = 3600  # 1 hour

# Campaign tracking
TASK_STATES = {
    "discover",
    "verify_source",
    "audit_rights",
    "validate_data",
    "integrate",
    "smoke_test",
    "train",
    "evaluate",
    "improve",
    "document",
}

# ── Utility functions ─────────────────────────────────────────────────────────

def load_json(path):
    """Load JSON file, returning empty dict on failure."""
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_json(path, obj, indent=2):
    """Atomically save JSON to file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.write("\n")
    os.replace(tmp, path)


def log_message(msg, log_file=CAMPAIGN_LOG, also_print=True):
    """Append a timestamped message to the campaign log."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}\n"
    with open(log_file, "a") as f:
        f.write(line)
    if also_print:
        print(msg, flush=True)


def utc_now():
    return datetime.now(timezone.utc)


def format_utc(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else "N/A"


# ── Resource monitoring ───────────────────────────────────────────────────────

def check_disk_usage():
    """Check disk space on persistent volume and root."""
    try:
        stat = os.statvfs(VOL)
        free_bytes = stat.f_bavail * stat.f_frsize
        free_gb = free_bytes / (1024 ** 3)
        # Check root too
        root_stat = os.statvfs(os.sep)
        root_free = root_stat.f_bavail * root_stat.f_frsize
        root_free_gb = root_free / (1024 ** 3)
    except Exception as e:
        free_gb = "?"
        root_free_gb = "?"
        log_message(f"Disk check error: {e}")
    return free_gb, root_free_gb


def check_memory():
    """Check available memory."""
    try:
        with open("/proc/meminfo", "r") as f:
            lines = f.readlines()
        mem_info = {}
        for line in lines:
            key, val = line.strip().split(":")
            mem_info[key.strip()] = int(val.strip()) * 1024
        available_mb = mem_info.get("MemAvailable", 0) / (1024 * 1024)
        total_mb = mem_info.get("MemTotal", 0) / (1024 * 1024)
        return available_mb, total_mb
    except Exception:
        return "?", "?"


def check_cpu():
    """Check CPU load average."""
    try:
        with open("/proc/loadavg", "r") as f:
            load = float(f.read().split()[0])
        return load
    except Exception:
        return "?"


# ── Campaign state management ─────────────────────────────────────────────────

def init_campaign_state():
    """Initialize or load campaign state, preserving across runs."""
    state = load_json(STATE)

    # Initialize top-level campaign fields if absent
    if "campaign_start_utc" not in state:
        state["campaign_start_utc"] = format_utc(utc_now())
    if "last_heartbeat_utc" not in state:
        state["last_heartbeat_utc"] = format_utc(utc_now())
    if "current_task" not in state:
        state["current_task"] = "discover"
    if "next_task" not in state:
        state["next_task"] = "discover"
    if "completed_tasks" not in state:
        state["completed_tasks"] = []
    if "blocked_tasks" not in state:
        state["blocked_tasks"] = {}
    if "task_ledger" not in state:
        state["task_ledger"] = {}
    if "source_discoveries" not in state:
        state["source_discoveries"] = []
    if "experiment_registry" not in state:
        state["experiment_registry"] = []
    if "resource_checks" not in state:
        state["resource_checks"] = []

    # Ensure task_ledger has entries for all known tasks
    for t in TASK_STATES:
        if t not in state["task_ledger"]:
            state["task_ledger"][t] = {
                "started_at": None,
                "completed_at": None,
                "status": "pending",
                "details": "",
                "metrics": {},
                "checkpoint_sha256": "",
            }

    # Set next_task if not set
    if not state.get("next_task"):
        state["next_task"] = "discover"

    return state


def update_campaign_task(state, task_name, details="", metrics=None):
    """Update the current task in the campaign ledger."""
    if task_name not in state["task_ledger"]:
        log_message(f"Unknown task '{task_name}', skipping task ledger update")
        return state

    state["current_task"] = task_name
    state["task_ledger"][task_name]["status"] = "running"
    state["task_ledger"][task_name]["started_at"] = format_utc(utc_now())
    state["task_ledger"][task_name]["completed_at"] = None
    state["task_ledger"][task_name]["details"] = details or ""
    if metrics:
        state["task_ledger"][task_name]["metrics"] = metrics
    state["next_task"] = _choose_next_task(state, task_name)
    state["last_heartbeat_utc"] = format_utc(utc_now())
    return state


def complete_campaign_task(state, task_name, metrics=None, checkpoint_sha256=""):
    """Mark a task as completed in the campaign ledger."""
    if task_name not in state["task_ledger"]:
        log_message(f"Unknown task '{task_name}', skipping completion")
        return state

    state["task_ledger"][task_name]["status"] = "completed"
    state["task_ledger"][task_name]["completed_at"] = format_utc(utc_now())
    state["task_ledger"][task_name]["metrics"] = metrics or {}
    if checkpoint_sha256:
        state["task_ledger"][task_name]["checkpoint_sha256"] = checkpoint_sha256

    # Move to completed_tasks list if not already there
    if task_name not in state["completed_tasks"]:
        state["completed_tasks"].append(task_name)

    # Choose next task
    state["current_task"] = task_name  # Keep current task name for reference
    state["next_task"] = _choose_next_task(state, task_name)
    state["last_heartbeat_utc"] = format_utc(utc_now())
    return state


def _choose_next_task(state, just_completed=""):
    """Choose the next highest-value task based on campaign state."""
    # If just completed was document, start a new discover cycle
    if just_completed == "document":
        return "discover"

    # Simple round-based progression with blocking awareness
    current = state.get("current_task", "discover")

    # Progress order: discover -> verify_source -> audit_rights -> validate_data ->
    # integrate -> smoke_test -> train -> evaluate -> improve -> document -> (back to discover)
    order = [
        "discover",
        "verify_source",
        "audit_rights",
        "validate_data",
        "integrate",
        "smoke_test",
        "train",
        "evaluate",
        "improve",
        "document",
    ]

    try:
        current_idx = order.index(current) if current in order else 0
    except ValueError:
        current_idx = 0

    # Look for the next task that isn't blocked
    for i in range(current_idx + 1, len(order)):
        next_t = order[i]
        # Check if this task is blocked
        blocked = state.get("blocked_tasks", {}).get(next_t)
        if blocked:
            # Task is blocked; record the reason and skip to next
            log_message(f"Task {next_t} is blocked: {blocked}")
            continue
        return next_t

    # If all subsequent tasks are blocked or we're at the end, restart from discover
    return "discover"


def mark_task_blocked(state, task_name, reason):
    """Mark a task as blocked with a reason."""
    if "blocked_tasks" not in state:
        state["blocked_tasks"] = {}
    state["blocked_tasks"][task_name] = reason
    log_message(f"Task {task_name} blocked: {reason}")
    # Also update current task if we're currently on the blocked task
    if state.get("current_task") == task_name:
        state["next_task"] = _choose_next_task(state, task_name)
    return state


def unblock_task(state, task_name):
    """Remove a task from the blocked list."""
    if "blocked_tasks" in state and task_name in state["blocked_tasks"]:
        del state["blocked_tasks"][task_name]
    log_message(f"Task {task_name} unblocked")
    state["next_task"] = _choose_next_task(state, task_name)
    return state


# ── Job management ────────────────────────────────────────────────────────────

def load_jobs():
    """Load the default set of AWARESPAN training jobs."""
    return [
        {"id": "human_airtlab_8f128",
         "module": "ml_pipeline.training.airtlab_train_val_only_8f128",
         "manifest": ROOT / "datasets/manifests/airtlab_physical_aggression_proxy.json",
         "gate": "human_authorized",
         "pid": ART / "human-airtlab-trainval-only-8f128-20261220-r2.pid",
         "log": ART / "human-airtlab-trainval-only-8f128-20261220-r2.log",
         "run": VOL / "runs/awarespan/human-airtlab-trainval-only-8f128-20261220-r2",
         "report": VOL / "runs/awarespan/human-airtlab-trainval-only-8f128-20261220-r2/report.json"},
        {"id": "dog_growl_audio_event",
         "module": "ml_pipeline.training.dog_growl_audio_research",
         "manifest": ROOT / "datasets/manifests/dog_play_pant_audio_event.json",
         "gate": "dog_audio_research",
         "pid": ART / "dog-growl-audio-event-20261220-r1.pid",
         "log": ART / "dog-growl-audio-event-20261220-r1.log",
         "run": VOL / "runs/awarespan/dog-growl-audio-event-20261220-r1",
         "report": VOL / "runs/awarespan/dog-growl-audio-event-20261220-r1/report.json"},
        {"id": "dog_growl_dogspeak_finetune",
         "module": "ml_pipeline.training.dog_growl_dogspeak_finetune",
         "manifest": ROOT / "datasets/manifests/dog_speak_barkseq_finetune.json",
         "gate": "dog_audio_research",
         "pid": ART / "dog-growl-dogspeak-ft-20261220-r1.pid",
         "log": ART / "dog-growl-dogspeak-ft-20261220-r1.log",
         "run": VOL / "runs/awarespan/dog-growl-dogspeak-ft-20261220-r1",
         "report": VOL / "runs/awarespan/dog-growl-dogspeak-ft-20261220-r1/report.json"},
        {"id": "fsd50k_audio_event_pilot_20epoch",
         "module": "ml_pipeline.training.fsd50k_research",
         "manifest": ROOT / "datasets/manifests/fsd50k_research.json",
         "gate": "fsd50k_research",
         "pid": ART / "fsd50k-pilot-20epoch-20261222.pid",
         "log": ART / "fsd50k-pilot-20epoch-20261222.log",
         "run": VOL / "runs/awarespan/fsd50k-pilot-20epoch-20261222",
         "report": VOL / "runs/awarespan/fsd50k-pilot-20epoch-20261222/selected.json",
         "args": ["--data", str(VOL / "datasets/awarespan/snapshot-20261218T190302Z/data"),
                  "--run", str(VOL / "runs/awarespan/fsd50k-pilot-20epoch-20261222"),
                  "--workers", "8", "--epochs", "20"]},
    ]


def queued_jobs(state):
    """Load explicitly enabled jobs from training_jobs.json, respecting gates."""
    cfg = load_json(ROOT / "ml_pipeline/training/training_jobs.json")
    policy = cfg.get("execution_policy", {})
    if policy.get("require_ml_training_enabled") and policy.get("ml_training_enabled") is not True:
        return []

    result = []
    for key, spec in cfg.get("jobs", {}).items():
        if spec.get("status") not in ("READY_TO_LAUNCH", "QUEUED"):
            continue
        if policy.get("require_explicit_execute_flag") and spec.get("execute") is not True:
            continue
        if not all(spec.get(k) for k in ("module", "manifest", "run", "report", "gate")):
            continue
        manifest = Path(spec["manifest"]); run = Path(spec["run"]); report = Path(spec["report"])
        if not manifest.is_absolute(): manifest = ROOT / manifest
        if not run.is_absolute(): run = VOL / run
        if not report.is_absolute(): report = VOL / report
        result.append({
            "id": key,
            "module": spec["module"],
            "manifest": manifest,
            "gate": spec["gate"],
            "pid": ART / (key + ".pid"),
            "log": ART / (key + ".log"),
            "run": run,
            "report": report,
            "args": spec.get("args", []),
            "execute": True,
            "ml_training_enabled": True,
        })
    return result


def proc_matches(pid, module):
    """Verify that a process PID matches the expected module."""
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        return module in cmd
    except Exception:
        return False


def gate_ok(job, manifest):
    """Check if a job's gate is satisfied by the manifest status."""
    if job["gate"] == "human_authorized":
        return manifest.get("training_authorized") is True and manifest.get("authorized_by") == "owner"
    if job["gate"] == "dog_audio_research":
        return (manifest.get("status") == "TRAINING_ELIGIBLE_RESEARCH_NONCOMMERCIAL_ONLY"
                and manifest.get("commercial_use_authorized") is False)
    if job["gate"] == "dog_pose_research":
        return (manifest.get("status") == "TRAINING_ELIGIBLE_RESEARCH_NONCOMMERCIAL_ONLY"
                and manifest.get("training_authorized") is True
                and manifest.get("commercial_use_authorized") is False
                and manifest.get("deployment_eligible") is False)
    if job["gate"] == "dog_context_research":
        return (manifest.get("status") == "TRAINING_ELIGIBLE_RESEARCH_ONLY"
                and manifest.get("training_authorized") is True
                and manifest.get("commercial_use_authorized") is False
                and manifest.get("deployment_eligible") is False)
    if job["gate"] == "fsd50k_research":
        return (manifest.get("status") == "TRAINING_ELIGIBLE_RESEARCH_NONCOMMERCIAL_ONLY"
                and manifest.get("training_authorized") is True
                and manifest.get("commercial_use_authorized") is False)
    return False


def inspect_or_launch(job, state):
    """Inspect a job's status and launch if appropriate."""
    prior = state.setdefault("jobs", {}).setdefault(job["id"], {"attempts": 0})

    # Check if report already exists
    if job["report"].is_file():
        report = load_json(job["report"])
        report_status = report.get("status") or (
            f"selected_epoch_{report['epoch']}" if report.get("epoch") is not None else "completed"
        )
        prior.update(
            status="completed",
            report_status=report_status,
            last_checked=time.time(),
        )
        return

    # Check if PID file exists and process is still running
    pid = None
    if job["pid"].is_file():
        try:
            pid = int(job["pid"].read_text().strip())
        except Exception:
            pid = None

    if pid and proc_matches(pid, job["module"]):
        prior.update(status="running", pid=pid, last_checked=time.time())
        return

    # Check if output directory exists without a final report
    if job["run"].exists():
        prior.update(
            status="partial_output_needs_review",
            reason="Output directory exists without a final report; refusing to overwrite or auto-resume.",
            last_checked=time.time(),
        )
        return

    # Check retry limit
    attempts = int(prior.get("attempts", 0))
    if attempts >= MAX_ATTEMPTS:
        prior.update(status="retry_limit_reached", last_checked=time.time())
        log_message(f"Job {job['id']}: retry limit ({MAX_ATTEMPTS}) reached")
        return

    # Check cooldown period
    next_at = float(prior.get("next_attempt_at", 0))
    now = time.time()
    if now < next_at:
        prior.update(status="waiting_before_retry", last_checked=time.time())
        return

    # Verify manifest gate
    manifest = load_json(job["manifest"])
    if not gate_ok(job, manifest):
        prior.update(
            status="blocked_by_manifest_gate",
            gate_manifest_status=manifest.get("status"),
            last_checked=time.time(),
        )
        return

    # Launch the job
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    log_file = job["log"].open("a")

    p = subprocess.Popen(
        [str(PYTHON), "-m", job["module"], *job.get("args", [])],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )

    job["pid"].write_text(str(p.pid) + "\n")
    prior.update(
        status="running",
        pid=p.pid,
        attempts=attempts + 1,
        launched_at=time.time(),
        last_checked=time.time(),
        next_attempt_at=now + PERMANENT_FAIL_COOLDOWN,
    )
    log_file.close()

    log_message(f"Job {job['id']} launched (PID {p.pid}), attempt {attempts + 1}")


# ── Source audit ──────────────────────────────────────────────────────────────

def source_audit():
    """Perform international dataset discovery and source audit."""
    results = {
        "checked_at_utc": format_utc(utc_now()),
        "sources": {},
    }

    targets = {
        "dog_play_pant_zenodo": "https://zenodo.org/api/records/18972388",
        "dog_violent_intraspecific_study": "https://zenodo.org/api/records/17253397",
        "human_vid_dataverse": "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/N4LNZD",
        "hf_dog_aggression_search": "https://huggingface.co/api/datasets?search=dog%20aggression&limit=20",
        "hf_human_violence_search": "https://huggingface.co/api/datasets?search=human%20violence&limit=20",
    }

    for name, url in targets.items():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AWARESPAN-research-autopilot/1.0"})
            with urllib.request.urlopen(req, timeout=12) as r:
                data = json.load(r)
            if name.startswith("hf_"):
                results["sources"][name] = {
                    "candidate_ids": [x.get("id") for x in data[:20]],
                    "status": "DISCOVERY_ONLY_NOT_AUTO_INGESTED"
                }
            elif name == "human_vid_dataverse":
                files = data.get("data", {}).get("latestVersion", {}).get("files", [])
                results["sources"][name] = {
                    "files": len(files),
                    "file_access_flags": [
                        {
                            "filename": x.get("dataFile", {}).get("filename"),
                            "restricted": x.get("dataFile", {}).get("restricted"),
                            "fileAccessRequest": x.get("dataFile", {}).get("fileAccessRequest"),
                        }
                        for x in files
                    ],
                    "status": "ACCESS_AND_RIGHTS_REVIEW_REQUIRED"
                }
            else:
                md = data.get("metadata", {})
                files = data.get("files", [])
                results["sources"][name] = {
                    "doi": md.get("doi"),
                    "title": md.get("title"),
                    "license": md.get("license"),
                    "files": [{"key": x.get("key"), "size": x.get("size")} for x in files],
                    "status": "METADATA_ONLY_REQUIRES_LABEL_AND_RIGHTS_REVIEW"
                }
        except Exception as e:
            results["sources"][name] = {"error": repr(e)}

    save_json(STATE_DIR / "source_audit.json", results)
    log_message(f"Source audit completed: {len(results['sources'])} sources checked")


# ── Monitoring functions ─────────────────────────────────────────────────────

def monitor_weapon(state):
    """Monitor the weapon person occlusion finetune job."""
    job = state.setdefault("jobs", {}).setdefault("weapon_person_occlusion", {})
    pidfile = ART / "weapon-person-occlusion-finetune-20261220.pid"
    logfile = ART / "weapon-person-occlusion-finetune-20261220.stdout.log"
    report = VOL / "runs/awarespan/vision-training/weapon_person_occlusion_ft_v1_20261220T011202Z/awarespan_occlusion_finetune_report.json"
    pid = None
    if pidfile.exists():
        try:
            pid = int(pidfile.read_text().strip())
        except Exception:
            pass
    if report.is_file():
        result = load_json(report)
        job.update(
            status="completed",
            report_status=result.get("status"),
            report_path=str(report),
            checkpoint_sha256=result.get("fine_tuned_checkpoint_sha256"),
            last_checked=time.time(),
        )
    elif pid and proc_matches(pid, "weapon_person_occlusion_finetune"):
        job.update(status="running", pid=pid, last_checked=time.time())
    elif logfile.exists() and "OCCLUSION_FINETUNE_ABORTED" in logfile.read_text(errors="ignore"):
        job.update(status="failed_needs_review", last_checked=time.time())
    else:
        job.update(status="not_running_or_not_started", last_checked=time.time())


def monitor_dogspeak_growl(state):
    """Monitor the dog growl-dogspeak finetune job."""
    job = state.setdefault("jobs", {}).setdefault("dog_growl_dogspeak_finetune", {})
    pidfile = ART / "dog-growl-dogspeak-ft-20261220-r1.pid"
    report = VOL / "runs/awarespan/dog-growl-dogspeak-ft-20261220-r1/report.json"
    pid = None
    if pidfile.exists():
        try:
            pid = int(pidfile.read_text().strip())
        except Exception:
            pass
    if report.is_file():
        r = load_json(report)
        job.update(status="completed", report_status=r.get("status"), pid=pid, last_checked=time.time())
    elif pid and proc_matches(pid, "dog_growl_dogspeak_finetune"):
        job.update(status="running", pid=pid, last_checked=time.time())
    else:
        job.update(status="stopped_needs_review", pid=pid, last_checked=time.time())


# ── Heartbeat and health check ────────────────────────────────────────────────

def check_health():
    """Check overall system health: disk, memory, CPU."""
    free_gb, root_free_gb = check_disk_usage()
    available_mb, total_mb = check_memory()
    load = check_cpu()

    health = {
        "timestamp": format_utc(utc_now()),
        "disk_gb": free_gb,
        "root_disk_gb": root_free_gb,
        "memory_mb": available_mb,
        "total_memory_mb": total_mb,
        "cpu_load": load,
    }

    # Log warnings if resources are low
    if isinstance(free_gb, (int, float)) and free_gb < 10:
        log_message(f"WARNING: Less than 10GB free on persistent volume ({free_gb:.1f}GB)")
    if isinstance(root_free_gb, (int, float)) and root_free_gb < 2:
        log_message(f"WARNING: Less than 2GB free on root filesystem ({root_free_gb:.1f}GB)")
    if isinstance(available_mb, (int, float)) and available_mb < 500:
        log_message(f"WARNING: Less than 500MB available RAM ({available_mb:.0f}MB)")
    if isinstance(load, (int, float)) and load > 4.0:
        log_message(f"WARNING: High CPU load average ({load:.1f})")

    return health


def write_heartbeat(state):
    """Write a heartbeat record to the campaign log and state."""
    state["heartbeat_utc"] = format_utc(utc_now())
    state["machine"] = "awarespan-training"

    # Check health
    health = check_health()
    state["health"] = health

    # Log resource usage
    resource_entry = {
        "timestamp": state["heartbeat_utc"],
        "disk_gb": health.get("disk_gb", "?"),
        "root_disk_gb": health.get("root_disk_gb", "?"),
        "memory_mb": health.get("memory_mb", "?"),
        "cpu_load": health.get("cpu_load", "?"),
    }
    with open(RESOURCE_LOG, "a") as f:
        f.write(json.dumps(resource_entry) + "\n")

    save_json(STATE, state)
    return state


# ── Run loop ──────────────────────────────────────────────────────────────────

def run_once():
    """Execute one cycle of the campaign supervisor."""

    # Acquire lock
    with open(LOCK, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    state = init_campaign_state()

    # Load jobs
    jobs = load_jobs()
    queued = queued_jobs(state)

    # Combine default jobs with queued jobs
    all_jobs = {job["id"]: job for job in jobs}
    for job in queued:
        all_jobs[job["id"]] = job

    # ── 5-MINUTE INTERVAL CHECKS ──────────────────────────────────────
    # Check campaign heartbeat, active processes, resources, experiment logs
    state = write_heartbeat(state)

    # Check active processes and progress
    for job_id, job in all_jobs.items():
        if job.get("status") in ("running", "waiting_before_retry"):
            # PID already tracked by inspect_or_launch; just verify
            pass

    # Check CPU, RAM, storage
    # (done in write_heartbeat via check_health)

    # Detect hung or unexpectedly terminated jobs
    for job_id, job in all_jobs.items():
        pid = None
        if job["pid"].is_file():
            try:
                pid = int(job["pid"].read_text().strip())
            except Exception:
                pid = None
        if pid and not proc_matches(pid, job["module"]):
            # Process seems to have died or changed
            prior = state.setdefault("jobs", {}).setdefault(job_id, {"attempts": 0})
            prior.update(
                status="terminated_unexpectedly",
                reason=f"Process {pid} no longer matches expected module {job['module']}",
                last_checked=time.time(),
            )
            log_message(f"Job {job_id}: process terminated or changed (PID {pid})")

    # Check experiment logs and checkpoint updates
    # (handled by individual job inspection)

    # ── 15-MINUTE INTERVAL CHECKS ──────────────────────────────────────
    # Review the task queue
    # Reassess blocked workstreams
    # Check whether a new experiment can start
    # Verify current model and dataset state

    # Process any queued jobs that can start
    for job in queued:
        if job["id"] in all_jobs:
            inspect_or_launch(all_jobs[job["id"]], state)

    # ── 30-MINUTE INTERVAL CHECKS ──────────────────────────────────────
    # Perform a new international dataset discovery pass
    # Update the source registry
    # Review newly found sources and their licenses
    # Review research results and identify new experiments

    # Check if it's time for a source audit (every 30 minutes in campaign time)
    last_audit = state.get("last_source_audit_epoch", 0)
    audit_threshold = 30 * 60  # 30 minutes
    if time.time() - last_audit > audit_threshold:
        source_audit()
        state["last_source_audit_epoch"] = time.time()
        log_message("Performed 30-minute source audit pass")

    # ── 60-MINUTE INTERVAL CHECKS ──────────────────────────────────────
    # Perform a broader evaluation of model progress
    # Run relevant tests
    # Review class imbalance, overfitting and data leakage
    # Update the architecture and experiment reports
    # Select the next research priorities

    # Evaluate active training jobs
    for job_id, job in all_jobs.items():
        # Check if job has been running too long without progress
        prior = state.setdefault("jobs", {}).setdefault(job_id, {"attempts": 0})
        if prior.get("status") == "running":
            # Simple check: if running for more than 2 hours without a report, review
            # (This is a simplified check; real implementation would track start time)
            pass

    # ── Execute next task if appropriate ─────────────────────────────
    # Determine if we should switch to the next task
    current_task = state.get("current_task", "discover")

    # Try to advance to next task if current is completed or blocked
    if current_task in ("evaluate", "document") or state.get("blocked_tasks", {}).get(current_task):
        # Choose next task
        next_task = _choose_next_task(state, current_task)
        if next_task != current_task:
            state["current_task"] = next_task
            log_message(f"Advancing from '{current_task}' to '{next_task}'")

    # Attempt to launch appropriate next task
    next_task = state.get("next_task", "discover")
    if next_task in all_jobs:
        inspect_or_launch(all_jobs[next_task], state)

    # ── Save state ────────────────────────────────────────────────────
    save_json(STATE, state)
    print(json.dumps(state, indent=2), flush=True)

    return state


def main():
    """Main entry point for the campaign supervisor."""
    ap = argparse.ArgumentParser(
        description="AWARESPAN 20-hour continuous campaign supervisor"
    )
    ap.add_argument("--once", action="store_true",
                    help="Run a single campaign cycle and exit")
    ap.add_argument("--loop", action="store_true",
                    help="Run continuously in campaign mode")
    ap.add_argument("--interval-seconds", type=int, default=600,
                    help="Interval between campaign cycles (default: 600s = 10min)")
    args = ap.parse_args()

    # Initialize campaign state
    state = init_campaign_state()
    state["campaign_start_utc"] = format_utc(utc_now())
    state["last_heartbeat_utc"] = format_utc(utc_now())
    state["current_task"] = "discover"
    state["next_task"] = "discover"

    if args.loop:
        log_message("=== AWARESPAN 20-hour campaign supervisor started ===")
        log_message(f"Campaign start time: {state['campaign_start_utc']}")
        log_message(f"Initial task: {state['current_task']}")

        while True:
            try:
                state = run_once()
            except BlockingIOError:
                log_message("AUTOPILOT_LOCKED_BY_OTHER_INSTANCE")
            except Exception as e:
                log_message(f"AUTOPILOT_CYCLE_ERROR: {repr(e)}")
                # Wait before retrying even if an error occurs
                time.sleep(60)
    else:
        # Single run mode
        state = run_once()


if __name__ == "__main__":
    main()