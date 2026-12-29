import json
from ml_pipeline.training import research_autopilot as autopilot


def test_queued_jobs_require_global_enable_and_explicit_execute(tmp_path, monkeypatch):
    repo=tmp_path/"repo"
    art=tmp_path/"art"
    vol=tmp_path/"vol"
    (repo/"ml_pipeline/training").mkdir(parents=True)
    art.mkdir(); vol.mkdir()
    cfg={"execution_policy":{
        "require_explicit_execute_flag":True,
        "require_ml_training_enabled":True,
        "ml_training_enabled":True},
      "jobs":{"pilot":{
        "status":"READY_TO_LAUNCH","execute":True,
        "module":"ml_pipeline.training.example",
        "manifest":"datasets/manifests/example.json",
        "gate":"human_authorized",
        "run":"runs/pilot","report":"runs/pilot/report.json",
        "args":["--epochs","2"]}}}
    (repo/"ml_pipeline/training/training_jobs.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(autopilot,"ROOT",repo)
    monkeypatch.setattr(autopilot,"ART",art)
    monkeypatch.setattr(autopilot,"VOL",vol)

    jobs=autopilot.queued_jobs({})
    assert len(jobs)==1
    assert jobs[0]["args"]==["--epochs","2"]
    assert jobs[0]["manifest"]==repo/"datasets/manifests/example.json"
    assert jobs[0]["run"]==vol/"runs/pilot"

    cfg["jobs"]["pilot"]["execute"]=False
    (repo/"ml_pipeline/training/training_jobs.json").write_text(json.dumps(cfg))
    assert autopilot.queued_jobs({})==[]

    cfg["jobs"]["pilot"]["execute"]=True
    cfg["execution_policy"]["ml_training_enabled"]=False
    (repo/"ml_pipeline/training/training_jobs.json").write_text(json.dumps(cfg))
    assert autopilot.queued_jobs({})==[]


def test_dog_context_gate_requires_owner_authorized_research_only_manifest():
    job={"gate":"dog_context_research"}
    good={"status":"TRAINING_ELIGIBLE_RESEARCH_ONLY","training_authorized":True,
          "commercial_use_authorized":False,"deployment_eligible":False}
    assert autopilot.gate_ok(job,good)
    for key,value in [("training_authorized",False),("commercial_use_authorized",True),
                      ("deployment_eligible",True)]:
        bad=dict(good);bad[key]=value
        assert not autopilot.gate_ok(job,bad)


def test_dog_pose_gate_requires_noncommercial_owner_authorisation():
    job={"gate":"dog_pose_research"}
    good={"status":"TRAINING_ELIGIBLE_RESEARCH_NONCOMMERCIAL_ONLY","training_authorized":True,
          "commercial_use_authorized":False,"deployment_eligible":False}
    assert autopilot.gate_ok(job,good)
    for key,value in [("training_authorized",False),("commercial_use_authorized",True),("deployment_eligible",True)]:
        bad=dict(good);bad[key]=value
        assert not autopilot.gate_ok(job,bad)
