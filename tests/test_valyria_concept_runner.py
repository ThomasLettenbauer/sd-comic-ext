"""Behavioral tests for the local, resumable concept-shot runner."""
import json
from pathlib import Path
from unittest.mock import Mock
import pytest
from PIL import Image
from scripts import run_valyria_concepts as runner

def script():
    return {"title":"Runner fixture","characters":{},
      "generation":{"base_positive":"Ancient green mineral city.","latent_hires":{"enabled":True,"scale":1.25,"denoise":.4}},
      "pages":[{"layout":"splash","panels":[
        {"id":"v001","seed":42,"scene":"An empty green bridge above blue water.","shot":"wide",
         "aspect_ratio":"16:9","no_character":True,
         "_hires_options":{"preserve":{"scale":1.25,"denoise":.24},
                           "recommended":{"scale":1.25,"denoise":.34},
                           "explore":{"scale":1.25,"denoise":.4}}}]}]}

def record():return runner.make_records(script())[0]

class FakeClient:
    def __init__(self,source):
        self.source=source
        self.queue_calls=0
        self.known={}
        self.active=[]
    def queue(self,workflow):
        self.queue_calls+=1
        return "existing-job"
    def history(self,prompt_id):
        return {"status":{"completed":True,"status_str":"success"},
                "outputs":{"9":{"images":[{"filename":"fixture.png","type":"output","subfolder":""}]}}}
    def download_image(self,image,destination):
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(self.source.read_bytes())
    def _request(self,path):
        if path=="/queue":return {"queue_running":self.active,"queue_pending":[]}
        if path.startswith("/history"):return self.known
        raise AssertionError(f"Unexpected request {path}")

@pytest.fixture
def client(tmp_path):
    source=tmp_path/"fixture.png"
    Image.new("RGB",(32,24),(30,50,60)).save(source)
    return FakeClient(source)

def test_per_shot_settings_reach_the_actual_second_sampler():
    rec=record()
    assert rec["workflow"]["12"]["inputs"]["scale_by"]==1.25
    assert rec["workflow"]["13"]["inputs"]["denoise"]==.34
    preserve=runner.make_records(script(),preset="preserve")[0]
    assert preserve["workflow"]["12"]["inputs"]["scale_by"]==1.25
    assert preserve["workflow"]["13"]["inputs"]["denoise"]==.24
    assert preserve["fingerprint"]!=rec["fingerprint"]
    override=runner.make_records(script(),scale=1.25,denoise=.27)[0]
    assert override["workflow"]["12"]["inputs"]["scale_by"]==1.25
    assert override["workflow"]["13"]["inputs"]["denoise"]==.27

def test_rewrite_ceiling_rejects_destabilizing_hires():
    with pytest.raises(ValueError,match="maximum is 1.25x/0.4"):
        runner.make_records(script(),scale=1.5)
    with pytest.raises(ValueError,match="maximum is 1.25x/0.4"):
        runner.make_records(script(),denoise=.5)

def test_changed_prompt_or_seed_keeps_previous_variant_separate():
    original=record()
    changed=script()
    changed["pages"][0]["panels"][0]["scene"]="A ruined blue bridge above green water."
    assert runner.make_records(changed)[0]["image"]!=original["image"]
    changed=script()
    changed["pages"][0]["panels"][0]["seed"]=43
    assert runner.make_records(changed)[0]["fingerprint"]!=original["fingerprint"]

def test_off_and_invalid_settings_cannot_be_silently_ignored():
    off=runner.make_records(script(),preset="off")[0]
    assert "12" not in off["workflow"]
    with pytest.raises(ValueError):runner.make_records(script(),preset="off",scale=1.5)
    for denoise in (0,1.1,float("nan"),float("inf")):
        with pytest.raises(ValueError):runner.make_records(script(),denoise=denoise)
    with pytest.raises(ValueError):runner.make_records(script(),scale=.5)

def test_selection_rejects_silent_out_of_range_or_reverse_ranges():
    assert runner.select_numbers("1-3,3,7",8)=={1,2,3,7}
    for value in ("0","4-2","1-9","1,","../x"):
        with pytest.raises(ValueError):runner.select_numbers(value,8)

def test_known_submitted_job_is_downloaded_without_requeue(tmp_path,client):
    rec=record();root=tmp_path/"out"
    state_path=root/"jobs"/(rec["fingerprint"]+".json")
    runner.atomic_json(state_path,{"fingerprint":rec["fingerprint"],"id":rec["id"],
                                  "state":"queued","prompt_id":"already-queued"})
    assert runner.render_one(rec,root,client)=="rendered"
    assert client.queue_calls==0
    assert runner.render_one(rec,root,client)=="skipped"
    assert client.queue_calls==0
    assert runner.read_json(state_path)["dimensions"]==[32,24]

def test_uncertain_post_is_recovered_from_queue_without_duplicate(tmp_path,client):
    rec=record();root=tmp_path/"out"
    runner.atomic_json(root/"jobs"/(rec["fingerprint"]+".json"),
                       {"fingerprint":rec["fingerprint"],"state":"submission_uncertain"})
    client.active=[[7,"previous-post",rec["workflow"],{},[]]]
    assert runner.render_one(rec,root,client)=="rendered"
    assert client.queue_calls==0

def test_unresolved_post_stops_without_resubmission(tmp_path,client):
    rec=record();root=tmp_path/"out"
    runner.atomic_json(root/"jobs"/(rec["fingerprint"]+".json"),
                       {"fingerprint":rec["fingerprint"],"state":"submission_uncertain"})
    with pytest.raises(RuntimeError,match="No automatic resubmission"):runner.render_one(rec,root,client)
    assert client.queue_calls==0

def test_changed_completed_file_is_preserved_and_flagged(tmp_path,client):
    rec=record();root=tmp_path/"out"
    runner.render_one(rec,root,client)
    destination=root/rec["image"]
    Image.new("RGB",(32,24),(90,20,30)).save(destination)
    changed=destination.read_bytes()
    with pytest.raises(RuntimeError,match="Completed image changed"):runner.render_one(rec,root,client)
    assert destination.read_bytes()==changed
    assert client.queue_calls==1

def test_plan_only_never_contacts_comfy(tmp_path,monkeypatch):
    path=tmp_path/"shots.json"
    path.write_text(json.dumps(script()),encoding="utf-8")
    forbidden=Mock(side_effect=AssertionError("Network must not be used in plan mode"))
    monkeypatch.setattr(runner,"ComfyClient",forbidden)
    assert runner.main(["--script",str(path),"--output-root",str(tmp_path/"out")])==0
    assert runner.read_json(tmp_path/"out/plan.json")["selected"]==1
    forbidden.assert_not_called()

def test_output_lock_prevents_two_writers(tmp_path):
    with runner.output_lock(tmp_path):
        with pytest.raises(RuntimeError,match="Another runner"):
            with runner.output_lock(tmp_path):pass
