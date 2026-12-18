"""Render authored concept shots with local Krea2 and per-shot hires.

Default: validate and write the plan. Add --render to submit one image at a time.
No cloud backend, model installation, server restart, or queue clearing.
Completed variants are immutable: changed prompts/settings get new filenames.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from PIL import Image
from comic.generation_settings import parse_latent_hires
from comic_cli.comfy_krea2_comics import (
    ComfyClient, LOCAL_MODEL_DEFAULT, LOCAL_TEXT_ENCODER_DEFAULT, LOCAL_VAE_DEFAULT,
    LOCAL_DIMENSIONS, compile_krea_prompt, iter_panel_specs, local_workflow_for, validate_script,
)

def assert_hires_within_contract(value: dict, *, label: str = "latent hires") -> None:
    """Preserve this runner's conservative 1.25x / 0.4 generation limit."""
    if not value.get("enabled", True):
        return
    scale, denoise = float(value["scale"]), float(value["denoise"])
    if scale > 1.25 or denoise > 0.4:
        raise ValueError(f"{label} exceeds hires ceiling: {scale:g}x/{denoise:g}; maximum is 1.25x/0.4")


def now():return datetime.now(timezone.utc).isoformat()
def read_json(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temporary.replace(path)

def select_numbers(value,total):
    if not value:return set(range(1,total+1))
    chosen=set()
    for part in value.replace(" ","").split(","):
        if not part:raise ValueError("Empty item in --shots")
        match=re.fullmatch(r"(\d+)(?:-(\d+))?",part)
        if not match:raise ValueError(f"Invalid shot selection: {part!r}; use 1-10,25,80-100")
        lo=int(match[1]);hi=int(match[2] or lo)
        if not 1<=lo<=hi<=total:raise ValueError(f"Shot range {part!r} is outside 1-{total}")
        chosen.update(range(lo,hi+1))
    return chosen

def resolved_hires(panel,generation,preset,scale=None,denoise=None):
    if preset=="off":
        if scale is not None or denoise is not None:
            raise ValueError("Do not combine --hires-preset off with hires overrides")
        return parse_latent_hires(False).as_dict()
    options=panel.get("_hires_options")
    if options is not None:
        if not isinstance(options,dict) or preset not in options:
            raise ValueError(f"{panel['id']}: missing hires option {preset!r}")
        raw=options[preset]
    else:raw=generation.get("latent_hires",{"enabled":True,"scale":1.25,"denoise":.4})
    result=parse_latent_hires(raw).as_dict()
    if scale is not None:result["scale"]=scale
    if denoise is not None:result["denoise"]=denoise
    result=parse_latent_hires(result).as_dict()
    if result["enabled"] and result["scale"]<1.0:raise ValueError("A hires scale must be at least 1.0")
    assert_hires_within_contract(result)
    return result

def make_records(script,*,preset="recommended",scale=None,denoise=None,shots=None,
                 model=LOCAL_MODEL_DEFAULT,text_encoder=LOCAL_TEXT_ENCODER_DEFAULT,vae=LOCAL_VAE_DEFAULT):
    errors=validate_script(script,Path("selected_script.json"))
    if errors:raise ValueError("\n".join(errors))
    specs=list(iter_panel_specs(script))
    selected=select_numbers(shots,len(specs))
    records=[]
    ids=set()
    for number,(page_index,_,panel,ratio) in enumerate(specs,1):
        panel_id=str(panel["id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+",panel_id):raise ValueError(f"Unsafe panel id {panel_id!r}")
        if panel_id in ids:raise ValueError(f"Repeated id {panel_id}")
        ids.add(panel_id)
        # Validate every authored preset, including presets not selected this run.
        for option in panel.get("_hires_options",{}).values():
            parsed_option=parse_latent_hires(option).as_dict()
            assert_hires_within_contract(parsed_option,label=f"{panel_id} authored hires option")
        if number not in selected:continue
        if panel.get("init_from"):raise ValueError("This independent-shot runner does not accept init_from")
        seed=panel.get("seed")
        if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**31:
            raise ValueError(f"{panel_id}: supply an explicit nonnegative 31-bit seed")
        prompt=compile_krea_prompt(script,panel,page_index)
        hires=resolved_hires(panel,script.get("generation",{}),preset,scale,denoise)
        workflow=local_workflow_for(prompt,ratio,seed,"valyria_concepts/pending",
                                    model=model,text_encoder=text_encoder,vae=vae,latent_hires=hires)
        # Hash the actual workflow, excluding only its output prefix.
        fingerprint=hashlib.sha256(json.dumps(workflow,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        prefix=f"valyria_concepts/{panel_id}/{fingerprint}"
        save_nodes=[node for node in workflow.values() if node["class_type"]=="SaveImage"]
        if len(save_nodes)!=1:raise ValueError("Expected exactly one SaveImage node")
        save_nodes[0]["inputs"]["filename_prefix"]=prefix
        w,h=LOCAL_DIMENSIONS[ratio]
        factor=hires["scale"] if hires["enabled"] else 1.
        records.append({"number":number,"id":panel_id,"title":panel.get("_concept",{}).get("title",panel_id),
                        "fingerprint":fingerprint,"image":f"images/{panel_id}_{fingerprint[:16]}.png",
                        "seed":seed,"aspect_ratio":ratio,"hires":hires,"hires_preset":preset,
                        "base_dimensions":[w,h],"approximate_hires_dimensions":[round(w*factor/8)*8,round(h*factor/8)*8],
                        "prompt":prompt,"workflow":workflow,"prefix":prefix})
    return records

@contextmanager
def output_lock(root):
    root.mkdir(parents=True,exist_ok=True)
    handle=(root/".runner.lock").open("a+b")
    try:
        if handle.seek(0,2)==0:handle.write(b"0");handle.flush()
        handle.seek(0)
        if sys.platform=="win32":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(f"Another runner is using {root}; do not start duplicate batches")
    try:yield
    finally:
        handle.seek(0)
        if sys.platform=="win32":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()

def image_info(path):
    with Image.open(path) as image:
        size=list(image.size)
        image.verify()
    return {"dimensions":size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

def matching_workflow(workflow,prefix):
    if not isinstance(workflow,dict):return False
    return any(isinstance(n,dict) and n.get("class_type")=="SaveImage" and
               n.get("inputs",{}).get("filename_prefix")==prefix for n in workflow.values())

def recover_prompt(client,prefix):
    """Read queue/history only; never cancel or resubmit an uncertain POST."""
    queue=client._request("/queue") or {}
    found=set()
    for entry in list(queue.get("queue_running",[]))+list(queue.get("queue_pending",[])):
        if len(entry)>2 and matching_workflow(entry[2],prefix):found.add(str(entry[1]))
    history=client._request("/history?max_items=500") or {}
    for prompt_id,item in history.items():
        entry=item.get("prompt",[])
        if len(entry)>2 and matching_workflow(entry[2],prefix):found.add(str(prompt_id))
    if len(found)>1:raise RuntimeError("Multiple matching jobs exist; inspect ComfyUI before resuming")
    return next(iter(found),None)

def image_from_history(item,prompt_id):
    status=item.get("status",{})
    if status.get("status_str")=="error":
        raise RuntimeError(f"ComfyUI job {prompt_id} failed: {status.get('messages',[])}")
    for output in item.get("outputs",{}).values():
        images=output.get("images",[]) if isinstance(output,dict) else []
        if images:
            first=images[0]
            return {k:str(first.get(k,"output" if k=="type" else "")) for k in ("filename","subfolder","type")}
    if status.get("completed"):raise RuntimeError(f"ComfyUI job {prompt_id} completed without an image")
    return None

def wait_image(client,prompt_id,poll_seconds,job_timeout):
    deadline=time.monotonic()+job_timeout
    while time.monotonic()<deadline:
        item=client.history(prompt_id)
        if item:
            image=image_from_history(item,prompt_id)
            if image:return image
        time.sleep(poll_seconds)
    raise TimeoutError(f"Job {prompt_id} is still unresolved. It was not cancelled; rerun to resume waiting.")

def render_one(record,root,client,*,poll_seconds=3.,job_timeout=3600.,retry_failed=False):
    destination=root/record["image"]
    state_path=root/"jobs"/(record["fingerprint"]+".json")
    state=read_json(state_path) if state_path.is_file() else {}
    if state and state.get("fingerprint")!=record["fingerprint"]:raise RuntimeError("Mismatched job fingerprint")
    if destination.is_file():
        checked=image_info(destination)
        if state.get("state")=="complete" and state.get("sha256")==checked["sha256"]:
            return "skipped"
        if state.get("prompt_id") and state.get("state") in {"queued","downloading","waiting","complete"}:
            if state.get("state")=="complete":raise RuntimeError(f"Completed image changed: {destination}")
            state.update(state="complete",**checked,completed_at=now())
            atomic_json(state_path,state)
            return "recovered"
        raise RuntimeError(f"Unverified existing image is preserved: {destination}")
    if state.get("state")=="complete":
        # Re-download the exact known result; do not regenerate a missing local file.
        state["state"]="queued"
    if state.get("state")=="failed" and not retry_failed:
        raise RuntimeError(f"{record['id']} failed earlier; inspect its job JSON, then use --retry-failed if appropriate")
    if state.get("state")=="failed" and retry_failed:state={}
    prompt_id=state.get("prompt_id")
    if not prompt_id and state.get("state") in {"submitting","submission_uncertain"}:
        prompt_id=recover_prompt(client,record["prefix"])
        if not prompt_id:
            raise RuntimeError(f"{record['id']}: submission is uncertain. No automatic resubmission; inspect ComfyUI and the job JSON.")
    if not prompt_id:
        state={"fingerprint":record["fingerprint"],"id":record["id"],"state":"submitting",
               "prefix":record["prefix"],"submitted_at":now(),"image":record["image"],"hires":record["hires"]}
        atomic_json(state_path,state)
        try:prompt_id=client.queue(record["workflow"])
        except Exception as exc:
            state.update(state="submission_uncertain",error=str(exc),updated_at=now())
            atomic_json(state_path,state)
            raise
    state.update(prompt_id=prompt_id,state="queued",updated_at=now())
    atomic_json(state_path,state)
    try:
        remote_image=wait_image(client,prompt_id,poll_seconds,job_timeout)
        state.update(state="downloading",comfy_output=remote_image,updated_at=now())
        atomic_json(state_path,state)
        client.download_image(remote_image,destination)
        state.update(state="complete",**image_info(destination),completed_at=now())
        atomic_json(state_path,state)
    except TimeoutError as exc:
        state.update(state="waiting",error=str(exc),updated_at=now())
        atomic_json(state_path,state)
        raise
    except Exception as exc:
        # Only mark a verified remote execution failure retryable. A transport or
        # download failure retains its prompt id and is resumed, never reposted.
        item=None
        try:item=client.history(prompt_id)
        except Exception:pass
        failed=bool(item and item.get("status",{}).get("status_str")=="error")
        state.update(state="failed" if failed else "waiting",error=str(exc),updated_at=now())
        atomic_json(state_path,state)
        raise
    return "rendered"

def write_gallery(root,records):
    cards=[]
    for record in records:
        dest=root/record["image"]
        title=html.escape(f'{record["number"]:03d} — {record["title"]}')
        media=(f'<img loading="lazy" src="{html.escape(record["image"],quote=True)}" alt="{title}">'
               if dest.is_file() else '<div class="pending">Not rendered</div>')
        h=record["hires"]
        label=f'{record["aspect_ratio"]} · {h["scale"]:g}x · denoise {h["denoise"]:.2f}'
        cards.append(f'<article>{media}<h2>{title}</h2><p>{html.escape(label)}</p><details><summary>Brief</summary><p>{html.escape(record["prompt"])}</p></details></article>')
    page='<!doctype html><meta charset="utf-8"><title>Valyria concept studies</title><style>body{background:#101d25;color:#e1eae5;font:16px system-ui;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:20px}article{background:#1a3038;padding:12px;border-radius:7px}img,.pending{width:100%;height:290px;object-fit:contain;background:#091419}.pending{display:grid;place-items:center}h2{font-size:17px}p{line-height:1.5;white-space:pre-wrap}</style><h1>Valyria concept studies</h1><p>Actual images appear as each local Krea2 job finishes. Empty cells are pending briefs.</p><main>'+''.join(cards)+'</main>'
    (root/"gallery.html").write_text(page,encoding="utf-8")

def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,required=True)
    parser.add_argument("--render",action="store_true",help="Submit local GPU jobs; without this flag only write the plan")
    parser.add_argument("--shots",help="One-based ordinal selection, e.g. 1-10,25,80-100")
    parser.add_argument("--hires-preset",choices=("preserve","recommended","explore","off"),default="recommended")
    parser.add_argument("--scale",type=float,help="Override the selected scale on each requested shot")
    parser.add_argument("--denoise",type=float,help="Override the selected denoise on each requested shot")
    parser.add_argument("--comfy-url",default="http://127.0.0.1:8188")
    parser.add_argument("--local-model",default=LOCAL_MODEL_DEFAULT)
    parser.add_argument("--local-text-encoder",default=LOCAL_TEXT_ENCODER_DEFAULT)
    parser.add_argument("--local-vae",default=LOCAL_VAE_DEFAULT)
    parser.add_argument("--poll-seconds",type=float,default=3.)
    parser.add_argument("--job-timeout",type=float,default=3600.)
    parser.add_argument("--retry-failed",action="store_true",help="Requeue only jobs with a verified remote execution error")
    return parser.parse_args(argv)

def main(argv=None):
    args=parse_args(argv)
    if not math.isfinite(args.poll_seconds) or not .5<=args.poll_seconds<=30:raise ValueError("--poll-seconds must be 0.5 to 30")
    if not math.isfinite(args.job_timeout) or args.job_timeout<=0:raise ValueError("--job-timeout must be positive")
    script=read_json(args.script.resolve())
    records=make_records(script,preset=args.hires_preset,scale=args.scale,denoise=args.denoise,shots=args.shots,
                         model=args.local_model,text_encoder=args.local_text_encoder,vae=args.local_vae)
    root=args.output_root.resolve()
    with output_lock(root):
        atomic_json(root/"plan.json",{"script":str(args.script.resolve()),"mode":"render" if args.render else "plan",
                   "selected":len(records),"created_at":now(),"records":records})
        write_gallery(root,records)
        print(f"Validated {len(records)} shots; preset={args.hires_preset}; mode={'render' if args.render else 'plan only'}",flush=True)
        if not args.render:
            print(f"Plan: {root/'plan.json'}\nAdd --render to generate; existing images remain unchanged.",flush=True)
            return 0
        client=ComfyClient(args.comfy_url)
        client.check_local_krea(args.local_model,args.local_text_encoder,args.local_vae,
                              require_latent_hires=any(r["hires"]["enabled"] for r in records))
        status={"state":"running","selected":len(records),"completed":0,"started_at":now()}
        atomic_json(root/"status.json",status)
        try:
            for record in records:
                h=record["hires"]
                print(f"SHOT {record['number']:03d} {record['id']} {h['scale']:g}x/{h['denoise']:.2f}",flush=True)
                status.update(current=record["id"],updated_at=now())
                atomic_json(root/"status.json",status)
                result=render_one(record,root,client,poll_seconds=args.poll_seconds,
                                  job_timeout=args.job_timeout,retry_failed=args.retry_failed)
                status["completed"]+=1
                atomic_json(root/"status.json",status)
                write_gallery(root,records)
                print(f"OK {record['id']} {result}",flush=True)
        except BaseException as exc:
            status.update(state="interrupted" if isinstance(exc,KeyboardInterrupt) else "paused",
                          error=str(exc),updated_at=now())
            atomic_json(root/"status.json",status)
            raise
        status.update(state="complete",completed_at=now())
        atomic_json(root/"status.json",status)
        print(f"DONE {len(records)} shots. Gallery: {root/'gallery.html'}",flush=True)
    return 0

if __name__=="__main__":
    try:raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped locally; any submitted ComfyUI job remains recoverable. Rerun the same command.",file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        raise SystemExit(1)
