"""Local, manifest-driven vertical finishing. Run with --help."""
from __future__ import annotations
import argparse
from array import array
import copy
import hashlib
from importlib.resources import files
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont


def run(argv, cwd=None):
    p = subprocess.run([str(x) for x in argv], cwd=cwd, capture_output=True,
        timeout=1800, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(p.stderr.decode("utf-8", errors="replace")[-6000:])
    return p


def probe(path, ffprobe="ffprobe"):
    return json.loads(run([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", path]).stdout)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def number(x, label, lo, hi):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or not lo<=x<=hi:
        raise ValueError(f"{label} must be finite in {lo}..{hi}")
    return float(x)


def template(name):
    if name not in {"motion-comic","cinematic","full-bleed","stacked-reveal"}:
        raise ValueError("unknown template")
    return json.loads(files("comic_agent").joinpath("postproduction_templates",name+".json").read_text(encoding="utf-8"))


def compile_edit(edit, manifest, root, *, template_name=None, ffprobe="ffprobe", pins_required=False):
    if edit.get("schema_version") != 1:
        raise ValueError("postproduction schema_version must be 1")
    cfg=template(template_name or edit.get("template","motion-comic"))
    if not isinstance(edit.get("title"),str) or not edit["title"].strip():
        raise ValueError("title is required")
    if not isinstance(edit.get("beats"),list) or not 1<=len(edit["beats"])<=120:
        raise ValueError("beats must contain 1..120 entries")
    root=Path(root).resolve()
    cache={}
    def media(entry,key,required=False):
        if not entry.get(key):
            if required: raise ValueError(f"missing {key}")
            return None
        p=(root/entry[key]).resolve()
        if not p.is_file(): raise ValueError(f"missing local media: {p}")
        if p not in cache:
            cache[p]={"path":str(p),"sha256":sha256(p),"probe":probe(p,ffprobe)}
        info=cache[p]
        pin=entry.get(key+"_sha256")
        if pins_required and not pin: raise ValueError(f"{key}_sha256 required")
        if pin and pin!=info["sha256"]: raise ValueError(f"changed media hash: {p}")
        kind="video" if key in {"video","context_video"} else "audio"
        if not any(s["codec_type"]==kind for s in info["probe"]["streams"]):
            raise ValueError(f"{key} has no {kind} stream")
        return copy.deepcopy(info)
    beats=[]; cursor=0; ids=set()
    for authored in edit["beats"]:
        b=copy.deepcopy(authored); bid=b.get("id")
        if not isinstance(bid,str) or not bid.strip() or bid in ids:
            raise ValueError("beat ids must be unique nonempty strings")
        ids.add(bid)
        if bid not in manifest.get("assets",{}): raise ValueError(f"missing assets for {bid}")
        entry=manifest["assets"][bid]
        b["video"]=media(entry,"video",True)
        b["voice"]=media(entry,"voice",bool(b.get("narration")))
        b["context_video"]=media(entry,"context_video",cfg["layout"]=="stacked-reveal")
        for field in ("focal_x","focal_y","context_focal_x","context_focal_y"):
            b[field]=number(b.get(field,.5),field,0,1)
        if b.get("active_panel","bottom") not in {"top","bottom"}: raise ValueError("active_panel must be top or bottom")
        b["context_in_s"]=number(b.get("context_in_s",1),"context_in_s",0,86400)
        if b["context_video"] and b["context_in_s"]>=float(b["context_video"]["probe"]["format"]["duration"]):
            raise ValueError("context_in_s outside source")
        duration=math.ceil(number(b.get("duration_s"),"duration_s",.5,30)*cfg["fps"]-1e-7)/cfg["fps"]
        start=number(b.get("in_s",0),"in_s",0,86400)
        source=float(b["video"]["probe"]["format"]["duration"])
        if start>=source: raise ValueError("in_s outside source")
        delay=number(b.get("voice_delay_s",.2),"voice_delay_s",0,duration)
        if b["voice"] and float(b["voice"]["probe"]["format"]["duration"])+delay>duration-.05:
            raise ValueError(f"narration would be truncated in {bid}; lengthen beat")
        last=0
        for c in b.get("captions",[]):
            a=number(c.get("start_s"),"caption start_s",0,duration)
            z=number(c.get("end_s"),"caption end_s",0,duration)
            if z<=a or a<last or not isinstance(c.get("text"),str) or not c["text"].strip():
                raise ValueError("captions must be ordered, nonoverlapping and nonempty")
            last=z
        gain=number(b.get("source_gain_db",cfg["source_gain_db"]),"source_gain_db",-80,0)
        b.update(start_s=cursor,duration_s=duration,in_s=start,voice_delay_s=delay,
                 source_span_s=min(duration,source-start),source_gain_db=gain)
        beats.append(b); cursor+=duration
    if cursor>180: raise ValueError("split edits longer than 180 seconds")
    return {"schema_version":1,"title":edit["title"],"series":edit.get("series","MOTION STORIES"),
        "end_label":edit.get("end_label","TO BE CONTINUED"),"settings":cfg,"duration_s":cursor,"beats":beats,
        "music":media(manifest,"music"),"voice_provider":manifest.get("voice_provider","supplied audio"),
        "caption_timing":manifest.get("caption_timing","authored")}


def font(size,bold=False):
    for p in ["C:/Windows/Fonts/seguisb.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
              "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]:
        try: return ImageFont.truetype(p,size)
        except OSError: pass
    raise RuntimeError("Install Segoe UI or DejaVu Sans")


def wrap(text,face,width):
    lines=[]
    for para in text.splitlines():
        line=""
        for word in para.split():
            if face.getlength(word)>width: raise ValueError("word exceeds safe width")
            trial=(line+" "+word).strip()
            if face.getlength(trial)>width: lines.append(line); line=word
            else: line=trial
        if line: lines.append(line)
    return lines


def graphics(plan,i,out):
    cfg=plan["settings"]; b=plan["beats"][i]
    im=Image.new("RGBA",(1080,1920)); d=ImageDraw.Draw(im); amber="#f5bc72"
    if cfg["layout"] in {"full-bleed","stacked-reveal"}:
        for y in range(420):
            d.line((0,y,1080,y),fill=(8,10,14,int(170*max(0,1-y/420))))
        d.rounded_rectangle((62,145,875,207),radius=9,fill=(8,10,14,160))
        small=f'{plan["title"].upper()}  /  {i+1:02}'
        if font(28,True).getlength(small)>780: raise ValueError("compact title exceeds safe width")
        d.text((82,160),small,font=font(28,True),fill=amber)
        d.rounded_rectangle((65,1420,925,1554),radius=12,fill=(8,10,14,195))
        if cfg["layout"]=="stacked-reveal":
            d.rectangle((0,738,1080,746),fill="#0b0e13")
            box=(3,3,1076,735) if b.get("active_panel","bottom")=="top" else (3,749,1076,1916)
            d.rectangle(box,outline=(245,188,114,220),width=4)
        if i==0:
            face=font(50,True); lines=wrap(b.get("heading",""),face,790)
            if len(lines)>2: raise ValueError("hook exceeds two lines")
            d.multiline_text((78,239),"\n".join(lines),font=face,fill="#f4f0e8",stroke_width=2,stroke_fill="#15121a")
        im.save(out)
        return
    if cfg["layout"]=="cinematic":
        for y in range(1920):
            alpha=int(185*max(0,1-y/650)) if y<650 else int(225*max(0,(y-1220)/700))
            if alpha: d.line((0,y,1080,y),fill=(8,10,14,alpha))
    else:
        d.rectangle((56,358,964,1474),outline=(245,188,114,180),width=2)
        d.rectangle((60,363,66,445),fill=amber)
        d.text((72,1495),f'{i+1:02d} / {len(plan["beats"]):02d}',font=font(24,True),fill=amber)
    d.text((72,168),plan["series"].upper(),font=font(26,True),fill=amber)
    face=font(60,True); lines=wrap(b.get("heading",plan["title"]),face,805)
    if len(lines)>2: raise ValueError("heading exceeds two lines")
    d.multiline_text((70,219),"\n".join(lines),font=face,fill="#f4f0e8",spacing=0)
    d.rounded_rectangle((60,1550,924,1688),radius=15,fill=(8,10,14,225))
    label=plan["end_label"] if i==len(plan["beats"])-1 else plan["title"].upper()
    if font(25,True).getlength(label)>800: raise ValueError("footer exceeds safe width")
    d.text((72,1730),label,font=font(25,True),fill=amber)
    step=800/len(plan["beats"])
    for n in range(len(plan["beats"])):
        d.rectangle((72+n*step,1800,72+(n+1)*step-8,1804),fill=amber if n<=i else (240,230,215,55))
    im.save(out)


def timestamp(t,srt=False):
    n=round(t*(1000 if srt else 100)); unit=1000 if srt else 100
    return f"{n//(3600*unit):02}:{n//(60*unit)%60:02}:{n//unit%60:02}"+(f",{n%unit:03}" if srt else f".{n%unit:02}")


def captions(plan,out):
    face=font(44,True); family=face.getname()[0]
    ass=["[Script Info]","ScriptType: v4.00+","PlayResX: 1080","PlayResY: 1920","WrapStyle: 2",
         "[V4+ Styles]","Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
         f"Style: Default,{family},44,&H00F8F5EF,&H00F8F5EF,&H00120D09,&H00120D09,-1,0,0,0,100,100,0,0,1,1,0,5,90,180,0,1",
         "[Events]","Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    srt=[]
    for b in plan["beats"]:
        for c in b.get("captions",[]):
            a=b["start_s"]+c["start_s"]; z=b["start_s"]+c["end_s"]
            clean=c["text"].replace("\\","/").replace("{","(").replace("}",")")
            lines=wrap(clean,face,780)
            if len(lines)>2: raise ValueError("caption exceeds two mobile-safe lines")
            text="\\N".join(lines)
            caption_y=1487 if plan["settings"]["layout"] in {"full-bleed","stacked-reveal"} else 1619
            ass.append(f"Dialogue: 0,{timestamp(a)},{timestamp(z)},Default,,0,0,0,,{{\\pos(495,{caption_y})}}{text}")
            srt.append(f"{len(srt)+1}\n{timestamp(a,True)} --> {timestamp(z,True)}\n"+"\n".join(lines)+"\n")
    (out/"captions.ass").write_text("\n".join(ass),encoding="utf-8-sig")
    (out/"captions.srt").write_text("\n".join(srt),encoding="utf-8")


def effects(plan,path):
    from .music import write_wav
    rate=48000; mix=array("f",[0])*round(plan["duration_s"]*rate); rng=random.Random(37)
    for i,b in enumerate(plan["beats"]):
        start=max(0,b["start_s"]-.10)
        for n in range(int(.48*rate)):
            t=n/rate; env=math.sin(math.pi*t/.48)**2
            value=.035*rng.uniform(-1,1)*env+.14*math.sin(2*math.pi*62*t)*math.exp(-12*t)
            value+=.025*math.sin(2*math.pi*(880 if i%2 else 1320)*t)*math.exp(-18*t)
            at=round(start*rate)+n
            if at<len(mix): mix[at]+=value
    write_wav(path,mix,rate)


def render(plan,output,*,ffmpeg="ffmpeg",ffprobe="ffprobe"):
    out=Path(output).resolve()
    if (out/"master.mp4").exists(): raise FileExistsError("use a new output directory; master already exists")
    out.mkdir(parents=True,exist_ok=True)
    captions(plan,out); cfg=plan["settings"]; dur=plan["duration_s"]; fps=cfg["fps"]
    for i in range(len(plan["beats"])): graphics(plan,i,out/f"overlay-{i:03}.png")
    (out/"edit-resolved.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    (out/"narration.txt").write_text("\n\n".join(b.get("narration","") for b in plan["beats"]),encoding="utf-8")
    for i,b in enumerate(plan["beats"]):
        d=b["duration_s"]; span=b["source_span_s"]
        prefix=f"trim=duration={span},setpts=PTS-STARTPTS,fps={fps},tpad=stop_mode=clone:stop_duration={d},trim=duration={d},setsar=1"
        extra=[]
        if cfg["layout"] in {"cinematic","full-bleed"}:
            vf=f"[0:v]{prefix},scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920:x=(iw-ow)*{b['focal_x']}:y=(ih-oh)*{b['focal_y']}[v]"
        elif cfg["layout"]=="stacked-reveal":
            context=out/f"context-{i:03}.png"
            run([ffmpeg,"-v","error","-y","-ss",b["context_in_s"],"-i",b["context_video"]["path"],"-frames:v","1",context])
            extra=["-loop","1","-framerate",fps,"-i",context]
            top=b.get("active_panel","bottom")=="top"
            ah,ch=(740,1172) if top else (1172,740)
            vf=(f"[0:v]{prefix},scale=1080:{ah}:force_original_aspect_ratio=increase,crop=1080:{ah}:x=(iw-ow)*{b['focal_x']}:y=(ih-oh)*{b['focal_y']}[active];"
                f"[2:v]scale=1080:{ch}:force_original_aspect_ratio=increase,crop=1080:{ch}:x=(iw-ow)*{b['context_focal_x']}:y=(ih-oh)*{b['context_focal_y']},eq=brightness=-0.07:saturation=0.8,setsar=1[hold];")
            vf+=("[active]pad=1080:1920:0:0:color=0x0b0e13[base];[base][hold]overlay=0:748[v]" if top else
                 "[hold]pad=1080:1920:0:0:color=0x0b0e13[base];[base][active]overlay=0:748[v]")
        else:
            vf=(f"[0:v]{prefix},split=2[fg][bg];"
                "[bg]scale=900:1110:force_original_aspect_ratio=increase,crop=900:1110,boxblur=25:2,eq=brightness=-0.14:saturation=0.6[blur];"
                "[fg]scale=900:1110:force_original_aspect_ratio=decrease[fit];"
                "[blur][fit]overlay=(W-w)/2:(H-h)/2,pad=1080:1920:60:362:color=0x0b0e13[v]")
        vf+=f";[v][1:v]overlay=0:0,fps={fps},fade=t=in:d={cfg['transition_s']},fade=t=out:st={d-cfg['transition_s']}:d={cfg['transition_s']},format=yuv420p[final]"
        run([ffmpeg,"-v","error","-y","-filter_complex_threads","2","-ss",b["in_s"],"-i",b["video"]["path"],
             "-loop","1","-framerate",fps,"-i",out/f"overlay-{i:03}.png",*extra,"-filter_complex",vf,"-map","[final]","-an","-t",d,
             "-c:v","libx264","-preset","fast","-crf",cfg["crf"],"-threads","4",out/f"shot-{i:03}.mp4"])
        has=any(s["codec_type"]=="audio" for s in b["video"]["probe"]["streams"])
        inp=["-ss",b["in_s"],"-i",b["video"]["path"]] if has else ["-f","lavfi","-i","anullsrc=r=48000:cl=mono"]
        run([ffmpeg,"-v","error","-y",*inp,"-vn","-af",
             f"atrim=duration={span},asetpts=PTS-STARTPTS,volume={b['source_gain_db']}dB,apad,atrim=duration={d},afade=t=in:d=0.08,afade=t=out:st={max(0,d-.15)}:d=0.15",
             "-t",d,"-ar","48000","-ac","1",out/f"native-{i:03}.wav"])
        inp=["-i",b["voice"]["path"]] if b["voice"] else ["-f","lavfi","-i","anullsrc=r=48000:cl=mono"]
        run([ffmpeg,"-v","error","-y",*inp,"-af",
             f"highpass=f=85,lowpass=f=10000,adelay={round(b['voice_delay_s']*1000)}:all=1,apad,atrim=duration={d}",
             "-t",d,"-ar","48000","-ac","1",out/f"voice-{i:03}.wav"])
        print(f"Rendered {i+1}/{len(plan['beats'])}: {b['id']}",file=sys.stderr,flush=True)
    for kind,suffix,dest in [("shot","mp4","picture.mp4"),("voice","wav","voice.wav"),("native","wav","native.wav")]:
        listing=out/f"{kind}-concat.txt"
        listing.write_text("\n".join(f"file '{kind}-{i:03}.{suffix}'" for i in range(len(plan["beats"]))),encoding="utf-8")
        run([ffmpeg,"-v","error","-y","-f","concat","-safe","1","-i",listing,"-c","copy",out/dest])
    effects(plan,out/"effects.wav")
    inp=["-i",plan["music"]["path"]] if plan["music"] else ["-f","lavfi","-i","anullsrc=r=48000:cl=mono"]
    run([ffmpeg,"-v","error","-y",*inp,"-af",
         f"apad,atrim=duration={dur},volume={cfg['music_gain_db']}dB,afade=t=in:d=0.5,afade=t=out:st={max(0,dur-1.2)}:d=1.2",
         "-t",dur,"-ar","48000","-ac","1",out/"music.wav"])
    mix=("[0:a]asplit=3[v][key1][key2];"
         "[1:a][key1]sidechaincompress=threshold=0.02:ratio=6:attack=15:release=280[bed];"
         "[2:a][key2]sidechaincompress=threshold=0.025:ratio=4:attack=10:release=180[native];"
         "[v][bed][native][3:a]amix=inputs=4:normalize=0:duration=longest[mix]")
    run([ffmpeg,"-v","error","-y","-i",out/"voice.wav","-i",out/"music.wav","-i",out/"native.wav","-i",out/"effects.wav",
         "-filter_complex",mix,"-map","[mix]","-t",dur,"-c:a","pcm_f32le",out/"mix-premaster.wav"])
    def loudness(path):
        p=run([ffmpeg,"-hide_banner","-i",path,"-af","loudnorm=I=-16:TP=-1.5:LRA=9:print_format=json","-f","null","-"])
        log=p.stderr.decode("utf-8",errors="replace")
        return json.loads(log[log.rfind("{"):log.rfind("}")+1])
    m=loudness(out/"mix-premaster.wav")
    norm="loudnorm=I=-16:TP=-1.5:LRA=9:linear=true:"+":".join(f"{k}={m[v]}" for k,v in [
         ("measured_I","input_i"),("measured_TP","input_tp"),("measured_LRA","input_lra"),("measured_thresh","input_thresh"),("offset","target_offset")])
    run([ffmpeg,"-v","error","-y","-i",out/"mix-premaster.wav","-af",norm,"-ar","48000","-ac","2",out/"mix.wav"])
    run([ffmpeg,"-v","error","-y","-i","picture.mp4","-i","mix.wav","-vf","subtitles=captions.ass","-map","0:v","-map","1:a",
         "-c:v","libx264","-preset","fast","-crf",cfg["crf"],"-threads","4","-c:a","aac","-b:a","192k","-ar","48000",
         "-r",fps,"-fps_mode","cfr","-t",dur,"-movflags","+faststart","master.mp4"],cwd=out)
    # Check the encoded master, then correct residual loudness without re-encoding picture.
    measured=loudness(out/"master.mp4")
    delta=-16-float(measured["input_i"])
    if math.isfinite(delta) and abs(delta)>.5:
        peak=float(measured["input_tp"])+delta
        af=f"volume={delta}dB"
        if peak>-1.5: af+=",alimiter=limit=0.841395:level=false"
        run([ffmpeg,"-v","error","-y","-i",out/"mix.wav","-af",af,"-ar","48000","-ac","2",out/"mix-corrected.wav"])
        (out/"mix-corrected.wav").replace(out/"mix.wav")
        run([ffmpeg,"-v","error","-y","-i",out/"master.mp4","-i",out/"mix.wav","-map","0:v","-map","1:a",
             "-c:v","copy","-c:a","aac","-b:a","192k","-t",dur,"-movflags","+faststart",out/"master-corrected.mp4"])
        (out/"master-corrected.mp4").replace(out/"master.mp4")
    p=probe(out/"master.mp4",ffprobe); v=next(s for s in p["streams"] if s["codec_type"]=="video")
    qc={"width":v["width"],"height":v["height"],"fps":v["avg_frame_rate"],"duration_s":float(p["format"]["duration"]),
        "expected_duration_s":dur,"voice_provider":plan["voice_provider"],"caption_timing":plan["caption_timing"],
        "master_sha256":sha256(out/"master.mp4"),"narration_fits":True,"review_status":"awaiting_editorial_review",
        "loudness":loudness(out/"master.mp4")}
    qc["audio_within_target"]=abs(float(qc["loudness"]["input_i"])+16)<1 and float(qc["loudness"]["input_tp"])<=-1
    from fractions import Fraction
    a=next(s for s in p["streams"] if s["codec_type"]=="audio")
    qc["format_pass"]=((v["width"],v["height"])==(1080,1920) and abs(qc["duration_s"]-dur)<.1
        and Fraction(v["avg_frame_rate"])==fps and v["pix_fmt"]=="yuv420p"
        and v["codec_name"]=="h264" and a["codec_name"]=="aac" and int(a["sample_rate"])==48000)
    (out/"qc.json").write_text(json.dumps(qc,indent=2),encoding="utf-8")
    if not qc["format_pass"] or not qc["audio_within_target"]: raise RuntimeError("master failed QC; inspect qc.json")
    return out/"master.mp4"


class PostproductionEngine:
    version="1"
    def __init__(self,asset_manifest,*,manifest_sha256=None,ffmpeg="ffmpeg",ffprobe="ffprobe"):
        self.asset_manifest=Path(asset_manifest).resolve(); self.manifest_sha256=manifest_sha256
        self.ffmpeg=ffmpeg; self.ffprobe=ffprobe
    def execute(self,request,*,staging_dir):
        from .schemas import AdapterResult
        if self.manifest_sha256 is None or sha256(self.asset_manifest)!=self.manifest_sha256:
            raise ValueError("production manifest requires matching manifest_sha256 pin")
        manifest=json.loads(self.asset_manifest.read_text(encoding="utf-8-sig"))
        edit=request["script"].get("postproduction")
        if not isinstance(edit,dict): raise ValueError("script.postproduction must contain the edit")
        plan=compile_edit(edit,manifest,self.asset_manifest.parent,ffprobe=self.ffprobe,pins_required=True)
        render(plan,staging_dir,ffmpeg=self.ffmpeg,ffprobe=self.ffprobe)
        types={"master.mp4":("vertical_master","video/mp4"),"captions.srt":("vertical_captions","application/x-subrip"),
               "edit-resolved.json":("vertical_edit","application/json"),"qc.json":("vertical_qc","application/json"),
               "narration.txt":("vertical_narration","text/plain")}
        types.update({n:("vertical_stem","audio/wav") for n in ["voice.wav","native.wav","music.wav","effects.wav","mix.wav"]})
        return AdapterResult(status="succeeded",artifacts=[{"path":str(Path(staging_dir)/n),"kind":k,"media_type":m} for n,(k,m) in types.items()],
            provenance={"provider":"builtin_ffmpeg_vertical","version":self.version,"template":plan["settings"]["name"],
                        "manifest_sha256":self.manifest_sha256,"voice_provider":plan["voice_provider"]})


def create(**kwargs):
    return PostproductionEngine(**kwargs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True,type=Path); p.add_argument("--output",required=True,type=Path)
    p.add_argument("--template",choices=["motion-comic","cinematic","full-bleed","stacked-reveal"]); p.add_argument("--dry-run",action="store_true")
    args=p.parse_args(); m=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    plan=compile_edit(m["edit"],m,args.manifest.parent,template_name=args.template)
    print(json.dumps(plan,indent=2) if args.dry_run else render(plan,args.output))


if __name__=="__main__":
    main()
