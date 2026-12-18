"""Regression coverage for edit timing, immutable inputs and inactive audio."""
import copy
import json
from pathlib import Path
import shutil
import wave
from array import array
from fractions import Fraction
import pytest
from comic_agent import postproduction as pp


@pytest.fixture
def authored(tmp_path,monkeypatch):
    for name in ['video.mp4','voice.wav','music.wav']:
        (tmp_path/name).write_bytes(name.encode())
    def probe(path,ffprobe='ffprobe'):
        video=Path(path).suffix=='.mp4'
        return {'format':{'duration':'8' if video else '2'},'streams':[{'codec_type':'video' if video else 'audio'}]}
    monkeypatch.setattr(pp,'probe',probe)
    edit={'schema_version':1,'title':'Test','beats':[{'id':'a','duration_s':3,'narration':'Hello','captions':[{'text':'Hello','start_s':.2,'end_s':2.2}]}]}
    manifest={'assets':{'a':{'video':'video.mp4','voice':'voice.wav'}},'music':'music.wav'}
    return edit,manifest,tmp_path


def test_voice_cannot_be_silently_truncated(authored):
    edit,m,root=authored;edit['beats'][0]['duration_s']=2
    with pytest.raises(ValueError,match='narration would be truncated'):pp.compile_edit(edit,m,root)


def test_all_runtime_media_must_match_pins(authored):
    edit,m,root=authored
    with pytest.raises(ValueError,match='sha256 required'):pp.compile_edit(edit,m,root,pins_required=True)
    for key in ['video','voice']:m['assets']['a'][key+'_sha256']=pp.sha256(root/m['assets']['a'][key])
    m['music_sha256']=pp.sha256(root/'music.wav')
    pp.compile_edit(edit,m,root,pins_required=True)
    (root/'voice.wav').write_bytes(b'new voice')
    with pytest.raises(ValueError,match='changed media hash'):pp.compile_edit(edit,m,root,pins_required=True)


def test_invalid_captions_crops_and_context(authored):
    edit,m,root=authored
    edit['beats'][0]['captions'].append({'text':'Overlap','start_s':1,'end_s':2.5})
    with pytest.raises(ValueError,match='captions'):pp.compile_edit(edit,m,root)
    edit['beats'][0]['captions']=[];edit['beats'][0]['focal_x']=1.2
    with pytest.raises(ValueError,match='focal_x'):pp.compile_edit(edit,m,root)
    edit['beats'][0]['focal_x']=.5
    with pytest.raises(ValueError,match='context_video'):pp.compile_edit(edit,m,root,template_name='stacked-reveal')


def test_frame_rounding_is_idempotent(authored):
    edit,m,root=authored;edit['beats'][0]['duration_s']=4.766666666666667
    first=pp.compile_edit(edit,m,root)
    edit['beats'][0]['duration_s']=first['beats'][0]['duration_s']
    assert pp.compile_edit(edit,m,root)['duration_s']==first['duration_s']==143/30


def test_ass_tags_are_literal_and_long_captions_fail(authored,tmp_path):
    edit,m,root=authored;edit['beats'][0]['captions'][0]['text']=r'{\pos(0,0)} example'
    plan=pp.compile_edit(edit,m,root);pp.captions(plan,tmp_path)
    ass=(tmp_path/'captions.ass').read_text(encoding='utf-8-sig')
    assert r'{\pos(0,0)}' not in ass
    plan['beats'][0]['captions'][0]['text']='too many words '*40
    with pytest.raises(ValueError,match='caption exceeds'):pp.captions(plan,tmp_path)


@pytest.mark.parametrize('layout',['full-bleed','stacked-reveal'])
def test_real_export_cfr_and_context_never_contributes_audio(tmp_path,layout):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):pytest.skip('FFmpeg required')
    source=tmp_path/'tone.mp4';silent=tmp_path/'silent.mp4'
    pp.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','color=c=red:s=320x240:r=24:d=3','-f','lavfi','-i','sine=frequency=440:duration=3',
            '-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-shortest',source])
    pp.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','color=c=blue:s=320x240:r=24:d=3','-c:v','libx264','-pix_fmt','yuv420p',silent])
    edit={'schema_version':1,'template':layout,'title':'Test','beats':[{'id':'a','duration_s':2,'active_panel':'top'}, {'id':'b','duration_s':2,'active_panel':'bottom'}]}
    # Both held contexts have audio. Beat b's active clip has none.
    m={'assets':{'a':{'video':str(source),'context_video':str(source)},'b':{'video':str(silent),'context_video':str(source)}}}
    plan=pp.compile_edit(edit,m,tmp_path);out=tmp_path/'render';pp.render(plan,out)
    qc=json.loads((out/'qc.json').read_text());assert qc['format_pass'] and qc['audio_within_target']
    assert Fraction(qc['fps'])==30
    with wave.open(str(out/'native.wav')) as f:
        rate=f.getframerate();samples=array('h',f.readframes(f.getnframes()))
    assert max(abs(x) for x in samples[int(.5*rate):rate])>100
    assert max(abs(x) for x in samples[int(2.2*rate):])==0
    with pytest.raises(FileExistsError):pp.render(plan,out)


def test_plugin_checks_manifest_pin_before_render(tmp_path):
    manifest=tmp_path/'manifest.json';manifest.write_text('{}')
    engine=pp.PostproductionEngine(manifest,manifest_sha256='bad')
    with pytest.raises(ValueError,match='manifest_sha256'):
        engine.execute({'script':{}},staging_dir=tmp_path/'stage')
    assert not (tmp_path/'stage').exists()

def test_plugin_runs_through_production_review_boundary(tmp_path,monkeypatch):
    from comic_agent import Engine
    from comic_agent.harnesses import configure_engine
    from comic_agent.schemas import OperationEnvelope,Target
    from .test_production import modular_script,operation,write
    source=modular_script(tmp_path)
    script=json.loads(source.read_text());script['postproduction']={'schema_version':1,'title':'Test','beats':[{'id':'a','duration_s':3}]}
    write(source,script)
    video=tmp_path/'source.mp4';video.write_bytes(b'media')
    manifest=write(tmp_path/'assets.json',{'assets':{'a':{'video':str(video),'video_sha256':pp.sha256(video)}}})
    monkeypatch.setattr(pp,'probe',lambda *args:{'format':{'duration':'3'},'streams':[{'codec_type':'video'}]})
    def fake_render(plan,out,**kwargs):
        out.mkdir(exist_ok=True,parents=True)
        for name in ['master.mp4','captions.srt','edit-resolved.json','qc.json','narration.txt','voice.wav','native.wav','music.wav','effects.wav','mix.wav']:
            (out/name).write_bytes(name.encode())
        return out/'master.mp4'
    monkeypatch.setattr(pp,'render',fake_render)
    runtime=write(tmp_path/'runtime.json',{'production_plugins':{'postproduction':{'factory':'comic_agent.postproduction:create','settings':{'asset_manifest':str(manifest),'manifest_sha256':pp.sha256(manifest)}}}})
    with Engine.open(tmp_path/'project') as engine:
        result=engine.apply(OperationEnvelope(op='import_legacy_project',target=Target(project_id=engine.project_id),params={'script_path':str(source)}))
        assert result.status=='succeeded'
        configure_engine(engine,runtime)
        op=operation(engine,'postproduction');result=engine.apply(op)
        assert result.status=='needs_human',result
        assert result.outputs[0]['status']=='awaiting_review'
        assert len(result.outputs[0]['artifacts'])==10
        assert engine.apply(op)==result
