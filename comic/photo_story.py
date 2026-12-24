"""Photo Story 1.4.1 - page editing and local A1111 rendering."""
import hashlib
import logging
import json
import re
import secrets
import time
import tempfile
from pathlib import Path

from . import story_regions as regions
from . import assembler, comic_engine, generation_engine, story_progress
from .prompt_builder import get_shot_token

PROFILES = {
    "Entwurf": (768, 768, 15, 6, False, False),
    "Standard": (1024, 1024, 20, 6, False, False),
    "Qualität": (1024, 1280, 30, 6, True, False),
}
SLOTS = 4
FIELDS = ("scene", "shot", "dialogue", "caption", "seed", "seed_lock", "locked", "dialogue_anchor", "bubble_max", "dialogue_font_size", "show_bubble")
DEFAULTS = ("", "medium", "", "", -1, False, False, "auto", 45, 32, True)


def options():
    from modules import shared, sd_samplers
    model = getattr(shared.opts, "sd_model_checkpoint", "") or ""
    samplers = [s.name for s in sd_samplers.samplers]
    try:
        from modules import sd_schedulers
        schedulers = [s.label for s in sd_schedulers.schedulers]
    except (ImportError, AttributeError):
        schedulers = ["Automatic"]
    try:
        import networks
        loras = sorted(networks.available_networks, key=str.casefold)
    except (ImportError, AttributeError):
        loras = []
    return model, samplers or ["Euler a"], schedulers or ["Automatic"], loras


def prompt(gen, panel):
    parts = []
    for item in gen.get("loras", []):
        name = item["name"]
        if not name or not item["enabled"]:
            continue
        weight = float(item["weight"])
        if not -1 <= weight <= 2 or any(c in name for c in "<>:"):
            raise ValueError("Ungültige LoRA oder Gewichtung")
        parts.extend([f"<lora:{name}:{weight:g}>", item["trigger"]])
    parts.extend([gen.get("base_positive"), panel.get("scene"),
                  panel.get("positive_extra"), get_shot_token(panel.get("shot", "medium"))])
    common = ", ".join(str(part).strip() for part in parts if part and str(part).strip())
    return regions.compose(common, gen, panel)


def unpack(raw):
    data = json.loads(raw) if raw and raw.strip() else {"pages": [], "character": {}}
    if not isinstance(data, dict) or not isinstance(data.get("pages"), list):
        raise ValueError("Ungültiges Drehbuch")
    if "characters" not in data:
        data.setdefault("character", {})
    return data


def sync(data, index, values, layouts):
    title, layout, style, width, height, steps, cfg, ad, hr, sampler, scheduler, *rest = values
    if not title.strip():
        raise ValueError("Bitte einen Titel eingeben")
    data["title"] = title.strip()
    gen = data.setdefault("generation", {})
    loras = []
    for i in range(SLOTS):
        active, name, weight, trigger = rest[4*i:4*i+4]
        loras.append(dict(enabled=active, name=name or "", weight=round(float(weight), 2),
                          trigger=trigger or ""))
    gen.update(width=int(width), height=int(height), steps=int(steps), cfg=float(cfg),
               sampler=sampler, scheduler=scheduler, adetailer=ad, latent_hires=hr,
               base_positive=style, loras=loras)
    if index == len(data["pages"]):
        data["pages"].append({"panels": []})
    page = data["pages"][index]
    panels = page["panels"]
    count = layouts[layout]
    if len(panels) > count:
        raise ValueError("Layout hat zu wenige Plätze. Zum Schutz der Panels bitte größeres Layout wählen.")
    page["layout"] = layout
    rest = rest[SLOTS*4:]
    for i in range(count):
        if i == len(panels):
            panels.append({"id": f"p{index+1:02d}{i+1:02d}"})
        p = panels[i]
        p.setdefault("id", f"p{index+1:02d}{i+1:02d}")
        p.update(zip(FIELDS, rest[i*len(FIELDS):(i+1)*len(FIELDS)]))
        p["compact_speech"] = True
        if p.get("dialogue_anchor") == "auto":
            p.pop("dialogue_anchor", None)
        p["seed"] = int(p["seed"] if p["seed"] is not None else -1)
        if not -1 <= p["seed"] <= 4294967295:
            raise ValueError("Seed muss zwischen -1 und 4294967295 liegen")
    return data


LAST_RUN = Path("comics") / ".photo-story" / "last-run.json"


def remember(data, index, checkpoint):
    """Keep the previous snapshot intact if writing the new one fails."""
    LAST_RUN.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {"story": data, "page": index, "checkpoint": checkpoint}
    with tempfile.NamedTemporaryFile(dir=LAST_RUN.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        temp.replace(LAST_RUN)
    finally:
        temp.unlink(missing_ok=True)


def recall():
    if not LAST_RUN.is_file():
        raise ValueError("Noch kein Lauf ab Version 1.3 gespeichert.")
    saved = json.loads(LAST_RUN.read_text(encoding="utf-8"))
    data, pos = saved["story"], saved["page"]
    if not 0 <= pos < len(data["pages"]):
        raise ValueError("Gespeicherte Seitennummer ungültig.")
    message = "Letzten Lauf geladen."
    model = saved.get("checkpoint")
    if model and model != options()[0]:
        message += f" Damaliger Checkpoint: {model}. Bei Bedarf oben in A1111 auswählen."
    return data, pos, message


def folder(data):
    return Path("comics") / comic_engine.make_title_tag(data["title"]) / "pages"


def preview(data, panel):
    tag = comic_engine.make_title_tag(data["title"])
    # Do not expose arbitrary files from imported reuse paths in the editor.
    path = assembler.find_script_panel_image({"id": panel["id"]}, [str(folder(data))], tag)
    if not path or not panel.get("show_bubble", True):
        return path
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert("RGBA")
    assembler.render_panel_lettering(image, panel)
    return image


def render(data, panel, seed):
    from modules import processing, shared
    gen = data["generation"]
    tag = comic_engine.make_title_tag(data["title"])
    path = str(folder(data))
    Path(path).mkdir(parents=True, exist_ok=True)
    kwargs = {}
    if gen.get("scheduler") not in (None, "", "Automatic"):
        kwargs["scheduler"] = gen["scheduler"]
    if gen.get("latent_hires"):
        kwargs.update(enable_hr=True, hr_scale=1.5, hr_upscaler="Latent", denoising_strength=0.5)
    processing_args = dict(
        sd_model=shared.sd_model, prompt=prompt(gen, panel), negative_prompt="",
        width=gen["width"], height=gen["height"], steps=gen["steps"],
        sampler_name=gen["sampler"], cfg_scale=gen["cfg"], seed=seed,
        batch_size=1, n_iter=1, do_not_save_samples=True, do_not_save_grid=True,
        outpath_samples=path, outpath_grids=path, **kwargs)
    p = processing.StableDiffusionProcessingTxt2Img(**processing_args)
    try:
        regions.configure(p, panel, gen["adetailer"])
        def log_sampling(stage):
            actual = (p.steps, p.sampler_name, getattr(p, "scheduler", None) or "Automatic", p.cfg_scale)
            expected = (gen["steps"], gen["sampler"], gen.get("scheduler") or "Automatic", gen["cfg"])
            if actual != expected:
                logging.getLogger(__name__).warning(
                    "Photo Story %s %s: (Steps, Sampler, Scheduler, CFG) erwartet %s, erhalten %s",
                    panel["id"], stage, expected, actual)
            return actual

        settings = log_sampling("vor Generierung")
        print(f"[Photo Story] {panel['id']} Steps={settings[0]} Sampler={settings[1]} "
              f"Scheduler={settings[2]} CFG={settings[3]}")
        result = processing.process_images(p)
        log_sampling("nach Generierung")
        if shared.state.interrupted or not result.images:
            raise RuntimeError("Abgebrochen oder kein Bild erhalten")
        if regions.pair(panel) and not getattr(p, "extra_generation_params", {}).get("RP Active"):
            raise RuntimeError("Regional Prompter hat die Aktivierung nicht bestätigt. A1111-Log prüfen.")
        image = result.images[getattr(result, "index_of_first_image", 0)]
        files = generation_engine._save_images([image], path,
            f"{time.time_ns()}_{tag}_{panel['id']}", info_text=result.info)
        if not files:
            raise OSError("Bild konnte nicht gespeichert werden")
    finally:
        p.close()


def generate(data, index, target, reroll, progress):
    from modules import shared
    from modules.call_queue import queue_lock
    candidates = [p for _, _, p, _ in comic_engine.iter_panels(data)] if target is None else [
        data["pages"][index]["panels"][target]]
    jobs = [p for p in candidates if not p.get("locked") and not p.get("reuse")]
    if not jobs:
        return "Keine freien Panels. Gesperrte und wiederverwendete Bilder bleiben erhalten."
    for p in jobs:
        if not re.fullmatch(r"[\w-]+", p.get("id", "")) or not p.get("scene", "").strip():
            raise ValueError(f"Panel {p.get('id')}: Scene oder gültige ID fehlt")
        try:
            prompt(data["generation"], p)
        except ValueError as exc:
            raise ValueError(f"{p['id']} - {exc}") from exc
    checkpoint, _, _, available = options()
    for item in data["generation"]["loras"]:
        if item["enabled"] and item["name"] and item["name"] not in available:
            raise ValueError("LoRA nicht verfügbar: " + item["name"])
    with queue_lock:
        shared.state.begin()
        try:
            save_error = ""
            start = time.monotonic()
            for n, p in enumerate(jobs):
                if shared.state.interrupted:
                    return f"Gestoppt nach {n} von {len(jobs)} Bildern"
                elapsed = time.monotonic() - start
                eta = f" | ca. {elapsed / n * (len(jobs)-n):.0f} s übrig" if n else ""
                shared.state.job = f"Photo Story {n+1}/{len(jobs)}"
                progress((n, len(jobs)), desc=f"{p['id']} | {elapsed:.0f} s{eta}")
                seed = int(p.get("seed", -1))
                if seed == -1 or (reroll and not p.get("seed_lock")):
                    seed = secrets.randbelow(2**32)
                generation_engine.torch_gc()
                pi, qi = next((pi, qi) for pi, qi, item, _ in comic_engine.iter_panels(data) if item is p)
                story_progress.start(pi+1, qi+1, n+1, len(jobs))
                try:
                    render(data, p, seed)
                finally:
                    story_progress.clear()
                p["seed"] = seed
                try:
                    remember(data, index, checkpoint)
                    save_error = ""
                except (OSError, ValueError, TypeError) as exc:
                    save_error = f" | Wiederherstellung nicht gespeichert: {exc}"
            progress(1, desc="Fertig")
            return f"Fertig: {len(jobs)} in {time.monotonic()-start:.1f} s | {folder(data)}{save_error}"
        finally:
            shared.state.end()


def page_values(data, index):
    page = data["pages"][index]
    gen = data.get("generation", {})
    hr = gen.get("latent_hires", False)
    values = [data["title"], page["layout"], gen.get("base_positive", ""),
              gen.get("width", 1024), gen.get("height", 1024), gen.get("steps", 20),
              gen.get("cfg", 6), gen.get("adetailer", False),
              hr.get("enabled", True) if isinstance(hr, dict) else bool(hr),
              gen.get("sampler", "Euler a"), gen.get("scheduler", "Automatic")]
    loras = gen.get("loras", [])
    for i in range(SLOTS):
        item = loras[i] if i < len(loras) else {}
        values.extend([item.get("enabled", True), item.get("name") or None,
                       item.get("weight", 1), item.get("trigger", "")])
    for i in range(4):
        panel = page["panels"][i] if i < len(page["panels"]) else {}
        values.extend(panel.get(k, v) for k, v in zip(FIELDS, DEFAULTS))
    return values


def story_values(data, index):
    values = page_values(data, index)
    gen = data.get("generation", {})
    values.extend(gen.get(k, "") for k in regions.PROFILES)
    panels = data["pages"][index]["panels"]
    for i in range(4):
        panel = panels[i] if i < len(panels) else {}
        values.extend(panel.get(k, v) for k, v in zip(regions.KEYS, regions.DEFAULT))
    return values


def sync_story(data, index, values, layouts, new=False):
    split = 11 + 4*SLOTS
    end = split + 4*len(FIELDS)
    base = list(values[:end])
    if new:
        base[split:] = list(DEFAULTS)*4
    sync(data, index, base, layouts)
    data["generation"].update(zip(regions.PROFILES, values[end:]))
    start = end + len(regions.PROFILES)
    for i, panel in enumerate(data["pages"][index]["panels"]):
        offset = start + i*len(regions.KEYS)
        panel.update(zip(regions.KEYS, regions.DEFAULT if new else values[offset:]))
    return data


def preview_prompt(gen, panel):
    try:
        return prompt(gen, panel)
    except (KeyError, ValueError) as exc:
        return f"{panel.get('id', '?')} - {exc}"


def build(layouts, shots):
    import gradio as gr
    model, samplers, schedulers, names = options()
    with gr.Row():
        title = gr.Textbox(label="Story-Titel | bestimmt den Ausgabeordner", value="Story_" + time.strftime("%y%m%d_%H%M%S"))
        restore = gr.Button("↙ Letzter Lauf", size="sm", scale=0, min_width=145)
        layout = gr.Dropdown(list(layouts), value="grid_2x2", label="Layout", interactive=True)
        page_info = gr.Textbox(label="Seite", elem_id="ps_page", value="1 / 1", interactive=False)
    index = gr.State(0)
    revision = gr.State("")
    with gr.Row():
        checkpoint = gr.Textbox(label="Checkpoint aus A1111", value=model, interactive=False)
        refresh = gr.Button("Modell und LoRAs aktualisieren")
    style = gr.Textbox(label="Globaler positiver Prompt", lines=2, placeholder="photorealistic, natural light")
    profiles = regions.profile_ui(gr)
    region_fields = []
    with gr.Accordion("Generierung", open=True):
        with gr.Row():
            presets = {k: gr.Button(k) for k in PROFILES}
        with gr.Row():
            width = gr.Slider(256, 2048, value=1024, step=8, label="Breite")
            height = gr.Slider(256, 2048, value=1024, step=8, label="Höhe")
            steps = gr.Slider(1, 100, value=20, step=1, label="Steps")
            cfg = gr.Slider(1, 20, value=6, step=0.5, label="CFG")
        with gr.Row():
            sampler = gr.Dropdown(samplers, value="Euler a" if "Euler a" in samplers else samplers[0], label="Sampler", interactive=True)
            scheduler = gr.Dropdown(schedulers, value=schedulers[0], label="Scheduler", interactive=True)
            ad = gr.Checkbox(label="ADetailer (installiert erforderlich)", value=False)
            hr = gr.Checkbox(label="Hires.fix 1,5x", value=False)
        def preset(key):
            return lambda: PROFILES[key]
        for key, button in presets.items():
            button.click(preset(key), outputs=[width, height, steps, cfg, ad, hr], queue=False)
    fields = [title, layout, style, width, height, steps, cfg, ad, hr, sampler, scheduler]
    selectors = []
    with gr.Accordion("Globale LoRAs für alle Panels", open=False):
        for i in range(SLOTS):
            with gr.Row():
                active = gr.Checkbox(label="Aktiv", value=True, scale=1)
                name = gr.Dropdown(names, label=f"LoRA {i+1}", interactive=True, scale=3)
                weight = gr.Slider(-1, 2, step=0.05, value=1, label="Gewicht", scale=3)
                trigger = gr.Textbox(label="Triggerwort", scale=2)
            fields.extend([active, name, weight, trigger])
            selectors.append(name)

    def reload_options():
        import networks
        networks.list_available_networks()
        current, _, _, choices = options()
        return [current] + [gr.update(choices=choices) for _ in selectors]
    refresh.click(reload_options, outputs=[checkpoint, *selectors])

    with gr.Row():
        previous = gr.Button("Vorige Seite")
        following = gr.Button("Nächste Seite")
        append = gr.Button("Neue Seite")
        load = gr.Button("Aus Comic laden")
        save = gr.Button("Drehbuch übernehmen")
    gr.Markdown("Generieren, Blättern und Zusammenstellen übernehmen die Eingaben ins Comic-Drehbuch. "
                "Vor dem Wechsel zum Font Editor Änderungen übernehmen. Zum Speichern Comic > Save Script verwenden.")
    status = gr.Textbox(label="Status", interactive=False)
    gr.HTML("<span></span>", elem_id="ps_meter_0")
    gr.HTML("<style>#ps_refresh_ready{display:none!important}</style>")
    refresh_ready = gr.Button("Fertige Bilder laden", elem_id="ps_refresh_ready")
    groups, images, jobs, previews = [], [], [], []
    for i in range(4):
        with gr.Accordion(f"Panel {i+1}", open=True) as group:
            groups.append(group)
            with gr.Row():
                with gr.Column(scale=3):
                    scene = gr.Textbox(label="Scene | gemeinsame Szene", lines=3)
                    region_fields.append(regions.panel_ui(gr, region_fields[-1] if region_fields else None))
                    with gr.Row():
                        shot = gr.Dropdown(shots, value="medium", label="Shot type", interactive=True)
                        seed = gr.Number(label="Seed (-1 = Zufall)", value=-1, precision=0)
                    dialogue = gr.Textbox(label="Dialogue | Sprechblase")
                    caption = gr.Textbox(label="Caption | Erzählertext")
                    with gr.Row():
                        seed_lock = gr.Checkbox(label="Seed sperren", value=False)
                        lock = gr.Checkbox(label="Bild sperren", value=False)
                    with gr.Row():
                        anchor = gr.Dropdown(["auto", *assembler.text_styles.ANCHORS], value="auto",
                                             interactive=True, label="Sprechblase")
                        maximum = gr.Slider(25, 65, value=45, step=1, label="Blasenbreite bis (%)")
                        font_size = gr.Slider(16, 64, value=32, step=1, label="Schriftgröße")
                    with gr.Row():
                        show = gr.Checkbox(value=True, label="Text in Vorschau")
                        previews.append(gr.Button("Vorschau aktualisieren"))
                    with gr.Row():
                        jobs.append((gr.Button("Generate", variant="primary", elem_id=f"ps_render_gen{i}"), i, False))
                        jobs.append((gr.Button("Regenerate", elem_id=f"ps_render_new{i}"), i, True))
                    fields.extend([scene, shot, dialogue, caption, seed, seed_lock, lock, anchor, maximum, font_size, show])
                with gr.Column(scale=2):
                    gr.HTML("<span></span>", elem_id=f"ps_meter_{i+1}")
                    images.append(gr.Image(label=f"Bild {i+1}", type="pil", interactive=False, height=320))
    fields.extend(profiles)
    for controls in region_fields:
        fields.extend(controls)
    def visibility(key):
        return [gr.update(visible=i < layouts.get(key, 1)) for i in range(4)]
    layout.change(visibility, inputs=[layout], outputs=groups, queue=False)
    with gr.Row():
        all_btn = gr.Button("Generate Panels | Alle freien Bilder", elem_id="ps_render_all", variant="primary")
        stop = gr.Button("Stop")
        assemble = gr.Button("Assemble Pages | Mit Sprechblasen")
    pages = gr.Gallery(label="Fertige Seiten", columns=2)
    with gr.Accordion("Zusammengesetzte Bildprompts", open=False):
        prompts = gr.Textbox(lines=5, interactive=False, label="Aktuelle Seite")

    def wire(editor, assemble_fn, stop_fn):
        inputs = [editor, index, *fields, revision]
        outputs = [editor, index, page_info, *fields, *images, status, pages, prompts, checkpoint, revision]
        from modules import shared
        use_queue = not getattr(getattr(shared, "cmd_opts", None), "no_gradio_queue", False)
        progress_arg = gr.Progress() if use_queue else None

        def digest(text):
            return hashlib.sha256((text or "").encode()).hexdigest()

        def action(kind, target=None, reroll=False):
            def execute(raw, pos, values, progress):
                updates = [gr.update() for _ in outputs]
                try:
                    *values, last = values
                    message = "Drehbuch aktualisiert"
                    if kind == "restore":
                        data, pos, message = recall()
                    else:
                        data = unpack(raw)
                    if kind == "load":
                        if not data["pages"]:
                            raise ValueError("Im Comic-Editor ist kein Drehbuch geladen.")
                        pos = 0
                    elif kind != "restore":
                        if (last and last != digest(raw)) or (not last and data["pages"]):
                            raise ValueError("Zuerst 'Aus Comic laden' wählen.")
                        data = sync_story(data, pos, values, layouts)
                        data["photo_story"] = "1.4"
                    gallery = [] if kind == "restore" else gr.update()
                    if kind == "new":
                        pos = len(data["pages"])
                        sync_story(data, pos, values, layouts, new=True)
                    elif kind in ("next", "prev"):
                        pos = min(max(pos + (1 if kind == "next" else -1), 0), len(data["pages"])-1)
                    elif kind == "render":
                        try:
                            message = generate(data, pos, target, reroll, progress)
                        except Exception as exc:
                            message = f"Generierung: {exc}"
                    elif kind == "assemble":
                        message, gallery = assemble_fn(json.dumps(data), "", 2400)
                    elif kind == "load":
                        message = "Seite aus Comic geladen"
                    page = data["pages"][pos]
                    if layouts.get(page["layout"]) != len(page["panels"]):
                        raise ValueError("Seitenlayout passt nicht zur Panelzahl.")
                    pics = [preview(data, p) for p in page["panels"]]
                    texts = [preview_prompt(data.get("generation", {}), p) for p in page["panels"]]
                    text = json.dumps(data, ensure_ascii=False, indent=2)
                    return [text, pos,
                            f"{pos+1} / {len(data['pages'])}", *story_values(data, pos),
                            *pics, *([None]*(4-len(pics))), message, gallery,
                            "\n\n".join(texts), options()[0], digest(text)]
                except Exception as exc:
                    updates[-5] = str(exc)
                    return updates
            if use_queue:
                def run(raw, pos, progress=progress_arg, *values):
                    return execute(raw, pos, values, progress)
            else:
                def run(raw, pos, *values):
                    return execute(raw, pos, values, lambda *a, **k: None)
            return run

        # Fetch only finished images, without waiting behind the GPU job or
        # writing stale values back to the editor, seeds or session state.
        def ready(raw, pos, *values):
            result = [gr.update() for _ in images]
            try:
                data = sync_story(unpack(raw), pos, values, layouts)
                for i, panel in enumerate(data["pages"][pos]["panels"]):
                    image = preview(data, panel)
                    if image is not None:
                        result[i] = image
            except (OSError, ValueError, IndexError, KeyError, TypeError):
                # The final generation callback also supplies the full set.
                pass
            return result

        refresh_ready.click(ready, inputs=inputs[:-1], outputs=images,
                            queue=False, show_progress="hidden")
        for button, kind in [(restore, "restore"), (previous, "prev"), (following, "next"), (append, "new"),
                             (load, "load"), (save, "sync"), (assemble, "assemble"),
                             (all_btn, "render")]:
            event = button.click(action(kind), inputs=inputs, outputs=outputs, show_progress="hidden")
            if kind == "render":
                event.then(None, _js="() => {window.photoStoryDone?.(); return []}", queue=False)
        for button, target, reroll in jobs:
            event = button.click(action("render", target, reroll), inputs=inputs, outputs=outputs, show_progress="hidden")
            event.then(None, _js="() => {window.photoStoryDone?.(); return []}", queue=False)
        for button in previews:
            button.click(action("sync"), inputs=inputs, outputs=outputs, show_progress="hidden")
        stop.click(stop_fn, outputs=[status], queue=False)
    return wire
