"""Gradio 3 editor. JSON remains the source of truth."""
import json
from .regional import compose
from .prompt_builder import get_shot_token, infer_shot_type

FIELDS = ("name", "description", "outfit", "lora")
ROLE = ("key", "action", "outfit", "lora")


def dump(data):
    return json.dumps(data, ensure_ascii=False, indent=2)


def panels(data):
    items = [p for page in data["pages"] for p in page["panels"]]
    result = {p["id"]: p for p in items}
    if not items or len(result) != len(items):
        raise ValueError("Panels mit eindeutigen IDs erforderlich.")
    return result


def demo():
    data = {"title": "Wohnzimmer 1.1", "characters": {},
            "generation": {"width": 1216, "height": 832, "steps": 30, "cfg": 5,
                           "sampler": "Euler a", "adetailer": False, "latent_hires": False,
                           "base_positive": "Photorealistic candid photography, warm light, 35mm lens"},
            "comic_cast": {"A": dict(name="Martha", description="Obese 70-year-old woman, short curly white hair",
                                    outfit="red floral blouse, black skirt"),
                           "B": dict(name="Elisabeth", description="Slim 70-year-old woman, straight brown hair",
                                     outfit="green blouse, beige skirt")},
            "pages": [{"layout": "two_row", "panels": []}]}
    for i, keys in enumerate(("AB", "A"), 1):
        roles = [dict(key=k, action="sitting in a plush armchair" if k == "A" else "standing beside the chair") for k in keys]
        data["pages"][0]["panels"].append(dict(id=f"p010{i}", shot="full_body",
            scene="cozy traditional living room", casting=dict(roles=roles, percent=60, mode="Attention")))
    return dump(data)


def values(data, pid, source=None):
    items = panels(data)
    p = items[pid]
    cfg = source if source is not None else p.get("casting", {})
    cast = data.get("comic_cast", {})
    result = [cast.get(k, {}).get(field, "") for k in "AB" for field in FIELDS]
    result += [p.get("scene", ""), cfg.get("mode", "Attention"), cfg.get("percent", 60)]
    roles = cfg.get("roles", [{"key": "A"}])
    for role in roles + ([{"key": "-"}] if len(roles) == 1 else []):
        result.extend(role.get(field, "") for field in ROLE)
    return result


def apply(raw, pid, inputs, template=""):
    data = json.loads(raw)
    p = panels(data)[pid]
    if p.get("reuse"):
        raise ValueError("Dieses Panel verwendet ein vorhandenes Bild (reuse).")
    cast = {k: dict(zip(FIELDS, inputs[i:i+4])) for k, i in (("A", 0), ("B", 4))}
    data["comic_cast"] = cast
    p["scene"], mode, percent = inputs[8:11]
    roles = [dict(zip(ROLE, inputs[i:i+4])) for i in (11, 15) if inputs[i] != "-"]
    cfg = dict(roles=roles, mode=mode, percent=int(percent))
    p["casting"] = cfg
    if p.pop("no_character", False):
        p["_legacy_no_character"] = True
    if template.strip():
        data.setdefault("cast_templates", {})[template.strip()] = dict(cfg, scene=p["scene"])
    base = data.get("generation", {}).get("base_positive", "")
    shot = p.get("shot") or infer_shot_type(p["scene"], p.get("positive_extra", ""), False)
    prompt = compose(cast, p, base, get_shot_token(shot, 0))
    for item in panels(data).values():
        if "casting" in item:
            try:
                compose(cast, item, base)
            except ValueError as exc:
                raise ValueError(f"{item['id']} - {exc}") from exc
    return dump(data), str(prompt)


def build(editor):
    import gradio as gr

    def safe(fn):
        from functools import wraps
        @wraps(fn)
        def run(*args):
            try:
                return fn(*args)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                raise gr.Error("Projekt und Panel prüfen - " + str(exc)) from exc
        return run

    with gr.Accordion("Figuren & Regional Prompter - 1.1", open=False):
        gr.Markdown("Projekt im JSON-Editor öffnen oder mit leerem Editor das Beispiel starten. Änderungen vor dem Panelwechsel übernehmen.")
        with gr.Row():
            example = gr.Button("Beispiel starten")
            refresh = gr.Button("Projekt einlesen")
            pid = gr.Dropdown(label="Panel", choices=[], interactive=True)
        with gr.Accordion("Figuren für das gesamte Projekt", open=True):
            fields = []
            with gr.Row():
                for k in "AB":
                    with gr.Column():
                        fields += [gr.Textbox(label="Figur " + k + " - Name"),
                                   gr.Textbox(label="Beschreibung " + k, lines=2),
                                   gr.Textbox(label="Standardkleidung " + k),
                                   gr.Textbox(label="LoRA " + k + " (optional)", placeholder="<lora:Name:0.8>")]
        scene = gr.Textbox(label="Gemeinsame Szene", lines=2)
        with gr.Row():
            mode = gr.Radio(["Attention", "Latent"], value="Attention", label="Modus - regionale LoRAs benötigen Latent")
            ratio = gr.Slider(10, 90, value=60, step=1, label="Anteil links in Prozent")
        bar = gr.HTML()
        roles = []
        with gr.Row():
            for side in ("Links / Solo", "Rechts"):
                with gr.Column():
                    roles.extend([gr.Dropdown(["A", "B"] if not roles else ["-", "A", "B"],
                                              value="A" if not roles else "-", label=side),
                                  gr.Textbox(label="Aktion / Pose"),
                                  gr.Textbox(label="Kleidung im Panel (leer = Standard)"),
                                  gr.Textbox(label="LoRA im Panel (leer = Standard, - = aus)")])
        controls = fields + [scene, mode, ratio] + roles
        with gr.Row():
            swap = gr.Button("Seiten tauschen")
            previous = gr.Button("Besetzung vom vorigen Panel")
            reset = gr.Button("1.0-Zuordnung wiederherstellen")
        with gr.Row():
            name = gr.Textbox(label="Vorlagenname (optional, gleicher Name überschreibt)")
            templates = gr.Dropdown(choices=[], label="Szenenvorlage", interactive=True)
            restore = gr.Button("Vorlage laden")
        save = gr.Button("Panel ins JSON übernehmen", variant="primary")
        preview = gr.Textbox(label="Prompt nach Übernahme", lines=5, interactive=False, show_copy_button=True)
        gr.Markdown("Rechts - für eine einzelne Figur wählen. Danach das JSON mit Save Script speichern. Zum erneuten Rendern unter Only panels die ID eintragen und Skip existing panels ausschalten.")

    def chart(left, right, percent, a, b):
        from html import escape
        labels = {"A": escape(a or "A"), "B": escape(b or "B")}
        n = int(percent) if right in labels else 100
        return '<div style="display:flex;text-align:center;color:white">' + ''.join(
            f'<div style="width:{w}%;padding:10px 0;background:{c};overflow:hidden">{labels[k]} - {w}%</div>'
            for k, w, c in ((left, n, "#245780"), (right, 100-n, "#8c4632")) if w and k in labels) + '</div>'

    bar_inputs = [roles[0], roles[4], ratio, fields[0], fields[4]]
    for component in bar_inputs:
        component.change(chart, bar_inputs, bar)

    def options(data):
        return gr.update(choices=list(data.get("cast_templates", {})), value=None)

    def read(raw, new=False):
        if new:
            if (raw or "").strip():
                raise ValueError("Beispiel nur bei leerem JSON-Editor möglich.")
            raw = demo()
        data = json.loads(raw)
        ids = list(panels(data))
        return [raw, gr.update(choices=ids, value=ids[0]), options(data), "", ""] + values(data, ids[0])

    outputs = [editor, pid, templates, preview, name] + controls
    example.click(safe(lambda raw: read(raw, True)), [editor], outputs)
    refresh.click(safe(lambda raw: read(raw)), [editor], outputs)
    pid.input(safe(lambda raw, key: values(json.loads(raw), key) + ["", ""]),
              [editor, pid], controls + [preview, name])

    def switch(n, *args):
        if args[4] == "-":
            raise ValueError("Zum Tauschen zwei Figuren auswählen.")
        return list(args[4:]) + list(args[:4]) + [100-int(n)]
    swap.click(safe(switch), [ratio]+roles, roles+[ratio])

    def copy_previous(raw, key):
        data = json.loads(raw)
        items = panels(data)
        index = list(items).index(key)
        if not index or "casting" not in list(items.values())[index-1]:
            raise ValueError("Kein vorheriges Panel mit Figuren aus 1.1.")
        return values(data, key, list(items.values())[index-1]["casting"])[9:]
    previous.click(safe(copy_previous), [editor, pid], controls[9:])

    def load_template(raw, key, title):
        data = json.loads(raw)
        cfg = data["cast_templates"][title]
        return [cfg["scene"]] + values(data, key, cfg)[9:]
    restore.click(safe(load_template), [editor, pid, templates], controls[8:])

    def save_panel(raw, key, title, *inputs):
        raw, prompt = apply(raw, key, inputs, title)
        return raw, prompt, options(json.loads(raw)), ""
    save.click(safe(save_panel), [editor, pid, name]+controls, [editor, preview, templates, name])

    def remove(raw, key):
        data = json.loads(raw)
        panel = panels(data)[key]
        panel.pop("casting", None)
        if panel.pop("_legacy_no_character", False):
            panel["no_character"] = True
        return [dump(data), "1.0-Zuordnung aktiv"] + values(data, key)
    reset.click(safe(remove), [editor, pid], [editor, preview]+controls)
