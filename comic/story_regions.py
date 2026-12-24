"""Regional Prompter integration for Photo Story's txt2img renderer."""
import math
import re

PROFILES = ("actor_a", "wardrobe_a", "actor_b", "wardrobe_b")
KEYS = ("cast_order", "action_a", "clothes_a", "action_b", "clothes_b", "left_percent", "rp_mode")
DEFAULT = ("Frei", "", "", "", "", 60, "Attention")
ORDERS = {"Frei": "", "A": "a", "B": "b", "A | B": "ab", "B | A": "ba"}


def pair(panel):
    return panel.get("cast_order") in ("A | B", "B | A")


def compose(common, gen, panel):
    order = ORDERS[panel.get("cast_order", "Frei")]
    if not order:
        return common
    parts = [common]
    for key in order:
        body = (gen.get("actor_" + key) or "").strip()
        action = panel.get("action_" + key) or ""
        clothes = (panel.get("clothes_" + key) or "").strip() or gen.get("wardrobe_" + key, "")
        if not body and not action.strip():
            raise ValueError(f"Figur {key.upper()} braucht eine Beschreibung oder Aktion.")
        parts.append(", ".join(t.strip() for t in (action, body, clothes) if t and t.strip()))
    if len(order) == 1:
        return ", ".join(filter(None, parts))
    if any(re.search(r"\b(BREAK|AND|ADDBASE|ADDCOMM|ADDCOL|ADDROW)\b", s) for s in parts):
        raise ValueError("Regionentrenner entfernen. Photo Story setzt BREAK automatisch.")
    if panel.get("rp_mode", "Attention") != "Latent" and any("<lora:" in s.lower() for s in parts[1:]):
        raise ValueError("Für Figuren-LoRAs bitte Latent wählen.")
    return "\nBREAK\n".join(parts)


def configure(p, panel, ad):
    regional = pair(panel)
    if not (regional or ad):
        return
    from modules import scripts
    runner = scripts.scripts_txt2img
    args = [0] + [getattr(c, "value", None) for c in runner.inputs[1:]]
    rp = next((s for s in runner.alwayson_scripts if s.title().strip().lower() == "regional prompter"), None)
    if rp is not None and rp.args_from < len(args):
        args[rp.args_from] = False
    if regional:
        if rp is None:
            raise ValueError("Regional Prompter fehlt. Erweiterung aktivieren und A1111 neu starten.")
        start, end = rp.args_from, rp.args_to
        if end - start != 20 or len(args) < end:
            raise ValueError("Regional Prompter hat eine abweichende Schnittstelle. 20 Felder erwartet.")
        percent = int(panel.get("left_percent", 60))
        mode = panel.get("rp_mode", "Attention")
        if not 10 <= percent <= 90 or mode not in ("Attention", "Latent"):
            raise ValueError("Ungültige Aufteilung oder Regional Prompter-Modus.")
        d = math.gcd(percent, 100)
        ratio = f"{percent//d},{(100-percent)//d}"
        args[start:end] = [True, False, "Matrix", "Columns", "Mask", "Prompt",
                           ratio, "0.2", False, True, False, mode, [], "0", "0",
                           "0.4", None, "0", "0", False]
    if ad:
        script = next((s for s in runner.alwayson_scripts if s.title().lower().startswith("adetailer")), None)
        if script is None:
            raise ValueError("ADetailer fehlt. Bitte ausschalten oder anderes Profil wählen.")
        args.extend([None] * max(0, script.args_to - len(args)))
        args[script.args_from:script.args_from+3] = [True, False, {"ad_model": "face_yolov8n.pt"}]
    # A1111 runs ScriptSampler.setup when script_args is assigned. Pass the
    # story settings in its own slots so setup cannot restore UI defaults.
    sampler = next((s for s in runner.alwayson_scripts if s.title() == "Sampler"), None)
    if sampler is not None:
        start, end = sampler.args_from, sampler.args_to
        if end - start != 3 or len(args) < end:
            raise ValueError("A1111 Sampler hat eine abweichende Schnittstelle. 3 Felder erwartet.")
        args[start:end] = [p.steps, p.sampler_name, getattr(p, "scheduler", None) or "Automatic"]
    p.scripts = runner
    p.script_args = tuple(args)


def profile_ui(gr):
    fields = []
    with gr.Accordion("Figuren A und B für alle Seiten", open=False):
        gr.Markdown("Stil und Licht oben eintragen. Im Panel die Szene und die Besetzung wählen. Figuren-LoRAs als Tag in der Beschreibung mit Latent verwenden.")
        with gr.Row():
            for key in "AB":
                with gr.Column():
                    fields.append(gr.Textbox(label="Figur " + key, lines=2, placeholder="Aussehen und Merkmale"))
                    fields.append(gr.Textbox(label="Standardkleidung " + key))
    return fields


def panel_ui(gr, previous):
    order = gr.Radio(list(ORDERS), value="Frei", label="Besetzung von links nach rechts | Frei nutzt nur die Szene")
    fields = [order]
    with gr.Accordion("Aktionen, Kleidung und Regional Prompter", open=False):
        for key in "AB":
            with gr.Row():
                fields.append(gr.Textbox(label="Aktion " + key, lines=2))
                fields.append(gr.Textbox(label="Kleidung " + key, placeholder="Leer übernimmt Standard"))
        with gr.Row():
            ratio = gr.Slider(10, 90, value=60, step=1, label="Platz links (%)")
            mode = gr.Radio(["Attention", "Latent"], value="Attention", label="Modus für zwei Figuren")
        fields.extend([ratio, mode])
        bar = gr.HTML()
        def chart(choice, percent):
            keys = ORDERS.get(choice, "")
            if len(keys) != 2:
                return "Regional Prompter aus"
            n = int(percent)
            return '<div style="display:flex;color:white;text-align:center">' + "".join(
                f'<div style="background:{color};width:{w}%;padding:6px 0">{k.upper()} - {w}%</div>'
                for k, w, color in zip(keys, (n, 100-n), ("#21567b", "#86432d"))) + '</div>'
        for c in (order, ratio):
            c.change(chart, [order, ratio], bar, queue=False)
        with gr.Row():
            flip = gr.Button("Seiten tauschen", size="sm")
            flip.click(lambda k, n: (k[::-1], 100-n) if k in ("A | B", "B | A") else (k, n),
                       [order, ratio], [order, ratio], queue=False)
            if previous:
                copy = gr.Button("Vom vorigen Panel übernehmen", size="sm")
                copy.click(lambda *args: list(args), previous, fields, queue=False)
    return fields
