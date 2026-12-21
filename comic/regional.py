"""Panel-specific cast and Regional Prompter adapter for local A1111."""
import math
import re


class PanelPrompt(str):
    """Keep region metadata local to one generation, including candidate runs."""


def join(*parts):
    return ", ".join(x.strip(" ,") for x in parts if x and x.strip(" ,"))


def compose(cast, panel, base, shot=""):
    cfg = panel["casting"]
    roles = cfg["roles"]
    if len(roles) not in (1, 2) or len({r["key"] for r in roles}) != len(roles):
        raise ValueError("Eine oder zwei verschiedene Figuren auswählen.")
    mode = cfg.get("mode", "Attention")
    percent = int(cfg.get("percent", 60))
    if mode not in ("Attention", "Latent") or not 10 <= percent <= 90:
        raise ValueError("Ungültige Aufteilung oder Regional Prompter-Modus.")
    common = join(base, shot, panel.get("scene"), panel.get("positive_extra"))
    descriptions = []
    for role in roles:
        person = cast[role["key"]]
        desc = person["description"].strip()
        if not desc:
            raise ValueError("Beschreibung für Figur " + role["key"] + " fehlt.")
        desc = join(desc, role.get("outfit") or person.get("outfit"), role.get("action"))
        lora = role.get("lora", "").strip() or person.get("lora", "").strip()
        if lora and lora != "-":
            if not re.fullmatch(r"<lora:[^<>\n]+>", lora):
                raise ValueError("LoRA als vollständigen <lora:Name:Stärke> Tag angeben.")
            desc = join(lora, desc)
        descriptions.append(desc)
    if len(roles) == 1:
        return join(common, descriptions[0])
    common = re.sub(r"\b(?:solo|1girl|1boy|1woman)\b", "", common, flags=re.I)
    common = re.sub(r",\s*,+", ",", common).strip(", ") or "two people"
    parts = [common] + descriptions
    if any(re.search(r"\b(BREAK|AND|ADDCOL|ADDROW|ADDCOMM|ADDBASE)\b", p) for p in parts):
        raise ValueError("Regionentrenner entfernen. Der Editor setzt BREAK automatisch.")
    if mode == "Attention" and any("<lora:" in s.lower() for s in descriptions):
        raise ValueError("Für regionale LoRAs Latent auswählen.")
    prompt = PanelPrompt("\nBREAK\n".join(parts))
    d = math.gcd(percent, 100)
    prompt.regions = (f"{percent//d},{(100-percent)//d}", mode)
    return prompt


def attach(p, prompt, img=False):
    if not hasattr(prompt, "regions"):
        return
    from modules import scripts
    runner = scripts.scripts_img2img if img else scripts.scripts_txt2img
    rp = next((s for s in runner.alwayson_scripts
               if s.title().strip().lower() == "regional prompter"), None)
    if rp is None:
        raise RuntimeError("Regional Prompter fehlt. In A1111 aktivieren und neu starten.")
    start, end = rp.args_from, rp.args_to
    if end - start != 20 or len(runner.inputs) < end:
        raise RuntimeError("Inkompatible Regional Prompter-Schnittstelle (20 Felder erwartet).")
    args = [getattr(c, "value", None) for c in runner.inputs]
    args[0] = 0
    ratio, mode = prompt.regions
    args[start:end] = [True, False, "Matrix", "Columns", "Mask", "Prompt",
                       ratio, "0.2", False, True, False, mode, [], "0", "0",
                       "0.4", None, "0", "0", False]
    p.scripts = runner
    p.script_args = args
