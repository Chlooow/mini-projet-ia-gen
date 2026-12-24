import base64, json, os, re, tempfile, urllib.request
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape
import gradio as gr, torch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as PdfImage, Paragraph, SimpleDocTemplate, Spacer, Table
from src import lab


# Charte graphique
NAVY, INDIGO, TEAL, RED, MIST, SLATE = "#0F1B4C", "#4648F4", "#12856D", "#C4314B", "#F5F6FA", "#5E6788"
LOGO = Path(__file__).parent / "docs" / "logo.png"

MODELS = {p.stem: p for p in sorted(lab.RUN.glob("*.pt"))}
if not MODELS: raise SystemExit("Aucun modèle : lancez d'abord `python lab.py train`.")
CKPT = {k: torch.load(p, map_location=lab.DEV, weights_only=True) for k, p in MODELS.items()}
BEST = max(CKPT, key=lambda k: CKPT[k]["val_auroc"])   # choisi sur validation
RES = json.loads((lab.RUN / "results.json").read_text())

def findings():
    """Affirmations calculées uniquement à partir de results.json."""
    a, out = RES["scenarios"]["A_reel"], []
    for k, b in RES["scenarios"].items():
        if k == "A_reel": continue
        for m in ("f1", "auroc"):
            d, noise = b[m][0] - a[m][0], a[m][1] + b[m][1]
            v = ("écart non concluant" if abs(d) <= noise or RES["meta"]["seeds"] < 2
                 else "gain observé" if d > 0 else "dégradation observée")
            out.append(f"{k} vs A, {m.upper()} : {b[m][0]:.3f} contre {a[m][0]:.3f} (écart {d:+.3f}) : {v}.")
    return out or ["Aucun scénario synthétique évalué."]

SYSTEM = ("Tu es un assistant de contrôle qualité. Réponds en français, en texte brut, 200 mots maximum, "
          "en deux parties : Interprétation, puis Recommandations (3 au plus). Appuie-toi uniquement sur "
          "les faits fournis, n'invente aucun chiffre et respecte les verdicts déjà calculés. Le F1 n'est pas "
          "l'exactitude. N'écris jamais « significatif » : aucun test statistique n'a été fait.")

def ask(facts):
    base = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "qwen2.5:3b")
    body = dict(model=model, temperature=0.2, messages=[
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": facts}])
    # Sans User-Agent explicite, certaines API refusent la requête d'urllib (403).
    headers = {"Authorization": f"Bearer {os.getenv('LLM_API_KEY', 'ollama')}",
               "Content-Type": "application/json", "User-Agent": "genaibottle"}
    req = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=300) as res:
        return model, json.load(res)["choices"][0]["message"]["content"]

def numbers(t):
    return {round(float(x.replace(",", ".")), 3) for x in re.findall(r"\d+(?:[.,]\d+)?", t)}

def assistant():
    meta = RES["meta"]
    facts = "\n".join([
        f"Test réel : {meta['n_test']} images dont {meta['n_test_defects']} défauts, {meta['seeds']} graines.",
        "A : réel seul. B_gan et B_diffusion : réel plus images synthétiques.",
        "Un défaut manqué est plus grave qu'une fausse alerte.",
        *[f"{k} : " + ", ".join(f"{m} {v[m][0]:.3f}" for m in ("precision", "recall", "f1", "auroc"))
          for k, v in RES["scenarios"].items()],
        *findings(),
        *[f"{k} : {label} {'égal(e) à' if d == 0 else 'au-dessus de' if d > 0 else 'en dessous de'} A."
          for k, v in RES["scenarios"].items() if k != "A_reel"
          for m, label in (("precision", "précision"), ("recall", "rappel"))
          for d in [round(v[m][0] - RES["scenarios"]["A_reel"][m][0], 3)]],
        "Non étudiés : nombre d'étapes et force de diffusion."])
    try:
        model, answer = ask(facts)
    except (OSError, ValueError, KeyError) as error:
        print(f"Assistant indisponible : {error}")
        return None
    answer = re.sub(r"[*#`]", "", answer).strip()
    unknown = sorted(numbers(answer) - numbers(facts) - {1, 2, 3})
    return (model, answer, unknown) if answer else None

def interpret():
    llm = assistant()
    if not llm:
        raise gr.Error("Assistant indisponible : vérifiez qu'Ollama est ouvert ou que le fichier .env est correct.")
    model, answer, unknown = llm
    warning = "\n\nNombres absents des résultats : " + ", ".join(f"{x:g}" for x in unknown) if unknown else ""
    return f"Généré par {model}, à valider.\n\n{answer}{warning}"

def card(title, detail, color):
    return (f'<div class="verdict" style="--c:{color}"><strong>{title}</strong>'
            f'<span>{detail}</span></div>')

EMPTY = card("En attente", "Ajoutez une image, puis lancez l'analyse.", SLATE)

def predict(path, name):
    if not path: raise gr.Error("Ajoutez une image.")
    try:
        m = lab.build(); m.load_state_dict(CKPT[name]["state"])
        p = float(lab.scores(m, [(path, 0)])[0])
    except OSError:
        raise gr.Error("Fichier illisible : envoyez une image PNG ou JPEG.")
    thr = CKPT[name]["threshold"]
    r = dict(model=name, score=p, threshold=thr, verdict="DÉFECTUEUSE" if p >= thr else "CONFORME")
    return card(r["verdict"].capitalize(), f"Score de défaut {p:.3f} (seuil {thr:.3f})",
                RED if p >= thr else TEAL), r

def report(r, who, decision, note):
    if not r: raise gr.Error("Analysez d'abord une image.")
    if not who.strip() or not decision: raise gr.Error("Validation humaine requise : nom et décision.")
    s, f = getSampleStyleSheet(), tempfile.NamedTemporaryFile(suffix=".pdf", delete=False).name
    for st in ("Title", "Normal"): s[st].textColor = colors.HexColor(NAVY)
    text = lambda t, st="Normal": Paragraph(escape(t), s[st])
    keys = ["precision", "recall", "f1", "auroc", "train_s", "infer_ms", "gpu_mo"]
    rows = [["scénario"] + keys] + [[k] + [f"{v[x][0]:.3f}" if x in keys[:4] else f"{v[x][0]:.0f}" for x in keys]
                                    for k, v in RES["scenarios"].items()]
    meta = RES["meta"]
    llm = assistant()
    if llm:
        model, answer, unknown = llm
        analysis = [text(f"Analyse générée par {model}, à valider", "Heading2"),
                    *[text(line) for line in answer.splitlines() if line.strip()]]
        if unknown:
            analysis.append(text("Attention, nombres absents des résultats : " + ", ".join(f"{x:g}" for x in unknown)))
    else:
        analysis = [text("Assistant génératif indisponible : seules les règles ci-dessus s'appliquent.")]
    SimpleDocTemplate(f, leftMargin=30, rightMargin=30).build([
        PdfImage(str(LOGO), width=180, height=180 * 0.53, kind="proportional"),
        text("Rapport de contrôle qualité : bouteille", "Title"),
        text(f"{datetime.now():%d/%m/%Y %H:%M}. Modèle {r['model']}, score {r['score']:.3f}, "
             f"seuil {r['threshold']:.3f}. Verdict automatique : {r['verdict']}."),
        text(f"Décision de {who} : {decision}. Commentaire : {note or 'aucun'}"), Spacer(1, 12),
        text(f"Test réel : {meta['n_test']} images dont {meta['n_test_defects']} défauts ; "
             f"moyennes sur {meta['seeds']} graine(s) ; poids initiaux : {meta['weights']}."),
        Spacer(1, 6),
        Table(rows, style=[("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#D5D8E6")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), 8)]),
        Spacer(1, 12),
        *[text(x) for x in findings()],
        Spacer(1, 12),
        *analysis,
        Spacer(1, 12),
        text("Limites : petit jeu de test ; découpage non officiel, scores non comparables au benchmark MVTec AD.")])
    return f

def both(**kw):
    return {**kw, **{f"{k}_dark": v for k, v in kw.items() if not k.endswith("radius")}}

DARK = dict(
    body_background_fill="#0B0F24", body_text_color="#EEF0FA", body_text_color_subdued="#A6ADCB",
    background_fill_primary="#151B38", background_fill_secondary="#0B0F24",
    block_background_fill="#151B38", block_border_color="#2A3260",
    block_label_background_fill="#151B38", block_label_text_color="#A6ADCB", block_title_text_color="#EEF0FA",
    input_background_fill="#1D2446", input_border_color="#343D70", border_color_primary="#343D70",
    checkbox_label_background_fill="#1D2446", checkbox_label_text_color="#EEF0FA",
    checkbox_background_color="#151B38",
    button_primary_background_fill_hover="#6769FF",
    button_secondary_background_fill="#1D2446", button_secondary_text_color="#EEF0FA",
    button_secondary_border_color="#6769FF")

THEME = gr.themes.Base(font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "sans-serif"]).set(**{**both(
    body_background_fill=MIST, body_text_color=NAVY, body_text_color_subdued=SLATE,
    background_fill_primary="white", background_fill_secondary=MIST,
    block_background_fill="white", block_border_color="#E1E4F0", block_radius="12px",
    block_label_background_fill="white", block_label_text_color=SLATE, block_title_text_color=NAVY,
    input_background_fill=MIST, input_border_color="#D5D8E6", border_color_primary="#D5D8E6",
    checkbox_label_background_fill=MIST, checkbox_label_text_color=NAVY,
    checkbox_background_color="white", checkbox_background_color_selected=INDIGO,
    button_primary_background_fill=INDIGO, button_primary_background_fill_hover=NAVY,
    button_primary_text_color="white",
    button_secondary_background_fill="white", button_secondary_text_color=NAVY,
    button_secondary_border_color=NAVY), **{f"{k}_dark": v for k, v in DARK.items()}})

CSS = """
.gradio-container {max-width: 1060px !important; margin: auto !important}
.brand {background: white; border-radius: 12px; padding: 16px; text-align: center}
.brand img {width: min(320px, 80%); margin: auto}
/* cadre de visée repris du logo */
.verdict {--l: 28px; --w: 4px; padding: 28px; text-align: center; background-color: var(--block-background-fill);
  background-image: linear-gradient(var(--c),var(--c)),linear-gradient(var(--c),var(--c)),linear-gradient(var(--c),var(--c)),linear-gradient(var(--c),var(--c)),linear-gradient(var(--c),var(--c)),linear-gradient(var(--c),var(--c)),linear-gradient(var(--c),var(--c)),linear-gradient(var(--c),var(--c));
  background-size: var(--l) var(--w), var(--w) var(--l), var(--l) var(--w), var(--w) var(--l), var(--l) var(--w), var(--w) var(--l), var(--l) var(--w), var(--w) var(--l);
  background-position: left top, left top, right top, right top, left bottom, left bottom, right bottom, right bottom;
  background-repeat: no-repeat}
.verdict strong {display: block; font-size: 2rem; color: var(--c)}
.verdict span {color: var(--body-text-color-subdued)}
.credits {text-align: center}
"""

logo64 = base64.b64encode(LOGO.read_bytes()).decode()

with gr.Blocks(title="VisionGuard AI") as demo:
    gr.HTML(f'<div class="brand"><img src="data:image/png;base64,{logo64}" '
            'alt="VisionGuard AI, contrôle qualité des bouteilles"></div>')
    toggle = gr.Button("Mode clair / sombre", size="sm")
    toggle.click(None, js="() => { document.body.classList.toggle('dark') }")
    state = gr.State()

    with gr.Row():
        with gr.Column():
            img = gr.Image(type="filepath", label="Image (vue de dessus)", height=320)
            model = gr.Dropdown(list(MODELS), value=BEST, label="Modèle")
            go = gr.Button("Analyser", variant="primary")
        with gr.Column():
            out = gr.HTML(EMPTY)
            who = gr.Textbox(label="Validateur")
            decision = gr.Radio(["Verdict confirmé", "Verdict rejeté", "À réinspecter"],
                                label="Décision humaine")
            note = gr.Textbox(label="Commentaire")
            export = gr.Button("Exporter le rapport PDF")
            pdf = gr.File(label="Rapport")

    ask_button = gr.Button("Interpréter les résultats")
    analysis_box = gr.Textbox(label="Analyse de l'assistant (résultats sur le test réel)", lines=10)
    ask_button.click(interpret, None, analysis_box)

    gr.Markdown("Développé par [Chloé](https://github.com/Chlooow) & "
                "[Emmanuel](https://github.com/Emmanuel-dev7), Master 2 Big Data, Paris 8",
                elem_classes="credits")

    go.click(predict, [img, model], [out, state])
    img.change(lambda: (None, EMPTY, None), None, [state, out, pdf])
    model.change(lambda: (None, EMPTY, None), None, [state, out, pdf])
    export.click(report, [state, who, decision, note], pdf)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, favicon_path=str(LOGO))