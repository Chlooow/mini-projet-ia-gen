import json, tempfile
from datetime import datetime
from xml.sax.saxutils import escape
import gradio as gr, torch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table
import lab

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

def predict(path, name):
    if not path: raise gr.Error("Ajoutez une image.")
    try:
        m = lab.build(); m.load_state_dict(CKPT[name]["state"])
        p = float(lab.scores(m, [(path, 0)])[0])
    except OSError:
        raise gr.Error("Fichier illisible : envoyez une image PNG ou JPEG.")
    thr = CKPT[name]["threshold"]
    r = dict(model=name, score=p, threshold=thr, verdict="DÉFECTUEUSE" if p >= thr else "CONFORME")
    return f"## {r['verdict']}\nScore de défaut {p:.3f} (seuil {thr:.3f})", r

def report(r, who, decision, note):
    if not r: raise gr.Error("Analysez d'abord une image.")
    if not who.strip() or not decision: raise gr.Error("Validation humaine requise : nom et décision.")
    s, f = getSampleStyleSheet(), tempfile.NamedTemporaryFile(suffix=".pdf", delete=False).name
    text = lambda t, st="Normal": Paragraph(escape(t), s[st])
    keys = ["precision", "recall", "f1", "auroc", "train_s", "infer_ms", "gpu_mo"]
    rows = [["scénario"] + keys] + [[k] + [f"{v[x][0]:.3f}" if x in keys[:4] else f"{v[x][0]:.0f}" for x in keys]
                                    for k, v in RES["scenarios"].items()]
    meta = RES["meta"]
    SimpleDocTemplate(f, leftMargin=30, rightMargin=30).build([
        text("Rapport de contrôle qualité : bouteille", "Title"),
        text(f"{datetime.now():%d/%m/%Y %H:%M}. Modèle {r['model']}, score {r['score']:.3f}, "
             f"seuil {r['threshold']:.3f}. Verdict automatique : {r['verdict']}."),
        text(f"Décision de {who} : {decision}. Commentaire : {note or 'aucun'}"), Spacer(1, 12),
        text(f"Test réel : {meta['n_test']} images dont {meta['n_test_defects']} défauts ; "
             f"moyennes sur {meta['seeds']} graine(s) ; poids initiaux : {meta['weights']}."),
        Table(rows, style=[("GRID", (0, 0), (-1, -1), .5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]),
        *[text(x) for x in findings()],
        text("Limites : petit jeu de test ; découpage non officiel, scores non comparables au benchmark MVTec AD.")])
    return f

APP_CSS = """
.gradio-container {
    background: linear-gradient(135deg, #f4f6ff 0%, #eeeaff 50%, #f8f5ff 100%) !important;
}

.dark .gradio-container {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%) !important;
}
"""

with gr.Blocks(
    title="GenAI Quality Lab",
    
) as demo:

    gr.Markdown("# GenAI Quality Lab : contrôle de bouteilles ")

    state = gr.State()

    with gr.Row():
        with gr.Column():
            img = gr.Image(type="filepath", label="Image (vue de dessus)")
            model = gr.Dropdown(list(MODELS), value=BEST, label="Modèle")
            go = gr.Button("Analyser", variant="primary")
            dedicace = gr.Markdown(
                "Développé par [chloé](https://github.com/Chlooow) & "
                "[Emmanuel](https://github.com/Emmanuel-dev7) "
                "Master 2 BIG Data paris 8"
            )

        with gr.Column():
            out = gr.Markdown()
            who = gr.Textbox(label="Validateur")
            decision = gr.Radio(
                ["Verdict confirmé", "Verdict rejeté", "À réinspecter"],
                label="Décision humaine"
            )
            note = gr.Textbox(label="Commentaire")
            export = gr.Button("Exporter le rapport PDF")
            pdf = gr.File(label="Rapport")

    go.click(predict, [img, model], [out, state])

    img.change(lambda: (None, "", None), None, [state, out, pdf])

    model.change(lambda: (None, "", None), None, [state, out, pdf])

    export.click(report, [state, who, decision, note], pdf)

demo.launch(
    css=APP_CSS
)
# if __name__ == "__main__":
#     demo.launch(share=True)
