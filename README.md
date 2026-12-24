# GenAI Quality Lab : GenAIBottle

Contrôle qualité de bouteilles (MVTec AD `bottle`) avec données synthétiques.

## Démo

## Architecture du projet

```text
.
├── app.py                # interface Gradio
├── src/                  # data.py, lab.py, figures.py
├── tests/                # tests unitaires
├── data/                 # dataset (hors Git)
├── docs/                 # Rapport.docx, logo, énoncé, captures
├── notebooks/
├── report/
├── results/
├── runs/                 # découpage, modèles, métriques
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── README.md
```

## Architecture

```mermaid
flowchart LR
  D[MVTec bottle] --> S[Split figé]
  S -->|train seul| G[DCGAN] & F[Diffusion inpainting]
  S --> C[ResNet18]
  G & F --> C
  C --> E[Test réel commun] --> UI[Gradio + rapport PDF validé]
```

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/).

```bash
git clone <url-du-depot>
cd <nom-du-projet>
uv sync
```

### Sans uv (venv et pip)

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\Activate.ps1       # Windows (PowerShell)
pip install -r requirements.txt
```

N'exécuter que la ligne d'activation de votre système. Remplacer ensuite `uv run python` par `python`. Les versions ne sont alors pas verrouillées par `uv.lock`.

## Données

Télécharger `bottle` sur https://www.mvtec.com/company/research/datasets/mvtec-ad et l'extraire dans `data/bottle`.

## Lancement

Application seule (modèles `runs/*.pt` et `runs/results.json` requis) :

```bash
uv run python app.py
```

Chaîne complète (réécrit `runs/`) :

```bash
uv run python src/lab.py split
uv run python src/lab.py gan
uv run python src/lab.py diffusion   # GPU NVIDIA obligatoire
uv run python src/lab.py train
```
Assistant : 

```
copier .env.example en .env
puis uv run --env-file .env python app.py
```

Sur Colab, utiliser `demo.launch(share=True, theme=THEME, css=CSS)` dans `app.py`.

## Dépendances

`uv add <paquet>` pour ajouter ; versionner `pyproject.toml` et `uv.lock`.
