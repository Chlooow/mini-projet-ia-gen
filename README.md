# GenAI Quality Lab

Contrôle qualité de bouteilles (MVTec AD `bottle`) avec données synthétiques.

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

## Données

Télécharger `bottle` sur https://www.mvtec.com/company/research/datasets/mvtec-ad et l'extraire dans `data/bottle`.

## Lancement

Application seule (modèles `runs/*.pt` et `runs/results.json` requis) :

```bash
uv run python app.py
```

Chaîne complète (réécrit `runs/`) :

```bash
uv run python lab.py split
uv run python lab.py gan
uv run python lab.py diffusion   # GPU NVIDIA obligatoire
uv run python lab.py train
```

Sur Colab, utiliser `demo.launch(share=True, theme=THEME, css=CSS)` dans `app.py`.

## Dépendances

`uv add <paquet>` pour ajouter ; versionner `pyproject.toml` et `uv.lock`.
