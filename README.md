# mini-projet-ia-gen

# Installation et configuration du projet

## Prérequis

- Python (version compatible avec le projet)
- [uv](https://docs.astral.sh/uv/)

## 1. Récupérer le projet

Cloner le dépôt Git puis se placer à la racine du projet :

```bash
git clone <url-du-depot>
cd <nom-du-projet>
```

## 2. Installer les dépendances

À la racine du projet, exécuter :

```bash
uv sync
```

Cette commande permet de :
- Créer automatiquement l'environnement virtuel `.venv` s'il n'existe pas.
- Installer les dépendances définies dans `pyproject.toml`.
- Respecter les versions verrouillées dans `uv.lock`.

**Important :** il est recommandé de conserver le fichier `uv.lock` dans le dépôt afin que tous les membres de l'équipe utilisent les mêmes versions de dépendances.

## 3. Activer l'environnement virtuel (facultatif)

Il n'est pas nécessaire d'activer manuellement l'environnement pour utiliser `uv`.

Pour exécuter une commande dans l'environnement du projet :

```bash
uv run <commande>
```

Pour activer l'environnement manuellement :

**Linux / macOS :**
```bash
source .venv/bin/activate
```

**Windows (PowerShell) :**
```powershell
.venv\Scripts\Activate.ps1
```

## 4. Ajouter une dépendance

Pour ajouter une nouvelle bibliothèque :

```bash
uv add <nom-du-package>
```

Exemple :

```bash
uv add pyspark
```

## 5. Synchroniser après une modification

Si le fichier `pyproject.toml` ou `uv.lock` a été modifié, exécuter :

```bash
uv sync
```

L'environnement sera ainsi synchronisé avec les dépendances du projet.

---

**À retenir :** après avoir récupéré le projet, une seule commande suffit normalement pour préparer l'environnement :

```bash
uv sync
```
