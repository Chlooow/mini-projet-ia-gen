# GenAI Quality Lab — dossier étudiant

## Démarrage
1. Lire `01_Enonce_Mini_Projet.pdf` et `02_Ressources_Scientifiques.pdf`.
2. Télécharger une catégorie MVTec AD depuis le site officiel, vérifier la licence, extraire dans `data/<categorie>/` (dossiers `train`, `test`, `ground_truth`).
3. Ouvrir `03_Starter_Notebook.ipynb` dans Jupyter ou Colab. Adapter le chemin. Installer les dépendances si nécessaire.
4. Concevoir votre propre solution. Le notebook ne fournit aucun modèle entraîné ni correction.

## Organisation proposée du dépôt
```text
project/
  README.md
  requirements.txt
  data/          # hors Git
  notebooks/
  src/
  tests/
  results/
  app/
  report/
```

## Contraintes
- Aucune API payante obligatoire. Ne pas réentraîner un grand modèle de diffusion si les ressources ne le permettent pas.
- Sur Colab, surveiller RAM et VRAM séparément. Charger les modèles un à un, limiter les lots et fermer les figures. Le GPU T4 ne garantit pas une RAM suffisante.
- Figer les partitions avant la génération ; ne jamais utiliser le test final pour choisir les paramètres ou générer les données.
- Documenter graines, versions, matériel, temps, licences, code réutilisé et recours à l’IA.
- Ne pas déposer de clés API, poids volumineux ou données dont la redistribution est interdite.

## Remise
Code reproductible, application et rapport technique. Conserver les groupes constitués lors des TP.

## Sources LaTeX
Les deux fichiers `.tex` sont modifiables. Compiler avec `pdflatex` (deux passages si nécessaire) ou Overleaf. Les PDF sont fournis.
