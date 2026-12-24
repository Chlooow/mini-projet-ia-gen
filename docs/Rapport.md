---
title: "GenAI Quality Lab : MVTec AD, catégorie Bottle"
author: "Chloé Makoundou Nsonde et Emmanuel Dogbe"
---

## 1. Problématique

Une entreprise dispose de nombreuses images de bouteilles conformes, mais de peu de défauts. Les images synthétiques améliorent-elles la détection sur des bouteilles réelles inédites ?

Contrainte métier retenue : un défaut manqué est jugé plus grave qu'une fausse alerte ; la décision finale est validée par une personne.

## 2. Données

MVTec AD, `bottle`, vues de dessus. Défauts : grande casse, petite casse, contamination.

| Type | Train | Validation | Test | Total |
|:--|--:|--:|--:|--:|
| Conforme | 137 | 46 | 46 | 229 |
| Grande casse | 12 | 4 | 4 | 20 |
| Petite casse | 13 | 5 | 4 | 22 |
| Contamination | 13 | 4 | 4 | 21 |

Découpage stratifié 60/20/20 (graine 42), figé avant génération. Il diffère du découpage officiel : les scores ne sont pas comparables au benchmark MVTec AD.

## 3. Méthodes et architecture

```mermaid
flowchart LR
  D[MVTec bottle] --> S[Split figé]
  S -->|train seul| G[DCGAN] & F[Diffusion inpainting]
  S --> C[ResNet18]
  G & F --> C
  C --> E[Test réel commun] --> UI[Gradio + rapport PDF validé]
```

- **DCGAN** (64 × 64, 3 000 itérations par défaut) : entraîné sur les zones défectueuses du train, réinsérées dans des images conformes. 150 images.
- **Diffusion** : `stable-diffusion-v1-5/stable-diffusion-inpainting`, préentraîné, guidé par masque et texte ; 30 étapes, graine 0, 150 images en 893 s.
- **Détecteur** : ResNet18 préentraîné sur ImageNet, choisi pour que les défauts synthétiques entrent directement dans l'apprentissage. 300 itérations, classes équilibrées.
- **Assistant** : rapport à base de règles, sans LLM, calculé à partir de `results.json`.

Invites de diffusion :

- Grande casse : *large broken glass, missing shard on a bottle rim, top view macro photo*
- Petite casse : *small chip and crack in the glass bottle rim, top view macro photo*
- Contamination : *dirt and foreign particles inside a glass bottle, top view macro photo*

## 4. Protocole

- Scénarios : A (réel), B_gan et B_diffusion (réel + 150 images).
- Mêmes données réelles, augmentations, équilibrage et nombre d'itérations.
- Meilleur point et seuil choisis sur la validation ; test réservé à l'évaluation.
- 3 graines pour le détecteur (une seule pour chaque génération).

## 5. Résultats

Test : 58 images réelles, dont 12 défectueuses. Moyenne ± écart-type sur 3 graines.

| Scénario | Précision | Rappel | F1 | AUROC |
|:--|--:|--:|--:|--:|
| A (réel) | 0,974 ± 0,036 | 1,000 | 0,987 ± 0,019 | 1,000 |
| B_gan | 1,000 | 1,000 | 1,000 | 1,000 |
| B_diffusion | 0,901 ± 0,031 | 1,000 | 0,948 ± 0,017 | 1,000 |

| Scénario | Entraînement (s) | Inférence (ms/image) | Pic VRAM (Mo) |
|:--|--:|--:|--:|
| A (réel) | 451 | 128 ± 126 | 1 084 |
| B_gan | 431 | 39 | 1 084 |
| B_diffusion | 437 | 39 | 1 084 |

L'ajout d'images synthétiques **n'améliore pas de manière démontrable** la détection. La référence est déjà proche du maximum. Le gain avec le GAN représente une seule fausse alerte en moins sur les trois essais. Avec la diffusion, les fausses alertes sont un peu plus nombreuses. Le temps d'inférence du scénario A est très variable et ne permet pas de conclure sur la vitesse.

## 6. Qualité des images synthétiques

**À compléter** : exemples réussis et ratés pour le GAN et la diffusion, avec commentaire sur le réalisme et la diversité.

## 7. Études de sensibilité

- Graine : étudiée pour le détecteur seulement (tableaux ci-dessus).
- Nombre d'étapes de diffusion : non étudié (30 uniquement).
- Force de transformation : non étudiée.

## 8. Limites et recommandations

- Peu de défauts réels ; validation et test petits.
- Le détecteur peut apprendre les artefacts de collage.
- Invites de diffusion non affinées, pas de fine-tuning.
- Recommandations : tester avec moins de défauts réels en entraînement ou sur une catégorie plus difficile, puis étudier le nombre d'étapes et la force.

## 9. Ressources et licences

Entraînement sur GPU CUDA (**à compléter** : modèle de GPU et RAM).

| Ressource | Licence |
|:--|:--|
| MVTec AD (Bergmann et al., CVPR 2019) | CC BY-NC-SA 4.0 (usage non commercial) |
| Stable Diffusion 1.5 inpainting | CreativeML OpenRAIL-M |
| PyTorch, torchvision (ResNet18) | BSD-3-Clause |
| Diffusers | Apache 2.0 |

Code réutilisé : modèles et pipelines fournis par torchvision et Diffusers.

Outils d'IA : des assistants d'IA (dont Claude) ont été utilisés pour l'aide au développement, à l'interface et à la rédaction.

## 10. Application

**À compléter** : capture de la nouvelle interface.
