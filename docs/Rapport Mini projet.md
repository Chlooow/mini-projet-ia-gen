## **Mini projet ia generative**  : Makoundou Chloé Nsonde   &  Dogbe Emmanuel

## GenAI Quality Lab : MVTec AD, catégorie Bottle

### Instructions de lancement 

1. `pip install -r requirements.txt`
2. Télécharger `bottle` sur https://www.mvtec.com/company/research/datasets/mvtec-ad et l'extraire dans `data/bottle`.
3. `python lab.py split`
4. `python lab.py gan`
5. `python lab.py diffusion`
6. Inspecter `synthetic/` (noter les images ratées), puis `python lab.py train`
7. `python app.py` (sur collab utiliser  `demo.launch(share=True)`)

## Architecture

```mermaid
flowchart LR
  D[MVTec bottle] --> S[Split figé]
  S -->|train seul| G[DCGAN] & F[Diffusion inpainting]
  S --> C[ResNet18]
  G & F --> C
  C --> E[Test réel commun] --> UI[Gradio + rapport PDF validé]
```

Choix : classifieur supervisé  pour que les défauts synthétiques entrent directement dans l'apprentissage. DCGAN sur les zones de défaut (peu de données) ; diffusion pré-entraînée, guidée par masque.

## Protocole

- Split stratifié 60/20/20 par type (graine 42).
- Générateurs alimentés uniquement par le train. Seuil et meilleur point choisis sur la validation.
- A, B_gan, B_diffusion : mêmes données réelles, augmentations, équilibrage, itérations ; 3 graines.

## Rapport technique 

Problématique : les images synthétiques améliorent-elles la détection sur des bouteilles réelles inédites ?
Résultats (`runs/results.json`) : 

Dans les conditions testées, l'ajout d'images synthétiques n'améliore pas de manière démontrable la détection des défauts sur des bouteilles réelles inédites. Le détecteur entraîné sur les seules données réelles atteint déjà un F1 de 0,987 et un rappel de 1,000, ce qui laisse très peu de marge de progression. Avec le GAN, le F1 passe à 1,000, mais l'écart ne représente qu'une fausse alerte sur l'ensemble des trois essais. Avec la diffusion, le F1 descend à 0,948, à cause de fausses alertes un peu plus nombreuses. L'AUROC reste à 1,000 dans les trois scénarios. Ces résultats portent sur un petit jeu de test (58 images, dont 12 défectueuses) et ne permettent pas de conclure pour des situations où les défauts réels sont plus rares ou plus difficiles à détecter.

Sur 58 images réelles de test (12 défectueuses), moyennées sur 3 graines, le F1 est de 0,987 sans données synthétiques, 1,000 avec GAN et 0,948 avec diffusion. Le rappel et l'AUROC valent 1,000 dans les trois cas. L'expérience ne démontre pas de gain lié aux données synthétiques : la performance de référence est proche du maximum et le jeu de test est trop petit pour distinguer de faibles écarts. L'entraînement du détecteur dure entre 431 et 451 s en moyenne, hors génération des images.

## Limites

Peu de défauts réels ; validation et test petits ; le classifieur peut apprendre les artefacts de collage ;
prompts de diffusion non affinés (pas de fine-tuning) ; « assistant textuel » à base de règles, sans LLM.

## Déclaration

 Ressources : PyTorch, torchvision (ResNet18 ImageNet),
Diffusers, Stable Diffusion inpainting, MVTec AD (Bergmann et al., CVPR 2019).

## Capture 

![1798038374363](image/README/1798038374363.png)
