# Projet Intelligence Artificielle Embarquée : Segmentation & Détection 3D (KITTI)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

Ce projet implémente une chaîne complète de déploiement d'IA pour la conduite autonome (Dataset KITTI). Il couvre l'entraînement d'un modèle de segmentation sémantique (**ResNet18-UNet**), son optimisation via **QAT (Quantization Aware Training)**, et son déploiement en **INT8** sur GPU NVIDIA via **TensorRT**.

Le projet inclut également une brique d'estimation 3D (profondeur et position) basée sur la géométrie optique (Pinhole Camera Model).

## Fonctionnalités Clés

* **Architecture Hybride :** Encodeur ResNet18 (léger) + Décodeur U-Net personnalisé pour une segmentation précise.
* **Pipeline QAT (Quantization Aware Training) :** Simulation de la quantification INT8 durant l'entraînement pour minimiser la perte de précision.
* **Optimisation TensorRT :** Conversion du modèle en moteur d'inférence (Engine) INT8 hautement optimisé.
* **Estimation 3D :** Calcul de la distance (Z), de la position latérale (X) et de l'angle d'observation à partir des masques 2D et des paramètres intrinsèques de la caméra.

## Structure du Projet

Voici l'organisation des fichiers principaux du projet :

### 1. Gestion des Données
* **`box_to_mask.py`** : Convertit les annotations "Bounding Box" brutes de KITTI en masques de segmentation sémantique pour l'entraînement supervisé.
* **`dataset.py`** : Charge les images et labels KITTI, applique les augmentations et la normalisation.

### 2. Modèle & Entraînement
* **`model.py`** : Définition de l'architecture `ResNetUNet` et logique de fusion des couches (`fuse_model`) pour l'optimisation.
* **`training.py`** : Script principal d'entraînement du modèle (Float32).
* **`loss.py`** : Fonction de perte adaptée à la segmentation multi-classes.
* **`plot_loss.py`** : Visualisation des courbes d'apprentissage.

### 3. Optimisation & Déploiement (Embarqué)
* **`test.py`** : Script d'inférence et de validation. Il contient également la logique mathématique pour l'estimation 3D (x, y, z).
* **`qat_export.py`** : Script critique réalisant la fusion Conv+BN+ReLU, le Fine-Tuning QAT, et l'export au format ONNX (Opset 13).

---

## Installation et Utilisation

### Prérequis
* Python 3.8+
* CUDA Toolkit (compatible avec votre GPU)
* TensorRT (pour l'étape de conversion finale)

Installation des dépendances Python :
```bash
pip install torch torchvision opencv-python numpy matplotlib onnx onnxscript
```

### Jeu de Données

Le dataset utilisé pour ce projet est une version allégée du KITTI Vision Benchmark Suite. Il est nécessaire de le télécharger pour entraîner le modèle.

* **Lien de téléchargement :** [Kaggle - KITTI Dataset](https://www.kaggle.com/datasets/klemenko/kitti-dataset)

Veuillez extraire le contenu dans un dossier nommé `dataset/` à la racine du projet.

#### Étape 1 ： Entraînement
Entraîner le modèle de base en précision flottante (FP32).
```bash
python training.py
```

#### Étape 2 ： Inférence et Estimation 3D
Tester le modèle et visualiser les prédictions 3D.
```bash
python test.py
```

#### Étape 3 ： Quantization Aware Training (QAT) & Export ONNX
Cette étape charge le modèle, fusionne les couches, simule la quantification (Fine-tuning 1 epoch) et exporte vers ONNX.
```bash
python qat_export.py
```
Sortie： `model_qat.onnx`

#### Étape 4 ： Génération du Moteur TensorRT (INT8)
Utilisation de l'outil CLI **`trtexec`** (fourni avec TensorRT) pour builder le moteur final.
```bash
trtexec --onnx=model_qat.onnx \
        --saveEngine=model_int8.engine \
        --int8 \
        --minShapes=input:1x3x256x512 \
        --optShapes=input:1x3x256x512 \
        --maxShapes=input:4x3x256x512
```

## Performances

Tests réalisés sur GPU NVIDIA (ex: RTX 4060 Laptop) :

| Métrique | Valeur |
| :--- | :--- |
| **Format** | INT8 (TensorRT Engine) |
| **FPS (Débit)** | **~540 FPS** |
| **Latence** | **~1.8 ms** |
| **Taille Modèle** | ~17 MiB |

## Méthode d'Estimation 3D

L'estimation de la profondeur (Z) et de la position latérale (X) est réalisée sans LiDAR, en utilisant uniquement la caméra (Mono-camera 3D estimation) :

1. **Détection 2D :** Segmentation de l'objet via le réseau de neurones (ResNet-UNet).
2. **Géométrie Pinhole :** Utilisation des relations de triangles semblables (Thalès) basées sur la focale de la caméra et la taille réelle moyenne des objets.
    * $Z = (f_y \times H_{reel}) / H_{pixel}$
    * $X = (u - c_x) \times Z / f_x$
3. **Hypothèse de sol plat :** On suppose que le bas de la bounding box touche le sol. La hauteur de la caméra est fixe (Y ≈ 1.65m), ce qui permet de valider la cohérence des prédictions.

## Crédits et Références

Ce projet s'inspire fortement du travail réalisé par **usuyama** pour l'implémentation de l'architecture du modèle (ResNet-UNet).

* Dépôt original : [https://github.com/usuyama/pytorch-unet](https://github.com/usuyama/pytorch-unet)

## Auteurs

Projet réalisé dans le cadre du cours d'Intelligence Artificielle Embarquée.

* **Asdjad BAKARY**
* **Zimeng JIANG**