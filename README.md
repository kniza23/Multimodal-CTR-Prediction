# 🎯 Prédiction du CTR avec un modèle hybride de Deep Learning

## 📌 Présentation du projet

Ce projet consiste à prédire la probabilité qu'un utilisateur clique sur une vidéo proposée (CTR : Click-Through Rate).

Pour réaliser cette prédiction, nous avons développé une architecture hybride de Deep Learning combinant plusieurs mécanismes complémentaires :

- **Transformer Encoder** : modélisation du comportement séquentiel de l'utilisateur.
- **Target-Aware Attention** : identification des interactions les plus pertinentes par rapport à la vidéo cible.
- **DCN-V2 (Deep & Cross Network Version 2)** : apprentissage explicite des interactions entre les caractéristiques.
- **MLP (Multi-Layer Perceptron)** : apprentissage des relations non linéaires entre les caractéristiques.

Notre approche réutilise les embeddings multimodaux préparés dans la tâche 1, puis les affine pendant l'entraînement du modèle CTR.

---

## 🏗️ Architecture globale du modèle

Le pipeline de notre modèle est présenté ci-dessous :

![Architecture du modèle CTR](images/architecture_pipeline.png)

Le fonctionnement général suit les étapes suivantes :

1. Représentation de la vidéo cible et de l'historique utilisateur.
2. Ajout des informations temporelles et positionnelles.
3. Traitement de l'historique avec le Transformer Encoder.
4. Identification des interactions pertinentes avec Target-Aware Attention.
5. Combinaison des caractéristiques (Feature Concatenation).
6. Apprentissage parallèle avec DCN-V2 et MLP.
7. Fusion des résultats et prédiction finale du CTR.

---

## 📂 1. Données utilisées

Le projet utilise le dataset **MicroLens_1M_x2**, composé principalement de quatre fichiers :

| Fichier | Description |
|---|---|
| `item_info.parquet` | Informations sur les items, embeddings multimodaux et tags |
| `train.parquet` | Données d'entraînement |
| `valid.parquet` | Données de validation |
| `test_unlabeled.parquet` | Données de test sans labels |

### Les quatre entrées du modèle

Notre modèle exploite quatre types d'informations :

| Entrée | Origine | Rôle |
|---|---|---|
| Vidéo cible | Embedding multimodal de 128 dimensions préparé dans la tâche 1, enrichi avec les tags | Représenter la vidéo pour laquelle on prédit un clic |
| Historique utilisateur | Embeddings des 50 dernières vidéos consultées, issus de la tâche 1 | Représenter les intérêts récents de l'utilisateur |
| Temps écoulé | Calculé à partir des timestamps des interactions | Prendre en compte l'ancienneté des interactions |
| Likes et views | Colonnes `likes_level` et `views_level` du dataset de la tâche 2 | Ajouter des informations statistiques complémentaires |

### Préparation des informations temporelles et statistiques

**Temps écoulé :**

Les timestamps permettent de calculer le temps écoulé entre chaque interaction de l'historique et le moment de référence de la prédiction.

Nous appliquons une transformation logarithmique avec `log1p`, puis une division par 10 afin de réduire l'échelle des grandes valeurs temporelles.

**Statistiques likes et views :**

Nous récupérons directement les colonnes `likes_level` et `views_level` du dataset, puis nous divisons leurs valeurs par 10 pour faciliter leur exploitation par le modèle.

L'historique de chaque utilisateur est limité à ses **50 dernières interactions**. Les séquences plus courtes sont complétées avec des identifiants de padding.

---

## 🔢 2. Représentation des items

Nous utilisons les embeddings multimodaux de **128 dimensions**, déjà préparés dans la tâche 1.

Ces embeddings sont chargés dans une couche `Embedding` avec `freeze=False`, ce qui permet de les affiner pendant l'entraînement du modèle CTR.

Nous utilisons également les tags des vidéos, représentés par une couche d'embedding, puis projetés dans le même espace de 128 dimensions.

La représentation finale de chaque item combine donc son embedding multimodal et les informations apportées par ses tags.

---

## 🔄 3. Transformer Encoder

L'historique des 50 dernières interactions est traité par un **Transformer Encoder**.

Avant son passage dans le Transformer, nous ajoutons :

- **Les informations positionnelles** : elles permettent de conserver l'ordre des vidéos consultées.
- **Les informations temporelles** : elles indiquent le temps écoulé depuis chaque interaction.

Le Transformer Encoder apprend ensuite les relations entre les vidéos de l'historique afin de modéliser le comportement séquentiel de l'utilisateur.

### Configuration utilisée

| Paramètre | Valeur |
|---|---|
| Dimension du modèle | 128 |
| Nombre de têtes d'attention | 4 |
| Nombre de couches Encoder | 1 |
| Dimension Feed Forward | 256 |
| Dropout | 0.2 |
| Fonction d'activation | GELU |

---

## 🎯 4. Target-Aware Attention

La **Target-Aware Attention** utilise l'embedding de la vidéo cible comme requête (*Query*) pour calculer l'importance des vidéos de l'historique.

Elle attribue davantage de poids aux interactions les plus pertinentes par rapport à la vidéo cible.

Le résultat est un **vecteur d'intérêt utilisateur**, qui représente les préférences de l'utilisateur par rapport à la vidéo proposée.

**Exemple :** si la vidéo cible concerne le sport, le mécanisme peut accorder davantage d'importance aux anciennes vidéos sportives consultées par l'utilisateur.

---

## 🔗 5. Feature Concatenation

Après le Transformer Encoder et la Target-Aware Attention, nous combinons plusieurs caractéristiques pour construire un vecteur de **516 dimensions**.

| Caractéristique | Dimension |
|---|---:|
| Embedding de la vidéo cible (`Target`) | 128 |
| Vecteur d'intérêt (`Interest`) | 128 |
| Produit élément par élément (`Target × Interest`) | 128 |
| Différence absolue (`|Target - Interest|`) | 128 |
| Statistiques likes et views | 2 |
| Dernier écart temporel | 1 |
| Longueur de l'historique | 1 |
| **Total** | **516** |

Cette étape permet de regrouper les informations importantes dans un seul vecteur avant de les transmettre aux deux branches du modèle.

---

## 🧠 6. Branches complémentaires : DCN-V2 et MLP

Le vecteur de 516 dimensions est envoyé vers deux branches parallèles.

### A. DCN-V2 — Deep & Cross Network Version 2

DCN-V2 est utilisé pour apprendre explicitement les interactions entre les différentes caractéristiques.

Il permet notamment de capturer les relations entre la vidéo cible, les intérêts de l'utilisateur et les statistiques.

**Configuration :**
- Nombre de couches Cross : 2
- Rang : 64
- Dropout : 0.2

### B. MLP — Multi-Layer Perceptron

Le MLP est un réseau de neurones composé de plusieurs couches entièrement connectées.

Il permet d'apprendre les relations non linéaires et les combinaisons complexes entre les caractéristiques.

**Architecture utilisée :**

`516 → 128 → 64`

Les couches utilisent notamment Batch Normalization, SiLU et Dropout.

### Pourquoi utiliser les deux branches ?

Les deux branches sont complémentaires :

- **DCN-V2** apprend les interactions explicites entre les caractéristiques.
- **MLP** apprend les relations non linéaires et complexes.

Leur combinaison permet d'exploiter différents types de relations présentes dans les données.

---

## 📊 7. Fusion et prédiction finale

Les sorties des deux branches sont concaténées :

| Branche | Dimension |
|---|---:|
| DCN-V2 | 516 |
| MLP | 64 |
| **Vecteur fusionné** | **580** |

Une couche linéaire transforme ensuite ce vecteur en un score (*logit*).

Enfin, nous appliquons une fonction **Sigmoïde** pour obtenir une probabilité comprise entre 0 et 1 :

- Une probabilité proche de 1 indique une forte probabilité de clic.
- Une probabilité proche de 0 indique une faible probabilité de clic.

---

## ⚙️ 8. Entraînement du modèle

Les principaux paramètres d'entraînement sont :

| Paramètre | Valeur |
|---|---|
| Fonction de perte | BCEWithLogitsLoss |
| Optimiseur | AdamW |
| Scheduler | CosineAnnealingLR |
| Nombre maximal d'époques | 10 |
| Batch Size | 4096 |
| Longueur de l'historique | 50 |
| Critère de sélection | AUC de validation |
| Early Stopping | Patience = 3 |

Le meilleur modèle est sélectionné selon son AUC sur l'ensemble de validation.

---

## 📈 9. Résultats

L'évolution de l'entraînement montre une amélioration progressive des performances du modèle.

Le meilleur résultat obtenu sur l'ensemble de validation est :

| Métrique | Résultat |
|---|---:|
| **AUC de validation** | **0.8217** |
| Époque correspondante | 10 |

L'AUC (*Area Under the ROC Curve*) mesure la capacité du modèle à distinguer les exemples positifs (clics) des exemples négatifs (non-clics).

Une AUC de **0.8217** indique une bonne capacité de discrimination sur les données de validation.

---

## 🛠️ 10. Technologies utilisées

- **Python**
- **PyTorch**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **PyArrow / Parquet**
- **Google Colab**

---

## 📝 Conclusion

Ce projet propose une architecture hybride combinant la modélisation séquentielle du Transformer Encoder, l'attention ciblée de Target-Aware Attention et l'apprentissage des interactions avec DCN-V2 et MLP.

L'utilisation des embeddings multimodaux préparés dans la tâche 1, enrichis par les tags, les informations temporelles et les statistiques de likes et de vues, permet de construire une représentation plus complète du contexte utilisateur-vidéo.

Le modèle obtient une **AUC de validation de 0.8217**, montrant des résultats encourageants pour la prédiction du CTR.
