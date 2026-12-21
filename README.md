# Prédiction de l'équilibre de Nash en stratégies mixtes

Projet de Théorie des Jeux : Prédiction de l’équilibre de Nash en stratégies mixtes et Résolution par optimisation et prédiction par réseau de neurones
- **Partie I** : un solveur calcule l'équilibre exact d'un jeu bimatriciel `(A, B)`. Méthode finale : **Hybride MS**.
- **Partie II** : un réseau de neurones lit `A` et `B` et prédit directement `(x, y)`. Il apprend sur les équilibres calculés en Partie I.

Mesure utilisée partout : le **regret** (ou *Nash gap*) = ce que le joueur ligne gagnerait en déviant + ce que le joueur colonne gagnerait en déviant. Il vaut 0 pour un équilibre exact.

---

## Arborescence

```
nash-equilibrium-predictor-using-deep-learning/
├── common/                        jeux classique de la theorie de jeux comme dilemme du prisonier ...etc pour tester le modele
├── dataset/                       dataset generee par la partie une du solveur et utilisee dans l'entrainement de la partie 2
├── models/                        modèles entraînés (.pt), historiques, figures et CSV de résultats
├── notebooks/
│   ├── 01_exploration.ipynb       exploration du jeu de données
│   ├── 02_training.ipynb          entraînement des 5 modèles (Partie II)
│   └── 03_testing.ipynb           évaluation, tableaux et figures (Partie II)
├── part1_solver/
│   ├── __init__.py
│   ├── nash_common.py             fonctions communes : regret, vérification, génération de jeux
│   ├── solver_support.py          méthode 1 : recherche de support + résolution exacte
│   ├── solver_metaheuristic.py    méthode 2 : évolution différentielle (DE) et essaim de particules (PSO)
│   ├── solver_ms.py               méthode 3 : programme de Mangasarian et Stone
│   ├── solver_hybrid.py           méthode finale : Hybride MS (et variante Hybride DE)
│   ├── solver.py                  point d'entrée du solveur
│   ├── tests_small_games.py       tests sur les jeux connus (pile ou face, bataille des sexes...)
│   └── notebook0697313a75.ipynb   banc d'essai de la Partie I et génération du jeu de données
├── part2_nn/
│   ├── dataset.py                 chargement des jeux pour PyTorch (padding + masques)
│   ├── model.py                   réseau équivariant (EquivariantNashNet) et MLP de référence (FlatMLP)
│   └── losses.py                  pertes (distance, combinée, regret) et métriques d'évaluation
├── report/
│   └── Rapport_thj_2_finale.pdf   rapport final
├── projet_tp_thj_2.pdf            énoncé du projet
├── .gitignore
└── README.md
```

Le jeu de données (`train.npz`, `val.npz`, `test.npz`, `test_unseen_sizes.npz`) doit être placé dans un dossier `dataset/` à la racine. Les notebooks le lisent avec le chemin `../dataset`.

---

## Installation

Python 3.10 ou plus récent.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install numpy scipy nashpy torch matplotlib pandas jupyter
```

Pour entraîner sur GPU NVIDIA, installer la version de PyTorch correspondant à votre CUDA (voir https://pytorch.org). Sans GPU, tout fonctionne, mais l'entraînement est beaucoup plus long.

---

## Partie I : le solveur

### Lancer

Depuis la racine du dépôt :

```bash
python -m part1_solver.tests_small_games     # vérifie le solveur sur les jeux connus
```

Le banc d'essai complet (comparaison des méthodes, temps de calcul) et la génération du jeu de données sont dans `part1_solver/notebook0697313a75.ipynb`.

### Méthodes

| Méthode | Principe | Pourquoi elle ne suffit pas seule |
|---|---|---|
| 1. Recherche de support | essaie les supports du plus petit au plus grand et résout exactement les équations d'indifférence | le nombre de supports explose, elle atteint la limite de 3 s par jeu dès 10×10 |
| 2. DE / PSO | minimise directement le regret, sans gradient (20 000 évaluations) | s'arrête près d'un équilibre sans l'atteindre |
| 3. Mangasarian-Stone | gradient projeté sur une version pénalisée du programme, avec `ρ` = 10 → 1 000 | précision bloquée vers 1/ρ, tombe parfois sur un mauvais support |
| **Hybride MS** | la méthode 3 propose un point, puis on lit le support, on le répare (polish+), on résout exactement ; en cas d'échec, on teste les supports les plus plausibles d'abord (recherche guidée) ; jusqu'à 20 redémarrages | méthode retenue |

### Résultats

Part de jeux résolus (regret ≤ 10⁻⁶), moyenne sur les quatre familles (`random`, `zero_sum`, `planted`, `covariant_neg`), 20 jeux par famille et par taille, jeux sans équilibre pur :

| Méthode | 8×8 | 10×10 | 12×12 | 16×16 |
|---|---|---|---|---|
| **Hybride MS** | **1,00** | **1,00** | **1,00** | **0,99** |
| Hybride DE | 1,00 | 1,00 | 0,99 | 0,94 |
| Méthode 1 (support) | 1,00 | 0,71 | 0,50 | 0,46 |
| Méthode 3 + ancien polissage | 0,80 | 0,76 | 0,61 | 0,40 |
| DE seule | 0,13 | 0,03 | 0,00 | 0,00 |
| PSO seul | 0,04 | 0,03 | 0,00 | 0,00 |
| Méthode 3 seule | 0,00 | 0,00 | 0,00 | 0,00 |

Ce que montrent ces chiffres :

- **Hybride MS résout tous les jeux jusqu'à 12×12** et 99 % en 16×16 (100 % sur `random`, `zero_sum` et `planted`, 95 % sur `covariant_neg`). Ses réponses sont des équilibres exacts (regret médian de l'ordre de 10⁻¹⁶).
- La méthode 1 est parfaite jusqu'à 8×8 puis s'effondre, surtout sur `zero_sum` (0 % en 16×16).
- Les métaheuristiques seules ne dépassent pas 5 % à partir de 10×10.
- **Temps** : Hybride MS reste autour de 0,3 à 0,4 s par jeu jusqu'à 12×12, et 1,14 s en 16×16. La méthode 1 est la plus rapide en 2×2 (0,001 s) mais son temps est multiplié par 10 environ toutes les deux tailles.
- **Ce qui fait la différence** : remplacer l'ancien polissage (une seule lecture du support) par polish+ ou par la recherche guidée fait passer la réussite en 12×12 de 62,5 % à 92,5 % avec 5 redémarrages, puis à 100 % avec 20.
- Jeux rectangulaires (3×8, 6×12, 8×4, 12×8) : les deux hybrides résolvent 100 % des jeux.

### Jeu de données produit pour la Partie II

52 040 jeux, un équilibre exact par jeu (regret ≤ 10⁻⁸ au calcul, ≤ 1,8 × 10⁻⁷ après enregistrement en float32), gains complétés par des zéros jusqu'à 12×12.

| Fichier | Jeux | Tailles | Rôle |
|---|---|---|---|
| `train.npz` | 40 040 | 2 à 8 | apprentissage |
| `val.npz` | 5 000 | 2 à 8 | choix du meilleur modèle |
| `test.npz` | 5 000 | 2 à 8 | évaluation, tailles vues |
| `test_unseen_sizes.npz` | 2 000 | 9×9, 9×11, 10×10, 12×12, 3×10, 10×3, 6×12, 12×6 | tailles jamais vues |

Un seul équilibre est stocké par jeu, alors que 10,6 % des jeux en ont plusieurs. Ce point explique le choix de la perte en Partie II.

---

## Partie II : le réseau de neurones

### Modèles (`part2_nn/model.py`)

- **`EquivariantNashNet`** : chaque case `(i, j)` porte un vecteur, mis à jour à partir de la case, de la moyenne de sa ligne, de la moyenne de sa colonne et de la moyenne du jeu. Les mêmes poids servent pour toutes les cases, donc le réseau accepte **n'importe quelle taille** de jeu, et permuter les lignes du jeu permute `x` de la même façon. Sortie : un softmax masqué sur les lignes (`x`) et sur les colonnes (`y`).
- **`FlatMLP`** (référence) : met chaque jeu à 8×8, l'aplatit et passe dans un MLP. Il ne peut pas traiter de jeu plus grand que 8×8.

### Lancer

1. Placer le jeu de données dans `dataset/`.
2. Lancer `jupyter notebook` depuis la racine.
3. `notebooks/01_exploration.ipynb` : tailles, familles, équilibres purs ou mixtes, temps d'un solveur exact.
4. `notebooks/02_training.ipynb` : exécuter les cellules 1, 2, 3 puis 5. La cellule 5 entraîne les cinq modèles et saute ceux déjà présents dans `models/`. La cellule 4 est un essai facultatif.
5. `notebooks/03_testing.ipynb` : évalue tous les modèles trouvés dans `models/` et enregistre les tableaux et les figures.

### Entraînement et fonctions de perte

Réglages communs : AdamW (lr = 10⁻³, weight decay = 10⁻⁴), taux décroissant en cosinus, batchs de 256 jeux, gradient limité à une norme de 1. À chaque époque on évalue sur `val` et on garde le modèle au plus petit regret moyen. Sur une RTX 4090 Laptop, une époque prend environ 8 à 12 s.

Les trois pertes de `part2_nn/losses.py` :

- **distance** : distance L2 au carré entre la prédiction `(x, y)` et l'équilibre du label. C'est une perte supervisée classique.
- **regret** : le Nash gap `regret_ligne + regret_colonne` de la prédiction. Elle n'utilise pas le label : elle vérifie seulement que personne n'a intérêt à dévier, donc **tout équilibre valide** a une perte nulle.
- **combinée** : distance + λ × regret (λ = 1).

Les cinq modèles entraînés :

| Nom | Modèle | Paramètres | Perte | Époques |
|---|---|---|---|---|
| `equiv_distance` | équivariant, d = 64, 5 couches | 223 234 | distance | 30 |
| `equiv_combined` | équivariant, d = 64, 5 couches | 223 234 | combinée | 30 |
| `equiv_regret_small` | équivariant, d = 64, 5 couches | 223 234 | regret | 30 |
| `mlp_regret` | MLP à plat | 172 816 | regret | 30 |
| **`equiv_regret`** (final) | équivariant, d = 128, 6 couches | 1 053 314 | regret | 60 |

**La perte regret est la meilleure.** À réseau et durée égaux, elle résout 89,5 % des jeux de test à 0,05 près, contre 72,5 % pour la combinée et 53,7 % pour la distance. La raison : quand un jeu a plusieurs équilibres, la perte distance tire le réseau vers celui du label, et le réseau finit par prédire un mélange de plusieurs équilibres, qui n'en est aucun. La perte regret accepte n'importe lequel.

Pas de surapprentissage : le regret de validation reste très proche de celui d'entraînement (0,0114 contre 0,0098 pour le modèle final).

### Résultats

« @ε » = part des jeux dont le regret est au plus ε (on parle d'ε-équilibre). Test : 5 000 jeux de tailles 2 à 8. Tailles jamais vues : 2 000 jeux.

| Modèle | Regret test | @0,01 | @0,05 | @0,10 | Regret jamais vues | @0,05 jamais vues |
|---|---|---|---|---|---|---|
| Stratégie uniforme | 0,321 | 0,0 % | 0,1 % | 0,5 % | 0,299 | 0,0 % |
| `mlp_regret` | 0,147 | 0,3 % | 7,9 % | 28,5 % | impossible | impossible |
| `equiv_distance` | 0,059 | 9,2 % | 53,7 % | 82,9 % | 0,098 | 16,6 % |
| `equiv_combined` | 0,040 | 20,5 % | 72,5 % | 92,8 % | 0,077 | 29,6 % |
| `equiv_regret_small` | 0,023 | 33,8 % | 89,5 % | 98,9 % | 0,051 | 53,8 % |
| **`equiv_regret`** | **0,011** | **63,1 %** | **98,0 %** | **99,9 %** | **0,030** | **84,8 %** |

Comment lire ces résultats :

- **Équivariant contre MLP** : avec un nombre de paramètres proche et la même perte, le réseau équivariant a un regret 6 fois plus faible (0,023 contre 0,147). Mettre la symétrie dans l'architecture marche bien mieux que de la faire apprendre.
- **Modèle final** : 98,0 % des jeux de test résolus à 0,05 près, avec un regret moyen 29 fois plus faible que la stratégie uniforme.
- **Tailles jamais vues** : le regret monte doucement avec la taille, sans cassure après 8 (0,016 en taille 8, 0,030 en taille 9, 0,036 en taille 12). Le cas le plus dur est 12×12 : 62,0 % à 0,05 près, mais 96,4 % à 0,10 près. Les formes allongées 3×10 et 10×3 restent faciles (97 % à 0,05 près).
- **Par famille** : le modèle final a un regret entre 0,009 (`planted`) et 0,013 (`random`), il ne s'est donc pas spécialisé sur un type de jeu.
- **Jeux classiques** : sur le dilemme du prisonnier, pile ou face, pierre-feuille-ciseaux, la bataille des sexes, chicken et la chasse au cerf, la prédiction est un équilibre exact (regret 0,0000). Pour les jeux à plusieurs équilibres, le réseau donne l'un des équilibres purs.
- **Distance au label** : elle reste élevée (0,71 en L1 pour le modèle final) alors que le regret est faible. Le réseau trouve souvent un équilibre valide différent de celui du label, c'est pourquoi le regret est la mesure principale.

---

## Où voir les résultats

| Quoi | Où |
|---|---|
| Rapport complet, avec toutes les figures et l'analyse des deux parties | `report/Rapport_thj_2_finale.pdf` |
| Résultats de la Partie I (taux de réussite, temps, ablation) | `part1_solver/notebook0697313a75.ipynb` et chapitre « Résultats » du rapport |
| Courbes d'entraînement (regret et précision sur `val` à chaque époque) | `notebooks/02_training.ipynb`, `models/*_history.json`, `models/training_curves.png` |
| Tableau final de tous les modèles (regret, @0,01, @0,05, @0,10, distance L1) | `notebooks/03_testing.ipynb`, `models/results.csv`, `models/accuracy.csv` |
| Regret selon la taille du jeu (vues contre jamais vues) | `models/gap_by_size.png`, `models/gap_by_size.csv` |
| Distribution du regret, résultats par famille | `models/gap_histogram.png`, `models/gap_by_family.png` |
| Tailles vues contre jamais vues, par seuil | `models/accuracy_seen_vs_unseen.png` |
| Poids des modèles entraînés | `models/*.pt` (rechargeables sur CPU avec `map_location`) |
