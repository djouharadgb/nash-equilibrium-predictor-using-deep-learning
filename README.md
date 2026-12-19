# Prédiction de l'équilibre de Nash en stratégies mixtes

## Le sujet en bref

Dans un jeu à deux joueurs, chaque joueur a une matrice de gains (`A` pour le joueur ligne, `B` pour le joueur colonne). Un équilibre de Nash en stratégies mixtes est un couple de distributions de probabilité `(x, y)` tel qu'aucun joueur ne gagne plus en changeant seul de stratégie.

Le projet cherche cet équilibre de deux façons :

1. **Partie I : par optimisation.** Un solveur calcule l'équilibre exact. La méthode finale s'appelle **Hybride MS**.
2. **Partie II : par réseau de neurones.** Un réseau lit `A` et `B` et donne directement `(x, y)`, en un seul passage.

Les deux parties sont liées : les équilibres exacts calculés en Partie I servent de données d'apprentissage pour la Partie II.

Une seule mesure sert partout pour juger une réponse : le **regret** (ou *Nash gap*). C'est ce que chaque joueur gagnerait en changeant seul de stratégie, additionné pour les deux joueurs. Il vaut 0 pour un équilibre exact.

## Organisation du dossier

```
.
├── README.md                      ce fichier
├── part2/                         code Python (Partie II + fonctions communes)
│   ├── requirements.txt           bibliothèques à installer
│   ├── common/
│   │   ├── games.py               création de jeux (aléatoires, jeux classiques)
│   │   └── equilibrium.py         regret, Nash gap, vérification d'un équilibre
│   ├── part2_nn/
│   │   ├── dataset.py             chargement du jeu de données (PyTorch)
│   │   ├── model.py               réseau équivariant + MLP de comparaison
│   │   ├── losses.py              pertes (distance, regret, combinée) et métriques
│   │   └── generate_dataset.py    ancien générateur (remplacé par les données de la Partie I)
│   └── notebooks/
│       ├── 01_exploration.ipynb   découverte des données
│       ├── 02_training.ipynb      entraînement des modèles (GPU conseillé)
│       ├── 02_training_gpu_cells.py  mêmes cellules en script, à coller dans le notebook
│       └── 03_testing.ipynb       évaluation, figures et tableaux de résultats
└── rapport/
    ├── rapport.pdf                rapport final
    ├── rapport.tex                source LaTeX du rapport
    ├── figs/                      figures du rapport
    └── rapport_complet.zip        rapport + figures + logos, prêts à compiler
```

## Partie I : le solveur

Le problème : si on connaissait les actions jouées par chaque joueur (le *support*), l'équilibre serait la solution d'un petit système linéaire. Toute la difficulté est de trouver ce support. Trois méthodes ont été essayées, toutes codées à la main avec numpy :

| Méthode | Idée | Limite |
|---|---|---|
| 1. Recherche de support | essayer les supports un par un et résoudre le système exactement | trop lente au-delà de 8×8 |
| 2. Métaheuristiques (DE, PSO) | minimiser directement le regret | s'arrête près d'un équilibre sans l'atteindre |
| 3. Mangasarian et Stone | programme d'optimisation résolu par gradient projeté | précision limitée, tombe parfois sur un mauvais support |

**La méthode finale, Hybride MS**, combine les deux mondes : l'optimiseur (méthode 3) indique où chercher, puis les équations d'indifférence donnent la réponse exacte. Si la première lecture du support échoue, on le répare (polish+), puis on teste les supports les plus plausibles en premier (recherche guidée). Chaque réponse est vérifiée par le regret.

Résultat : Hybride MS résout tous les jeux de test jusqu'à 12×12 et 99 % des jeux 16×16, contre 46 % pour la recherche de support seule. Le temps reste autour de 0,3 à 0,4 s par jeu jusqu'à 12×12.

Le solveur a aussi produit le **jeu de données** de la Partie II, soit 52 040 jeux avec un équilibre exact chacun :

| Fichier | Jeux | Tailles | Rôle |
|---|---|---|---|
| `train.npz` | 40 040 | 2 à 8 | apprentissage |
| `val.npz` | 5 000 | 2 à 8 | choix du meilleur modèle |
| `test.npz` | 5 000 | 2 à 8 | note finale |
| `test_unseen_sizes.npz` | 2 000 | 9 à 12, et formes allongées (3×10, 6×12...) | tailles jamais vues |

Les jeux viennent de quatre familles : `random`, `zero_sum`, `planted` et `covariant_neg`.

> Le code de la Partie I et le dossier `dataset/` ne sont pas dans ce dossier partagé. Pour lancer la Partie II, il faut copier les quatre fichiers `.npz` dans `part2/dataset/`.

## Partie II : le réseau de neurones

Le modèle principal est un **réseau équivariant par permutation** (`EquivariantNashNet` dans `model.py`) :

- chaque case `(i, j)` du jeu porte un vecteur, mis à jour à partir de la case elle-même, de la moyenne de sa ligne, de la moyenne de sa colonne et de la moyenne du jeu entier ;
- les mêmes poids servent pour toutes les cases, donc le réseau accepte **n'importe quelle taille** de jeu ;
- mélanger les lignes du jeu mélange la réponse `x` de la même façon : l'ordre des actions n'a pas de sens, et le réseau le respecte par construction.

Il est comparé à un **MLP classique** (`FlatMLP`), qui met tous les jeux à 8×8 et ne peut pas traiter des jeux plus grands.

Trois pertes sont comparées (`losses.py`) :

- **distance** : distance à l'équilibre du label ;
- **regret** : le Nash gap, sans besoin de label ;
- **combinée** : distance + regret.

### Résultats principaux

Sur 5 000 jeux de test (tailles vues) et 2 000 jeux de tailles jamais vues. « @0,05 » est la part des jeux dont le regret est au plus 0,05.

| Modèle | Regret (test) | @0,05 (test) | Regret (jamais vues) | @0,05 (jamais vues) |
|---|---|---|---|---|
| Stratégie uniforme | 0,321 | 0,1 % | 0,299 | 0,0 % |
| `mlp_regret` | 0,147 | 7,9 % | impossible | impossible |
| `equiv_distance` | 0,059 | 53,7 % | 0,098 | 16,6 % |
| `equiv_combined` | 0,040 | 72,5 % | 0,077 | 29,6 % |
| `equiv_regret_small` | 0,023 | 89,5 % | 0,051 | 53,8 % |
| **`equiv_regret` (modèle final)** | **0,011** | **98,0 %** | **0,030** | **84,8 %** |

Ce qu'il faut retenir :

- la perte **regret** est la meilleure, car un jeu peut avoir plusieurs équilibres et cette perte les accepte tous ;
- à taille et perte égales, le réseau équivariant a un regret 6 fois plus faible que le MLP ;
- le modèle final (`d=128`, 6 couches, 60 époques) résout encore 84,8 % des jeux de tailles jamais vues.

## Installation

Il faut Python 3.10 ou plus récent. Depuis le dossier `part2/` :

```bash
python -m venv .venv
source .venv/bin/activate        # sous Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Bibliothèques installées : numpy, scipy, nashpy, torch, matplotlib, pandas, jupyter.

Pour entraîner sur une carte graphique NVIDIA, installez la version de PyTorch adaptée à votre CUDA en suivant les instructions de https://pytorch.org.

## Lancer le code

1. Placer les fichiers du jeu de données dans `part2/dataset/` (`train.npz`, `val.npz`, `test.npz`, `test_unseen_sizes.npz`).
2. Ouvrir Jupyter depuis `part2/` :
   ```bash
   jupyter notebook
   ```
3. Lancer les notebooks dans l'ordre :
   - `01_exploration.ipynb` : regarde les données (tailles, familles, équilibres purs ou mixtes) et mesure le temps d'un solveur exact ;
   - `02_training.ipynb` : lancer les cellules 1, 2, 3 puis 5. La cellule 5 entraîne les cinq modèles et saute ceux déjà présents dans `models/`. La cellule 4 est un essai optionnel ;
   - `03_testing.ipynb` : évalue tous les modèles trouvés dans `models/` et produit les tableaux et figures.

Les notebooks fonctionnent aussi sans carte graphique, mais l'entraînement est alors beaucoup plus long.

## Où trouver les résultats

- **Modèles entraînés** : `part2/models/*.pt` (créés par le notebook 02, non versionnés car lourds), avec l'historique de chaque entraînement dans `*_history.json`.
- **Tableaux** : `part2/models/results.csv`, `accuracy.csv` et `gap_by_size.csv` (créés par le notebook 03).
- **Figures** : `part2/models/gap_by_size.png`, `gap_histogram.png`, `gap_by_family.png`, `training_curves.png` et `accuracy_seen_vs_unseen.png`.
- **Rapport** : `rapport/rapport.pdf`, avec toutes les explications, les résultats de la Partie I et ceux de la Partie II.
