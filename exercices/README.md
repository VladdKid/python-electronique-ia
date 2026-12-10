# Les quatre exercices de la séance — Jupyter et Google Colab

Chaque exercice est fourni **en deux exemplaires** : une version élève à trous, et un
corrigé exécuté dont toutes les sorties sont déjà visibles.

Les versions élèves s'exécutent **telles quelles**, sans rien remplir : les étapes non faites
affichent le repère attendu au lieu de planter. Un élève peut donc ouvrir le notebook, tout
lancer de bout en bout, et voir immédiatement ce qu'il lui reste à écrire.

## Ouvrir un exercice

| # | Exercice | Durée | Version élève | Corrigé |
|---|----------|-------|--------------|---------|
| 1 | Classification et matrice de confusion | 60 min · binôme | [Colab](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/exercice_1_classification.ipynb) · [Binder](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fexercice_1_classification.ipynb) | [Colab](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/corriges/corrige_1_classification.ipynb) · [Binder](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fcorriges%2Fcorrige_1_classification.ipynb) |
| 2 | Régression : MAE, RMSE, R² | 60 min · binôme | [Colab](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/exercice_2_regression.ipynb) · [Binder](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fexercice_2_regression.ipynb) | [Colab](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/corriges/corrige_2_regression.ipynb) · [Binder](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fcorriges%2Fcorrige_2_regression.ipynb) |
| 3 | Non supervisé : k-moyennes, silhouette, anomalies | 50 min · binôme | [Colab](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/exercice_3_non_supervise.ipynb) · [Binder](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fexercice_3_non_supervise.ipynb) | [Colab](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/corriges/corrige_3_non_supervise.ipynb) · [Binder](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fcorriges%2Fcorrige_3_non_supervise.ipynb) |
| 4 | Réseaux : descente à la main, puis empilement | 80 min · binôme | [Colab](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/exercice_4_reseaux.ipynb) · [Binder](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fexercice_4_reseaux.ipynb) | [Colab](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/corriges/corrige_4_reseaux.ipynb) · [Binder](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fcorriges%2Fcorrige_4_reseaux.ipynb) |

Adresse Colab générique, en remplaçant le nom du fichier :

```
https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/<nom>.ipynb
```

## Dans Colab

Exécutez d'abord la cellule **« Utilisation en ligne »** : elle clone le dépôt public et
place le notebook à sa racine, sans quoi `data/maintenance_capteurs.csv` est introuvable.
Sur Binder et en local, cette cellule ne fait rien.

## Sur votre machine

```bash
git clone https://github.com/VladdKid/python-electronique-ia.git
cd python-electronique-ia
pip install -r requirements.txt
jupyter lab
```

**Lancez Jupyter depuis la racine du dépôt**, jamais depuis `exercices/` : les chemins
`data/...` sont relatifs à la racine. Si vous obtenez
`FileNotFoundError: data/maintenance_capteurs.csv`, c'est ce point.

## Les repères, et pourquoi ils sont écrits dans le notebook

Chaque `controle("...", votre_valeur, repere)` compare votre résultat à une valeur **mesurée**
sur les CSV de ce dépôt, avec les graines de la séance :

- **découpage** : `random_state=42` ;
- **modèles** : `random_state=2026`.

Un `[OK]` signé veut dire que votre pipeline est identique à celui des figures du diaporama.
Un `[à revoir]` veut dire qu'il diffère — et l'écart se cherche dans cet ordre : le découpage,
puis la normalisation, puis le seuil, puis le modèle.

## Données utilisées

| Fichier | Lignes | Sert à |
|---------|--------|--------|
| `data/maintenance_capteurs.csv` | 1 600 · 4 capteurs · 31,25 % de défauts | exercices 1 et 4 |
| `data/calibration_thermistance.csv` | 150 points | exercices 2 et 4 |
| `data/mesures_capteur.csv` | 1 800 relevés horodatés | exercice 3 |

Régénérez les trois avec `python scripts/generer_donnees.py` ; les graines sont dans le
script, les fichiers sont stables.

## Barème et rendu

| | Poids | Attendu |
|---|-------|---------|
| Les `[OK]` | 40 % | les contrôles de l'exercice, dans le notebook exécuté |
| Les figures | 20 % | lisibles, avec titres et unités en français |
| Les questions écrites | 30 % | une réponse par question, dans le notebook, en cellule Markdown |
| La phrase d'atelier | 10 % | la décision que vous prenez avec ces chiffres |

**Rendez le fichier `.ipynb` exécuté**, pas une capture d'écran : un notebook dont les sorties
ont disparu ne se corrige pas. Les questions écrites se répondent dans le notebook.
