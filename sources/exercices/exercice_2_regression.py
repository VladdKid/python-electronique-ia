# %% [markdown]
# # Exercice 2 — Régression : MAE, RMSE et R² écrits à la main, puis confrontés
#
# **Maîtrise de la régression linéaire — Master électronique, séance de travaux dirigés**
#
# [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/exercice_2_regression.ipynb)
# [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices/exercice_2_regression.ipynb)
#
# **Consigne.** Le diaporama affiche trois lignes de résultats. Vous ne les recopiez pas :
# vous codez les trois métriques **en numpy pur**, puis vous les confrontez à
# `sklearn.metrics` ligne par ligne. Un chiffre que vous ne savez pas écrire vous-même ne
# vous appartient pas.
#
# **Rendu.** Un tableau 3 × 3 (droite, 1/ln R, naïf) × (MAE, RMSE, R²), les deux nuages de
# résidus, trois phrases de commentaire.
#
# **Le chemin, cellule par cellule.**
#
# | Étape | Ce que vous faites | Ce que vous devez voir |
# |---|---|---|
# | 1 | Charger `calibration_thermistance.csv`, tracer T en fonction de R | La nuée est courbée : une droite ne suffira pas |
# | 2 | `LinearRegression` sur R seul | `coef_` et `intercept_`, minuscules |
# | 3 | Écrire `mae()`, `rmse()`, `r2()` en numpy | Pas une ligne de `sklearn.metrics` |
# | 4 | Confronter avec la bibliothèque | Écart = 0, sinon votre formule est fausse |
# | 5 | Recommencer avec x = 1/ln(R) | La MAE s'effondre : c'est la physique qui paie |
# | 6 | Tracer les résidus des deux modèles | L'un a une forme, l'autre non |
#
# **Les quatre mots qui comptent ici.**
# **Résidu** = ce qui reste entre la prédiction et la mesure, `y − ŷ`. **MAE** = valeur
# absolue moyenne du résidu, dans l'unité de la grandeur (°C). **RMSE** = racine carrée de
# la moyenne des carrés, dans la même unité, mais plus sévère avec les gros écarts.
# **R²** = la fraction de la variance que le modèle explique ; il ne se lit qu'en
# comparaison avec le **modèle naïf**, qui prédit la moyenne et ne peut pas faire semblant.

# %% [markdown]
# ## Utilisation en ligne (Google Colab)
#
# Dans Colab, exécutez d'abord la cellule suivante : elle télécharge le dépôt du cours,
# puis s'y place, pour que `data/calibration_thermistance.csv` se trouve.
# En local ou sur Binder, la cellule ne fait rien.

# %%
import os  # manipulation des chemins et du dossier courant
import subprocess  # lance la commande git clone
import sys  # permet de détecter l'environnement Colab

DEPOT = "https://github.com/VladdKid/python-electronique-ia.git"  # adresse publique du cours
DOSSIER = "python-electronique-ia"  # dossier local créé par le clone

if "google.colab" in sys.modules and not os.path.isdir("data"):  # uniquement Colab, si les données manquent
    if not os.path.isdir(DOSSIER):  # évite de cloner deux fois
        subprocess.run(["git", "clone", "--depth", "1", DEPOT, DOSSIER], check=True)  # télécharge le cours
    os.chdir(DOSSIER)  # se place à la racine du dépôt cloné

# %% [markdown]
# ## Mise en place
#
# Une seule cellule d'imports pour tout le notebook, pour qu'elle ne casse pas à la
# relecture. Les trois métriques de la bibliothèque sont importées tout de suite : elles ne
# servent qu'à **vérifier** les vôtres, jamais à les remplacer.

# %%
import numpy as np  # résidus, moyennes, racines
import pandas as pd  # lecture du CSV, tableau de synthèse
import matplotlib.pyplot as plt  # nuage de points, courbe, résidus

from sklearn.model_selection import train_test_split  # découpage reproductible
from sklearn.linear_model import LinearRegression  # la droite des moindres carrés
from sklearn.preprocessing import PolynomialFeatures  # degrés 2 et 3, pour la 4e ligne
from sklearn.pipeline import make_pipeline  # attaches le développement et la droite
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score  # la vérification


def controle(nom, obtenu, attendu):
    """Compare votre valeur au repère mesuré sur ce fichier avec la graine de la séance."""
    if obtenu is None:  # vous n'avez pas encore remplacé None par votre calcul
        print(f"• {nom} : pas encore calculé. Repère de la séance : {attendu}")
        return False
    ok = obtenu == attendu  # comparaison exacte, repères arrondis à 4 décimales
    print(f"{'[OK]      ' if ok else '[à revoir]'} {nom} : vous {obtenu} | repère {attendu}")
    return ok


def fr(valeur, decimales=4):
    """Écrit un nombre à la française : virgule décimale."""
    return f"{valeur:.{decimales}f}".replace(".", ",")


def pret(*noms):
    """Vrai si toutes les variables existent — évite les plantages en cours de route."""
    return all(nom in globals() for nom in noms)


def valeur(calcule):
    """Exécute votre calcul ; renvoie None tant qu'il n'est pas écrit, au lieu de planter.

    Usage : valeur(lambda: round(float(mae(Tv, pred)), 4)).
    """
    try:  # votre fonction peut être vide, ou dépendre d'une variable non créée
        return calcule()  # si tout est en place, on renvoie le nombre attendu
    except Exception:  # pas encore : le contrôle affichera le repère de la séance
        return None

# %% [markdown]
# ## 1. Charger et regarder la courbure

# %%
thermistance = pd.read_csv("data/calibration_thermistance.csv")  # la table de la figure de calibration
print("forme de la table :", thermistance.shape)  # 150 lignes, 2 colonnes
thermistance.describe().round(2)  # R sur cinq ordres de grandeur, T de −20 à 85 °C

# %%
controle("nombre de points", None if not pret("thermistance") else int(thermistance.shape[0]), 150)

# %%
plt.figure(figsize=(7.2, 3.8))  # T en fonction de R, bruts
plt.scatter(thermistance["resistance_ohm"], thermistance["temperature_C"], s=18)  # pas de transformation
plt.xlabel("résistance mesurée (Ω)")  # la grandeur électrique
plt.ylabel("température de consigne (°C)")  # la grandeur qu'on veut retrouver
plt.title("La nuée est courbée : R couvre cinq ordres de grandeur")  # ce que l'œil doit voir
plt.show()  # affiche

# %% [markdown]
# **Question 1 — à répondre par écrit.** Pourquoi une droite tracée sur ces points bruts
# laisse-t-elle des résidus structurés ? Répondez avec l'échelle de R en argument, pas avec
# « le modèle est trop simple ».

# %% [markdown]
# ## 2. Découper, puis ajuster la droite
#
# Le découpage est le même que celui des figures du diaporama : un quart en test, graine 42.

# %%
R = thermistance[["resistance_ohm"]].to_numpy(float)  # (150, 1) : deux dimensions, la bibliothèque l'exige
T = thermistance["temperature_C"].to_numpy(float)  # (150,) : une dimension

indices_app, indices_test = train_test_split(  # découpe sur les indices
    np.arange(len(R)), test_size=0.25, random_state=42  # graine des figures : 42
)
Ra, Ta, Rv, Tv = R[indices_app], T[indices_app], R[indices_test], T[indices_test]

# %%
controle("points d'apprentissage", len(Ra), 112)
controle("points de test", len(Rv), 38)

# %%
droite = None  # TODO : LinearRegression().fit(Ra, Ta) — une seule variable, aucune normalisation
coef_droite = None  # TODO : round(float(np.ravel(droite.coef_)[0]), 6) — la pente, très petite
b0_droite = None  # TODO : round(float(droite.intercept_), 4) — sans [0] : ici intercept_ est un scalaire
pred_droite = None  # TODO : droite.predict(Rv) — sur le test uniquement

# %%
controle("coef_ de la droite", coef_droite, -0.001531)
controle("intercept_ de la droite", b0_droite, 55.1705)

# %% [markdown]
# ## 3. Écrire les trois métriques vous-mêmes
#
# C'est le cœur de l'exercice. Trois fonctions, chacune en une ou deux lignes de numpy.
# Les formules, dans l'ordre :
#
# - **MAE** = moyenne des \|résidus\|
# - **RMSE** = racine carrée de la moyenne des résidus **au carré**
# - **R²** = 1 − (somme des résidus au carré) / (somme des écarts à la **moyenne de y**)
#
# Le dénominateur de R² est la variance du vrai `y` multipliée par `n` : c'est pour cela
# qu'il faut `np.mean(y_vrai)` et non une prédiction.

# %%
def mae(y_vrai, y_pred):
    """Erreur absolue moyenne, dans l'unité de y : moyenne des \|résidus\|."""
    # TODO : residu = y_vrai - y_pred, puis return float(np.mean(np.abs(residu)))
    return None


def rmse(y_vrai, y_pred):
    """Racine de l'erreur quadratique moyenne, dans l'unité de y."""
    # TODO : return float(np.sqrt(np.mean((y_vrai - y_pred) ** 2)))
    return None


def r2(y_vrai, y_pred):
    """Fraction de variance expliquée : 1 − SS_res / SS_tot."""
    # TODO : ss_res = np.sum((y_vrai - y_pred) ** 2)
    # TODO : ss_tot = np.sum((y_vrai - np.mean(y_vrai)) ** 2)   <- la moyenne du VRAI y
    # TODO : return float(1 - ss_res / ss_tot)
    return None

# %% [markdown]
# Vérifiez d'abord vos fonctions sur un cas que vous pouvez calculer de tête :
# résidus ` −1, +1, +2, +2 `. Votre MAE doit donner 1,5, votre RMSE environ 1,5811 et votre
# R² 0,5238 — les trois sont cohérents, et MAE ≠ RMSE, ce qui est tout l'objet de la
# distinction.

# %%
res_y = np.array([0.0, 1.0, 3.0, 6.0])  # quatre mesures
res_p = np.array([1.0, 0.0, 1.0, 4.0])  # quatre prédictions, donc résidus −1, +1, +2, +2

# %%
if pret("mae"):
    print("test de vos fonctions → MAE", valeur(lambda: mae(res_y, res_p)),
          "| RMSE", valeur(lambda: rmse(res_y, res_p)),
          "| R²", valeur(lambda: r2(res_y, res_p)))
    print("Attendu de tête : MAE 1,5 | RMSE 1,5811 | R² 0,5238")
else:
    print("Fonctions non écrites : mae/rmse/r2 rendent None.")

controle("MAE sur le cas de tête", valeur(lambda: round(float(mae(res_y, res_p)), 4)), 1.5)
controle("RMSE sur le cas de tête", valeur(lambda: round(float(rmse(res_y, res_p)), 4)), 1.5811)
controle("R² sur le cas de tête", valeur(lambda: round(float(r2(res_y, res_p)), 4)), 0.5238)

# %% [markdown]
# ## 4. Confronter avec la bibliothèque
#
# Trois comparaisons, un seul chiffre attendu à chaque fois : **0**. Si l'écart n'est pas
# nul, ce n'est pas scikit qui s'est trompé.

# %%
mae_main = valeur(lambda: float(mae(Tv, pred_droite)))
rmse_main = valeur(lambda: float(rmse(Tv, pred_droite)))
r2_main = valeur(lambda: float(r2(Tv, pred_droite)))

if mae_main is not None and pred_droite is not None:
    print(f"la vôtre   : MAE {fr(mae_main)} | RMSE {fr(rmse_main)} | R² {fr(r2_main)}")
    print(f"scikit     : MAE {fr(mean_absolute_error(Tv, pred_droite))} | "
          f"RMSE {fr(root_mean_squared_error(Tv, pred_droite))} | R² {fr(r2_score(Tv, pred_droite))}")
    print(f"écart      : {abs(mae_main - mean_absolute_error(Tv, pred_droite)):.1e}")
else:
    print("Étapes 2 et 3 incomplètes : écrivez la droite, puis mae / rmse / r2, avant de confronter.")

# %%
controle("MAE de la droite, écrite à la main",
         valeur(lambda: round(float(mae(Tv, pred_droite)), 4)), 12.0888)
controle("RMSE de la droite, écrite à la main",
         valeur(lambda: round(float(rmse(Tv, pred_droite)), 4)), 13.468)
controle("R² de la droite, écrit à la main",
         valeur(lambda: round(float(r2(Tv, pred_droite)), 4)), 0.7511)

# %% [markdown]
# **Attention à l'écriture ancienne.** Beaucoup de tutoriels écrivent
# `mean_squared_error(y, p, squared=False)` pour obtenir la RMSE. Ce mot-clé est
# déprécié : prenez `root_mean_squared_error`, ou `np.sqrt(mean_squared_error(...))`.

# %% [markdown]
# ## 5. Laisser la physique choisir la variable
#
# Un capteur NTC suit `T = A / ln(R) + B`. On ne change pas le modèle, on change
# **l'entrée** : on régresse T sur `1 / ln(R)` avec la même droite.

# %%
entree_phys = None  # TODO : 1.0 / np.log(Ra) au lieu de Ra — une seule expression

# %%
if entree_phys is not None:
    modele_phys = LinearRegression().fit(entree_phys, Ta)  # la même classe, une autre entrée
    pred_phys = modele_phys.predict(1.0 / np.log(Rv))  # même transformation sur le test
    print("coef_ :", fr(float(np.ravel(modele_phys.coef_)[0]), 4), "| intercept_ :", fr(float(modele_phys.intercept_), 4))
else:
    print("Étape 5 non engagée : construisez entree_phys = 1 / ln(Ra).")

# %% [markdown]
# La ligne `PolynomialFeatures(3)` est donnée : elle sert de point de milieu entre la
# droite et la formule physique, pour qu'aucun des deux ne paraisse miraculeux.

# %%
poly3 = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(Ra, Ta)  # degrés 1, 2, 3
pred_poly = poly3.predict(Rv)  # la même droite, sur trois colonnes développées

naif = LinearRegression().fit(Ra, Ta * 0 + Ta.mean())  # prédit la moyenne : le plancher à battre

# %%
lignes = []  # une ligne par modèle
for nom, pred in [("droite sur R", pred_droite), ("droite sur 1/ln R", None), ("polynôme degré 3", pred_poly), ("naïf (moyenne)", naif.predict(Rv))]:
    if pred is None:
        lignes.append({"modèle": nom, "MAE": None, "RMSE": None, "R²": None})  # à remplir à l'étape 5
        continue
    lignes.append({"modèle": nom,
                   "MAE": round(float(mean_absolute_error(Tv, pred)), 4),
                   "RMSE": round(float(root_mean_squared_error(Tv, pred)), 4),
                   "R²": round(float(r2_score(Tv, pred)), 4)})

tableau = pd.DataFrame(lignes)  # le rendu demandé : 3 colonnes de métriques
tableau

# %%
controle("MAE du modèle physique", None, 0.793)  # TODO : remplacez None par round(float(mae(Tv, pred_phys)), 4)
controle("RMSE du modèle physique", None, 0.9172)  # TODO : idem avec rmse
controle("R² du modèle physique", None, 0.9988)  # TODO : idem avec r2

# %%
controle("MAE du polynôme degré 3", None if not pret("pred_poly") else round(float(mean_absolute_error(Tv, pred_poly)), 4), 4.1646)
controle("R² du polynôme degré 3", None if not pret("pred_poly") else round(float(r2_score(Tv, pred_poly)), 4), 0.9675)
controle("MAE du modèle naïf", None if not pret("naif") else round(float(mean_absolute_error(Tv, naif.predict(Rv))), 4), 23.9344)
controle("R² du modèle naïf", None if not pret("naif") else round(float(r2_score(Tv, naif.predict(Rv))), 4), -0.0223)
controle("écart-type de T sur tout le fichier", None if not pret("T") else round(float(T.std()), 4), 26.1575)

# %% [markdown]
# ## 6. Les résidus, pas seulement les chiffres

# %%
if pred_droite is not None and "pred_phys" in globals():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)  # deux panneaux côte à côte
    axes[0].axhline(0, color="k", lw=1)  # zéro résidu
    axes[0].scatter(Rv[:, 0], Tv - pred_droite, s=18)  # résidus de la droite naïve
    axes[0].set_title("Résidus de la droite sur R : une forme")  # le U est visible
    axes[0].set_xlabel("résistance (Ω)")  # l'abscisse
    axes[1].axhline(0, color="k", lw=1)  # zéro résidu
    axes[1].scatter(Rv[:, 0], Tv - pred_phys, s=18)  # résidus du modèle physique
    axes[1].set_title("Résidus sur 1/ln R : du bruit")  # plus de structure
    axes[1].set_xlabel("résistance (Ω)")  # la même abscisse
    plt.tight_layout()  # évite les chevauchements
    plt.show()  # affiche
else:
    print("Étape 5 incomplète : il faut pred_droite et pred_phys pour tracer les résidus.")

# %% [markdown]
# **Question 2 — à répondre par écrit.** Pourquoi le R² du modèle naïf est-il **négatif**
# alors que sa MAE est parfaitement finie (23,9344 °C) ? De quoi `R² < 0` est-il la preuve ?
#
# **Question 3 — à répondre par écrit.** La RMSE est toujours supérieure ou égale à la MAE.
# Dites pourquoi en une phrase, et dites dans quel cas concret les deux chiffres
# s'écartent le plus.
#
# **Question 4 — à répondre par écrit.** Le modèle physique donne R² = 0,9988. Est-ce une
# raison de supprimer le point de calibration du milieu ? Justifiez avec la MAE, pas avec R².

# %% [markdown]
# ## À retenir
#
# - **La MAE se lit en degrés, R² non.** R² est un score relatif, jamais une température.
# - **Comparez toujours à un modèle naïf.** Sans lui, R² = 0,75 ne veut rien dire.
# - **La RMSE punit les gros écarts** ; c'est le chiffre à regarder sur une chaîne de
#   mesure où un seul point catastrophique fait perdre l'étalonnage.
# - **Changer l'entrée coûte une ligne, changer le modèle coûte un poste.** La physique
#   dans `1/ln(R)` bat n'importe quel degré de polynôme.
#
# **Corrigé détaillé, avec les sorties attendues** :
# [`corriges/corrige_2_regression.ipynb`](corriges/corrige_2_regression.ipynb)
