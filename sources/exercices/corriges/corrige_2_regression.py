# %% [markdown]
# # Corrigé — Exercice 2 : régression, métriques écrites à la main
#
# Version entièrement exécutée de [`exercice_2_regression.ipynb`](../exercice_2_regression.ipynb).
# Les repères proviennent de `data/calibration_thermistance.csv`, découpage 112 / 38, graine 42.
#
# **Le résultat à retenir** : une droite sur R donne MAE = 12,09 °C ; la même droite sur
# `1/ln(R)` donne MAE = 0,79 °C. Le modèle n'a pas changé, une ligne d'entrée a changé.

# %% [markdown]
# ## Utilisation en ligne (Google Colab)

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

# %%
import numpy as np  # résidus, moyennes, racines
import pandas as pd  # lecture du CSV, tableau de synthèse
import matplotlib.pyplot as plt  # nuage de points, courbe, résidus

from sklearn.model_selection import train_test_split  # découpage reproductible
from sklearn.linear_model import LinearRegression  # la droite des moindres carrés
from sklearn.preprocessing import PolynomialFeatures  # degrés 2 et 3
from sklearn.pipeline import make_pipeline  # attaches le développement et la droite
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score  # la vérification


def controle(nom, obtenu, attendu):
    """Compare votre valeur au repère mesuré sur ce fichier avec la graine de la séance."""
    if obtenu is None:
        print(f"• {nom} : pas encore calculé. Repère de la séance : {attendu}")
        return False
    ok = obtenu == attendu
    print(f"{'[OK]      ' if ok else '[à revoir]'} {nom} : vous {obtenu} | repère {attendu}")
    return ok


def fr(valeur, decimales=4):
    """Écrit un nombre à la française : virgule décimale."""
    return f"{valeur:.{decimales}f}".replace(".", ",")

# %% [markdown]
# ## 1. Charger et regarder

# %%
thermistance = pd.read_csv("data/calibration_thermistance.csv")  # 150 points d'étalonnage
print("forme de la table :", thermistance.shape)  # (150, 2)
thermistance.describe().round(2)  # R de 456 à 57 553 Ω : cinq ordres de grandeur

# %%
controle("nombre de points", int(thermistance.shape[0]), 150)

# %%
plt.figure(figsize=(7.2, 3.8))  # la courbure, visible sans modèle
plt.scatter(thermistance["resistance_ohm"], thermistance["temperature_C"], s=18)
plt.xlabel("résistance mesurée (Ω)")  # la grandeur électrique
plt.ylabel("température de consigne (°C)")  # la grandeur voulue
plt.title("La nuée est courbée : R couvre cinq ordres de grandeur")
plt.show()  # affiche

# %% [markdown]
# ## 2. Découper, puis ajuster la droite

# %%
R = thermistance[["resistance_ohm"]].to_numpy(float)  # (150, 1) : deux dimensions
T = thermistance["temperature_C"].to_numpy(float)  # (150,) : une dimension

indices_app, indices_test = train_test_split(  # le découpage des figures du diaporama
    np.arange(len(R)), test_size=0.25, random_state=42  # graine 42 pour le découpage
)
Ra, Ta, Rv, Tv = R[indices_app], T[indices_app], R[indices_test], T[indices_test]

controle("points d'apprentissage", len(Ra), 112)
controle("points de test", len(Rv), 38)

# %%
droite = LinearRegression().fit(Ra, Ta)  # une variable : aucune normalisation utile
coef_droite = round(float(np.ravel(droite.coef_)[0]), 6)  # −0,001531 °C par ohm
b0_droite = round(float(droite.intercept_), 4)  # 55,1705 °C — intercept_ est un scalaire ici
pred_droite = droite.predict(Rv)  # sur le test uniquement

controle("coef_ de la droite", coef_droite, -0.001531)
controle("intercept_ de la droite", b0_droite, 55.1705)

# %% [markdown]
# **L'intercept_ ne se lit pas.** 55,17 °C serait la température pour R = 0 Ω, c'est-à-dire
# un capteur en court-circuit, hors du domaine mesuré (456 à 57 553 Ω). Une constante de
# droite n'a de sens que dans la zone où l'on a des points.
#
# **Le piège d'exécution de cette étape.** Avec une seule variable et une seule cible,
# `coef_` est un tableau de taille 1 — donc `coef_[0]` — mais `intercept_` est un **scalaire**
# : `intercept_[0]` lève `IndexError: invalid index to scalar variable`. Écrivez
# `float(droite.intercept_)`, ou `float(np.ravel(droite.intercept_)[0])` pour une écriture
# unique qui marche aussi en multi-sortie.

# %% [markdown]
# ## 3. Les trois métriques, en numpy pur

# %%
def mae(y_vrai, y_pred):
    """Erreur absolue moyenne : dans l'unité de y, insensible à la signe."""
    residu = np.asarray(y_vrai, float) - np.asarray(y_pred, float)  # ce qui reste
    return float(np.mean(np.abs(residu)))  # moyenne des distances, sans carré


def rmse(y_vrai, y_pred):
    """Racine de l'erreur quadratique moyenne : same unité, plus sévère."""
    residu = np.asarray(y_vrai, float) - np.asarray(y_pred, float)  # ce qui reste
    return float(np.sqrt(np.mean(residu ** 2)))  # le carré écrase, la racine redonne l'unité


def r2(y_vrai, y_pred):
    """Fraction de variance expliquée, comparée à « prédire la moyenne de y »."""
    residu = np.asarray(y_vrai, float) - np.asarray(y_pred, float)  # votre erreur
    ss_res = float(np.sum(residu ** 2))  # somme des carrés des résidus
    ss_tot = float(np.sum((y_vrai - np.mean(y_vrai)) ** 2))  # autour du VRAI y, pas d'une prédiction
    return 1.0 - ss_res / ss_tot  # 1 = parfait, 0 = aussi bien que la moyenne, < 0 = pire

# %%
res_y = np.array([0.0, 1.0, 3.0, 6.0])  # quatre mesures
res_p = np.array([1.0, 0.0, 1.0, 4.0])  # résidus : −1, +1, +2, +2

print(f"cas de tête → MAE {fr(mae(res_y, res_p))} | RMSE {fr(rmse(res_y, res_p))} | R² {fr(r2(res_y, res_p))}")
controle("MAE sur le cas de tête", round(mae(res_y, res_p), 4), 1.5)
controle("RMSE sur le cas de tête", round(rmse(res_y, res_p), 4), 1.5811)
controle("R² sur le cas de tête", round(r2(res_y, res_p), 4), 0.5238)

# %% [markdown]
# **Pourquoi RMSE > MAE ici.** Les résidus valent 1, 1, 2, 2. La MAE les moyenne
# simplement : 1,5. La RMSE met les 2 au carré (4), donc ils pèsent quatre fois plus avant
# la moyenne ; la racine ne suffisait pas à annuler cet écrasement. **Retenez l'inégalité :
# RMSE ≥ MAE, toujours**, avec égalité seulement si tous les résidus ont la même valeur
# absolue.

# %% [markdown]
# ## 4. Confrontation avec la bibliothèque

# %%
print(f"la vôtre   : MAE {fr(mae(Tv, pred_droite))} | RMSE {fr(rmse(Tv, pred_droite))} | R² {fr(r2(Tv, pred_droite))}")
print(f"scikit     : MAE {fr(mean_absolute_error(Tv, pred_droite))} | "
      f"RMSE {fr(root_mean_squared_error(Tv, pred_droite))} | R² {fr(r2_score(Tv, pred_droite))}")
print(f"plus grand écart entre vos trois fonctions et scikit : "
      f"{max(abs(mae(Tv, pred_droite) - mean_absolute_error(Tv, pred_droite)), abs(rmse(Tv, pred_droite) - root_mean_squared_error(Tv, pred_droite)), abs(r2(Tv, pred_droite) - r2_score(Tv, pred_droite))):.1e}")

# %%
controle("MAE de la droite, écrite à la main", round(mae(Tv, pred_droite), 4), 12.0888)
controle("RMSE de la droite, écrite à la main", round(rmse(Tv, pred_droite), 4), 13.468)
controle("R² de la droite, écrit à la main", round(r2(Tv, pred_droite), 4), 0.7511)

# %% [markdown]
# **Le mot-clé `squared=False` est mort.** `mean_squared_error(Tv, p, squared=False)` rend
# un avertissement depuis scikit-learn 1.2 et disparaîtra. Deux écritures vivantes :
# `root_mean_squared_error(Tv, p)`, ou `np.sqrt(mean_squared_error(Tv, p))`.

# %% [markdown]
# ## 5. Laisser la physique choisir l'entrée
#
# Un NTC suit `R = R0 · exp(B(1/T − 1/T0))`, donc `T ≈ A / ln(R) + B`. On garde
# `LinearRegression` et on change **ce qu'on lui donne**.

# %%
phys = LinearRegression().fit(1.0 / np.log(Ra), Ta)  # régression linéaire SUR 1/ln(R)
pred_phys = phys.predict(1.0 / np.log(Rv))  # la même transformation sur le test
coef_phys = round(float(np.ravel(phys.coef_)[0]), 4)  # ≈ 1846,8
b0_phys = round(float(phys.intercept_), 4)  # ≈ −176,3

print(f"modèle physique : T ≈ {fr(coef_phys, 1)} / ln(R) {'−' if b0_phys < 0 else '+'} {fr(abs(b0_phys), 1)}")
controle("coef_ du modèle physique", coef_phys, 1846.8167)
controle("intercept_ du modèle physique", b0_phys, -176.3138)

# %%
controle("MAE du modèle physique", round(mae(Tv, pred_phys), 4), 0.793)
controle("RMSE du modèle physique", round(rmse(Tv, pred_phys), 4), 0.9172)
controle("R² du modèle physique", round(r2(Tv, pred_phys), 4), 0.9988)

# %%
poly3 = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(Ra, Ta)  # degré 3 sur R brut
pred_poly = poly3.predict(Rv)  # le point de milieu

naif = LinearRegression().fit(Ra, Ta * 0 + Ta.mean())  # prédit la moyenne d'apprentissage
pred_naif = naif.predict(Rv)  # le plancher

print(f"MAE naïve {fr(mae(Tv, pred_naif))} °C contre un écart-type de T de {fr(T.std())} °C")
controle("MAE du polynôme degré 3", round(mae(Tv, pred_poly), 4), 4.1646)
controle("RMSE du polynôme degré 3", round(rmse(Tv, pred_poly), 4), 4.8636)
controle("R² du polynôme degré 3", round(r2(Tv, pred_poly), 4), 0.9675)
controle("MAE du modèle naïf", round(mae(Tv, pred_naif), 4), 23.9344)
controle("RMSE du modèle naïf", round(rmse(Tv, pred_naif), 4), 27.2958)
controle("R² du modèle naïf", round(r2(Tv, pred_naif), 4), -0.0223)
controle("écart-type de T sur tout le fichier", round(float(T.std()), 4), 26.1575)

# %% [markdown]
# ## Le tableau rendu

# %%
tableau = pd.DataFrame([  # une ligne par modèle, trois colonnes de métriques
    {"modèle": "droite sur R", "MAE": round(mae(Tv, pred_droite), 4),
     "RMSE": round(rmse(Tv, pred_droite), 4), "R²": round(r2(Tv, pred_droite), 4)},
    {"modèle": "droite sur 1/ln R", "MAE": round(mae(Tv, pred_phys), 4),
     "RMSE": round(rmse(Tv, pred_phys), 4), "R²": round(r2(Tv, pred_phys), 4)},
    {"modèle": "polynôme degré 3", "MAE": round(mae(Tv, pred_poly), 4),
     "RMSE": round(rmse(Tv, pred_poly), 4), "R²": round(r2(Tv, pred_poly), 4)},
    {"modèle": "naïf (la moyenne)", "MAE": round(mae(Tv, pred_naif), 4),
     "RMSE": round(rmse(Tv, pred_naif), 4), "R²": round(r2(Tv, pred_naif), 4)},
])
tableau

# %% [markdown]
# **Lecture en une ligne chacun.**
#
# - **Droite sur R : MAE 12,09 °C.** Inutilisable pour un étalonnage ; l'erreur fait la
#   moitié de l'amplitude totale.
# - **Polynôme degré 3 : MAE 4,16 °C.** Quatre fois mieux sans rien comprendre au capteur —
#   mais il s'effondre hors domaine, entre 456 et 57 553 Ω.
# - **Droite sur 1/ln R : MAE 0,79 °C.** Meilleur que le polynôme avec **deux paramètres**
#   au lieu de quatre, et il extrapole correctement.
# - **Naïf : MAE 23,93 °C, R² −0,0223.** Le plancher. Sans lui, 0,7511 ne veut rien dire.

# %% [markdown]
# ## 6. Les résidus

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)  # deux panneaux
for ax, pred, titre in [(axes[0], pred_droite, "Résidus de la droite sur R : une forme"),
                        (axes[1], pred_phys, "Résidus sur 1/ln R : du bruit")]:
    ax.axhline(0, color="k", lw=1)  # zéro résidu
    ax.scatter(Rv[:, 0], Tv - pred, s=18)  # l'erreur en fonction de R
    ax.set_title(titre)  # ce qu'il faut regarder
    ax.set_xlabel("résistance (Ω)")  # l'abscisse commune
    ax.set_ylabel("T mesurée − T prédite (°C)")  # le résidu
plt.tight_layout()  # évite les chevauchements
plt.show()  # affiche

# %% [markdown]
# À gauche, les résidus dessinent un **U** : la droite est systématiquement trop haute aux
# deux extrémités et trop basse au milieu. Une forme dans les résidus = un modèle mal
# formulé. À droite, plus de forme : un nuage plat autour de zéro, ce qui est le seul
# aspect que l'on veut voir.

# %% [markdown]
# ## Réponses aux questions écrites
#
# **1. Pourquoi la droite sur R brute laisse-t-elle des résidus structurés ?**
# Parce que R couvre cinq ordres de grandeur (456 à 57 553 Ω) sur un axe **linéaire** :
# 99 % des points tiennent dans les 15 % de droite du graphique, et la droite ajustée est
# tirée par la queue. La relation physique est exponentielle inverse, donc courbe dans ces
# coordonnées. Ce n'est pas « le modèle est trop simple » : c'est que la variable n'est pas
# celle qui rend la relation droite.
#
# **2. Pourquoi R² < 0 alors que la MAE est finie ?**
# La MAE est une moyenne de distances : elle est toujours positive et finie, même pour une
# prédiction absurde. R² est **relatif** : `1 − SS_res/SS_tot`. Prédire la moyenne donne déjà
# `SS_tot` comme erreur, donc R² = 0 ; le naïf ici est ajusté sur 112 points et prédit leur
# moyenne, mais la variance de calcul se fait sur les 38 points de test, où `SS_res` dépasse
# `SS_tot`. **R² < 0 prouve une seule chose : vous êtes moins bon que la moyenne.**
#
# **3. Pourquoi RMSE ≥ MAE, toujours ?**
# Parce que `√(mean(e²)) ≥ mean(|e|)` (inégalité de Jensen / QAM ≥ AM). L'écart est nul si
# tous les résidus ont la même valeur absolue, et grand quand **quelques-uns sont énormes**.
# Concrètement : un capteur qui dérape une fois sur 150. Sur 38 points de test, un seul
# résidu de 40 °C fait bondir la RMSE bien plus que la MAE — c'est le chiffre à surveiller
# sur une chaîne d'étalonnage, où un point faux ruine toute la table.
#
# **4. R² = 0,9988 : faut-il supprimer le point du milieu ?**
# Non. **On ne supprime jamais un point au motif qu'un score est haut.** R² est déjà
# quasi-parfait, donc le point n'abîme rien ; et son utilité est de tenir la courbure au
# milieu de la plage, là où l'appareil travaille le plus. Ce qui justifierait une étude :
# un résidu de plusieurs degrés avec les voisins d'accord — donc la MAE et le résidu,
# jamais le R².

# %% [markdown]
# ## À retenir
#
# - **MAE et RMSE sont dans l'unité du capteur ; R² ne dit rien d'une température.**
# - **Un modèle naïf accompagne chaque chiffre**, sinon le score ne veut rien dire.
# - **Une forme dans les résidus condamne la formulation**, pas la bibliothèque.
# - **Une ligne de physique (`1/ln(R)`) bat quatre degrés de polynôme.**
