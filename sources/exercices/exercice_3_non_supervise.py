# %% [markdown]
# # Exercice 3 — Non supervisé : trois groupes, et un nom pour chacun
#
# **Regroupement et détection d'anomalies — Master électronique, séance de travaux dirigés**
#
# [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/exercice_3_non_supervise.ipynb)
# [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices/exercice_3_non_supervise.ipynb)
#
# **Consigne.** Le code tient en cinq lignes. L'exercice est dans ce que vous écrivez
# autour : la **méthode** pour choisir k, et le **nom** de chaque groupe. Un
# `KMeans(n_clusters=4)` sans justification ne prouve rien.
#
# **Rendu.** Courbe du coude, courbe de silhouette, tableau des centroïdes
# **déstandardisés**, deux phrases par groupe, rappel et précision d'IsolationForest.
#
# **Le chemin, cellule par cellule.**
#
# | Étape | Ce que vous faites | Ce que vous devez voir |
# |---|---|---|
# | 1 | Charger `mesures_capteur.csv`, garder les 4 grandeurs, standardiser sur l'apprentissage | σ de la tension = 0,008 : sans scaler, cette colonne ne pèse rien |
# | 2 | `KMeans` pour k = 2 à 8, enregistrer `inertia_` | La chute s'arrête net après k = 4 |
# | 3 | `silhouette_score` sur 900 relevés | Maximum à k = 4, et il faut justifier le 900 |
# | 4 | centroïdes **en unités réelles** | Un groupe à 48,24 mA contre 12 mA ailleurs |
# | 5 | Nommer chaque groupe en une phrase, avec son effectif | 462 / 455 / **4** / 429 |
# | 6 | `IsolationForest` sur le courant seul, contre les relevés > 40 mA | Rappel 100 %, précision 28,57 % |
#
# **Les quatre mots qui comptent ici.** **Centroïde** = le point milieu d'un groupe.
# **Inertie** = somme des carrés des distances à son centroïde ; elle ne peut que baisser
# quand k augmente, donc elle ne choisit pas k toute seule. **Silhouette** = à quel point
# chaque relevé est mieux dans son groupe que dans le voisin, entre −1 et 1 ; c'est elle qui
# choisit k. **Contamination** = la fraction d'anomalies que vous annoncez à l'avance.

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
import numpy as np  # compteurs, masques, tri chronologique
import pandas as pd  # lecture du CSV avec dates
import matplotlib.pyplot as plt  # coude, silhouette, séries temporelles

from sklearn.model_selection import train_test_split  # découpage chronologique
from sklearn.preprocessing import StandardScaler  # z = (x − µ) / σ
from sklearn.cluster import KMeans  # les k centres
from sklearn.metrics import silhouette_score  # la qualité du regroupement
from sklearn.ensemble import IsolationForest  # l'anomalie par isolement
from sklearn.decomposition import PCA  # la projection à plat, deux colonnes seulement


def controle(nom, obtenu, attendu):
    """Compare votre valeur au repère mesuré sur ce fichier avec les graines de la séance."""
    if obtenu is None:
        print(f"• {nom} : pas encore calculé. Repère de la séance : {attendu}")
        return False
    ok = obtenu == attendu
    print(f"{'[OK]      ' if ok else '[à revoir]'} {nom} : vous {obtenu} | repère {attendu}")
    return ok


def fr(valeur, decimales=4):
    """Écrit un nombre à la française : virgule décimale."""
    return f"{valeur:.{decimales}f}".replace(".", ",")


def pourcentage(taux, decimales=2):
    """Écrit un taux en français."""
    return f"{taux * 100:.{decimales}f}".replace(".", ",") + " %"


def pret(*noms):
    """Vrai si toutes les variables existent."""
    return all(nom in globals() for nom in noms)

# %% [markdown]
# ## 1. Charger, standardiser sur l'apprentissage
#
# Le découpage est **chronologique** : on ne prédit pas le passé. `shuffle=False` garde
# l'ordre des horodatages, et les 450 dernières minutes servent de test.

# %%
COLONNES = ["temperature_C", "humidite_pct", "tension_V", "courant_mA"]  # les quatre grandeurs

capteur = pd.read_csv("data/mesures_capteur.csv", parse_dates=["horodatage"])  # lit la colonne en dates
print("forme de la table :", capteur.shape)  # (1800, 5) : horodatage + 4 grandeurs
capteur[COLONNES].describe().round(3).to_string()  # regardez l'écart-type de tension_V

# %%
controle("nombre de relevés", int(capteur.shape[0]), 1800)
controle("écart-type de la tension (V)", round(float(capteur["tension_V"].std()), 3), 0.008)

# %%
Xc = capteur[COLONNES].to_numpy(float)  # (1800, 4), sans l'horodatage

# %%
i_app, i_test = train_test_split(  # découpage sans mélange
    np.arange(len(Xc)), test_size=0.25, random_state=42, shuffle=False  # les 450 derniers en test
)
X_app, X_test = Xc[i_app], Xc[i_test]  # 1350 lignes, puis 450

# %%
controle("relevés d'apprentissage", len(X_app), 1350)
controle("relevés de test", len(X_test), 450)

# %%
reducteur = None  # TODO : StandardScaler().fit(X_app) — jamais fit sur Xc entier
Z_app = None  # TODO : reducteur.transform(X_app)
Z_test = None  # TODO : reducteur.transform(X_test)

# %%
if Z_app is not None:
    print("moyennes µ retenues :", np.round(reducteur.mean_, 4))
    print("écarts-types σ retenus :", np.round(reducteur.scale_, 4))
else:
    print("Étape 1 inachevée : standardisez X_app avant de regrouper.")

controle("µ et σ de la tension", None if Z_app is None else [round(float(reducteur.mean_[2]), 4), round(float(reducteur.scale_[2]), 4)], [5.0223, 0.008])
controle("σ du courant (mA)", None if Z_app is None else round(float(reducteur.scale_[3]), 4), 2.0575)

# %% [markdown]
# ## 2. Balayer k de 2 à 8 : la courbe du coude
#
# Les graines sont imposées pour que deux rendus soient comparables :
# `random_state=2026` et `n_init=10` au balayage.

# %%
ks = list(range(2, 9))  # 2, 3, 4, 5, 6, 7, 8
G = 2026  # la graine des modèles de la séance (le découpage, lui, est en 42)

# %%
inerties = None  # TODO : liste des km.inertia_ pour chaque k, avec KMeans(n_clusters=k, n_init=10, random_state=G).fit(Z_app)

# %%
if inerties is not None:
    print("inerties :", [round(float(v), 2) for v in inerties])
else:
    print("Étape 2 inachevée : bouclez sur ks et collectez inertia_.")

# %%
controle("inertie à k = 2", None if inerties is None else round(float(inerties[0]), 2), 3803.95)
controle("inertie à k = 4", None if inerties is None else round(float(inerties[2]), 2), 1346.99)  # ks[2] == 4
controle("inertie à k = 8", None if inerties is None else round(float(inerties[-1]), 2), 730.85)

# %%
if inerties is not None:
    plt.figure(figsize=(7.2, 3.4))  # la courbe du coude
    plt.plot(ks, inerties, "o-")  # l'axe des k est un entier : pas d'interpolation
    plt.xlabel("k, le nombre de groupes demandé")  # ce que l'on choisit
    plt.ylabel("inertie (somme des carrés des distances)")  # ce que l'algorithme minimise
    plt.title("L'inertie baisse toujours : elle ne peut pas choisir k seule")
    plt.show()  # affiche

# %% [markdown]
# ## 3. La silhouette, qui choisit k à la place du coude
#
# `silhouette_score` est en O(n²) : sur 1350 points il est déjà lent, et sur un jeu
# plus grand il devient impossible. On évalue donc sur un sous-échantillon fixe.

# %%
rng = np.random.default_rng(1)  # graine propre au sous-échantillon de silhouette
sous = rng.choice(len(X_app), 900, replace=False) if X_app is not None else None  # 900 relevés, sans remise
if sous is not None:
    print("sous-échantillon de silhouette : 900 relevés sur", len(X_app))

# %%
silhouettes = None  # TODO : pour chaque k, silhouette_score(Z_app[sous], labels_du_k[sous])

# %%
if silhouettes is not None:
    print("silhouettes :", [round(float(v), 4) for v in silhouettes])
    meilleur_k = int(ks[int(np.argmax(silhouettes))])  # le k qui maximise, pas celui qui minimise
    print("meilleur k par la silhouette :", meilleur_k)
else:
    print("Étape 3 inachevée : enregistrez les étiquettes de chaque k, puis calculez la silhouette.")

# %%
controle("silhouette à k = 2", None if silhouettes is None else round(float(silhouettes[0]), 4), 0.3732)
controle("silhouette à k = 4", None if silhouettes is None else round(float(silhouettes[2]), 4), 0.4773)
controle("meilleur k", None if not pret("meilleur_k") else meilleur_k, 4)

# %% [markdown]
# **Question 3 — à répondre par écrit.** Vous avez évalué la silhouette sur 900 relevés sur
# 1350. Dites précisément ce que ce sous-échantillonnage **coûte** en vérité de mesure, et
# ce qu'il **évite** en temps de calcul. Une réponse honnête contient les deux.

# %% [markdown]
# ## 4. Les centroïdes en unités réelles
#
# C'est l'étape que tout le monde oublie : `cluster_centers_` vit dans l'espace normalisé.
# Il faut `reducteur.inverse_transform(...)` pour retrouver des °C et des mA.

# %%
km = None  # TODO : KMeans(n_clusters=4, n_init=25, random_state=G).fit(Z_app) — n_init = 25 au rendu final
centres = None  # TODO : reducteur.inverse_transform(km.cluster_centers_)
tailles = None  # TODO : np.bincount(km.labels_, minlength=4)

# %%
if centres is not None:
    tableau = pd.DataFrame(centres.round(2), columns=COLONNES)  # une ligne par groupe
    tableau.insert(0, "groupe", range(len(tableau)))  # 0, 1, 2, 3
    tableau["effectif"] = tailles  # combien de relevés dans chaque groupe
    tableau.to_string(index=False)  # le rendu demandé
else:
    print("Étape 4 inachevée : ajustez k = 4 avec n_init=25, puis déstandardisez les centroïdes.")

# %%
controle("effectifs par groupe", None if tailles is None else [int(v) for v in tailles], [462, 455, 4, 429])
controle("somme des effectifs = relevés d'apprentissage", None if tailles is None else int(np.sum(tailles)), 1350)

# %%
if tailles is not None and centres is not None:
    petit = int(np.where(np.asarray(tailles) == 4)[0][0])  # le groupe de quatre relevés
    print(f"groupe de 4 relevés : index {petit}, centroïde {np.round(centres[petit], 2)}")
    print(f"  soit {centres[petit][0]} °C, {centres[petit][1]} %, {centres[petit][2]} V, {centres[petit][3]} mA")
else:
    petit = None  # rempli à l'étape 4
    print("Étape 4 inachevée : le groupe de quatre relevés est la clé de l'exercice.")

controle("courant du groupe de 4 (mA)", None if petit is None else round(float(centres[petit][3]), 2), 48.24)

# %% [markdown]
# ## 5. Nommer les groupes
#
# Écrivez une phrase par groupe, avec son effectif et **la grandeur qui le distingue**.
# Le groupe de 4 relevés n'est pas « le groupe 2 » : il a un nom d'atelier.

# %%
# TODO : quatre phrases, par exemple « 462 relevés à 22,7 °C, 52,5 %, 5,01 V, 12,58 mA :
# TODO : fonctionnement nominal ». Ce qui est attendu est l'interprétation, pas le tableau.

# %% [markdown]
# ## 6. IsolationForest sur le courant seul

# %%
foret = None  # TODO : IsolationForest(contamination=0.01, n_estimators=200, random_state=G).fit(X_app[:, [3]])

# %%
alertes = None  # TODO : foret.predict(X_app[:, [3]]) == -1  (-1 = anomalie annoncée)
pics = None  # TODO : X_app[:, 3] > 40.0  (la vérité terrain de la séance)

# %%
if alertes is not None and pics is not None:
    vus = int(np.count_nonzero(alertes & pics))  # pics réellement annoncés
    print(f"alertes annoncées : {int(alertes.sum())} | pics réels : {int(pics.sum())} | rattrapés : {vus}")
    print(f"précision {pourcentage(vus / alertes.sum())} | rappel {pourcentage(vus / pics.sum())}")
else:
    print("Étape 6 inachevée : ajustez la forêt sur le courant, puis comparez aux seuils de 40 mA.")

# %%
fait = alertes is not None and pics is not None  # les deux masques doivent être calculés, pas seulement déclarés

controle("nombre d'alertes annoncées", None if alertes is None else int(alertes.sum()), 14)
controle("nombre de pics réels (> 40 mA)", None if pics is None else int(pics.sum()), 4)
controle("pics rattrapés", None if not fait else int(np.count_nonzero(alertes & pics)), 4)
controle("précision d'IsolationForest",
         None if not fait else pourcentage(np.count_nonzero(alertes & pics) / alertes.sum()), "28,57 %")
controle("rappel d'IsolationForest",
         None if not fait else pourcentage(np.count_nonzero(alertes & pics) / pics.sum()), "100,00 %")

# %%
controle("médiane du courant d'apprentissage (mA)", round(float(np.median(X_app[:, 3])), 3), 12.325)
controle("courant maximal (mA)", round(float(X_app[:, 3].max()), 2), 51.17)

# %%
if alertes is not None:
    plt.figure(figsize=(9.2, 3.4))  # la série dans l'ordre du temps
    plt.plot(capteur["horodatage"].iloc[i_app], X_app[:, 3], lw=.9, color="#7FB2E5")  # le courant
    plt.scatter(capteur["horodatage"].iloc[i_app][alertes], X_app[alertes, 3],  # les alertes de la forêt
                color="#D9605A", zorder=5, s=30, label="anomalie annoncée")  # ce que le modèle crie
    plt.axhline(40, color="#34B57F", ls="--", lw=1.2, label="seuil métier : 40 mA")  # la vérité terrain
    plt.ylabel("courant (mA)")  # l'unité
    plt.legend()  # laquelle est laquelle
    plt.tight_layout()  # évite les chevauchements
    plt.show()  # affiche

# %% [markdown]
# **Question 6 — à répondre par écrit.** Quatre pics, quatorze alertes : le rappel est de
# 100 % et la précision de 28,57 %. Écrivez la phrase que vous diriez au technicien qui doit
# intervenir sur chacune des alertes.

# %% [markdown]
# ## 7. La preuve visuelle : que se passe-t-il sans standardiser ?

# %%
km_brut = None  # TODO : KMeans(n_clusters=4, n_init=10, random_state=G).fit(X_app) — sans scaler

# %%
if km_brut is not None:
    brut = round(float(km_brut.inertia_), 1)  # l'inertie dans l'espace non standardisé
    avec = round(float(km.inertia_), 1) if km is not None else None  # celle de l'étape 4
    print(f"inertie sans standardisation : {brut}" + (f" | avec : {avec}" if avec else " | avec : étape 4 non faite"))
    print("effectifs sans standardisation :", np.bincount(km_brut.labels_, minlength=4))
    print("centroïdes sans standardisation (première ligne) :", np.round(km_brut.cluster_centers_[0], 2))
else:
    print("Étape 7 inachevée : regroupez X_app brut, puis comparez effectifs et centroïdes.")

# %% [markdown]
# **Question 7 — à répondre par écrit.** Sans `StandardScaler`, quelle colonne décide du
# regroupement, et pourquoi ? Appuyez-vous sur les écarts-types imprimés à l'étape 1 :
# `humidite_pct` et `temperature_C` ont des portées de dizaines, `tension_V` de 0,008.
#
# **Question 7 bis.** Dessinez (ou décrivez précisément) le graphique qui prouve votre
# réponse à un camarade qui prétend que « de toute façon k-means trouve les mêmes groupes ».

# %% [markdown]
# ## 8. Pour finir : voir la structure à plat

# %%
plan = None  # TODO : PCA(n_components=2).fit_transform(Z_app) — deux colonnes, pas plus

# %%
if plan is not None and tailles is not None:
    var = PCA(n_components=4).fit(Z_app)  # quatre axes pour lire la répartition complète
    print("variance portée par chaque axe :", [round(float(v), 4) for v in var.explained_variance_ratio_])
    plt.figure(figsize=(6.4, 3.8))  # nuage à plat, coloré par groupe
    plt.scatter(plan[:, 0], plan[:, 1], c=km.labels_, cmap="viridis", s=12)  # couleurs = groupes
    plt.xlabel("axe 1")  # sans unité : une combinaison des quatre grandeurs
    plt.ylabel("axe 2")  # idem
    plt.title("Projection à plat — quatre nuages, dont un de quatre points")
    plt.show()  # affiche
else:
    print("Étape 8 inachevée : projetez Z_app sur deux composantes (et terminez l'étape 4).")

# %% [markdown]
# ## À retenir
#
# - **L'inertie baisse toujours quand k augmente** : elle ne choisit pas k, elle décrit le
#   prix payé. Le coude se lit à l'œil, la silhouette se calcule.
# - **Des centroïdes en unités z-normalisées ne se racontent pas.** Déstandardisez.
# - **Un effectif de 4 sur 1350 n'est pas un groupe, c'est une anomalie** que k-means a
#   fini par isoler.
# - **Rappel 100 %, précision 28,57 %** : vous ne ratez rien, mais vous dérangez quatre fois
#   sur cinq. C'est un arbitrage, pas un bug.
#
# **Corrigé détaillé, avec les sorties attendues** :
# [`corriges/corrige_3_non_supervise.ipynb`](corriges/corrige_3_non_supervise.ipynb)
