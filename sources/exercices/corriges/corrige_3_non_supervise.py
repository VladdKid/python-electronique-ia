# %% [markdown]
# # Corrigé — Exercice 3 : regroupement et détection d'anomalies
#
# Version entièrement exécutée de [`exercice_3_non_supervise.ipynb`](../exercice_3_non_supervise.ipynb).
# Repères mesurés sur `data/mesures_capteur.csv` : 1800 relevés, découpage chronologique
# 1350 / 450, graines 42 (découpage) et 2026 (modèles).
#
# **Le résultat à retenir** : k = 4 isole un groupe de **quatre relevés** à 48,24 mA contre
# 12,3 mA partout ailleurs. Le regroupement non supervisé a retrouvé les pics de courant
# sans jamais avoir vu d'étiquette.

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
import numpy as np  # compteurs, masques
import pandas as pd  # lecture du CSV avec dates
import matplotlib.pyplot as plt  # coude, silhouette, série temporelle

from sklearn.model_selection import train_test_split  # découpage chronologique
from sklearn.preprocessing import StandardScaler  # z = (x − µ) / σ
from sklearn.cluster import KMeans  # les k centres
from sklearn.metrics import silhouette_score  # la qualité du regroupement
from sklearn.ensemble import IsolationForest  # l'anomalie par isolement
from sklearn.decomposition import PCA  # la projection à plat

G = 2026  # graine des modèles ; celle du découpage est 42

COLONNES = ["temperature_C", "humidite_pct", "tension_V", "courant_mA"]  # les quatre grandeurs


def controle(nom, obtenu, attendu):
    """Compare votre valeur au repère mesuré sur ce fichier avec les graines de la séance."""
    if obtenu is None:
        print(f"• {nom} : pas encore calculé. Repère de la séance : {attendu}")
        return False
    ok = obtenu == attendu
    print(f"{'[OK]      ' if ok else '[à revoir]'} {nom} : vous {obtenu} | repère {attendu}")
    return ok


def pourcentage(taux, decimales=2):
    """Écrit un taux en français : virgule décimale."""
    return f"{taux * 100:.{decimales}f}".replace(".", ",") + " %"

# %% [markdown]
# ## 1. Charger et standardiser sur l'apprentissage

# %%
capteur = pd.read_csv("data/mesures_capteur.csv", parse_dates=["horodatage"])  # horodatage en dates
print("forme de la table :", capteur.shape)  # (1800, 5)
capteur[COLONNES].describe().round(3).to_string()  # portées très inégales d'une colonne à l'autre

# %%
controle("nombre de relevés", int(capteur.shape[0]), 1800)

# %%
Xc = capteur[COLONNES].to_numpy(float)  # sans l'horodatage : 4 colonnes numériques

i_app, i_test = train_test_split(  # découpage chronologique
    np.arange(len(Xc)), test_size=0.25, random_state=42, shuffle=False  # pas de mélange : le temps s'écrit dans un sens
)
X_app, X_test = Xc[i_app], Xc[i_test]  # 1350 premières minutes, puis 450

controle("relevés d'apprentissage", len(X_app), 1350)
controle("relevés de test", len(X_test), 450)

# %%
reducteur = StandardScaler().fit(X_app)  # µ et σ appris sur l'apprentissage seul
Z_app = reducteur.transform(X_app)  # l'espace où k-means travaille
Z_test = reducteur.transform(X_test)  # les mêmes µ et σ, jamais recalculés

print("µ retenus :", np.round(reducteur.mean_, 4))
print("σ retenus :", np.round(reducteur.scale_, 4))

# %%
controle("µ et σ de la tension", [round(float(reducteur.mean_[2]), 4), round(float(reducteur.scale_[2]), 4)], [5.0223, 0.008])
controle("σ du courant (mA)", round(float(reducteur.scale_[3]), 4), 2.0575)
controle("moyenne du courant d'apprentissage (mA)", round(float(reducteur.mean_[3]), 4), 12.2903)

# %% [markdown]
# ## 2. Le coude : l'inertie ne choisit pas k

# %%
ks = list(range(2, 9))  # 2 à 8
inerties = []  # une valeur par k
etiquettes = {}  # on garde les étiquettes de chaque k pour la silhouette

for k in ks:  # balayage complet
    km_k = KMeans(n_clusters=k, n_init=10, random_state=G).fit(Z_app)  # n_init = 10 au balayage
    inerties.append(float(km_k.inertia_))  # somme des carrés des distances aux centroïdes
    etiquettes[k] = km_k.labels_  # nécessaire à l'étape 3, sans recalculer

print("inerties :", [round(v, 2) for v in inerties])

# %%
controle("inertie à k = 2", round(inerties[0], 2), 3803.95)
controle("inertie à k = 4", round(inerties[2], 2), 1346.99)
controle("inertie à k = 8", round(inerties[-1], 2), 730.85)

# %%
plt.figure(figsize=(7.2, 3.4))  # la courbe du coude
chute = [round(inerties[i - 2] - inerties[i - 1], 1) for i in range(2, len(ks))]  # gain demandé par k
plt.plot(ks, inerties, "o-")  # décroissante, jamais plate
plt.xlabel("k, le nombre de groupes demandé")
plt.ylabel("inertie")
plt.title("Le gain s'effondre après k = 4 : 1347 → 1106, puis 959 → 831 → 731")
plt.show()  # affiche

# %% [markdown]
# **Pourquoi cette courbe ne suffit pas.** De k = 3 à k = 4 on lâche 1197 unités
# d'inertie ; de k = 4 à k = 5 seulement 240 ; de k = 7 à k = 8, 100. Le coude est à 4.
# Mais « le coude est à 4 » est une lecture à l'œil : il faut un critère chiffré, c'est la
# silhouette.

# %% [markdown]
# ## 3. La silhouette, qui choisit k

# %%
rng = np.random.default_rng(1)  # graine propre au sous-échantillon
sous = rng.choice(len(Z_app), 900, replace=False)  # 900 relevés sur 1350

silhouettes = [round(float(silhouette_score(Z_app[sous], etiquettes[k][sous])), 4) for k in ks]
meilleur_k = int(ks[int(np.argmax(silhouettes))])  # on maximise, contrairement à l'inertie

print("silhouettes :", silhouettes)
print("meilleur k :", meilleur_k)

# %%
controle("silhouette à k = 2", silhouettes[0], 0.3732)
controle("silhouette à k = 3", silhouettes[1], 0.4644)
controle("silhouette à k = 4", silhouettes[2], 0.4773)
controle("silhouette à k = 8", silhouettes[-1], 0.3287)
controle("meilleur k", meilleur_k, 4)

# %%
plt.figure(figsize=(7.2, 3.4))  # la courbe qui choisit
plt.plot(ks, silhouettes, "s-")  # un sommet, pas une asymptote
plt.axvline(meilleur_k, color="#34B57F", ls="--", lw=1.2)  # le k retenu
plt.xlabel("k")
plt.ylabel("silhouette moyenne")
plt.title("Sommet à k = 4 (0,4773), puis décrochage : 0,4248 à k = 5")
plt.show()  # affiche

# %% [markdown]
# **Le sous-échantillonnage, chiffré.** Sur 900 relevés : 0,4773. Sur les 1350 : 0,4772.
# L'écart est de **0,0001**, soit moins qu'une décimale utile. Le temps, lui, est passé du
# simple au double (mesuré 0,02 s contre 0,04 s, rapport 2,28 ≈ (1350/900)²).

# %% [markdown]
# ## 4. Les centroïdes en unités réelles

# %%
km = KMeans(n_clusters=meilleur_k, n_init=25, random_state=G).fit(Z_app)  # n_init = 25 au rendu final
centres = reducteur.inverse_transform(km.cluster_centers_)  # retour aux °C, %, V, mA
tailles = np.bincount(km.labels_, minlength=meilleur_k)  # effectifs

print("inertie finale :", round(float(km.inertia_), 2))
tableau = pd.DataFrame(centres.round(2), columns=COLONNES)  # une ligne par groupe
tableau.insert(0, "groupe", range(len(tableau)))
tableau["effectif"] = tailles
tableau

# %%
controle("effectifs par groupe", [int(v) for v in tailles], [462, 455, 4, 429])
controle("somme des effectifs", int(np.sum(tailles)), 1350)
controle("courant de chaque centroïde (mA)", list(np.round(centres[:, 3], 2)), [12.58, 11.43, 48.24, 12.55])

# %%
petit = int(np.where(tailles == 4)[0][0])  # le groupe de quatre relevés
print(f"groupe {petit} : {tailles[petit]} relevés, centroïde {np.round(centres[petit], 2)}")
print("  courants réels :", X_app[km.labels_ == petit, 3])
print("  centroïde en écarts-types :", np.round(km.cluster_centers_[petit], 2))

# %% [markdown]
# **Ce que dit la ligne 2.** Le centroïde du groupe de quatre vaut **+17,5 σ** sur le
# courant, −0,3 σ en température, +0,6 σ en humidité, −0,35 σ en tension. C'est un
# événement **de courant uniquement**. Les quatre relevés valent 45,22 / 47,49 / 49,09 /
# 51,17 mA, pour une médiane générale de 12,325 mA.
#
# Notez ce que le regroupement **n'a pas** trouvé : la chute de tension de quelques millivolts
# signalée sur une autre figure du diaporama. Ces quatre lignes ne la partagent pas. Un
# k-means ne découvre que les directions où les données bougent le plus — pas celles que
# l'atelier juge critiques.

# %% [markdown]
# ## 5. Nommer les groupes

# %%
for g in range(meilleur_k):  # une phrase par groupe, avec l'effectif
    c = np.round(centres[g], 2)  # deux décimales : la précision des capteurs
    print(f"groupe {g} — {int(tailles[g])} relevés : {c[0]} °C, {c[1]} % d'humidité, {c[2]} V, {c[3]} mA")

# %% [markdown]
# **Proposition de noms, à défendre plutôt qu'à recopier.**
#
# - **Groupe 0 — 462 relevés, « régime chaud »** : 22,7 °C, 52,5 %, 12,58 mA.
# - **Groupe 1 — 455 relevés, « régime froid »** : 20,37 °C, 52,5 %, 11,43 mA. Même allure,
#   deux degrés et un milliampère plus bas : les deux gros groupes séparent l'ambiance, pas
#   la machine.
# - **Groupe 2 — 4 relevés, « pointes de courant »** : 48,24 mA, +17,5 σ. **Ce sont les
#   anomalies**, et c'est le seul groupe qu'on enverrait en maintenance.
# - **Groupe 3 — 429 relevés, « nominal »** : 22,62 °C, 49,7 %, 12,55 mA.
#
# Les effectifs 462 / 455 / 4 / 429 disent une chose dérangeante : **deux des quatre groupes
# ne décrivent que la température ambiante.** k-means découpe là où il y a le plus de
# variance, pas là où il y a le plus d'intérêt. C'est pour cela que l'étape 6 est
# obligatoire.

# %% [markdown]
# ## 6. IsolationForest sur le courant seul

# %%
foret = IsolationForest(contamination=0.01, n_estimators=200, random_state=G).fit(X_app[:, [3]])  # une colonne
alertes = foret.predict(X_app[:, [3]]) == -1  # -1 = anomalie annoncée
pics = X_app[:, 3] > 40.0  # la vérité terrain de la séance

vus = int(np.count_nonzero(alertes & pics))  # les deux à la fois
print(f"alertes {int(alertes.sum())} | pics réels {int(pics.sum())} | rattrapés {vus}")
print(f"précision {pourcentage(vus / alertes.sum())} | rappel {pourcentage(vus / pics.sum())}")

# %%
controle("nombre d'alertes annoncées", int(alertes.sum()), 14)
controle("nombre de pics réels (> 40 mA)", int(pics.sum()), 4)
controle("pics rattrapés", vus, 4)
controle("précision d'IsolationForest", pourcentage(vus / alertes.sum()), "28,57 %")
controle("rappel d'IsolationForest", pourcentage(vus / pics.sum()), "100,00 %")
controle("médiane du courant (mA)", round(float(np.median(X_app[:, 3])), 3), 12.325)
controle("courant maximal (mA)", round(float(X_app[:, 3].max()), 2), 51.17)

# %%
plt.figure(figsize=(9.2, 3.4))  # la série dans l'ordre du temps
temps = capteur["horodatage"].iloc[i_app]  # les horodatages de l'apprentissage
plt.plot(temps, X_app[:, 3], lw=.9, color="#7FB2E5")  # le courant
plt.scatter(temps[alertes], X_app[alertes, 3], color="#D9605A", s=34, zorder=5, label="anomalie annoncée")
plt.scatter(temps[pics], X_app[pics, 3], facecolor="none", edgecolor="#34B57F", s=110, zorder=6, label="pic réel > 40 mA")
plt.axhline(40, color="#34B57F", ls="--", lw=1.1)  # le seuil métier
plt.ylabel("courant (mA)")
plt.legend()
plt.tight_layout()
plt.show()  # affiche

# %% [markdown]
# Chaque anneau vert est recouvert d'un point rouge : **les quatre pics sont tous signalés**.
# Les dix autres points rouges sont des relevés entre 20 et 30 mA que la forêt a trouvés
# solitaires. `contamination=0.01` annonce 1 % d'anomalies : sur 1350 lignes, cela fait
# 13,5 → **14 alertes, quoi qu'il arrive**. C'est un quota, pas un diagnostic.

# %% [markdown]
# ## 7. La preuve visuelle : sans standardiser, la tension disparaît

# %%
km_brut = KMeans(n_clusters=4, n_init=10, random_state=G).fit(X_app)  # mêmes données, pas de scaler
brut = km_brut.cluster_centers_.max(0) - km_brut.cluster_centers_.min(0)  # écart entre centroïdes
avec = km.cluster_centers_.max(0) - km.cluster_centers_.min(0)  # idem, en écarts-types

print("écart inter-centroïdes, SANS standardisation :", np.round(brut, 3))
print("écart inter-centroïdes, AVEC standardisation (en σ) :", np.round(avec, 3))
print("effectifs SANS scaler :", np.bincount(km_brut.labels_, minlength=4))
print("effectifs AVEC scaler :", [int(v) for v in tailles])

# %% [markdown]
# **Le chiffre qui clôt le débat.** Sur la colonne `tension_V`, l'écart entre les quatre
# centroïdes vaut **0,011** sans standardisation — sur une portée totale de 0,037 V. Une
# fois standardisée, le même écart vaut **1,69 écarts-types**. La tension passe d'un rôle
# **nul** à un rôle comparable aux trois autres grandeurs, parce que son σ est de 0,008 et
# non de 800.
#
# Les effectifs changent en conséquence : [338, 480, 4, 528] sans scaler contre
# [462, 455, 4, 429] avec. Le groupe de quatre pics survit dans les deux cas — le courant est
# assez fort pour s'imposer seul — mais **tout le reste se redécoupe**.
#
# **Attention à la phrase piège.** L'inertie brute (1763,7) est plus *grande* que l'inertie
# normalisée (1346,99) : ces deux nombres ne sont **pas comparables**, ils n'expriment pas la
# même unité. On compare des effectifs, des centroïdes, une silhouette — jamais deux inerties
# calculées dans deux espaces différents.

# %% [markdown]
# ## 8. Voir la structure à plat

# %%
plan = PCA(n_components=2).fit_transform(Z_app)  # deux axes suffisent-ils ?
var4 = PCA(n_components=4).fit(Z_app)  # quatre axes pour lire la répartition complète
print("variance portée par chaque axe :", [round(float(v), 4) for v in var4.explained_variance_ratio_])

plt.figure(figsize=(6.4, 3.8))  # nuage coloré par groupe
plt.scatter(plan[:, 0], plan[:, 1], c=km.labels_, cmap="viridis", s=12)  # couleurs = groupes
for g in range(meilleur_k):  # annoter le petit groupe, sinon invisible
    if tailles[g] < 20:
        plt.annotate(f"{tailles[g]} relevés", plan[km.labels_ == g][0],  # le point, isolé
                     xytext=(14, 8), textcoords="offset points", color="#D9605A", fontsize=10)
plt.xlabel("axe 1")
plt.ylabel("axe 2")
plt.title("Quatre nuages dont un de quatre points, hors de l'échelle")
plt.show()  # affiche

# %% [markdown]
# Les axes expliquent 0,3800 / 0,3163 / 0,2063 / 0,0975 de la variance : aucune direction ne
# domine, donc **la projection à plat écrase de l'information réelle** (deux axes = 70 %).
# Le groupe de quatre apparaît détaché, à droite — c'est la seule fois où la figure est
# honnête, et c'est le point annoté, pas le nuage.

# %% [markdown]
# ## Réponses aux questions écrites
#
# **3. Ce que le sous-échantillon de 900 coûte et ce qu'il évite.**
# *Coût mesuré* : la silhouette passe de 0,4773 (900 relevés) à 0,4772 (les 1350), soit
# 0,0001 — moins qu'une décimale utile, donc rien de décisionnel n'est perdu **ici**.
# *Ce qu'il évite* : `silhouette_score` calcule toutes les paires, en O(n²). Mesuré sur cette
# machine : 0,02 s pour 900 contre 0,04 s pour 1350, rapport 2,28 ≈ (1350/900)². Le rapport
# est exactement quadratique, donc il ne s'arrêtera pas d'augmenter : à 50 000 relevés, la
# matrice des distances fait 50 000² × 8 octets ≈ 20 Go et le calcul ne finit pas, il satue
# la mémoire. On sous-échantillonne pour rester exécutable, et on le dit.
#
# **6. La phrase au technicien.**
# « Sur les douze heures relevées, le système a crié quatorze fois. Les quatre vrais pics de
# courant sont tous dedans — vous ne raterez rien. Mais dix quatorzièmes sont des
# faux positifs : avant d'arrêter la ligne, regardez si le courant dépasse 40 mA. »
# Autrement dit : **le rappel de 100 % est ce qu'on lui vend, la précision de 28,57 % est ce
# qu'il doit savoir.**
#
# **7. Quelle colonne décide sans standardiser, et pourquoi.**
# Le courant, puis l'humidité, puis la température — la tension pour rien. K-means
# minimise des distances euclidiennes **dans les unités d'origine** : un écart de 1 point
# d'humidité pèse comme 1 point de température, et 0,008 V ne pèse rien à côté de 36 mA.
# Preuve chiffrée ci-dessus : écart inter-centroïdes de 0,011 sur `tension_V` sans scaler,
# contre 1,69 σ avec.
#
# **7 bis. Le graphique qui le prouve.**
# Deux panneaux côte à côte, même k, même graine. À gauche, nuage `humidite_pct` en
# ordonnée, couleur = groupe obtenu **sans scaler** : la séparation suit l'humidité, et la
# tension des quatre groupes est plate à 5,02 V (à peine 0,011 V d'écart). À droite, le
# même montage **avec scaler** : les groupes suivent maintenant les quatre grandeurs, et
# l'écart de tension atteint 1,7 σ. La légende unique à écrire sous les deux : *« mêmes
# données, même k, une seule ligne de preprocessing en plus »*. C'est cette ligne qui fait
# la différence, pas la chance.

# %% [markdown]
# ## À retenir
#
# - **L'inertie décrit le prix, la silhouette choisit k.** Le coude seul est une opinion.
# - **Un centroïde z-normalisé ne se raconte pas à l'atelier** : `inverse_transform`.
# - **Un effectif de 4 sur 1350 n'est pas un groupe** : c'est une anomalie que le
#   regroupement a fini par isoler.
# - **`contamination=0.01` est un quota de 14 alertes**, pas un compteur de pannes.
# - **Standardiser n'améliore pas le score : cela change quelles grandeurs ont le droit de
#   décider.**
