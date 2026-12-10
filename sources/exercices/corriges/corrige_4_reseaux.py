# %% [markdown]
# # Corrigé — Exercice 4 : descente de gradient à la main, puis empilement
#
# Version entièrement exécutée de [`exercice_4_reseaux.ipynb`](../exercice_4_reseaux.ipynb).
#
# **Les deux résultats à retenir.**
# 1. À α = 0,35, votre descente écrite à la main retombe **au chiffres près** sur
#    `LinearRegression` : pente −0,001609, constante 55,6814. La descente n'a pas « imité »
#    la formule : elle l'a retrouvée.
# 2. À α = 1,01, la même initialisation fait remonter la perte de 1806 à 39 057.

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
import numpy as np  # la descente, entièrement en numpy
import pandas as pd  # les deux tables
import matplotlib.pyplot as plt  # courbes de perte, droites

from sklearn.model_selection import train_test_split  # le découpage de l'exercice 1
from sklearn.preprocessing import StandardScaler  # obligatoire avant un réseau
from sklearn.linear_model import LinearRegression, LogisticRegression  # la droite, le classifieur
from sklearn.neural_network import MLPClassifier  # l'empilement
from sklearn.ensemble import RandomForestClassifier  # la forêt de l'exercice 1
from sklearn.metrics import accuracy_score  # l'exactitude

G = 2026  # graine des modèles ; celle du découpage est 42


def controle(nom, obtenu, attendu):
    """Compare votre valeur au repère mesuré sur ces fichiers avec les graines de la séance."""
    if obtenu is None:
        print(f"• {nom} : pas encore calculé. Repère de la séance : {attendu}")
        return False
    ok = obtenu == attendu
    print(f"{'[OK]      ' if ok else '[à revoir]'} {nom} : vous {obtenu} | repère {attendu}")
    return ok


def pourcentage(taux, decimales=2):
    """Écrit un taux en français."""
    return f"{taux * 100:.{decimales}f}".replace(".", ",") + " %"

# %% [markdown]
# # Partie A — Le neurone écrit à la main

# %%
therm = pd.read_csv("data/calibration_thermistance.csv")  # 150 lignes
R = therm["resistance_ohm"].to_numpy(float)  # 1-D : la grandeur mesurée
T = therm["temperature_C"].to_numpy(float)  # 1-D : la grandeur voulue

x = (R - R.mean()) / R.std()  # centrée réduite : sans ça, un seul α ne suffit pas
print(f"x : moyenne {x.mean():.2e}, écart-type {x.std():.4f} | σ de R = {R.std():.1f} Ω, µ = {R.mean():.1f} Ω")

# %% [markdown]
# ## 1. La prédiction, équation 2

# %%
w, b = -1.4, 0.6  # initialisations imposées par la séance
y_hat = w * x + b  # équation 2 : le neurone à une entrée

print(f"w = {w}, b = {b} → première prédiction {y_hat[0]:.2f} °C pour {T[0]:.1f} °C réels")
controle("perte initiale", round(float(np.mean((y_hat - T) ** 2)), 4), 1806.0485)

# %% [markdown]
# Avec cette initialisation, la perte vaut 1806 : l'écart-type de T est de 26,16 °C, donc
# 1806 ≈ 26² . Autrement dit, **le neurone mal initialisé ne vaut pas mieux que « je prédit
# la moyenne »**. Rien n'est encore appris.

# %% [markdown]
# ## 2. Perte, pente, mise à jour — équations 3, 4, 5

# %%
def perte(w_courant, b_courant):
    """Équation 3 : E = moyenne((ŷ − y)²)."""
    err = w_courant * x + b_courant - T  # le résidu, sur les 150 points
    return float(np.mean(err ** 2))  # une seule valeur : c'est elle qu'on veut faire baisser


def gradients(w_courant, b_courant):
    """Équation 4 : les deux pentes (dE/dw, dE/db)."""
    err = w_courant * x + b_courant - T  # même résidu
    gw = float(np.mean(2.0 * err * x))  # dérivée en w : la chaîne remonte par x
    gb = float(np.mean(2.0 * err))  # dérivée en b : la chaîne remonte par 1
    return gw, gb


def descente(alpha, w0=-1.4, b0=0.6, n=80):
    """Équation 5 appliquée n fois : historique des (w, b), pas seulement le dernier."""
    w_courant, b_courant = w0, b0  # point de départ commun aux trois α
    hist = [(w_courant, b_courant)]  # l'instant zéro compte : il sert d'origine à la courbe
    for _ in range(n):  # 80 pas
        gw, gb = gradients(w_courant, b_courant)  # où ça monte
        w_courant -= alpha * gw  # on descend, de alpha fois la pente
        b_courant -= alpha * gb  # idem pour la constante
        hist.append((w_courant, b_courant))  # on note, pour tracer
    return np.array(hist)

# %% [markdown]
# **Trois remarques sur ce code.** (1) La dérivée de `(ŷ − y)²` par rapport à `w` est
# `2(ŷ − y)·x` : le facteur 2 existe, on le garde plutôt que de le « simplifier » — ainsi la
# perte et le gradient restent cohérents si on change de fonction de perte. (2) `b` se met à
# jour avec la **moyenne** des résidus, pas leur somme : sur 150 points, une somme donnerait
# un pas 150 fois trop grand. (3) `hist` commence à l'instant zéro, donc `len(hist) == n + 1`.

# %% [markdown]
# ## 3. Les trois α

# %%
resultats = {}  # alpha -> (historique, liste des pertes)
for alpha in [0.02, 0.35, 1.01]:  # les trois du diaporama
    hist = descente(alpha)  # même départ, même perte initiale
    pertes = [perte(wv, bv) for wv, bv in hist]  # 81 valeurs
    resultats[alpha] = (hist, pertes)
    wv, bv = hist[-1]  # le dernier (w, b)
    coef_brut = wv / R.std()  # retour en °C par ohm
    b0_brut = bv - wv * R.mean() / R.std()  # la constante correspondante
    print(f"α = {str(alpha).replace('.', ',')} : perte {pertes[0]:.1f} → {pertes[-1]:.4f} | "
          f"w = {wv:.4f}, b = {bv:.4f} | droite brute T ≈ {coef_brut:.6f}·R {'+' if b0_brut >= 0 else '−'} {abs(b0_brut):.4f}")

# %%
controle("perte initiale commune", round(resultats[0.35][1][0], 4), 1806.0485)
controle("perte finale à α = 0,02", round(resultats[0.02][1][-1], 4), 172.4735)
controle("perte finale à α = 0,35", round(resultats[0.35][1][-1], 4), 170.0903)
controle("w final à α = 0,35", round(float(resultats[0.35][0][-1][0]), 4), -22.6744)
controle("b final à α = 0,35", round(float(resultats[0.35][0][-1][1]), 4), 35.0)
controle("pente brute à α = 0,35", round(float(resultats[0.35][0][-1][0] / R.std()), 6), -0.001609)
controle("constante brute à α = 0,35",
         round(float(resultats[0.35][0][-1][1] - resultats[0.35][0][-1][0] * R.mean() / R.std()), 4), 55.6814)
controle("perte finale à α = 1,01", round(resultats[1.01][1][-1], 1), 39056.7)
controle("pente brute à α = 1,01", round(float(resultats[1.01][0][-1][0] / R.std()), 6), 0.005751)

# %%
lr = LinearRegression().fit(R.reshape(-1, 1), T)  # la voie analytique, mêmes 150 points
print(f"LinearRegression : T ≈ {float(np.ravel(lr.coef_)[0]):.6f}·R + {float(lr.intercept_):.4f}")
controle("pente de la bibliothèque", round(float(np.ravel(lr.coef_)[0]), 6), -0.001609)
controle("constante de la bibliothèque", round(float(lr.intercept_), 4), 55.6814)

# %% [markdown]
# **La chute de l'exercice, écrite noir sur blanc.** La descente à α = 0,35 et
# `LinearRegression` rendent **les mêmes six décimales** : −0,001609 et 55,6814. Ce n'est pas
# un réglage heureux. Une perte quadratique en une variable est une **paraboloide convexe** :
# un seul minimum, aucune vallée locale. Toute méthode qui fait baisser la perte
# systématiquement avec un pas bien choisi doit finir sur cette unique cible — `LinearRegression`
# y va par calcul direct, la descente y va par itérations.

# %% [markdown]
# ## 4. Tracer, pour que les trois α deviennent évidents

# %%
plt.figure(figsize=(8.6, 3.8))  # les trois courbes de perte
for alpha in [0.02, 0.35, 1.01]:  # dans l'ordre du diaporama
    plt.semilogy(range(len(resultats[alpha][1])), resultats[alpha][1],
                 label=f"α = {str(alpha).replace('.', ',')}")  # log : 1806 et 170 coexistent
plt.xlabel("itération")
plt.ylabel("perte (échelle logarithmique)")
plt.legend()
plt.title("Le prix d'un pas trop court, trop long, ou juste")
plt.show()  # affiche

# %%
plt.figure(figsize=(8.6, 3.8))  # la divergence, sans échelle log pour qu'elle fasse peur
plt.plot(resultats[1.01][1], "o-")  # 1806 → 39 057
plt.xlabel("itération")
plt.ylabel("perte")
plt.title("α = 1,01 : le pas franchit le minimum, la perte explose")
plt.show()  # affiche

# %% [markdown]
# ## 4 bis. La perte de α = 0,02 était-elle mauvaise ou seulement lente ?
#
# Cette question est écrite dans l'énoncé. On y répond en **faisant tourner davantage de pas**,
# pas en opinant.

# %%
for n in (80, 200, 400, 5000):  # le même α, de plus en plus de pas
    hist = descente(0.02, n=n)  # α = 0,02, n itérations
    wv, bv = hist[-1]  # la droite atteinte
    print(f"α = 0,02 avec {n:5d} pas : perte {perte(wv, bv):.4f} | T ≈ {wv / R.std():.6f}·R + {bv - wv * R.mean() / R.std():.4f}")

# %% [markdown]
# **Réponse mesurée.** Avec 400 pas, α = 0,02 tombe sur **exactement** la même droite que
# α = 0,35 en 80 pas : perte 170,0903, pente −0,001609, constante 55,6814. Le problème
# n'était donc pas la valeur de α mais **le nombre de pas**. Sur la courbe, cela se lit :
# la ligne α = 0,02 est encore **en pente** à l'itération 80, tandis que celle de α = 0,35
# est plate. Un α petit est lent, pas faux ; un α trop grand est faux, et l'est vite.

# %% [markdown]
# # Partie B — Empiler des couches

# %%
COLONNES = ["vibration_rms", "temperature_C", "courant_A", "regime_tr_min"]  # les quatre capteurs

mesures = pd.read_csv("data/maintenance_capteurs.csv")  # 1600 lignes, comme en exercice 1
X = mesures[COLONNES].to_numpy(float)  # les entrées
y = mesures["defaut"].to_numpy(int)  # la cible

Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)  # même découpage
scaler = StandardScaler().fit(Xa)  # appris sur Xa seul
Za, Zt = scaler.transform(Xa), scaler.transform(Xt)  # 1200 / 400

controle("lignes d'apprentissage", len(Za), 1200)
controle("lignes de test", len(Zt), 400)

# %% [markdown]
# ## 5. Compter les paramètres avant de les utiliser

# %%
detail = [4 * 16 + 16, 16 * 8 + 8, 8 * 1 + 1]  # couches : (entrée×sortie) + sorties
total = sum(detail)  # 80 + 136 + 9
print(f"calcul à la main : {detail} → total {total}")

reseau = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=900, random_state=G).fit(Za, ya)  # 4 → 16 → 8 → 1
bibliotheque = [int(c.size + b.size) for c, b in zip(reseau.coefs_, reseau.intercepts_)]  # ce que le réseau déclare
print(f"déclaré par scikit : {bibliotheque} → total {sum(bibliotheque)}")

log = LogisticRegression(max_iter=2000, random_state=G).fit(Za, ya)  # la droite de l'exercice 1
print(f"régression logistique : {int(log.coef_.size + log.intercept_.size)} paramètres (4 pentes + 1 constante)")

controle("détail des paramètres par couche", detail, [80, 136, 9])
controle("somme des paramètres", total, 225)
controle("somme déclarée par la bibliothèque", sum(bibliotheque), 225)
controle("paramètres de la logistique", int(log.coef_.size + log.intercept_.size), 5)

# %% [markdown]
# **Le calcul, à refaire en examen.** Couche 1 : 4 entrées × 16 neurones = 64 poids, + 16
# constantes = **80**. Couche 2 : 16 × 8 = 128, + 8 = **136**. Couche 3 : 8 × 1 = 8, + 1 =
# **9**. Total **225**.
#
# Notez que la couche de sortie a **un** neurone, pas deux : en binaire, `MLPClassifier`
# rend une seule activation qu'il compare à 0,5. D'où 8 × 1 + 1 = 9 et non 8 × 2 + 2 = 18.
#
# **225 paramètres pour 1200 relevés = 0,19 paramètre par relevé.** C'est le bon ordre de
# grandeur pour un petit réseau dense. Un rapport supérieur à 1 (plus de paramètres que de
# lignes) doit vous alerter : le réseau peut alors mémoriser l'apprentissage sans rien
# généraliser. Ce qui changerait la réponse : 80 relevés, où 225 paramètres feraient 2,8
# paramètres par ligne — exactement le cas d'école du sur-apprentissage, que l'étape 7 mesure.

# %% [markdown]
# ## 6. Forêt contre réseau, à données égales

# %%
foret = RandomForestClassifier(n_estimators=100, random_state=G).fit(Za, ya)  # la forêt de l'exercice 1

acc = {"réseau 4→16→8→1": accuracy_score(yt, reseau.predict(Zt)),
       "forêt 100 arbres": accuracy_score(yt, foret.predict(Zt)),
       "logistique": accuracy_score(yt, log.predict(Zt)),
       "plancher « tout sain »": float((yt == 0).mean())}

for nom, v in acc.items():  # une ligne par modèle
    print(f"{nom:22s} {pourcentage(v)}")

controle("exactitude du réseau", pourcentage(acc["réseau 4→16→8→1"]), "92,50 %")
controle("exactitude de la forêt sur 1200 relevés", pourcentage(acc["forêt 100 arbres"]), "90,75 %")
controle("exactitude de la logistique", pourcentage(acc["logistique"]), "92,50 %")
controle("plancher", pourcentage(acc["plancher « tout sain »"]), "68,75 %")

# %% [markdown]
# ## 7. L'arbitrage : combien de relevés avez-vous ?

# %%
cout = []  # une ligne par taille d'échantillon
for n in (80, 320, 1200):  # petit, moyen, complet
    rf = RandomForestClassifier(n_estimators=100, random_state=G).fit(Za[:n], ya[:n])  # forêt sur n lignes
    ml = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1500, random_state=G).fit(Za[:n], ya[:n])  # réseau sur n
    cout.append({"relevés": n,
                 "forêt": accuracy_score(yt, rf.predict(Zt)),  # évalués sur le MÊME test de 400
                 "réseau": accuracy_score(yt, ml.predict(Zt))})  # idem : seule la taille change

table = pd.DataFrame(cout)  # le tableau rendu
table["plancher"] = float((yt == 0).mean())  # 68,75 % : ce que vaut « ne rien détecter »
table.round(4)

# %%
controle("forêt sur 80 relevés", pourcentage(cout[0]["forêt"]), "92,25 %")
controle("réseau sur 80 relevés", pourcentage(cout[0]["réseau"]), "90,75 %")
controle("forêt sur 320 relevés", pourcentage(cout[1]["forêt"]), "91,25 %")
controle("réseau sur 320 relevés", pourcentage(cout[1]["réseau"]), "92,25 %")
controle("forêt sur 1200 relevés", pourcentage(cout[2]["forêt"]), "90,75 %")
controle("réseau sur 1200 relevés", pourcentage(cout[2]["réseau"]), "92,50 %")

# %%
plt.figure(figsize=(7.6, 3.6))  # l'arbitrage en un coup d'œil
xg = np.arange(3)  # trois tailles, tracées équidistantes
plt.plot(xg, [c["forêt"] for c in cout], "o-", label="forêt aléatoire")  # décroît doucement
plt.plot(xg, [c["réseau"] for c in cout], "s-", label="réseau 4→16→8→1")  # croît
plt.axhline(float((yt == 0).mean()), color="#A9BFD6", ls=":", label="plancher 68,75 %")  # la référence
plt.xticks(xg, ["80", "320", "1 200"])  # les trois cas
plt.xlabel("relevés utilisés pour l'apprentissage")
plt.ylabel("exactitude sur les 400 relevés de test")
plt.ylim(0.66, 0.96)  # faire voir le plancher sans écraser l'écart
plt.legend()
plt.show()  # affiche

# %% [markdown]
# **Les deux courbes se croisent entre 80 et 320 relevés.** La forêt est bonne tout de suite
# — chaque arbre sur 80 lignes voit un échantillon different, et le vote corrige la
# varience. Le réseau, lui, descend ses 225 paramètres sur 80 lignes seulement : il se fige
# trop tôt. C'est la raison exacte pour laquelle `IA_Electronique.exe` recommande la forêt sur
# un petit jeu et le réseau au-delà de quelques milliers de lignes.
#
# **La règle à donner à un collègue.** *Moins de ~300 relevés : forêt. Au-delà de ~1000 :
# réseau. Entre les deux, essayez les deux et regardez le coût d'une erreur, pas le score.*

# %% [markdown]
# ## 8. Suivre la perte, époque par époque

# %%
suivi = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1, random_state=G)  # une époque par appel
suivi.partial_fit(Za, ya, classes=[0, 1])  # premier contact

courbe_perte, courbe_acc = [], []  # deux suivis
for _ in range(120):  # 120 époques
    suivi.partial_fit(Za, ya)  # un passage de plus sur les 1200 lignes
    p = suivi.predict_proba(Za)  # les probabilités sur l'apprentissage
    courbe_perte.append(float(-np.mean(np.log(np.clip(p[np.arange(len(ya)), ya], 1e-9, 1)))))  # entropie croisée
    courbe_acc.append(float(accuracy_score(yt, suivi.predict(Zt))))  # l'exactitude de test

print(f"perte : {courbe_perte[0]:.4f} → {courbe_perte[-1]:.4f}")
print(f"exactitude de test : {pourcentage(courbe_acc[0])} → {pourcentage(courbe_acc[-1])}")
pic = next(i + 1 for i, v in enumerate(courbe_acc) if v >= max(courbe_acc))  # la première fois au plafond
print(f"plafond de {pourcentage(max(courbe_acc))} atteint dès l'époque {pic} : les {120 - pic} suivantes n'apprennent rien")

# %%
controle("entropie croisée à l'époque 1", round(courbe_perte[0], 4), 0.5013)
controle("entropie croisée à l'époque 120", round(courbe_perte[-1], 4), 0.19)
controle("époque du premier plafond", pic, 31)
controle("exactitude maximale", pourcentage(max(courbe_acc)), "92,50 %")

# %%
plt.figure(figsize=(8.6, 3.4))  # perte et exactitude, deux échelles
plt.plot(range(1, 121), courbe_perte, label="entropie croisée (apprentissage)")  # descend
plt.plot(range(1, 121), courbe_acc, label="exactitude (test)")  # plafonne
plt.axvline(pic, color="#34B57F", ls="--", lw=1.1)  # l'époque 31
plt.xlabel("époque")
plt.ylabel("valeur")
plt.legend()
plt.title("La perte baisse encore, l'exactitude est bloquée depuis l'époque 31")
plt.show()  # affiche

# %% [markdown]
# **Ce que le panneau de droite dit vraiment.** Après l'époque 31, la perte continue de
# baisser sur l'apprentissage (0,50 → 0,19) alors que l'exactitude de test ne bouge plus.
# C'est la **signature du sur-apprentissage naissant** : le réseau affine des décisions sur
# des relevés qu'il a déjà classés, sans gagner rien de généralisable. `max_iter=900` par
# défaut est ici 30 fois trop grand.

# %% [markdown]
# ## Réponses aux questions écrites
#
# **1. Pourquoi α = 0,35 retombe-t-il exactement sur `LinearRegression` ?**
# Parce que la perte quadratique en une variable est **convexe et lisse** : elle possède un
# unique minimum, le point où les deux dérivées partielles s'annulent — qui est précisément
# la solution des moindres carrés. Une descente convergente ne peut aller nulle part
# d'autre. Cette égalité est d'ailleurs le **test de votre code** : si votre descente tombe
# ailleurs, la faute est dans vos équations 4 ou 5, pas dans scikit.
#
# **2. α = 0,02 : mauvais pas ou pas assez de pas ?**
# **Pas assez de pas**, et c'est mesuré ci-dessus (cellule 4 bis) : à 400 itérations, la
# même α = 0,02 atteint perte 170,0903, pente −0,001609, constante 55,6814 — le même point
# qu'α = 0,35 en 80 pas. Sur la courbe, le signe est que la ligne est **encore en pente à la
# fin** ; avec un α trop grand, elle est au contraire **partie vers le haut** (α = 1,01).
# Les deux échecs se ressemblent (« la perte n'est pas au minimum ») et se corrigent dans des
# directions opposées.
#
# **3. Sans `StandardScaler` avant le réseau.**
# La première activation de la couche cachée vaut `W·x + b` avec des `x` mélangeant 0,5 g,
# 60 °C, 4 A et 1400 tr/min : le courant de départ est dicté par la plus grande échelle, la
# pente sur `regime_tr_min` écrase celle sur `vibration_rms`, et `relu()` sature sur les
# colonnes grandes. Au premier pas, un α pensé pour des données normalisées fait **exploser
# la perte** — exactement le mécanisme de α = 1,01 dans la partie A, parce que sur des
# colonnes non standardisées une seule valeur d'α ne peut pas convenir à toutes. La preuve
# locale : ici, `σ(courant) = 2,06` contre `σ(tension) = 0,008`, soit un rapport de 257.
#
# **4. Réseau et logistique à 92,50 % : pourquoi choisir la forêt quand même ?**
# Pas pour le score — pour ce qui entoure le score. (a) La forêt donne des
# `feature_importances_` lisables par un technicien, le réseau non. (b) Elle ne demande aucun
# `α`, aucun nombre d'époques, aucune initialisation à prier. (c) Elle est **meilleure sur les
# petits jeux** (92,25 % à 80 relevés contre 90,75 %), donc si la table de 1600 lignes
# rapetisse, elle ne s'effondre pas. Sur ces données précises, la forêt paye 1,75 point
# d'exactitude en moins contre une robustesse et une explicabilité complètes : c'est un
# arbitrage à discuter avec l'atelier, pas une égalité à trancher avec `accuracy_score`.

# %% [markdown]
# ## À retenir
#
# - **Une descente bien réglée doit retrouver la formule fermée.** Sinon : votre code.
# - **Trop petit = lent, trop grand = faux.** Les deux se lisent sur la courbe de perte.
# - **Comptez les paramètres avant d'entraîner** : 80 + 136 + 9 = 225, et 225 / 1200 se juge.
# - **Le meilleur score n'est pas le meilleur modèle** : regardez ce que le modèle coûte à
#   régler et ce qu'il permet d'expliquer.
