# %% [markdown]
# # Exercice 4 — Réseaux : un neurone écrit par vous, puis leur empilement
#
# **Descente de gradient et perceptron multicouche — Master électronique, TD de 80 minutes**
#
# [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/exercice_4_reseaux.ipynb)
# [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices/exercice_4_reseaux.ipynb)
#
# **Consigne.** La descente de gradient d'abord **à la main**, sur une seule variable :
# trois cellules, pas de bibliothèque. Ensuite seulement vous empilez des couches, et vous
# comptez leurs paramètres. Un réseau dont vous ne savez pas écrire la mise à jour reste une
# boîte noire.
#
# **Deux fichiers, deux objets.** `calibration_thermistance.csv` sert à la descente (une
# variable, un scalaire à comprendre) ; `maintenance_capteurs.csv` sert à l'empilement, pour
# comparer honnêtement avec la forêt de l'exercice 1 — même table, même découpage.
#
# **Rendu.** Courbe de perte pour trois α, droite obtenue, somme des paramètres = 225,
# tableau forêt / réseau, une phrase d'arbitrage.
#
# **Le chemin, cellule par cellule.**
#
# | Étape | Ce que vous faites | Ce que vous devez voir |
# |---|---|---|
# | 1 | Un neurone à la main : ŷ = w·x + b, w et b initialisés | Une prédiction absurde, et sa perte |
# | 2 | Perte (équation 3), pente ∂E/∂w (équation 4), boucle (équation 5) | Trois cellules, zéro `sklearn` |
# | 3 | Tracer la perte pour α = 0,02 / 0,35 / 1,01 | Une plate, une nette, une explosive |
# | 4 | Compter les paramètres de 4 → 16 → 8 → 1 | 80 + 136 + 9 = **225** |
# | 5 | Empiler ce réseau sur les capteurs, comparer à la forêt | 92,50 % des deux côtés |
# | 6 | Rejouer l'arbitrage selon 80 / 320 / 1200 relevés | Le réseau perd petit, gagne gros |
#
# **Les quatre mots qui comptent ici.** **Perte** = un nombre unique qui mesure à quel point
# le réseau se trompe. **Gradient** (∂E/∂w) = la pente de cette perte par rapport à chaque
# paramètre : il dit dans quel sens monterait l'erreur. **Taux d'apprentissage α** = la
# longueur du pas, en opposition de phase avec le gradient. **Époque** = un passage complet
# sur toutes les lignes d'apprentissage.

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
import pandas as pd  # les deux tables, le tableau de coût
import matplotlib.pyplot as plt  # courbes de perte, droites, tableau

from sklearn.model_selection import train_test_split  # le découpage de l'exercice 1
from sklearn.preprocessing import StandardScaler  # obligatoire avant un réseau
from sklearn.linear_model import LinearRegression, LogisticRegression  # la droite à battre, le classifieur de l'exercice 1
from sklearn.neural_network import MLPClassifier  # l'empilement
from sklearn.ensemble import RandomForestClassifier  # la forêt de l'exercice 1
from sklearn.metrics import accuracy_score  # l'exactitude, une seule métrique ici

G = 2026  # graine des modèles (le découpage, lui, est en 42)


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
# # Partie A — Un neurone, écrit par vous
#
# Une seule variable, une seule cible : la température en fonction de la résistance. Cet
# ajustement se fait **sur les 150 points**, sans découpage : l'objet de la partie A est de
# comprendre la mise à jour, pas de mesurer une généralisation. Nous dirons à la fin ce que
# cela coûte comme affirmation.

# %%
therm = pd.read_csv("data/calibration_thermistance.csv")  # 150 lignes
R = therm["resistance_ohm"].to_numpy(float)  # la grandeur mesurée
T = therm["temperature_C"].to_numpy(float)  # la grandeur voulue

x = (R - R.mean()) / R.std()  # variable centrée réduite : indispensable pour la descente
print("x normalisé : moyenne", round(float(x.mean()), 9), "écart-type", round(float(x.std()), 4))
print("démonstrateur de la règle : w normalisé = w_brut × σ ; b normalisé = b_brut + w_brut × µ")

# %% [markdown]
# **Pourquoi cette normalisation n'est pas une option.** Sur R brut, une variation de
# 0,0016 °C/Ω et une variation de 55 °C se disputent la même perte : le gradient de `w` est
# mille fois plus grand que celui de `b`, et un seul α ne peut pas servir les deux. Après
# centrage-réduction, les deux pentes sont du même ordre — et le pas a un sens unique.

# %% [markdown]
# ## 1. Le neurone et sa première bêtise

# %%
w = -1.4  # valeur initiale imposée par la séance (pas 0 : éviterait tout calcul utile)
b = 0.6  # valeur initiale imposée

# %%
y_hat = None  # TODO : w * x + b — une seule ligne, aucune bibliothèque
perte_initiale = None  # TODO : équation 3 sur y_hat, moyenne des carrés des écarts

# %%
if y_hat is not None:
    print(f"avec w = {w} et b = {b} : première prédiction {y_hat[0]:.2f} °C pour une vraie température de {T[0]:.1f} °C")
else:
    print("Étape 1 inachevée : écrivez la prédiction du neurone.")

# %% [markdown]
# ## 2. Les trois cellules, sans bibliothèque
#
# - **Équation 3, la perte** : `E = moyenne( (ŷ − y)² )`
# - **Équation 4, la pente** : `∂E/∂w = moyenne( 2 · (ŷ − y) · x )` et `∂E/∂b = moyenne( 2 · (ŷ − y) )`
# - **Équation 5, la mise à jour** : `w ← w − α · ∂E/∂w`, idem pour `b`
#
# Écrivez les trois séparément. C'est la séparation qui vous permettra de lire l'étape 3.

# %%
def perte(w_courant, b_courant):
    """Équation 3 : erreur quadratique moyenne sur les 150 points."""
    # TODO : err = w_courant * x + b_courant - T ; return float(np.mean(err ** 2))
    return None


def gradients(w_courant, b_courant):
    """Équation 4 : les deux pentes, dans l'ordre (dE/dw, dE/db)."""
    # TODO : err = w_courant * x + b_courant - T
    # TODO : gw = float(np.mean(2.0 * err * x))
    # TODO : gb = float(np.mean(2.0 * err))
    # TODO : return gw, gb
    return None, None

# %%
def descente(alpha, w0=-1.4, b0=0.6, n=80):
    """Équation 5 appliquée n fois : renvoie l'historique des (w, b)."""
    # TODO : w, b = w0, b0 ; hist = [(w, b)]
    # TODO : répéter n fois : gw, gb = gradients(w, b) ; w -= alpha * gw ; b -= alpha * gb ; hist.append((w, b))
    # TODO : return np.array(hist)
    return None

# %% [markdown]
# ## 3. Le taux d'apprentissage décide de tout

# %%
resultats = {}  # alpha -> (historique, pertes)

for alpha in [0.02, 0.35, 1.01]:  # les trois valeurs du diaporama
    hist = descente(alpha)  # None tant que la fonction n'est pas écrite
    if hist is None:
        print(f"α = {alpha} : descente non écrite.")
        continue
    pertes = [perte(wv, bv) for wv, bv in hist]  # la perte à chaque instant, y compris l'instant 0
    resultats[alpha] = (hist, pertes)

# %%
for alpha in [0.02, 0.35, 1.01]:  # les trois repères, un par ligne
    if alpha in resultats:
        hist, pertes = resultats[alpha]
        wv, bv = hist[-1]
        coef_brut = wv / R.std()  # retour à l'unité d'origine : Ω
        b0_brut = bv - wv * R.mean() / R.std()  # idem pour la constante
        print(f"α = {alpha:.2f} : perte {pertes[0]:.1f} → {pertes[-1]:.4f} | w = {wv:.4f} b = {bv:.4f} "
              f"| droite brute : T ≈ {coef_brut:.6f}·R {'+' if b0_brut >= 0 else '−'} {abs(b0_brut):.4f}")
    else:
        print(f"α = {alpha:.2f} : étape 2 inachevée.")

# %% [markdown]
# **Les trois repères de la séance, à retrouver.**

# %%
controle("perte initiale, identique aux trois α",
         None if 0.35 not in resultats else round(float(resultats[0.35][1][0]), 4), 1806.0485)
controle("perte finale à α = 0,02", None if 0.02 not in resultats else round(float(resultats[0.02][1][-1]), 4), 172.4735)
controle("perte finale à α = 0,35", None if 0.35 not in resultats else round(float(resultats[0.35][1][-1]), 4), 170.0903)
controle("droite obtenue à α = 0,35 (pente)",
         None if 0.35 not in resultats else round(float(resultats[0.35][0][-1][0] / R.std()), 6), -0.001609)
controle("droite obtenue à α = 0,35 (constante)",
         None if 0.35 not in resultats else round(float(resultats[0.35][0][-1][1] - resultats[0.35][0][-1][0] * R.mean() / R.std()), 4), 55.6814)
controle("perte finale à α = 1,01", None if 1.01 not in resultats else round(float(resultats[1.01][1][-1]), 1), 39056.7)

# %%
lr = LinearRegression().fit(R.reshape(-1, 1), T)  # la solution analytique : X en 2 dimensions
print(f"LinearRegression sur tout R : T ≈ {float(np.ravel(lr.coef_)[0]):.6f}·R + {float(lr.intercept_):.4f}")
controle("pente de LinearRegression", round(float(np.ravel(lr.coef_)[0]), 6), -0.001609)
controle("constante de LinearRegression", round(float(lr.intercept_), 4), 55.6814)

# %% [markdown]
# **La question que l'étape 3 doit faire naître.** La descente à α = 0,35 tombe sur les
# mêmes nombres que `LinearRegression`. Ce n'est pas un accident et ce n'est pas une
# coïncidence : expliquez pourquoi, par écrit, en une phrase.

# %% [markdown]
# ## 4. Tracer, pour voir la différence entre les trois α

# %%
if resultats:
    plt.figure(figsize=(8.6, 3.8))  # trois courbes de perte, même échelle
    for alpha, (hist, pertes) in resultats.items():
        plt.semilogy(range(len(pertes)), pertes, label=f"α = {str(alpha).replace('.', ',')}")  # log : 1806 → 170
    plt.xlabel("itération de la descente")  # 80 pas
    plt.ylabel("perte (échelle logarithmique)")  # sans log, α = 1,01 écrase tout
    plt.legend()
    plt.title("Une plate, une nette, une qui explose")
    plt.show()  # affiche
else:
    print("Aucune descente calculée pour l'instant.")

# %%
if 1.01 in resultats:
    plt.figure(figsize=(8.6, 3.8))  # le même α sur une échelle linéaire
    pertes = resultats[1.01][1]
    plt.plot(pertes, "o-")  # la divergence, sans artifice
    plt.xlabel("itération")
    plt.ylabel("perte")
    plt.title("α = 1,01 : le pas est trop long, la perte remonte")
    plt.show()  # affiche

# %% [markdown]
# # Partie B — Empiler des couches
#
# Ici on revient sur `maintenance_capteurs.csv`, **le même fichier et le même découpage que
# l'exercice 1**, pour que la comparaison soit honnête.

# %%
COLONNES = ["vibration_rms", "temperature_C", "courant_A", "regime_tr_min"]  # les quatre capteurs

mesures = pd.read_csv("data/maintenance_capteurs.csv")  # 1600 lignes
X = mesures[COLONNES].to_numpy(float)  # les entrées
y = mesures["defaut"].to_numpy(int)  # la cible

Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)  # comme en exercice 1
scaler = StandardScaler().fit(Xa)  # appris sur Xa seul
Za, Zt = scaler.transform(Xa), scaler.transform(Xt)  # 1200 / 400

controle("lignes d'apprentissage", len(Za), 1200)
controle("lignes de test", len(Zt), 400)

# %% [markdown]
# ## 5. Compter les paramètres avant de les utiliser
#
# Un réseau 4 → 16 → 8 → 1 a, par couche : `n_entrée × n_sortie + n_sortie`.
# Calculez les trois termes **à la main**, dans un tableau, avant d'appeler la bibliothèque.

# %%
detail = None  # TODO : [4*16 + 16, 16*8 + 8, 8*1 + 1] — les trois couches
total = None  # TODO : sum(detail)

# %%
print("votre calcul :", detail, "→ total", total)

reseau = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=900, random_state=G).fit(Za, ya)  # 4 → 16 → 8 → 1
bibliotheque = [int(c.size + b.size) for c, b in zip(reseau.coefs_, reseau.intercepts_)]  # ce que le réseau déclare
print("déclaré par scikit :", bibliotheque, "→ total", sum(bibliotheque))

controle("détail des paramètres par couche", detail, [80, 136, 9])
controle("somme des paramètres", total, 225)
controle("somme déclarée par la bibliothèque", sum(bibliotheque), 225)

log = LogisticRegression(max_iter=2000, random_state=G).fit(Za, ya)  # le classifieur de l'exercice 1
print("paramètres de la régression logistique :", int(log.coef_.size + log.intercept_.size), "(4 pentes + 1 constante)")

# %% [markdown]
# **Question écrite A.** 225 paramètres pour 1200 relevés d'apprentissage : est-ce raisonnable ?
# Répondez avec le rapport paramètres / relevés, et dites ce qui changerait votre réponse.

# %% [markdown]
# ## 6. Forêt contre réseau, à données égales

# %%
foret = RandomForestClassifier(n_estimators=100, random_state=G).fit(Za, ya)  # la forêt de l'exercice 1

acc_reseau = accuracy_score(yt, reseau.predict(Zt))  # le réseau de l'étape 5
acc_foret = accuracy_score(yt, foret.predict(Zt))  # la forêt, mêmes données
acc_log = accuracy_score(yt, log.predict(Zt))  # la droite, mêmes données

print(f"réseau 4→16→8→1 : {pourcentage(acc_reseau)} | forêt 100 arbres : {pourcentage(acc_foret)} | logistique : {pourcentage(acc_log)}")

controle("exactitude du réseau", pourcentage(acc_reseau), "92,50 %")
controle("exactitude de la forêt sur 1200 relevés", pourcentage(acc_foret), "90,75 %")
controle("exactitude de la régression logistique", pourcentage(acc_log), "92,50 %")

# %% [markdown]
# ## 7. L'arbitrage : combien de relevés avez-vous ?

# %%
cout = None  # TODO : pour n dans [80, 320, 1200], ajuster forêt et réseau sur Za[:n], évaluer sur Zt entier

# %%
if cout is not None:
    table = pd.DataFrame(cout)  # une ligne par taille d'échantillon
    table["plancher"] = float((yt == 0).mean())  # répondre « sain » à tout : 68,75 %
    table.to_string(index=False)
else:
    print("Étape 7 inachevée : bouclez sur [80, 320, 1200] avec Za[:n] et yt.")

# %% [markdown]
# **Les six repères de l'arbitrage.**

# %%
controle("forêt sur 80 relevés", None if cout is None else pourcentage(cout[0]["foret"]), "92,25 %")
controle("réseau sur 80 relevés", None if cout is None else pourcentage(cout[0]["reseau"]), "90,75 %")
controle("forêt sur 320 relevés", None if cout is None else pourcentage(cout[1]["foret"]), "91,25 %")
controle("réseau sur 320 relevés", None if cout is None else pourcentage(cout[1]["reseau"]), "92,25 %")
controle("forêt sur 1200 relevés", None if cout is None else pourcentage(cout[2]["foret"]), "90,75 %")
controle("réseau sur 1200 relevés", None if cout is None else pourcentage(cout[2]["reseau"]), "92,50 %")

# %% [markdown]
# **La question que ce tableau tranche.** Sur 80 relevés la forêt gagne ; sur 1200 le réseau
# gagne. Écrivez la règle de décision que vous donneriez à un collègue qui ouvre un jeu de
# données le lundi matin, en une phrase et avec le seuil qui va avec.

# %% [markdown]
# ## 8. Pour finir : la perte descend-elle vraiment ?

# %%
suivi = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1, random_state=G)  # une époque par appel
suivi.partial_fit(Za, ya, classes=[0, 1])  # premier contact avec les données

# %%
courbe_perte = None  # TODO : 120 appels à partial_fit, et à chaque fois la entropie croisée moyenne sur Za
courbe_acc = None  # TODO : accuracy_score(yt, suivi.predict(Zt)) à chaque époque

# %%
if courbe_perte is not None:
    plt.figure(figsize=(8.6, 3.4))  # deux courbes, deux axes
    plt.plot(courbe_perte, label="entropie croisée sur l'apprentissage")  # doit descendre
    plt.plot(courbe_acc, label="exactitude sur le test")  # peut plafonner
    plt.xlabel("époque (passage complet sur les 1200 lignes)")
    plt.ylabel("valeur")
    plt.legend()
    plt.show()  # affiche
else:
    print("Étape 8 inachevée : bouclez partial_fit et notez perte et exactitude à chaque tour.")

# %% [markdown]
# **Repère de l'étape 8.** La perte doit passer de 0,5013 à 0,1900, et l'exactitude atteint
# son plafond de 92,50 % dès l'époque 31 : les 89 époques suivantes n'apprennent rien de
# nouveau.

# %%
controle("entropie croisée à l'époque 1", None if courbe_perte is None else round(float(courbe_perte[0]), 4), 0.5013)
controle("entropie croisée à l'époque 120", None if courbe_perte is None else round(float(courbe_perte[-1]), 4), 0.19)
controle("époque du premier 92,50 %", None if courbe_acc is None else int(next(i for i, v in enumerate(courbe_acc) if v >= max(courbe_acc)) + 1), 31)

# %% [markdown]
# ## Questions écrites, à rendre avec le notebook
#
# **1.** Pourquoi la descente à α = 0,35 retombe-t-elle exactement sur `LinearRegression` ?
# Que dit cette égalité sur la convexité de la perte quadratique ?
#
# **2.** Avec α = 0,02, après 80 pas, la droite vaut `T ≈ −0,001551·R + 53,6278` au lieu de
# `−0,001609·R + 55,6814`. Dites en une phrase ce qui manque : un mauvais α, ou pas assez de
# pas ? Comment le distingueriez-vous sur la courbe ?
#
# **3.** Vous oubliez `StandardScaler` avant le réseau. Que devient la perte au premier pas,
# et pourquoi ? Comparez avec ce qui se passait pour la descente de la partie A.
#
# **4.** Le réseau et la régression logistique donnent tous deux 92,50 %. Pourquoi est-ce la
# forêt qu'on choisirait quand même sur ce jeu, avant toute considération de score ?

# %% [markdown]
# ## À retenir
#
# - **α est un engagement, pas un réglage.** 0,35 converge, 1,01 diverge : même point de
#   départ, même perte, comportement opposé.
# - **Sur une perte quadratique en une variable, il n'y a qu'un minimum** : la descente doit
#   retomber sur la formule analytique. Si elle s'en écarte, c'est votre code.
# - **Un paramètre se compte avant de se laisser utiliser.** 80 + 136 + 9 = 225, et le rapport 225 / 1200 se lit.
# - **Forêt petite donnée, réseau grosse donnée** — et le plancher à 68,75 % dans la poche.
#
# **Corrigé détaillé, avec les sorties attendues** :
# [`corriges/corrige_4_reseaux.ipynb`](corriges/corrige_4_reseaux.ipynb)
