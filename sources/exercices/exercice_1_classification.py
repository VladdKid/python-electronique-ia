# %% [markdown]
# # Exercice 1 — Classification : la matrice comptée à la main, puis vérifiée
#
# [![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/python-electronique-ia/blob/main/exercices/exercice_1_classification.ipynb)
# [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/VladdKid/python-electronique-ia/HEAD?labpath=exercices%2Fexercice_1_classification.ipynb)
#
# **Durée : 60 minutes, en binôme.** Diapositive 19 du diaporama « Introduction à l'IA ».
#
# **L'exercice.** Vous comptez les quatre cases de la matrice de confusion **avec
# numpy**, avant d'appeler `confusion_matrix`. Le chiffre que vous ne savez pas
# retrouver vous-même ne vous appartient pas.
#
# **Ce que vous rendez**
#
# 1. la matrice comptée à la main, et celle de scikit-learn ;
# 2. le rappel et la précision en pourcentage, deux décimales ;
# 3. le seuil que votre binôme choisirait à l'atelier, justifié **en une phrase** ;
# 4. la réponse aux quatre questions écrites de la dernière section.
#
# **Le chemin, cellule par cellule**
#
# | Étape | Ce que vous faites |
# |-------|--------------------|
# | 1 | Charger `maintenance_capteurs.csv` : forme, proportion de défauts, description |
# | 2 | Découper avec `train_test_split`, sans casser l'équilibre des classes |
# | 3 | Normaliser **puis** apprendre, dans un seul `Pipeline`, sur l'apprentissage seul |
# | 4 | `predict_proba` : histogramme des probabilités des sains et des défauts |
# | 5 | Choisir le seuil vous-même, compter VN / FP / FN / VP, comparer à `confusion_matrix` |
# | 6 | Écrire rappel et précision, puis discuter le seuil |
#
# **Quatre mots, tous mesurables.**
#
# - **Exactitude** : parmi toutes les lignes, la fraction bien classées.
# - **Rappel** : parmi les *vrais* défauts, la fraction détectée. C'est le nombre de pannes ratées.
# - **Précision** : parmi les lignes *annoncées* défaut, la fraction qui en sont vraiment.
# - **Seuil** : la probabilité à partir de laquelle on crie « défaut ». 0,5 par défaut ;
#   c'est un choix d'atelier, pas une loi de la physique.

# %% [markdown]
# ## Utilisation en ligne (Google Colab)
#
# Cette cellule ne fait rien sur votre ordinateur. Dans Google Colab, elle clone le
# dépôt public (données comprises) et place le notebook à sa racine, afin que les
# chemins `data/...` fonctionnent. Exécutez-la en premier.

# %%
import os  # manipulation des chemins et du dossier courant
import subprocess  # lance la commande git clone
import sys  # permet de détecter l'environnement Colab

DEPOT = "https://github.com/VladdKid/python-electronique-ia.git"  # adresse publique du cours
DOSSIER = "python-electronique-ia"  # dossier local créé par le clone

if "google.colab" in sys.modules and not os.path.isdir("data"):  # uniquement dans Colab, si les données manquent
    if not os.path.isdir(DOSSIER):  # évite de cloner deux fois le dépôt
        subprocess.run(["git", "clone", "--depth", "1", DEPOT, DOSSIER], check=True)  # télécharge le cours
    os.chdir(DOSSIER)  # se place à la racine du dépôt cloné
    print(f"Dépôt prêt : {os.getcwd()}")  # confirme le dossier de travail

# %% [markdown]
# ## Cellule de contrôle — à exécuter une fois

# %%
import numpy as np  # compteurs et masques booléens
import pandas as pd  # lecture du CSV et tableaux
import matplotlib.pyplot as plt  # histogrammes de la probabilité

from sklearn.model_selection import train_test_split  # découpage reproductible
from sklearn.pipeline import make_pipeline  # attache normalisation et modèle
from sklearn.preprocessing import StandardScaler  # z = (x − µ) / σ
from sklearn.linear_model import LogisticRegression  # la sortie σ(w·x + b)
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, precision_score  # métriques


def controle(nom, obtenu, attendu):
    """Compare votre valeur au repère mesuré par la séance sur ces mêmes fichiers."""
    if obtenu is None:  # vous n'avez pas encore remplacé None par votre calcul
        print(f"• {nom} : pas encore calculé. Repère de la séance : {attendu}")
        return False
    ok = obtenu == attendu  # comparaison exacte : les repères sont entiers ou arrondis à 4 décimales
    print(f"{'[OK]      ' if ok else '[à revoir]'} {nom} : vous {obtenu} | repère {attendu}")
    return ok


def pourcentage(taux, decimales=2):
    """Écrit un taux en français : virgule décimale, deux chiffres."""
    return f"{taux * 100:.{decimales}f}".replace(".", ",") + " %"


def pret(*noms):
    """Vrai si toutes les variables existent — évite qu'une cellule plante avant l'étape 3."""
    return all(nom in globals() for nom in noms)

# %% [markdown]
# ## 1. Charger et regarder la table
#
# Un modèle lancé sur une table qu'on n'a pas regardée ne peut pas être défendu. Les
# quatre grandeurs du moteur sont la vibration (g RMS), la température (°C), le courant
# (A) et le régime (tr/min) ; l'étiquette `defaut` vaut 1 pour une machine défaillante.

# %%
COLONNES = ["vibration_rms", "temperature_C", "courant_A", "regime_tr_min"]  # les quatre capteurs

mesures = pd.read_csv("data/maintenance_capteurs.csv")  # la table des figures du diaporama

# %% [markdown]
# **Étape 1 — à vous.** Trois lignes, dans l'ordre : la forme de la table, la
# répartition des étiquettes en pourcentages (`value_counts(normalize=True)`), puis la
# description statistique des colonnes (`mesures[COLONNES].describe()`).
#
# *Indice.* `describe()` affiche `mean` et `std` par colonne. Gardez la ligne
# `regime_tr_min` en tête : elle va expliquer pourquoi la normalisation n'est pas
# une politesse.

# %%
# TODO : print(mesures.shape)



# %% [markdown]
# **Vérification — est-ce bien la table des figures ?**

# %%
controle("nombre de lignes", None, 1600)
controle("nombre de lignes de défaut", None, 500)
controle("proportion de défaut", None, "31,25 %")

# %% [markdown]
# ## 2. Découper avant de calculer
#
# **Étape 2.** Trois arguments décident de tout :
#
# - `test_size` : la fraction gardée pour le test — un quart, comme sur les diapositives ;
# - `stratify` : la colonne d'étiquette, pour que les deux moitiés gardent la même
#   proportion de défauts (sinon une moitié peut n'en contenir aucune) ;
# - `random_state` : **42**, la graine de toutes les figures du diaporama. Avec une autre
#   graine, vos chiffres ne seront pas ceux de la diapositive — ce n'est pas un bug.

# %%
X = mesures[COLONNES].to_numpy(float)  # variables d'entrée : tableau à deux dimensions
y = mesures["defaut"].to_numpy(int)  # cible : 0 = sain, 1 = défaillant

# TODO : X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=..., stratify=..., random_state=...)



# %% [markdown]
# **Vérification — le découpage des figures**

# %%
controle("lignes d'apprentissage", None, 1200)
controle("lignes de test", None, 400)
controle("défauts dans l'apprentissage", None, 375)
controle("défauts dans le test", None, 125)

# %% [markdown]
# ## 3. Normaliser, puis apprendre — dans un seul objet
#
# **Étape 3.** Le régime tourne vers 1413 tr/min, la vibration autour de 0,54 g : sans
# remise à l'échelle, la première colonne écrase les trois autres. `StandardScaler` écrit
# `z = (x − µ) / σ`, avec `µ` et `σ` calculés **sur l'apprentissage uniquement** ; sinon
# le test participe à sa propre évaluation, et on appelle ça une *fuite* (diapositive 15).
#
# `make_pipeline` attache le réducteur et le modèle : un seul `.fit`, un seul
# `.predict`, et l'oubli devient impossible à écrire.

# %%
# TODO : modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=..., random_state=...))
# TODO : modele.fit(X_app, y_app)          # sur quoi exactement, et pourquoi ?



# %% [markdown]
# **Vérification — les cinq paramètres appris.** `coef_` et `intercept_` appartiennent au
# modèle *intérieur* du pipeline : `modele.named_steps["logistique"].coef_`. Arrondissez à
# 4 décimales avant de comparer.

# %%
controle("coefficients (vibration, température, courant, régime)", None, [1.9792, 0.9368, 0.661, -1.0191])
controle("constante d'intercept", None, -1.4815)

# %% [markdown]
# Ce que ces nombres veulent dire : la **vibration** pousse le plus fortement vers
# « défaillant » (+1,98 sur l'échelle réduite), le **régime** tire vers « sain » (−1,02).
# Des coefficients ne sont comparables qu'après normalisation.

# %% [markdown]
# ## 4. La probabilité, avant la décision
#
# **Étape 4.** Deux histogrammes de la probabilité Predicted, un pour les sains, un pour
# les défauts : c'est la seule image qui montre *où* le seuil va faire mal.
#
# *Indice.* `predict_proba` rend deux colonnes. La colonne 1 est la classe 1
# (« défaillant ») parce que `classes_` vaut `[0, 1]` — vérifiez, ne le supposez pas.

# %%
# TODO : proba = modele.predict_proba(X_test)[:, 1]
# TODO : prediction = modele.predict(X_test)
# TODO : plt.hist(proba[y_test == 0], bins=20, alpha=.6, label="vraiment sains")
# TODO : plt.hist(proba[y_test == 1], bins=20, alpha=.6, label="vraiment défaillants")
# TODO : plt.xlabel("probabilité annoncée par le modèle") ; plt.ylabel("nombre de relevés") ; plt.legend()



# %% [markdown]
# **Vérification — la colonne 1, pas la 0.** Comptez les relevés du test dont la
# probabilité dépasse 0,9 : c'est le coin droit de l'histogramme, là où le modèle est sûr.

# %%
if pret("proba", "y_test"):
    print(f"relevés de test à p > 0,9 : {int((proba > 0.9).sum())} sur {len(proba)}")
    print(f"plus grande probabilité atteinte : {proba.max():.4f}")
else:
    print("Étape 4 incomplète : calculez `proba` avant cette cellule.")

# %% [markdown]
# ## 5. Compter la matrice vous-même
#
# **Étape 5 — le cœur de l'exercice.** Avec des masques booléens numpy, comptez les
# quatre cases, puis comparez à `confusion_matrix(y_test, prediction)` :
#
# - **VP** : défaut annoncé défaut — la panne rattrapée ;
# - **FN** : défaut annoncé sain — la panne ratée ;
# - **FP** : sain annoncé défaut — la fausse alerte ;
# - **VN** : sain annoncé sain.
#
# *Indice.* `np.count_nonzero((reel == 1) & (annonce == 1))` fait un VP. Les deux
# conditions se lisent comme une phrase.

# %%
# TODO : reel_defaut = y_test == 1        # les lignes vraiment défaillantes
# TODO : annonce_defaut = prediction == 1  # les lignes annoncées défaillantes
# TODO : VP = np.count_nonzero(reel_defaut & annonce_defaut)
# TODO : FN = ...
# TODO : FP = ...
# TODO : VN = ...

if pret("VP", "FN", "FP", "VN"):
    matrice_a_la_main = [[VN, FP], [FN, VP]]  # lignes = réalité, colonnes = annonce
    print("votre matrice :", matrice_a_la_main)
    if pret("prediction"):
        print("celle de scikit :", confusion_matrix(y_test, prediction).tolist())
else:
    print("Étape 5 incomplète : comptez VP, FN, FP, VN avec des masques numpy.")

# %% [markdown]
# **Vérification — la matrice de la séance**

# %%
controle("matrice comptée à la main [[VN, FP], [FN, VP]]", None, [[266, 9], [21, 104]])
controle("matrice de scikit-learn", None, [[266, 9], [21, 104]])

# %% [markdown]
# ## 6. Rappel, précision, et le choix du seuil
#
# **Étape 6.** Écrivez les deux formules avec vos quatre entiers, puis vérifiez-les contre
# `recall_score` et `precision_score`. Un atelier qui préfère rater une alerte plutôt
# qu'une panne paie la différence en fausses alertes : c'est ce que le couple
# (rappel, fausses alertes) raconte.

# %%
# TODO : rappel = VP / (VP + FN)
# TODO : precision = VP / (VP + FP)
# TODO : exactitude = (VP + VN) / len(y_test)

if pret("rappel", "precision", "exactitude"):
    print(f"rappel     : {pourcentage(rappel)}")
    print(f"précision  : {pourcentage(precision)}")
    print(f"exactitude : {pourcentage(exactitude)}")
else:
    print("Étape 6 incomplète : calculez rappel, precision, exactitude.")

# %%
controle("rappel au seuil 0,5", None, "83,20 %")
controle("précision au seuil 0,5", None, "92,04 %")
controle("exactitude au seuil 0,5", None, "92,50 %")

# %% [markdown]
# **Le seuil est une décision d'atelier, pas un théorème.** Le même vecteur `proba`,
# quatre seuils, quatre couples différents.

# %%
if pret("proba", "y_test"):
    for seuil in [0.3, 0.5, 0.8, 0.9]:  # quatre décisions plausibles
        annonce = (proba >= seuil).astype(int)  # on crie « défaut » à partir du seuil
        case = confusion_matrix(y_test, annonce)  # lignes = réalité, colonnes = annonce
        rappel_s = case[1, 1] / (case[1, 0] + case[1, 1])  # défauts rattrapés / défauts réels
        fausses = case[0, 1]  # sains annoncés défaillants
        print(f"seuil {seuil:.1f} → rappel {pourcentage(rappel_s)} | {fausses} fausses alertes")
    print("repères de la séance : 0,3 → 88,00 % / 25 · 0,5 → 83,20 % / 9 · "
          "0,8 → 74,40 % / 3 · 0,9 → 60,00 % / 2")
else:
    print("Étape 4 incomplète : calculez `proba` avant cette cellule.")

# %% [markdown]
# ### Le plancher à connaître
#
# Quelle exactitude obtient-on en répondant « tout va bien » à chaque ligne ? Ce chiffre
# est le plancher en dessous duquel un modèle n'a aucun droit d'exister.

# %%
if pret("y_test"):
    plancher = accuracy_score(y_test, np.zeros_like(y_test))  # répondre « sain » à toutes les lignes
    print(f"réponse « tout sain » : {pourcentage(plancher)} d'exactitude — repère de la séance : 68,75 %")
else:
    print("Étape 2 incomplète : `y_test` n'existe pas encore.")

# %% [markdown]
# ## Questions écrites (à joindre au rendu)
#
# 1. Pourquoi `predict_proba(X_test)[:, 1]` et pas `[:, 0]` ? Répondez en citant
#    `modele.named_steps["logistique"].classes_`.
# 2. Pour un moteur dont la panne coûte une journée d'arrêt, quel seuil choisissez-vous :
#    0,3, 0,5 ou 0,8 ? Une phrase, en mentionnant le nombre de fausses alertes.
# 3. Un relevé sort à `p = 0,9996`. Que faites-vous de cette ligne à l'atelier ?
# 4. Si vos quatre entiers ne tombent pas sur 266 / 9 / 21 / 104, que vérifiez-vous en
#    premier — le modèle, le seuil, le découpage ou la normalisation ? Justifiez.

# %% [markdown]
# ## À retenir
#
# - Un découpage figé (`random_state=42`) rend votre chiffre vérifiable par n'importe qui.
# - Normaliser **après** le découpage, jamais avant : c'est la définition de la fuite.
# - L'exactitude seule ne dit rien des 21 pannes ratées ; le rappel, si.
# - Le seuil est une décision d'atelier, pas une sortie de l'algorithmique.
#
# **Corrigé détaillé, avec les sorties attendues** :
# [`corriges/corrige_1_classification.ipynb`](corriges/corrige_1_classification.ipynb)
