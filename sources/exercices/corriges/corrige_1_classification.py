# %% [markdown]
# # Corrigé — Exercice 1 : classification et matrice de confusion
#
# Version entièrement exécutée de [`exercice_1_classification.ipynb`](../exercice_1_classification.ipynb).
# Chaque cellule de contrôle imprime `[OK]` quand votre résultat tombe sur le repère
# mesuré sur `data/maintenance_capteurs.csv` avec les graines de la séance.
#
# **Ce que le corrigé ajoute par rapport à l'énoncé** : une ligne d'interprétation après
# chaque chiffre. En examen, le chiffre sans phrase ne rapporte rien.

# %% [markdown]
# ## Utilisation en ligne (Google Colab)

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

# %% [markdown]
# ## 1. Charger et regarder

# %%
COLONNES = ["vibration_rms", "temperature_C", "courant_A", "regime_tr_min"]  # les quatre capteurs

mesures = pd.read_csv("data/maintenance_capteurs.csv")  # la table des figures du diaporama
print("forme de la table :", mesures.shape)  # (1600, 5) : quatre capteurs et l'étiquette
mesures["defaut"].value_counts(normalize=True)  # proportion de chaque étiquette, avant tout modèle

# %%
controle("nombre de lignes", int(mesures.shape[0]), 1600)
controle("nombre de lignes de défaut", int(mesures["defaut"].sum()), 500)
controle("proportion de défaut", pourcentage(float(mesures["defaut"].mean())), "31,25 %")

# %% [markdown]
# **À lire dans `describe()`.** Le régime est autour de 1413 tr/min, la vibration de
# 0,54 g : trois ordres de grandeur d'écart. C'est pour ça que l'étape 3 n'est pas
# optionnelle.

# %%
mesures[COLONNES].describe().round(2)  # moyenne et écart-type par capteur

# %% [markdown]
# ## 2. Découper avant de calculer

# %%
X = mesures[COLONNES].to_numpy(float)  # variables d'entrée : tableau à deux dimensions
y = mesures["defaut"].to_numpy(int)  # cible : 0 = sain, 1 = défaillant

X_app, X_test, y_app, y_test = train_test_split(  # un quart réservé au test
    X, y, test_size=0.25, stratify=y, random_state=42  # 42 : la graine des figures du diaporama
)

controle("lignes d'apprentissage", len(X_app), 1200)
controle("lignes de test", len(X_test), 400)
controle("défauts dans l'apprentissage", int(y_app.sum()), 375)
controle("défauts dans le test", int(y_test.sum()), 125)

# %% [markdown]
# `stratify=y` donne 375 défauts d'un côté et 125 de l'autre : exactement 31,25 % dans
# les deux moitiés. Sans `stratify`, cette égalité n'est pas garantie, et le rappel du
# test ne veut plus rien dire.

# %% [markdown]
# ## 3. Normaliser, puis apprendre

# %%
modele = make_pipeline(  # un seul objet : réducteur puis classifieur
    StandardScaler(),  # z = (x − µ) / σ, appris sur X_app uniquement
    LogisticRegression(max_iter=2000, random_state=2026),  # 2000 passes : 100 ne suffisent pas
)
modele.fit(X_app, y_app)  # jamais X_test ici

lr = modele.named_steps["logisticregression"]  # make_pipeline nomme en minuscules
sc = modele.named_steps["standardscaler"]  # idem pour le réducteur
coef = [round(float(v), 4) for v in lr.coef_[0]]  # un coefficient par capteur
b0 = round(float(lr.intercept_[0]), 4)  # la constante du seuil
controle("coefficients (vibration, température, courant, régime)", coef, [1.9792, 0.9368, 0.661, -1.0191])
controle("constante d'intercept", b0, -1.4815)

# %%
pd.DataFrame({"capteur": COLONNES,  # une ligne par capteur
              "µ (moyenne d'apprentissage)": sc.mean_.round(3),
              "σ (écart-type)": sc.scale_.round(3),
              "coefficient w": lr.coef_[0].round(3)}).to_string(index=False)

# %% [markdown]
# **Lecture.** Vibration +1,98 : c'est le capteur qui fait basculer la décision. Régime
# −1,02 : plus le moteur tourne vite, plus le modèle penche vers « sain » — à vérifier
# avec un métier, pas avec les maths. Température +0,94, courant +0,66.
#
# `make_pipeline` nomme chaque étape avec le nom de la classe **en minuscules** :
# `modele.named_steps["logisticregression"]`. Pour choisir vous-même les noms, écrivez le
# pipeline à la main : `Pipeline([("normalisation", StandardScaler()), ("classifieur", ...)])`.
# En Colab, l'astuce reste `modele[-1]` : le dernier objet de la liste.

# %% [markdown]
# ## 4. La probabilité, avant la décision

# %%
proba = modele.predict_proba(X_test)[:, 1]  # colonne 1 = classe 1 = « défaillant »
prediction = modele.predict(X_test)  # la décision au seuil de 0,5

print("classes_ du modèle :", lr.classes_)  # [0 1]
print(f"relevés de test à p > 0,9 : {int((proba > 0.9).sum())} sur {len(proba)}")
print(f"plus grande probabilité atteinte : {proba.max():.4f}")

plt.figure(figsize=(7.2, 3.4))  # deux histogrammes superposés
plt.hist(proba[y_test == 0], bins=20, alpha=.6, label="vraiment sains")  # masse à gauche
plt.hist(proba[y_test == 1], bins=20, alpha=.6, label="vraiment défaillants")  # masse à droite
plt.axvline(0.5, color="k", ls="--", lw=1.2)  # le seuil par défaut
plt.xlabel("probabilité annoncée par le modèle")  # ce que le modèle croit savoir
plt.ylabel("nombre de relevés")  # combien de lignes
plt.legend()  # laquelle est laquelle
plt.show()  # affiche

# %% [markdown]
# Les deux nuées se chevauchent au milieu : c'est là que le seuil déplace les erreurs.
# À droite de 0,9, le modèle est sûr — et il a presque toujours raison.

# %% [markdown]
# ## 5. Compter la matrice vous-même

# %%
reel_defaut = y_test == 1  # les lignes vraiment défaillantes
annonce_defaut = prediction == 1  # les lignes annoncées défaillantes

VP = int(np.count_nonzero(reel_defaut & annonce_defaut))  # panne rattrapée
FN = int(np.count_nonzero(reel_defaut & ~annonce_defaut))  # panne ratée
FP = int(np.count_nonzero(~reel_defaut & annonce_defaut))  # fausse alerte
VN = int(np.count_nonzero(~reel_defaut & ~annonce_defaut))  # machine laissée tranquille

matrice_a_la_main = [[VN, FP], [FN, VP]]  # lignes = réalité, colonnes = annonce
print("votre matrice   :", matrice_a_la_main)
print("celle de scikit :", confusion_matrix(y_test, prediction).tolist())

controle("matrice comptée à la main [[VN, FP], [FN, VP]]", matrice_a_la_main, [[266, 9], [21, 104]])
controle("matrice de scikit-learn", confusion_matrix(y_test, prediction).tolist(), [[266, 9], [21, 104]])

# %% [markdown]
# **Les 21 de la case FN sont les 21 pannes ratées.** C'est le seul nombre de toute cette
# page qui parle de machines cassées.

# %% [markdown]
# ## 6. Rappel, précision, seuil

# %%
rappel = VP / (VP + FN)  # 104 / 125
precision = VP / (VP + FP)  # 104 / 113
exactitude = (VP + VN) / len(y_test)  # 370 / 400

print(f"rappel     : {pourcentage(rappel)}")
print(f"précision  : {pourcentage(precision)}")
print(f"exactitude : {pourcentage(exactitude)}")

controle("rappel au seuil 0,5", pourcentage(rappel), "83,20 %")
controle("précision au seuil 0,5", pourcentage(precision), "92,04 %")
controle("exactitude au seuil 0,5", pourcentage(exactitude), "92,50 %")
controle("rappel (scikit)", pourcentage(recall_score(y_test, prediction)), "83,20 %")
controle("précision (scikit)", pourcentage(precision_score(y_test, prediction)), "92,04 %")

# %%
for seuil in [0.3, 0.5, 0.8, 0.9]:  # quatre décisions plausibles
    annonce = (proba >= seuil).astype(int)  # on crie « défaut » à partir du seuil
    case = confusion_matrix(y_test, annonce)  # lignes = réalité, colonnes = annonce
    rappel_s = case[1, 1] / (case[1, 0] + case[1, 1])  # défauts rattrapés / défauts réels
    fausses = case[0, 1]  # sains annoncés défaillants
    print(f"seuil {seuil:.1f} → rappel {pourcentage(rappel_s)} | {fausses} fausses alertes")

# %%
plancher = accuracy_score(y_test, np.zeros_like(y_test))  # répondre « sain » à toutes les lignes
print(f"réponse « tout sain » : {pourcentage(plancher)} d'exactitude")
controle("plancher", pourcentage(plancher), "68,75 %")

# %% [markdown]
# **L'arbitrage, en une phrase.** Descendre le seuil de 0,5 à 0,3 fait passer le rappel
# de 83,20 % à 88,00 % — quatre pannes de plus rattrapées — pour seize fausses alertes
# de plus (9 → 25). Sur un moteur dont la panne coûte une journée d'arrêt, on paie les
# fausses alertes ; sur une ligne qui s'arrête pour un rien, on paie les pannes ratées.
# Le modèle ne tranche pas : c'est vous.

# %% [markdown]
# ## Réponses aux questions écrites
#
# **1. `[:, 1]` et pas `[:, 0]`.** `classes_` vaut `[0, 1]` : la colonne 0 du tableau
# rendu par `predict_proba` est la probabilité de la classe 0 (« sain »). Prendre `[:, 0]`
# inverserait toutes les décisions — et l'exactitude resterait identique, ce qui est
# exactement le piège : un chiffre qui ne bouge pas ne prouve pas que le code est juste.
#
# **2. Le seuil pour un moteur critique.** 0,3 : rappel 88,00 %, 25 fausses alertes sur
# 400 lignes. On accepte environ une visite inutile pour cinq sur trois afin de ne pas
# laisser partir une panne.
#
# **3. Un relevé à `p = 0,9996`.** On ne « vérifie » pas le modèle : on vérifie le
# capteur. Une probabilité aussi extrême sur une ligne isolée signale presque toujours
# une sonde déconnectée ou une erreur d'étiquetage, pas une machine en train de mourir.
#
# **4. Si la matrice ne tombe pas sur 266 / 9 / 21 / 104.** Dans cet ordre : le
# découpage (`random_state=42`, `stratify=y`), puis le seuil (0,5 par défaut), puis la
# normalisation (apprise sur `X_app` seulement), et le modèle en dernier. Un modèle
# différent peut donner un chiffre voisin ; un découpage différent donne un chiffre
# incomparable.

# %% [markdown]
# ## À retenir
#
# - `random_state=42` n'est pas une décoration : c'est ce qui rend deux rendus comparables.
# - La fuite est invisible dans l'exactitude et mortelle dans la discussion.
# - Rappel et précision se lisent ensemble, jamais l'un sans l'autre.
# - Le seuil est une décision d'atelier ; le modèle, lui, ne décide pas de son coût.
