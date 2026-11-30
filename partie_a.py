#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP5 - Saturation de TF dans BM25 : PARTIE A
Indexation et recherche d'information - FIGL2 - Enseignante : F. Chaabane

Etudiant : Taher YAHIA (taher.yahia@isimg.tn)

Partie A : on isole la composante TF saturee, sans IDF, dans le cas |D| = avgdl
(donc K_D = k1).

    TF_sat(t, D) = tf(t,D) * (k1 + 1) / ( tf(t,D) + K_D )
    K_D          = k1 * ( 1 - b + b * |D| / avgdl )

Usage : python3 partie_a.py      (affiche A1 a A5 et ecrit sorties/tp5_A3_saturation.png)
"""

import math
import os

# =====================================================================
# A1 - Programmer la composante TF saturee
# =====================================================================

def tf_sat(tf, k1=1.2, b=0.75, dl=None, avgdl=None):
    """Composante TF saturee de BM25.

    Si dl et avgdl ne sont pas fournis, on suppose |D| = avgdl (donc K_D = k1).
    tf      : frequence du terme dans le document
    k1      : parametre de saturation
    b       : parametre de normalisation de longueur
    dl      : |D|, longueur du document (termes indexes)
    avgdl   : longueur moyenne des documents de la collection
    """
    if dl is None or avgdl is None:
        K = k1                                  # |D| = avgdl  ->  K_D = k1
    else:
        K = k1 * (1 - b + b * dl / avgdl)       # normalisation de longueur
    if tf == 0:
        return 0.0
    return tf * (k1 + 1) / (tf + K)


# =====================================================================
# A2 - Tableau : TF sature, gain par rapport a la ligne precedente,
#      pourcentage de la borne k1 + 1
# =====================================================================

def a2(k1=1.2):
    print("=" * 74)
    print(f"A2 - Saturation du TF pour k1 = {k1} (|D| = avgdl, borne = k1 + 1 = {k1 + 1:.2f})")
    print("=" * 74)
    tf_valeurs = [1, 2, 3, 5, 10, 20, 50]
    print(f"{'tf':>5}{'TF_sat':>12}{'gain / ligne prec.':>22}{'gain par occurrence':>22}"
          f"{'% de la borne':>18}")
    print("-" * 88)
    precedent = None
    precedent_tf = None
    for tf in tf_valeurs:
        val = tf_sat(tf, k1)
        if precedent is None:
            gain, gain_occ = "-", "-"
        else:
            gain = f"{val - precedent:+.4f}"
            gain_occ = f"{(val - precedent) / (tf - precedent_tf):.4f}"
        pct = 100 * val / (k1 + 1)
        print(f"{tf:>5}{val:>12.4f}{gain:>22}{gain_occ:>22}{pct:>17.2f}%")
        precedent, precedent_tf = val, tf
    print("-" * 88)
    print(f"Borne : lim(tf -> inf) TF_sat = k1 + 1 = {k1 + 1:.2f}")
    print("Lecture : le GAIN PAR OCCURRENCE AJOUTEE diminue a chaque fois alors que le TF brut")
    print("augmenterait de 1.0000 a chaque occurrence : c'est exactement la saturation.")
    print(f"Comparez : 1re occurrence = +{tf_sat(1, k1):.4f}, 50e occurrence = +"
          f"{(tf_sat(50, k1) - tf_sat(20, k1)) / 30:.4f}")
    print("A comparer avec la diapo 31 du cours : meme progression (1.0000 puis 1.3750 ...),")
    print(f"et le tableau atteint {100 * tf_sat(50, k1) / (k1 + 1):.2f} % de la borne des tf = 50.")


# =====================================================================
# A3 - Courbes TF_sat(tf) pour plusieurs k1, TF brut, bornes
# =====================================================================

def a3(k1_liste=(0.5, 1.2, 2.0, 10.0)):
    print("\n" + "=" * 74)
    print("A3 - Courbes de saturation (graphique : sorties/tp5_A3_saturation.png)")
    print("=" * 74)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs("sorties", exist_ok=True)
    tfs = list(range(0, 31))
    couleurs = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for k1, couleur in zip(k1_liste, couleurs):
        ax.plot(tfs, [tf_sat(tf, k1) for tf in tfs], color=couleur, linewidth=2,
                label=f"BM25  k1 = {k1}")
        ax.axhline(k1 + 1, color=couleur, linestyle=":", linewidth=1)
    ax.plot(tfs, tfs, color="black", linestyle="--", linewidth=1.5, label="TF brut  y = tf")
    # k1 -> 0 : TF_sat = 1 pour tout tf >= 1 (modele booleen)
    ax.plot(tfs, [tf_sat(tf, 0.01) for tf in tfs], color="grey", linewidth=1, alpha=0.8,
            label="k1 = 0.01  (limite booleenne)")
    ax.axhline(1.0, color="grey", linestyle=":", linewidth=1)
    ax.annotate("borne k1 + 1", xy=(24, 11.2), fontsize=8, color="#9467bd")
    ax.set_xlabel("tf : nombre d'occurrences du terme dans le document")
    ax.set_ylabel("TF_sat(t, D)")
    ax.set_title("TP5 - A3 : saturation du TF dans BM25 (pointilles = borne k1 + 1)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("sorties/tp5_A3_saturation.png", dpi=150)
    plt.close(fig)

    print("Courbes tracees pour k1 in", k1_liste, "+ TF brut + asymptotes k1+1.")
    print("\nVerification numerique de la limite k1 -> 0 (k1 = 0.01) :")
    for tf in (1, 3, 10, 30):
        print(f"  tf = {tf:>2} : TF_sat = {tf_sat(tf, 0.01):.4f}")
    print("  -> TF_sat -> 1 des que tf >= 1 : seule la PRESENCE du terme compte.")
    print("\nReponses :")
    print("  * courbe la plus proche du modele BOOLEEN : k1 = 0.5 (plate, rasante, elle sature")
    print("    presque immediatement ; a la limite k1 -> 0 elle devient la constante 1).")
    print("  * courbe la plus proche du TF BRUT (y = tf) : k1 = 10 (elle monte presque")
    print("    lineairement sur [0, 30] ; quand k1 -> infini, TF_sat -> tf).")
    print(f"  * a l'origine toutes les courbes valent {tf_sat(1, 1.2):.4f} (= 1 pour tf = 1) : le")
    print("    TF sature ne depend de k1 qu'a partir de tf >= 2.")


# =====================================================================
# A4 - Demonstration : moitie de la borne pour tf = K_D, fraction p pour
#      tf = K_D * p / (1 - p)
# =====================================================================

def a4(k1=1.2):
    print("\n" + "=" * 74)
    print(f"A4 - Demonstration : TF_sat = (k1+1) * tf/(tf + K_D)  avec k1 = {k1} (K_D = k1)")
    print("=" * 74)
    print("Soit B = k1 + 1 la borne. On cherche la fraction p de B atteinte :")
    print("    TF_sat / B = tf / (tf + K_D) = p")
    print("  <=>  tf = p (tf + K_D)  <=>  tf (1 - p) = p K_D  <=>  tf = K_D * p / (1 - p).")
    print("\nCas p = 1/2 :  tf = K_D = k1  ->  TF_sat = B / 2.")
    print("Cas p -> 1   :  tf -> infini (la borne n'est jamais atteinte, seulement approchee).")
    print(f"\nK_D = k1 = {k1}  (|D| = avgdl),  B = {k1 + 1:.4f}")
    print(f"\n{'p':>6}{'tf theorique':>16}{'TF_sat(tf)':>14}{'p * B':>10}{'ecart':>10}")
    print("-" * 74)
    for p in (0.5, 0.9):
        tf_theorique = k1 * p / (1 - p)
        val = tf_sat(tf_theorique, k1)
        print(f"{p:>6.2f}{tf_theorique:>16.4f}{val:>14.4f}{p * (k1 + 1):>10.4f}"
              f"{abs(val - p * (k1 + 1)):>10.2e}")
    print("-" * 74)
    print(f"p = 0.5 : tf = {k1} -> TF_sat = {tf_sat(k1, k1):.4f} = {k1 + 1:.4f} / 2 "
          f"= {(k1 + 1) / 2:.4f}  (verifie)")
    print(f"p = 0.9 : tf = {k1 * 0.9 / 0.1:.1f} -> TF_sat = {tf_sat(10.8, k1):.4f} = "
          f"0.9 x {k1 + 1:.4f} = {0.9 * (k1 + 1):.4f}  (verifie)")
    print("Interpretation : pour depasser 90 % de la borne il faut deja tf = 10.8, soit 9 fois")
    print(f"plus d'occurrences que pour 50 % : le rendement marginal s'effondre.")


# =====================================================================
# A5 - Document court vs document long
# =====================================================================

def a5(k1=1.2, b=0.75, tf=3, avgdl=100):
    print("\n" + "=" * 74)
    print(f"A5 - tf = {tf}, k1 = {k1}, b = {b}, avgdl = {avgdl}")
    print("=" * 74)
    print(f"{'document':<16}{'|D|':>6}{'|D|/avgdl':>11}{'K_D':>9}{'TF_sat':>10}"
          f"{'% de la borne':>16}")
    print("-" * 74)
    for nom, dl in (("court", 50), ("long", 200)):
        K = k1 * (1 - b + b * dl / avgdl)
        val = tf_sat(tf, k1, b, dl, avgdl)
        print(f"{nom:<16}{dl:>6}{dl / avgdl:>11.2f}{K:>9.4f}{val:>10.4f}"
              f"{100 * val / (k1 + 1):>15.2f}%")
    print("-" * 74)
    print("La saturation arrive PLUS VITE dans le document COURT :")
    print("  K_D(court) = 0.750 < K_D(long) = 2.100, or TF_sat = B * tf/(tf + K_D) :")
    print("  plus K_D est petit, plus tf/(tf + K_D) est proche de 1 pour un meme tf.")
    print("C'est logique : la normalisation de longueur dit qu'un terme rare dans un document")
    print("court est un signal FORT (le document parle peu, et il parle de ca), alors que 3")
    print("occurrences dans un document 4 fois plus long que la moyenne sont un signal plus")
    print("faible : un long document doit repeter davantage pour convaincre.")


if __name__ == "__main__":
    print("=" * 74)
    print("TP5 - PARTIE A : saturation de TF dans BM25")
    print("=" * 74)
    print("\nA1 - fonction tf_sat() implementee (voir plus haut dans le fichier) :")
    print("    K = k1                          si |D| = avgdl")
    print("    K = k1 * (1 - b + b*dl/avgdl)   sinon")
    print("    TF_sat = tf * (k1 + 1) / (tf + K)  et  TF_sat = 0 si tf = 0")
    print(f"    controle : tf_sat(1) = {tf_sat(1):.4f}, tf_sat(0) = {tf_sat(0):.4f}, "
          f"borne = {1.2 + 1:.4f}")
    assert tf_sat(0) == 0.0
    assert abs(tf_sat(1) - 1.0) < 1e-12            # tf = 1 avec K = k1 -> exactement 1
    assert abs(tf_sat(10 ** 9) - 2.2) < 1e-6       # borne k1 + 1 jamais depassee

    a2()
    a3()
    a4()
    a5()
    print("\nFin de la partie A.")
