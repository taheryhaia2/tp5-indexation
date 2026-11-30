#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP5 - Saturation de TF dans BM25 : PARTIE B
Indexation et recherche d'information - FIGL2 - Enseignante : F. Chaabane

Etudiant : Taher YAHIA (taher.yahia@isimg.tn)

Partie B : on compare TF-IDF et BM25 COMPLET (IDF + saturation + longueur) sur
un corpus de 5 documents ou D1 est une page "spam". Requete : "blockchain securite".

Tokenisation : texte.split() uniquement (ni mots vides ni racinisation), pour que
les calculs restent verifiables a la main.

Usage : python3 partie_b.py   (affiche B2 a B5, ecrit sorties/tp5_B4_spam.png
                              et sorties/tp5_B5_parametres.png)
"""

import math
from collections import Counter

from corpus import CORPUS, REQUETE
from partie_a import tf_sat


# =====================================================================
# Outils communs : longueurs, IDF, TF-IDF, BM25
# =====================================================================

def longueurs(corpus):
    """|D| = nombre de tokens (texte.split()) ; avgdl = moyenne sur la collection."""
    doc_len = {d: len(t.split()) for d, t in corpus.items()}
    avgdl = sum(doc_len.values()) / len(doc_len)
    return doc_len, avgdl


def idf(terme, corpus, doc_len=None):
    """IDF de Lucene (toujours positive) : ln(1 + (N - df + 0.5) / (df + 0.5))."""
    N = len(corpus)
    df = sum(1 for texte in corpus.values() if terme in texte.split())
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


def tf(terme, texte):
    return texte.split().count(terme)


def tfidf_poids(terme, texte, corpus):
    """Poids TF-IDF d'un terme dans un document (sans normalisation)."""
    t = tf(terme, texte)
    if t == 0:
        return 0.0
    return (1 + math.log10(t)) * idf(terme, corpus)


def scores_tfidf(requete, corpus, normaliser=False):
    """Score TF-IDF d'une requete sur chaque document.

    normaliser=False : score brut  sum_t w(t,D)          (accumulation, sensible a la longueur)
    normaliser=True  : similarite cosinus  sum_t w(t,D) / ||D||  (modele vectoriel du TP3)
    Le sujet demande "TF-IDF" ; on affiche les deux, le brut etant celui qui
    montre la faiblesse que BM25 corrige.
    """
    termes = requete.split()
    scores = {}
    for doc_id, texte in corpus.items():
        brut = 0.0
        for terme in set(termes):
            t = tf(terme, texte)
            if t == 0:
                continue
            w_q = idf(terme, corpus)              # poids de la requete = IDF
            w_d = (1 + math.log10(t)) * idf(terme, corpus)
            brut += w_q * w_d
        if normaliser:
            norme = 0.0
            for terme in set(texte.split()):
                w = (1 + math.log10(tf(terme, texte))) * idf(terme, corpus)
                norme += w * w
            brut = brut / math.sqrt(norme) if norme else 0.0
        scores[doc_id] = brut
    return scores


def bm25_contributions(requete, corpus, doc_len, avgdl, k1=1.2, b=0.75):
    """BM25 complet, detaille par terme : {doc_id: {terme: contribution}}."""
    N = len(corpus)
    details = {d: {} for d in corpus}
    for doc_id, texte in corpus.items():
        K = k1 * (1 - b + b * doc_len[doc_id] / avgdl)
        for terme in dict.fromkeys(requete.split()):
            t = tf(terme, texte)
            if t == 0:
                continue
            details[doc_id][terme] = idf(terme, corpus) * t * (k1 + 1) / (t + K)
    return details


def scores_bm25(requete, corpus, doc_len, avgdl, k1=1.2, b=0.75):
    details = bm25_contributions(requete, corpus, doc_len, avgdl, k1, b)
    return {d: sum(v.values()) for d, v in details.items()}


def classer(scores):
    """Classement decroissant ; egalites departagees par DocID."""
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def formater_classement(scores, largeur=9):
    return " > ".join(f"{d}({s:.3f})" for d, s in classer(scores))


# =====================================================================
# B2 - Longueurs, avgdl, IDF, scores et classements TF-IDF / BM25
# =====================================================================

def b2(corpus=None, requete=REQUETE):
    corpus = corpus or CORPUS
    print("\n" + "=" * 78)
    print(f"B2 - Corpus : {len(corpus)} documents, requete = \"{requete}\", tokenisation = split()")
    print("=" * 78)
    doc_len, avgdl = longueurs(corpus)
    N = len(corpus)

    print(f"N = {N}, avgdl = {avgdl:.2f}\n")
    print(f"{'Doc':<5}{'|D|':>6}   texte")
    print("-" * 78)
    for d, l in doc_len.items():
        texte = corpus[d] if len(corpus[d]) <= 60 else corpus[d][:57] + "..."
        print(f"{d:<5}{l:>6}   {texte}")

    print(f"\nIDF des termes de la requete (Lucene) :")
    for terme in requete.split():
        df = sum(1 for t in corpus.values() if terme in t.split())
        idf_cl = math.log(N / df)                       # IDF classique du TP3
        idf_rsj = math.log((N - df + 0.5) / (df + 0.5))
        print(f"  {terme:<12} df = {df}  ->  IDF Lucene = {idf(terme, corpus):.4f}   "
              f"(IDF log10 N/df = {idf_cl:.4f}, IDF RSJ = {idf_rsj:.4f})")

    tfidf_brut = scores_tfidf(requete, corpus, normaliser=False)
    tfidf_cos = scores_tfidf(requete, corpus, normaliser=True)
    bm25 = scores_bm25(requete, corpus, doc_len, avgdl, k1=1.2, b=0.75)

    print(f"\n{'Doc':<5}{'TF-IDF brut':>13}{'TF-IDF cosinus':>16}{'BM25 (1.2 ; 0.75)':>20}")
    print("-" * 78)
    for d in corpus:
        print(f"{d:<5}{tfidf_brut[d]:>13.4f}{tfidf_cos[d]:>16.4f}{bm25[d]:>20.4f}")
    print("-" * 78)
    print(f"Classement TF-IDF (brut)    : {formater_classement(tfidf_brut)}")
    print(f"Classement TF-IDF (cosinus) : {formater_classement(tfidf_cos)}")
    print(f"Classement BM25             : {formater_classement(bm25)}")

    print("\nReponses :")
    print(f"  * TF-IDF brut    : {formater_classement(tfidf_brut)}")
    print(f"  * TF-IDF cosinus : {formater_classement(tfidf_cos)}")
    print(f"  * BM25           : {formater_classement(bm25)}")
    print("")
    print("  BM25 ecarte le spam, TF-IDF ne le fait pas assez :")
    print("   - D1 (page spam) contient 20 x 'blockchain' et AUCUN 'securite' : son TF-IDF")
    print("     est enorme car 1 + log10(20) = 2,30 contre 1 + log10(2) = 1,30 pour un")
    print("     document qui n'utilise le terme que 2 fois, et le TF-IDF classique n'a")
    print("     aucune saturation. En cosinus (TP3), D1 passe carrement PREMIER.")
    print("   - BM25 : le TF sature plafonne la contribution de 'blockchain' dans D1 a")
    print("     IDF x (k1+1) = 0,8755 x 2,2 = 1,926, et sa longueur (|D1| = 20) augmente")
    print("     K_D. D2 cumule 'blockchain' ET 'securite' et passe devant.")
    print("   - Nuance a signaler : D2 est 1er, mais D1 reste 2e devant D3 (le seul")
    print("     document qui parle vraiment de securite) : la saturation limite les degats")
    print("     du spam sans les annuler, car avec N = 5 on a IDF(blockchain) =")
    print("     IDF(securite) = 0,8755 (aucune des deux notions n'est plus discriminante).")
    print("  * Jugement humain : D2 (blockchain + securite argumentees), puis D3 (securite")
    print("    seule, aucun 'blockchain'), et D1 en dernier (pur spam). Le classement BM25")
    print("    est le plus proche de ce jugement ; le TF-IDF brut s'en ecarte et le TF-IDF")
    print("    cosinus est franchement mauvais (spam en tete).")
    return doc_len, avgdl

def b3(corpus=None, requete=REQUETE, k1_liste=(0.01, 0.5, 1.2, 2, 5, 10, 50)):
    corpus = corpus or CORPUS
    doc_len, avgdl = longueurs(corpus)
    print("\n" + "=" * 78)
    print("B3 - Classement BM25 selon k1 (b = 0.75)")
    print("=" * 78)
    print(f"{'k1':>6}{'score D1':>11}{'score D2':>11}{'D1/D2':>9}   premier")
    print("-" * 78)
    resultats = []
    for k1 in k1_liste:
        sc = scores_bm25(requete, corpus, doc_len, avgdl, k1=k1, b=0.75)
        premier = classer(sc)[0][0]
        resultats.append((k1, sc["D1"], sc["D2"], premier))
        print(f"{k1:>6}{sc['D1']:>11.4f}{sc['D2']:>11.4f}{sc['D1'] / sc['D2']:>9.3f}   {premier}")
    print("-" * 78)

    # recherche fine du seuil ou D1 repasse devant D2
    def ecart(k1):
        sc = scores_bm25(requete, corpus, doc_len, avgdl, k1=k1, b=0.75)
        return sc["D1"] - sc["D2"]

    bas, haut = 1.2, 50.0
    for _ in range(80):
        milieu = (bas + haut) / 2
        if ecart(milieu) < 0:
            bas = milieu
        else:
            haut = milieu
    seuil = (bas + haut) / 2
    print(f"\nSeuil (bissection) : D1 depasse D2 a partir de k1 ~ {seuil:.2f}")
    print(f"Verification : k1 = {seuil - 0.01:.2f} -> "
          f"{formater_classement(scores_bm25(requete, corpus, doc_len, avgdl, k1=seuil - 0.01))}")
    print(f"               k1 = {seuil + 0.01:.2f} -> "
          f"{formater_classement(scores_bm25(requete, corpus, doc_len, avgdl, k1=seuil + 0.01))}")
    print("")
    print("Lien avec la partie A :")
    print("  Quand k1 augmente, la borne k1 + 1 grandit et la saturation pese relativement")
    print("  moins : la courbe k1 = 10 est quasi lineaire sur [0, 30], le score redevient")
    print("  proportionnel au nombre d'occurrences, et le spam gagne.")
    print(f"  Le seuil mesure ici ({seuil:.2f}) tombe juste au-dessus de k1 = 1.2 : a k1 = 2,")
    print(f"  TF_sat(20 occurrences) vaut deja {tf_sat(20, 2.0, 0.75, doc_len['D1'], avgdl):.2f} "
          f"pour une borne de {2.0 + 1:.1f},")
    print("  donc D1 est servi presque 'plein' tandis que la borne de D2 ne progresse que")
    print("  lentement (D2 a tf = 2 pour chaque terme : sa saturation est atteinte tot).")
    print("  Autrement dit : plus k1 est grand, moins BM25 distingue 3 de 20 occurrences.")
    return resultats, seuil


# =====================================================================
# B4 - D1 = n repetitions de "blockchain" : borne theorique et effet sur D2
# =====================================================================

def b4(n_liste=(1, 5, 20, 100, 1000), k1=1.2, b=0.75, requete=REQUETE):
    print("\n" + "=" * 78)
    print(f"B4 - D1 = n repetitions de 'blockchain' (k1 = {k1}, b = {b})")
    print("=" * 78)
    print(f"{'n':>6}{'|D1|':>6}{'avgdl':>9}{'KD1':>8}{'TF_sat(D1)':>12}{'score D1':>10}"
          f"{'score D2':>10}{'borne D1':>10}")
    print("-" * 78)
    bornes, lignes = {}, []
    for n in n_liste:
        corpus = dict(CORPUS)
        corpus["D1"] = " ".join(["blockchain"] * n)
        doc_len, avgdl = longueurs(corpus)
        sc = scores_bm25(requete, corpus, doc_len, avgdl, k1=k1, b=b)
        idf_blockchain = idf("blockchain", corpus)
        borne = idf_blockchain * (k1 + 1)
        bornes[n] = borne
        K1 = k1 * (1 - b + b * doc_len["D1"] / avgdl)
        lignes.append((n, doc_len["D1"], avgdl, sc["D1"], sc["D2"], borne))
        print(f"{n:>6}{doc_len['D1']:>6}{avgdl:>9.2f}{K1:>8.3f}"
              f"{tf_sat(n, k1, b, doc_len['D1'], avgdl):>12.4f}{sc['D1']:>10.4f}"
              f"{sc['D2']:>10.4f}{borne:>10.4f}")
    print("-" * 78)
    print("Borne theorique du score de D1 : IDF(blockchain) x (k1 + 1).")
    print("  Le score de D1 ne la depasse JAMAIS : la partie TF_sat est bornee par k1 + 1,")
    print("  donc score(D1) = IDF(blockchain) x TF_sat <= IDF(blockchain) x (k1 + 1).")
    for n, dl1, avg, s1, s2, borne in lignes:
        print(f"    n = {n:<5} score(D1) = {s1:.4f}   borne = {borne:.4f}   "
              f"marge restante = {(borne - s1) / borne * 100:>5.2f} %")
    print("  A n = 1000 repetitions, D1 n'a toujours pas atteint la borne : la limite est")
    print("  approchee asymptotiquement (TF_sat / borne = tf / (tf + K_D) < 1).")

    print("\nPourquoi le score de D2 change-t-il alors que D2 est inchange ?")
    print("  Parce que BM25 normalise par avgdl, la longueur MOYENNE de la collection :")
    for n, dl1, avg, s1, s2, _ in lignes:
        print(f"    n = {n:<5} |D1| = {dl1:<5} avgdl = {avg:>7.2f}  ->  score(D2) = {s2:.4f}")
    print("  Quand n augmente, |D1| augmente, donc avgdl augmente ; le document D2 (devenu")
    print("  'court' par rapport a la moyenne) voit son K_D diminuer, donc son TF_sat")
    print("  augmenter : son score MONTE sans qu'une seule de ses occurrences change.")
    print("  C'est une dependance globale du modele a la collection (et un risque : un")
    print("  document spam tres long peut faire remonter tous les documents courts).")

    # graphique
    import os
    os.makedirs("sorties", exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [l[0] for l in lignes]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(xs, [l[3] for l in lignes], marker="o", label="score BM25 de D1 (spam)")
    ax.plot(xs, [l[5] for l in lignes], linestyle="--", marker="s",
            label="borne theorique de D1 : IDF x (k1+1)")
    ax.plot(xs, [l[4] for l in lignes], marker="^", label="score BM25 de D2 (inchange)")
    ax.set_xscale("log")
    ax.set_xlabel("n : nombre de repetitions de 'blockchain' dans D1 (echelle log)")
    ax.set_ylabel("score BM25")
    ax.set_title("TP5 - B4 : saturation du spam et borne theorique")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("sorties/tp5_B4_spam.png", dpi=150)
    plt.close(fig)
    print("\nGraphique ecrit dans sorties/tp5_B4_spam.png")
    return bornes, lignes


# =====================================================================
# B5 - Refaire B3 avec b dans {0 ; 0.75 ; 1}
# =====================================================================

def b5(k1_liste=(0.01, 0.5, 1.2, 2, 5, 10, 50), b_liste=(0, 0.75, 1)):
    corpus = CORPUS
    doc_len, avgdl = longueurs(corpus)
    print("\n" + "=" * 78)
    print("B5 - Effet de b sur le classement (seuil ou D1 depasse D2, selon b)")
    print("=" * 78)
    seuils = {}
    for b in b_liste:
        print(f"\nb = {b} :")
        print(f"{'k1':>6}{'score D1':>11}{'score D2':>11}   premier")
        print("-" * 60)
        for k1 in k1_liste:
            sc = scores_bm25(REQUETE, corpus, doc_len, avgdl, k1=k1, b=b)
            print(f"{k1:>6}{sc['D1']:>11.4f}{sc['D2']:>11.4f}   {classer(sc)[0][0]}")
        # seuil par bissection sur [0.01, 200]
        def ecart(k1, b=b):
            sc = scores_bm25(REQUETE, corpus, doc_len, avgdl, k1=k1, b=b)
            return sc["D1"] - sc["D2"]

        if ecart(200) < 0:
            seuils[b] = float("inf")
        else:
            bas, haut = 0.01, 200.0
            for _ in range(200):
                milieu = (bas + haut) / 2
                if ecart(milieu) < 0:
                    bas = milieu
                else:
                    haut = milieu
            seuils[b] = (bas + haut) / 2
        if seuils[b] != float("inf"):
            print(f"  -> D1 depasse D2 a partir de k1 ~ {seuils[b]:.2f}")
        else:
            print("  -> D1 ne depasse jamais D2, meme a k1 = 200")
        print(f"  K_D : D1 = {1.2 * (1 - b + b * doc_len['D1'] / avgdl):.3f}, "
              f"D2 = {1.2 * (1 - b + b * doc_len['D2'] / avgdl):.3f} "
              f"(a k1 = 1.2, pour situer)")

    labels = {b: (f"{seuils[b]:.2f}" if seuils[b] != float("inf") else "jamais")
              for b in b_liste}
    print("\nComparaison des deux parametres :")
    print(f"{'b':>6}{'seuil en k1':>15}")
    print("-" * 30)
    for b in b_liste:
        val = labels[b]
        print(f"{b:>6}{val:>15}")
    print("-" * 30)
    print("Reponse : le seuil en k1 ne varie que de %.2f a %.2f quand b passe de 0 a 1,"
          % (min(v for v in seuils.values() if v != float("inf")),
             max(v for v in seuils.values() if v != float("inf"))))
    print("alors qu'il suffit de changer k1 d'un facteur 2 (1.2 -> 2.5) pour inverser le")
    print("classement. En revanche, b modifie FORTEMENT les scores eux-memes :")
    for b in b_liste:
        sc = scores_bm25(REQUETE, corpus, doc_len, avgdl, k1=1.2, b=b)
        print(f"    b = {b:<5} score(D2) = {sc['D2']:.4f}, score(D1) = {sc['D1']:.4f}")
    print("Sur CE corpus, b a donc un effet plus FAIBLE que k1 sur le classement (le seuil")
    print(f"ne bouge que de {min(v for v in seuils.values() if v != float('inf')):.2f} a "
          f"{max(v for v in seuils.values() if v != float('inf')):.2f} en k1) parce que |D1|/avgdl = "
          f"{doc_len['D1'] / avgdl:.2f} :")
    print(f"K_D(D1) ne passe que de {1.2:.3f} (b = 0) a {1.2 * doc_len['D1'] / avgdl:.3f} (b = 1), soit "
          f"+{100 * (doc_len['D1'] / avgdl - 1):.0f} % seulement.")
    print("L'effet de b est de toute facon")
    print("limite par le fait que D1 est un cas extreme (20 repetitions) : pour qu'il cede")
    print("la place il faut de toute facon que k1 augmente. En revanche, b change nettement")
    print("les valeurs absolues des scores (voir ci-dessus), donc l'ecart entre documents.")
    print("Attention : conclusion valable pour ce corpus jouet de 5 documents ; sur une")
    print("vraie collection, les longueurs sont plus homogenes et c'est k1 qui domine.")

    # graphique : ratios D1/D2 selon k1 pour chaque b
    import os
    os.makedirs("sorties", exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    k1s = np.logspace(-2, 2, 200)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for b in b_liste:
        ratios = []
        for k1 in k1s:
            sc = scores_bm25(REQUETE, corpus, doc_len, avgdl, k1=k1, b=b)
            ratios.append(sc["D1"] / sc["D2"])
        ax.plot(k1s, ratios, label=f"b = {b}")
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("k1 (echelle log)")
    ax.set_ylabel("ratio score(D1) / score(D2)")
    ax.set_title("TP5 - B5 : quand le spam D1 depasse-t-il D2 ?")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("sorties/tp5_B5_parametres.png", dpi=150)
    plt.close(fig)
    print("\nGraphique ecrit dans sorties/tp5_B5_parametres.png")
    return seuils


if __name__ == "__main__":
    print("=" * 78)
    print("TP5 - PARTIE B : TF-IDF contre BM25, le corpus 'blockchain securite'")
    print("=" * 78)
    doc_len, avgdl = b2()
    print("\nDetail des contributions BM25 (k1 = 1.2, b = 0.75) :")
    details = bm25_contributions(REQUETE, CORPUS, doc_len, avgdl)
    print(f"{'Doc':<5}{'K_D':>8}{'blockchain':>13}{'securite':>11}{'total':>9}")
    print("-" * 60)
    for d in CORPUS:
        K = 1.2 * (1 - 0.75 + 0.75 * doc_len[d] / avgdl)
        c = details[d]
        print(f"{d:<5}{K:>8.3f}{c.get('blockchain', 0):>13.4f}{c.get('securite', 0):>11.4f}"
              f"{sum(c.values()):>9.4f}")
    b3()
    b4()
    b5()
    print("\nFin de la partie B.")
