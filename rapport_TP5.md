# TP5 — Saturation de TF dans BM25

**Cours :** Indexation et recherche d'information — FIGL2 — Enseignante : F. Chaabane
**Étudiant :** Taher YAHIA — `taher.yahia@isimg.tn`

---

## 0. Préambule — la vidéo *A no nonsense intro to BM25*

Trois notes prises pendant le visionnage (elles servent de fil rouge au TP) :

1. **Que devient le score quand un mot est répété ?** Il augmente de moins en moins : chaque occurrence supplémentaire apporte un gain décroissant, et le score tend vers un plafond au lieu de croître indéfiniment. C'est la **saturation**.
2. **Quel paramètre contrôle ce phénomène ?** **k₁** : plus il est petit, plus la saturation est rapide (k₁ → 0 : le score ne dépend plus que de la présence du terme) ; plus il est grand, plus on se rapproche d'un TF linéaire (k₁ → ∞ : TF_sat → tf).
3. **Quel défaut de TF-IDF est corrigé ?** Le TF-IDF classique (`(1 + log₂ tf)` ou `tf` brut dans le produit scalaire) **n'est pas borné** : un document qui répète 20 fois un mot-clé accumule un score énorme. C'est exactement la faille exploitée par le **bourrage de mots-clés** (keyword stuffing), et c'est aussi ce qui rend le TF-IDF très sensible à la longueur des documents. BM25 corrige les deux à la fois : saturation du TF (k₁) et normalisation de longueur (b, `avgdl`).

---

## 1. Fichiers livrés

| Fichier | Contenu |
| --- | --- |
| `partie_a.py` | Partie A complète : `tf_sat()`, tableau A2, graphique A3, démonstration A4, cas court/long A5 |
| `corpus.py` | Le corpus B1 (5 documents, dont la page spam D1) et la requête `blockchain sécurité` |
| `partie_b.py` | Partie B complète : TF-IDF vs BM25 (B2), seuil en k₁ (B3), spam à n répétitions (B4), effet de b (B5) |
| `sorties/tp5_A3_saturation.png` | Graphique A3 (4 courbes k₁ + TF brut + bornes k₁+1 + limite k₁ = 0,01) |
| `sorties/tp5_B4_spam.png` | Graphique B4 (score du spam vs borne théorique, score de D2 constant mais qui bouge) |
| `sorties/tp5_B5_parametres.png` | Graphique B5 (ratio score(D1)/score(D2) selon k₁, pour b = 0 ; 0,75 ; 1) |
| `sortie_partie_a.txt`, `sortie_partie_b.txt`, `sortie_console.txt` | Trace intégrale des calculs |

```bash
python3 partie_a.py    # partie A + sorties/tp5_A3_saturation.png
python3 partie_b.py    # partie B + sorties/tp5_B4_spam.png et tp5_B5_parametres.png
```

Prérequis respectés : Python 3.10+, bibliothèque standard + `matplotlib`, tokenisation limitée à `texte.split()` (ni mots vides ni racinisation).

---

# PARTIE A — la composante TF saturée

## A1. La fonction

```python
def tf_sat(tf, k1=1.2, b=0.75, dl=None, avgdl=None):
    """Composante TF saturée de BM25.
    Si dl et avgdl ne sont pas fournis, on suppose |D| = avgdl (donc K_D = k1)."""
    if dl is None or avgdl is None:
        K = k1                                  # |D| = avgdl  ->  K_D = k1
    else:
        K = k1 * (1 - b + b * dl / avgdl)       # normalisation de longueur
    if tf == 0:
        return 0.0
    return tf * (k1 + 1) / (tf + K)
```

Contrôles : `tf_sat(0) = 0`, `tf_sat(1) = 1,0000`, et pour tf = 10⁹ on obtient 2,2000 = k₁ + 1 (la borne n'est jamais dépassée).

## A2. Tableau de saturation (k₁ = 1,2 ; borne = k₁ + 1 = 2,20)

| tf | TF_sat | gain / ligne précédente | **gain par occurrence ajoutée** | % de la borne |
| --- | --- | --- | --- | --- |
| 1 | 1,0000 | — | — | 45,45 % |
| 2 | 1,3750 | +0,3750 | 0,3750 | 62,50 % |
| 3 | 1,5714 | +0,1964 | 0,1964 | 71,43 % |
| 5 | 1,7742 | +0,2028 | 0,1014 | 80,65 % |
| 10 | 1,9643 | +0,1901 | 0,0380 | 89,29 % |
| 20 | 2,0755 | +0,1112 | 0,0111 | 94,34 % |
| 50 | 2,1484 | +0,0730 | 0,0024 | 97,66 % |

> ⚠️ Le « gain par rapport à la ligne précédente » n'est pas monotone (0,1964 puis 0,2028) **simplement parce que les lignes ne sont pas espacées d'un tf constant** (3→5 saute de 2). La colonne décisive est le **gain par occurrence ajoutée**, qui décroît strictement : 0,3750 → 0,1964 → 0,1014 → 0,0380 → 0,0111 → 0,0024. C'est la définition même de la saturation : la 1ʳᵉ occurrence rapporte +1,0000, la 50ᵉ rapporte +0,0024.

**Comparaison avec la diapo 31 du cours :** mêmes valeurs de départ et même progression (1,0000 ; 1,3750 ; 1,5714 ; 1,7742 ; 1,9643 ; 2,0755 ; 2,1484) — le calcul reproduit exactement le tableau du cours, qui atteint 97,66 % de la borne dès tf = 50.

## A3. Courbes (graphique `sorties/tp5_A3_saturation.png`)

* **Courbe la plus proche du modèle booléen : k₁ = 0,5.** Elle est presque plate et rasante ; à la limite **k₁ → 0**, `TF_sat = tf(tf+…)/(tf + K)` avec K → 0 donne **TF_sat → 1** pour tout tf ≥ 1 : seule la présence du terme compte. Vérification avec k₁ = 0,01 : tf = 1 → 1,0000 ; tf = 3 → 1,0066 ; tf = 10 → 1,0090 ; tf = 30 → 1,0097.
* **Courbe la plus proche du TF brut : k₁ = 10.** Sur [0, 30] elle monte presque linéairement (TF_sat(tf = 30) = 8,26) ; quand **k₁ → ∞**, `tf(k₁+1)/(tf + K_D) → tf` : la saturation disparaît.
* Curiosité à signaler : **toutes les courbes valent 1 en tf = 1** (car `tf/(tf+K) = 1/(1+k₁)` fois `k₁+1` = 1). Le TF saturé ne dépend de k₁ qu'à partir de tf ≥ 2 — conséquence directe du choix d'utiliser le même k₁ au numérateur et dans K_D.

## A4. Démonstration : où se trouve la moitié (puis la fraction p) de la borne ?

Soit **B = k₁ + 1** la borne (cas |D| = avgdl, donc K_D = k₁). On cherche tf tel que `TF_sat / B = p` :

```
TF_sat / B = tf / (tf + K_D) = p
        ⇔  tf = p (tf + K_D)
        ⇔  tf (1 − p) = p K_D
        ⇔  tf = K_D · p / (1 − p)
```

* **p = 1/2** : `tf = K_D = k₁` → `TF_sat = B/2`. Vérification numérique (k₁ = 1,2) : tf = 1,2 → TF_sat = **1,1000** = 2,2/2 ✔ (écart machine 0,00e+00).
* **p = 0,9** : `tf = 1,2 × 0,9/0,1 = 10,8` → TF_sat = **1,9800** = 0,9 × 2,2 ✔ (écart 2,2e−16).
* **p → 1** : tf → ∞. La borne n'est jamais **atteinte**, seulement approchée.

Lecture : pour passer de 50 % à 90 % de la borne, il faut **9 fois plus d'occurrences** (1,2 → 10,8). C'est le rendement marginal qui s'effondre, et c'est une propriété du couple (numérateur, dénominateur) : **tf = K_D est le point d'inflexion** de la courbe.

## A5. Document court vs document long (tf = 3 ; k₁ = 1,2 ; b = 0,75 ; avgdl = 100)

| document | \|D\| | \|D\|/avgdl | K_D | TF_sat | % de la borne |
| --- | --- | --- | --- | --- | --- |
| court | 50 | 0,50 | **0,7500** | **1,7600** | 80,00 % |
| long | 200 | 2,00 | **2,1000** | **1,2941** | 58,82 % |

La saturation arrive **plus vite dans le document court** : `TF_sat = B · tf/(tf + K_D)`, donc plus K_D est petit, plus on est proche de la borne pour un même tf. C'est logique : la normalisation de longueur encode l'idée qu'**un terme rare dans un document court est un signal fort** (le document parle peu, et il parle de ça), alors que 3 occurrences dans un document deux fois plus long que la moyenne sont un signal plus faible — un long document doit répéter davantage pour convaincre.

---

# PARTIE B — TF-IDF contre BM25 sur le corpus « blockchain sécurité »

## B2. Longueurs, IDF, scores et classements

Corpus (B1, `corpus.py`) : N = 5 documents, tokenisation `split()`, **avgdl = 17,80**.

| Doc | \|D\| | contenu |
| --- | --- | --- |
| D1 | 20 | `blockchain` × 20 (page spam) |
| D2 | 23 | la blockchain renforce la sécurité … une blockchain distribuée et un consensus entre les nœuds du réseau |
| D3 | 16 | la sécurité des réseaux informatiques … chiffrement, pare-feu, surveillance des accès |
| D4 | 15 | le football … |
| D5 | 15 | la recette du couscous … |

**IDF** (les deux termes apparaissent dans D1 et D2 → df = 2) :

| terme | df | IDF Lucene `ln(1+(N−df+0,5)/(df+0,5))` | IDF `log10(N/df)` |
| --- | --- | --- | --- |
| blockchain | 2 | **0,8755** | 0,9163 |
| sécurité | 2 | **0,8755** | 0,9163 |

| Doc | TF-IDF brut | TF-IDF cosinus | **BM25 (1,2 ; 0,75)** |
| --- | --- | --- | --- |
| D1 | 1,7636 | **0,8755** | 1,8075 |
| D2 | **1,9943** | 0,4010 | **2,2247** |
| D3 | 0,7664 | 0,1891 | 0,9132 |
| D4 | 0 | 0 | 0 |
| D5 | 0 | 0 | 0 |

| modèle | classement |
| --- | --- |
| TF-IDF brut | D2 > **D1** > D3 > D4 = D5 |
| TF-IDF cosinus | **D1** > D2 > D3 > D4 = D5 |
| BM25 | **D2** > D1 > D3 > D4 = D5 |

**Qui arrive en tête ?** D1 (le spam) avec le cosinus du TP3, D2 avec le TF-IDF brut **et** avec BM25. Détail des contributions BM25 : D1 = `blockchain` 1,8075 + `sécurité` 0 ; D2 = 1,1124 + 1,1124 (il cumule **les deux** termes).

**Lequel correspond au jugement humain ?** BM25. D2 est le seul document qui répond vraiment (blockchain **et** sécurité, dans une phrase argumentée) ; D3 parle de sécurité sans blockchain ; D1 est du pur bourrage de mots-clés et ne contient **pas une seule fois** « sécurité ».

**À signaler honnêtement** : BM25 place D2 en tête, mais **D1 reste 2ᵉ devant D3**. La saturation limite les dégâts du spam, elle ne les annule pas — d'une part parce que N = 5 donne IDF(blockchain) = IDF(sécurité) = 0,8755 (aucune des deux notions n'est plus discriminante), d'autre part parce que D1 est court (|D1| = 20) et normalisé favorablement. C'est une **limite du modèle lexical** : BM25 ne sait pas que D1 n'a aucun sens.

## B3. À partir de quelle valeur de k₁ le spam repasse-t-il devant D2 ?

| k₁ | score D1 | score D2 | D1/D2 | 1ᵉʳ |
| --- | --- | --- | --- | --- |
| 0,01 | 0,8837 | 1,7577 | 0,503 | D2 |
| 0,5 | 1,2783 | 2,0129 | 0,635 | D2 |
| 1,2 | 1,8075 | 2,2247 | 0,812 | D2 |
| **2** | 2,3677 | 2,3671 | **1,000** | **D1** |
| 5 | 4,1258 | 2,5954 | 1,590 | D1 |
| 10 | 6,2277 | 2,7144 | 2,294 | D1 |
| 50 | 11,9646 | 2,8369 | 4,218 | D1 |

**Réponse : k₁ ≈ 2,00** (bissection : à k₁ = 1,99 → D2(2,366) > D1(2,360) ; à k₁ = 2,01 → D1(2,374) > D2(2,368)).

**Lien avec la partie A :** quand k₁ augmente, la borne k₁ + 1 grandit et la saturation pèse relativement moins — la courbe k₁ = 10 est quasi linéaire sur [0, 30]. Le score redevient proportionnel au nombre d'occurrences, donc le spam gagne. À k₁ = 2, TF_sat des 20 occurrences de D1 vaut déjà 2,70 sur une borne de 3,00, alors que D2 n'a que tf = 2 par terme (saturation atteinte très tôt) : le bourrage devient rentable. **k₁ = 1,2, la valeur par défaut, est justement sous ce seuil** — ce n'est pas un hasard.

## B4. D1 = n répétitions de « blockchain » (k₁ = 1,2 ; b = 0,75)

| n | \|D1\| | avgdl | K_D1 | TF_sat(D1) | score D1 | **score D2** | borne de D1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 14,00 | 0,364 | 1,6126 | 1,4118 | **2,0389** | 1,9260 |
| 5 | 5 | 14,80 | 0,604 | 1,9629 | 1,7184 | **2,0830** | 1,9260 |
| 20 | 20 | 17,80 | 1,311 | 2,0646 | 1,8075 | **2,2247** | 1,9260 |
| 100 | 100 | 33,80 | 2,963 | 2,1367 | 1,8706 | **2,6453** | 1,9260 |
| 1000 | 1000 | 213,80 | 4,510 | 2,1901 | 1,9174 | **3,2143** | 1,9260 |

**Borne théorique de D1 :** `IDF(blockchain) × (k₁ + 1) = 0,8755 × 2,2 = 1,9260`. Le score de D1 ne la dépasse **jamais** : il n'en est plus qu'à 0,45 % à n = 1000 (marge : 26,70 % → 10,78 % → 6,15 % → 2,88 % → 0,45 %). La limite est approchée asymptotiquement : `TF_sat / borne = tf/(tf + K_D) < 1`. **C'est la garantie anti-spam du modèle** : même avec un million de répétitions, D1 ne peut pas dépasser `IDF(blockchain) × (k₁+1)`.

**Pourquoi le score de D2 change-t-il alors que D2 n'a pas bougé ?** Parce que BM25 normalise par **avgdl**, la longueur *moyenne de la collection* : quand n augmente, |D1| augmente, donc avgdl augmente, donc D2 devient « court » par rapport à la moyenne, son K_D diminue, son TF_sat augmente → **son score monte sans qu'une seule de ses occurrences change** (2,0389 → 3,2143). C'est une dépendance globale du modèle à la collection — et un vrai risque pratique : un document spam très long peut **faire remonter tous les documents courts**. Le score d'un document n'est donc pas une propriété du seul couple (document, requête).

## B5. Refaire B3 avec b ∈ {0 ; 0,75 ; 1}

| b | seuil en k₁ où D1 dépasse D2 |
| --- | --- |
| 0 | 2,50 |
| 0,75 | 2,00 |
| 1 | 1,87 |

**L'effet de b est-il plus fort ou plus faible que celui de k₁ ?** Sur ce corpus, **plus faible sur le classement** : changer b de 0 à 1 ne déplace le seuil que de 2,50 à 1,87, alors que passer k₁ de 1,2 à 2,5 suffit à inverser le classement. La raison est arithmétique : `|D1|/avgdl = 1,12`, donc K_D(D1) ne passe que de **1,200 (b = 0) à 1,348 (b = 1)**, soit +12 % — la normalisation de longueur ne peut pas faire grand-chose quand le document spam a une longueur proche de la moyenne.

En revanche b change nettement les **valeurs absolues** (score de D2 : 2,4075 → 2,2247 → 2,1698 ; score de D1 : 1,8170 → 1,8075 → 1,8044), donc les écarts entre documents. Et l'ordre des courbes du graphique B5 surprend : c'est **b = 1 qui aide le spam le plus tôt**, parce que D1 est le document le plus long (K_D plus grand) mais que `(k₁+1)` augmente plus vite que TF_sat ne baisse quand k₁ grandit ; à l'inverse, à b = 0, D1 est traité comme les autres documents « normaux » et il lui faut k₁ plus grand pour gagner.

**Conclusion honnête** : sur ce corpus jouet de 5 documents aux longueurs très hétérogènes, c'est **k₁ qui décide du classement** ; b règle surtout l'écart entre documents. Sur une vraie collection (longueurs plus homogènes, vocabulaire plus riche), les deux jouent ensemble et c'est (k₁, b) qu'on règle par validation — exactement ce qu'on a fait au TP4 (grille de MAP sur un jeu de requêtes).

---

## 3. Ce que le TP démontre (synthèse)

1. **La saturation est réelle et bornée** : TF_sat ≤ k₁ + 1, atteint à 50 % pour tf = K_D, à 90 % pour tf = 10,8 (k₁ = 1,2), à 97,66 % pour tf = 50.
2. **k₁ est le bouton de la saturation** : k₁ → 0 = modèle booléen (présence), k₁ → ∞ = TF brut. La valeur par défaut 1,2 est un compromis qui garde le spam sous contrôle (seuil d'inversion à k₁ ≈ 2 sur ce corpus).
3. **b est le bouton de la longueur** : il ne change pas la saturation en soi, mais il modifie K_D donc la vitesse à laquelle chaque document sature ; il pèse d'autant plus que les longueurs sont hétérogènes.
4. **BM25 neutralise le bourrage de mots-clés beaucoup mieux que le TF-IDF** : sur le corpus du TP, BM25 place le document pertinent (D2) devant la page spam, ce que le TF-IDF cosinus ne fait pas du tout — mais la protection est partielle (D1 reste 2ᵉ) et elle ne remplace pas un modèle sémantique.
5. **Aucun score BM25 n'est absolu** : ils dépendent de N, des df, et d'avgdl — modifier un document change potentiellement le score de tous les autres (B4).
