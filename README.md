# TP5 — Saturation de TF dans BM25 (FIGL2)

**Nom :** Taher YAHIA — **Cours :** Indexation et recherche d'information — **Enseignante :** F. Chaabane

TP court en deux parties : (A) programmer la composante **TF saturée** de BM25 et vérifier
expérimentalement la saturation ; (B) montrer sur un petit corpus que **BM25 neutralise le
bourrage de mots-clés**, contrairement à TF-IDF.

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `partie_a.py` | A1 `tf_sat()`, A2 tableau de saturation, A3 courbes, A4 démonstration (moitié/fraction p de la borne), A5 document court vs long |
| `corpus.py` | B1 : corpus de 5 documents (D1 = page spam) + requête `blockchain sécurité` |
| `partie_b.py` | B2 longueurs/IDF/classements TF-IDF vs BM25, B3 seuil en k₁, B4 spam à n répétitions, B5 effet de b |
| `rapport_TP5.md` | Réponses à toutes les questions + préambule vidéo + synthèse |
| `sorties/tp5_A3_saturation.png` | A3 : TF_sat pour k₁ ∈ {0,5 ; 1,2 ; 2 ; 10}, TF brut, bornes k₁+1, limite k₁ = 0,01 |
| `sorties/tp5_B4_spam.png` | B4 : score du spam vs borne théorique IDF × (k₁+1), score de D2 |
| `sorties/tp5_B5_parametres.png` | B5 : ratio score(D1)/score(D2) selon k₁ pour b = 0 ; 0,75 ; 1 |
| `sortie_partie_a.txt`, `sortie_partie_b.txt`, `sortie_console.txt` | Traces complètes des calculs |

## Utilisation

```bash
python3 partie_a.py    # partie A (écrit sorties/tp5_A3_saturation.png)
python3 partie_b.py    # partie B (écrit sorties/tp5_B4_spam.png et tp5_B5_parametres.png)
```

Prérequis : Python 3.10+, bibliothèque standard + `matplotlib`. Aucune dépendance externe pour les
calculs. Tokenisation limitée à `texte.split()` (ni mots vides ni racinisation), comme demandé.

## Résultats principaux

**Partie A** (k₁ = 1,2, borne k₁ + 1 = 2,20) — TF_sat : 1,0000 → 1,3750 → 1,5714 → 1,7742 → 1,9643
→ 2,0755 → 2,1484 pour tf = 1, 2, 3, 5, 10, 20, 50 (identique au tableau de la diapo 31), soit
**97,66 % de la borne dès tf = 50** et un gain par occurrence qui s'effondre (0,3750 → 0,0024).

* k₁ → 0 (vérifié avec k₁ = 0,01) : TF_sat → 1, c'est le **modèle booléen** (présence seule).
* k₁ → ∞ : TF_sat → tf, on retrouve le **TF brut** (courbe k₁ = 10 quasi linéaire).
* Démonstration A4 : TF_sat atteint la moitié de la borne pour **tf = K_D** et la fraction p pour
  **tf = K_D·p/(1−p)** — vérifié à 1e−16 près (p = 0,5 → tf = 1,2 ; p = 0,9 → tf = 10,8).
* A5 : à tf = 3, TF_sat = **1,7600** dans un document court (|D| = 50) contre **1,2941** dans un
  document long (|D| = 200) : la saturation arrive plus vite dans le document court.

**Partie B** (N = 5, avgdl = 17,80, IDF(blockchain) = IDF(sécurité) = 0,8755) :

| modèle | classement |
| --- | --- |
| TF-IDF brut | D2 > D1 > D3 |
| TF-IDF cosinus | **D1 (spam)** > D2 > D3 |
| **BM25 (1,2 ; 0,75)** | **D2** > D1 > D3 |

* BM25 place le document pertinent en tête ; le TF-IDF cosinus met le spam premier.
* Le spam repasse devant D2 à partir de **k₁ ≈ 2,00** (b = 0,75) — au-delà, la saturation ne joue
  plus assez (seuils : 2,50 pour b = 0, 1,87 pour b = 1).
* Borne anti-spam : `score(D1) ≤ IDF(blockchain) × (k₁ + 1) = 1,9260`, jamais dépassée, même avec
  n = 1000 répétitions (score 1,9174, à 0,45 % de la borne).
* Le score de D2 **change sans que D2 change** (2,0389 → 3,2143 quand n va de 1 à 1000) : la
  normalisation par avgdl crée une dépendance globale à la collection.
"# tp5-indexation" 
