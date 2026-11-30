#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP5 - Saturation de TF dans BM25 : PARTIE B (corpus)
Indexation et recherche d'information - FIGL2 - Enseignante : F. Chaabane

Corpus de 5 documents ou D1 est une page "spam". La tokenisation se limite a
texte.split() (ni mots vides ni racinisation), pour que les calculs restent
verifiables a la main.
"""

CORPUS = {
    "D1": "blockchain " * 20,
    "D2": "la blockchain renforce la sécurité des transactions car la sécurité repose "
          "sur une blockchain distribuée et un consensus entre les nœuds du réseau",
    "D3": "la sécurité des réseaux informatiques repose sur le chiffrement les pare-feu "
          "et la surveillance des accès",
    "D4": "le football est un sport collectif très populaire en tunisie et dans le monde entier",
    "D5": "la recette du couscous tunisien demande de la semoule des légumes et de la viande",
}

REQUETE = "blockchain sécurité"
