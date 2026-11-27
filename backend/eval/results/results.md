# Évaluation du pipeline RAG

- Date : 2026-10-18 23:21
- Corpus : 3 documents, 20 questions avec page attendue, 6 questions hors sujet
  - ANSSI — Guide d'hygiène informatique (v2.0, 2017) (72 p.)
  - CNIL — Guide pratique : sécurité des données personnelles (2024) (64 p.)
  - Vaswani et al. — Attention Is All You Need (arXiv 1706.03762v7) (15 p.)
- Embeddings : `intfloat/multilingual-e5-small`
- Chunking : 500 tokens, chevauchement 50
- Génération non évaluée (`--retrieval-only`)

## Résultats

| Configuration | Hit rate@5 | MRR@5 |
| --- | --- | --- |
| Vectoriel seul | 80 % (16/20) | 0,618 |
| Hybride (RRF) | 90 % (18/20) | 0,792 |

**Définitions**

- *Hit rate@5* : part des questions dont au moins un des 5 premiers chunks est pertinent (bon document, plage de pages contenant une page attendue).
- *MRR@5* : moyenne de 1 / rang du premier chunk pertinent (0 s'il n'est pas dans le top 5).

## Retrieval par question (rang du premier chunk pertinent dans le top 5)

| Question | Attendu | Vectoriel seul | Hybride (RRF) |
| --- | --- | --- | --- |
| `anssi-01` Combien de mesures le guide d'hygiène informatique de l'ANSSI comport… | anssi-guide-hygiene-informatique.pdf, p. 1, 5 | 2 | 1 |
| `anssi-02` Quels ports d'administration faut-il bloquer sur les postes de travai… | anssi-guide-hygiene-informatique.pdf, p. 26 | 1 | 1 |
| `anssi-03` Dans quel délai l'ANSSI recommande-t-elle d'appliquer les correctifs… | anssi-guide-hygiene-informatique.pdf, p. 48 | ✗ | 2 |
| `anssi-04` Pendant combien de temps l'ANSSI recommande-t-elle de conserver les j… | anssi-guide-hygiene-informatique.pdf, p. 51 | 5 | 3 |
| `anssi-05` Que faut-il faire d'une machine suspectée d'être compromise selon le… | anssi-guide-hygiene-informatique.pdf, p. 56 | ✗ | ✗ |
| `anssi-06` Quel chiffrement le guide de l'ANSSI recommande-t-il pour les réseaux… | anssi-guide-hygiene-informatique.pdf, p. 30 | 3 | 1 |
| `anssi-07` Quelle méthode d'analyse de risques l'ANSSI recommande-t-elle pour un… | anssi-guide-hygiene-informatique.pdf, p. 59 | ✗ | 1 |
| `cnil-01` Quelle entropie minimale la CNIL recommande-t-elle par défaut pour un… | cnil-guide-securite-donnees-personnelles-2024.pdf, p. 14 | 1 | 1 |
| `cnil-02` Faut-il imposer un renouvellement périodique des mots de passe aux ut… | cnil-guide-securite-donnees-personnelles-2024.pdf, p. 13, 15 | 1 | 1 |
| `cnil-03` Dans quel délai faut-il notifier une violation de données personnelle… | cnil-guide-securite-donnees-personnelles-2024.pdf, p. 44 | 1 | 1 |
| `cnil-04` Combien de temps la CNIL recommande-t-elle de conserver les journaux… | cnil-guide-securite-donnees-personnelles-2024.pdf, p. 40 | 1 | 1 |
| `cnil-05` En quoi consiste la règle de sauvegarde 3-2-1 ? | cnil-guide-securite-donnees-personnelles-2024.pdf, p. 42 | 1 | 1 |
| `cnil-06` Quelles fonctions la CNIL recommande-t-elle pour stocker les mots de… | cnil-guide-securite-donnees-personnelles-2024.pdf, p. 50 | ✗ | ✗ |
| `cnil-07` À quelle fréquence la CNIL recommande-t-elle de revoir les habilitati… | cnil-guide-securite-donnees-personnelles-2024.pdf, p. 16 | 3 | 2 |
| `attention-01` How many identical layers make up the Transformer encoder? | attention-is-all-you-need.pdf, p. 3 | 1 | 1 |
| `attention-02` Why are the dot products divided by the square root of d_k in scaled… | attention-is-all-you-need.pdf, p. 4 | 1 | 1 |
| `attention-03` How many attention heads does the Transformer use, and what is the di… | attention-is-all-you-need.pdf, p. 5 | 2 | 1 |
| `attention-04` Quelle est la dimension de la couche interne du réseau feed-forward d… | attention-is-all-you-need.pdf, p. 5 | 2 | 2 |
| `attention-05` Quel optimiseur et combien de pas de warmup ont été utilisés pour ent… | attention-is-all-you-need.pdf, p. 7 | 1 | 1 |
| `attention-06` What BLEU score does the big Transformer reach on the WMT 2014 Englis… | attention-is-all-you-need.pdf, p. 1, 8 | 1 | 1 |
