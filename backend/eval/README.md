# Évaluation du pipeline RAG

Mesure la qualité du retrieval et des réponses sur un jeu de test fixe, et compare trois
configurations de recherche :

| Configuration | Recherche |
| --- | --- |
| `vector` | vectorielle seule (cosinus pgvector) |
| `hybrid` | vectorielle + plein texte, fusionnées par RRF |
| `hybrid_rerank` | hybride, puis reranking cross-encoder des `RERANK_CANDIDATES` meilleurs |

## Jeu de test — [`dataset.json`](dataset.json)

- **3 PDF publics**, téléchargés à la demande dans `eval/pdfs/` (non versionné) et vérifiés
  par SHA-256 : les pages attendues correspondent exactement au fichier d'origine.
  - ANSSI, *Guide d'hygiène informatique* (FR, 72 p., Licence Ouverte Etalab)
  - CNIL, *Guide pratique : sécurité des données personnelles* (FR, 64 p.)
  - Vaswani et al., *Attention Is All You Need* (EN, 15 p.)
- **20 questions**, chacune avec le document, la ou les page(s) où se trouve la réponse
  (numérotation du PDF, 1-indexée, celle des chunks) et une réponse de référence.
  Les deux guides traitent de sujets voisins (conservation des journaux, Wi-Fi, mots de
  passe) : le retrieval doit trouver le bon document, pas seulement le bon thème. Deux
  questions sur l'article anglais sont posées en français (recherche cross-lingue).
- **6 questions hors sujet**, auxquelles le modèle doit répondre « je ne sais pas » ; certaines
  sont proches du corpus (amendes RGPD, GPT-3) et tentent le modèle de répondre de mémoire.

## Métriques

| Métrique | Calcul |
| --- | --- |
| Hit rate@5 | part des questions dont un des 5 premiers chunks est pertinent (bon document et plage `page_start`–`page_end` contenant une page attendue) |
| MRR@5 | moyenne de 1 / rang du premier chunk pertinent (0 hors du top 5) |
| Fidélité | LLM-as-judge (0 / 0,5 / 1) : chaque affirmation est-elle étayée par les extraits fournis au modèle ? |
| Exactitude | LLM-as-judge (0 / 0,5 / 1) : la réponse contient-elle l'information de la référence ? Un refus compte 0 |
| Refus à tort | questions répondables auxquelles le modèle a répondu « je ne sais pas » |
| « Je ne sais pas » hors sujet | questions hors sujet correctement refusées |

Les réponses sont générées exactement comme dans l'application (`answer_question`, même
prompt). Un refus est détecté par la phrase imposée par le prompt ou une reformulation
(FR/EN), à condition que la réponse ne cite aucune source. Le juge passe par l'interface
`LLMProvider`, à température 0 ; ses notes discrètes sont plus stables qu'un score continu,
mais restent celles d'un LLM : comparer les configurations entre elles plutôt que lire les
valeurs absolues.

## Lancer l'évaluation

Prérequis : base migrée (`alembic upgrade head`) et, sauf `--retrieval-only`, un fournisseur
LLM configuré (`LLM_PROVIDER`, `GEMINI_API_KEY`...). Les documents d'évaluation sont indexés
avec les réglages courants (`CHUNK_SIZE`, `EMBEDDING_MODEL`...), recherchés en filtrant sur
leurs seuls identifiants (les documents de l'application n'interfèrent pas), puis supprimés.

```powershell
cd backend
python -m eval.eval                                   # tout : retrieval + réponses + juge
python -m eval.eval --retrieval-only                  # hit rate / MRR seulement, sans LLM
python -m eval.eval --configs vector hybrid           # sans reranker (pas de téléchargement)
python -m eval.eval --llm-pause 6                     # offre gratuite Gemini (~10 requêtes/min)
python -m eval.eval --judge-provider ollama           # juge différent du modèle évalué
```

Une exécution complète fait environ 140 appels LLM (3 configurations × 26 réponses + ~20
notations). Les résultats sont écrits dans `eval/results/` :

- `results.md` — tableau comparatif, rang du premier chunk pertinent par question, notes
  par réponse, refus hors sujet ;
- `details.json` — chunks récupérés, réponses et justifications du juge, pour l'analyse.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `dataset.py` | schéma et validation du jeu de test, téléchargement vérifié des PDF |
| `metrics.py` | pertinence d'un chunk, rang, MRR, détection des refus, agrégats (fonctions pures) |
| `judge.py` | prompt du juge et analyse de sa sortie JSON |
| `report.py` | rendu Markdown des résultats (fonctions pures) |
| `eval.py` | orchestration : indexation, configurations, génération, notation, export |

Tests unitaires : `pytest tests/eval` (sans base, modèle ni réseau).
