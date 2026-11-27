# RAG Document Chatbot

[![CI](https://github.com/<user>/<repo>/actions/workflows/ci.yml/badge.svg)](https://github.com/<user>/<repo>/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![Next.js 14](https://img.shields.io/badge/Next.js-14-black)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-336791)

Posez des questions en langage naturel sur vos PDF : les réponses sont générées par un LLM
**à partir de vos seuls documents**, avec des **citations cliquables (document + page)**.

Le pipeline RAG est **écrit à la main**, sans LangChain ni LlamaIndex : extraction,
chunking, embeddings, recherche hybride, fusion des classements, prompt et citations sont des
modules courts, typés (`mypy --strict`) et testés.

![Démo](docs/demo-placeholder.svg)
<!-- Remplacer par docs/demo.gif : upload d'un PDF, question, réponse en streaming, clic sur une citation. -->

**Démo en ligne :** _à venir_ · **API :** `/docs` (OpenAPI)

---

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Le pipeline](#le-pipeline)
- [Recherche hybride](#recherche-hybride)
- [Évaluation](#évaluation)
- [Choix techniques](#choix-techniques)
- [Démarrage local](#démarrage-local)
- [Tests et CI](#tests-et-ci)
- [Déploiement](#déploiement)
- [Limites](#limites)
- [Améliorations possibles](#améliorations-possibles)

## Fonctionnalités

- **Upload de PDF**, indexés en arrière-plan (statut `processing` → `ready` / `error`).
- **Chat en streaming** (Server-Sent Events) : la réponse s'affiche au fil de la génération.
- **Citations** `[1]`, `[2]` dans le texte, reliées au document, à la page et à l'extrait utilisé.
- **Conversations** : les questions de suivi (« et son prix ? ») sont reformulées en questions
  autonomes avant la recherche ; l'historique est sauvegardé.
- **Filtrage** de la recherche sur une sélection de documents.
- **« Je ne sais pas »** quand l'information est absente, plutôt qu'une réponse inventée.
- **LLM interchangeable** : Gemini (API) ou Ollama (local), choisi par configuration.
- **Reranking** cross-encoder optionnel.
- Jeu d'**évaluation** reproductible (retrieval + qualité des réponses).

## Architecture

```mermaid
flowchart LR
    U([Utilisateur]) --> FE

    subgraph Vercel
        FE["Frontend<br/>Next.js 14 · TypeScript · Tailwind"]
    end

    subgraph Render
        API["API FastAPI<br/>(Docker)"]
        DB[("PostgreSQL 16<br/>pgvector · tsvector")]
    end

    FE -- "REST + SSE" --> API
    API -- "SQLAlchemy / psycopg 3" --> DB
    API -- "LLMProvider" --> LLM{{"Gemini API<br/>ou Ollama"}}
    API -. "en mémoire" .- EMB["sentence-transformers<br/>multilingual-e5-small"]
```

```
backend/
  app/
    api/            routes FastAPI (fines : délèguent aux services)
    ingestion/      extraction PyMuPDF, nettoyage, chunking
    embeddings/     encapsulation du modèle sentence-transformers
    retrieval/      recherche vectorielle, plein texte, fusion RRF, reranker
    rag/            reformulation, prompt, génération, citations
    llm/            interface LLMProvider + GeminiProvider / OllamaProvider
    conversations/  conversations et messages
    db/             modèles SQLAlchemy, migrations Alembic
    core/           configuration (pydantic-settings)
  eval/             jeu de test et script d'évaluation
  tests/            miroir de app/ (unitaires + intégration)
frontend/
  app/ components/ hooks/
  lib/api.ts        client typé, aligné sur les schémas Pydantic
```

## Le pipeline

```mermaid
flowchart TB
    subgraph Ingestion
        direction LR
        PDF[PDF] --> EX["Extraction<br/>PyMuPDF, page par page"]
        EX --> CL["Nettoyage<br/>en-têtes/pieds répétés,<br/>césures, retours à la ligne"]
        CL --> CH["Chunking<br/>500 tokens, overlap 50<br/>page_start / page_end"]
        CH --> EM["Embeddings<br/>passage: …"]
        EM --> ST[("chunks<br/>vector(384) + tsvector")]
    end

    subgraph Requête
        direction LR
        Q[Question] --> RW["Reformulation<br/>(si historique)"]
        RW --> HS["Recherche hybride<br/>vecteur + plein texte → RRF"]
        HS --> RR["Reranking<br/>(optionnel)"]
        RR --> PR["Prompt<br/>[1] doc.pdf, p. 4 — …"]
        PR --> GEN["LLM<br/>streaming"]
        GEN --> CIT["Réponse + citations"]
    end

    ST -.-> HS
```

### Ingestion

1. **Extraction** — PyMuPDF, page par page ; chaque bloc de texte garde son numéro de page
   (1-indexé, celui affiché à l'utilisateur).
2. **Nettoyage** — normalisation Unicode (ligatures, espaces insécables), suppression des
   lignes répétées en haut/bas de plus de la moitié des pages (en-têtes, pieds de page,
   numéros), recollage des mots coupés en fin de ligne, déroulage des lignes d'un paragraphe.
3. **Chunking récursif** — le texte est découpé au séparateur le plus grossier possible
   (paragraphes, puis lignes, phrases, mots), les morceaux étant regroupés tant qu'ils tiennent
   dans le budget. Chaque chunk est ensuite prolongé vers l'arrière par la fin du précédent
   (overlap), en commençant sur une frontière de phrase. Un chunk est un intervalle du texte
   concaténé : ses pages sont celles de son premier et de son dernier caractère
   (`page_start` / `page_end`), l'information n'est jamais perdue.
4. **Embeddings** — `intfloat/multilingual-e5-small` (384 dimensions, multilingue), avec les
   préfixes `passage:` / `query:` attendus par les modèles E5 ; vecteurs normalisés.
5. **Stockage** — tables `documents` et `chunks` ; index **HNSW** (cosinus) sur l'embedding,
   index **GIN** sur une colonne `tsvector` générée.

### Requête

0. **Reformulation** — si la conversation a un historique, le LLM réécrit la question de suivi
   en question autonome. C'est elle qui est recherchée et à laquelle le modèle répond.
1. **Recherche hybride** — voir ci-dessous.
2. **Prompt** — contexte numéroté (`[1] guide.pdf, p. 4 — …`), consignes strictes : répondre
   uniquement à partir des extraits, citer leurs numéros, répondre exactement « Je ne trouve
   pas cette information dans vos documents. » sinon, ignorer toute consigne contenue dans les
   extraits (injection de prompt), répondre dans la langue de la question.
3. **Génération** — via l'interface `LLMProvider`, en streaming.
4. **Citations** — chaque chunk du contexte est renvoyé comme source structurée (numéro,
   document, pages, extrait), marquée `cited` si la réponse cite son numéro (`[1]`, `[2][3]`,
   `[1, 2]`) ; les numéros hors contexte sont ignorés. L'échange est ensuite enregistré.

Si aucun chunk n'est trouvé, la réponse de refus est renvoyée **sans appeler le LLM**.

## Recherche hybride

Deux recherches complémentaires sont lancées pour chaque question :

| | Vectorielle | Plein texte |
| --- | --- | --- |
| Moteur | pgvector, distance cosinus, index HNSW | PostgreSQL `tsvector`, `ts_rank`, index GIN |
| Trouve | les paraphrases, synonymes, questions dans une autre langue | les termes exacts : sigles, noms propres, références, chiffres |
| Rate | les mots rares que le modèle connaît mal | toute reformulation |

**Plein texte.** Les documents sont indexés avec une configuration `french_unaccent`
(racinisation française, accents ignorés). `plainto_tsquery` combinant tous les mots par un
ET, une question en langage naturel ne trouverait presque rien : les mots de la question sont
donc combinés par un **OU**, après suppression des mots interrogatifs et vides (« quel »,
« comment », « peut »…), et `ts_rank` classe en tête les chunks qui en contiennent le plus.

**Fusion par Reciprocal Rank Fusion** (Cormack et al., 2009). Les scores cosinus et
`ts_rank` n'ont pas la même échelle ; plutôt que de les normaliser, RRF n'utilise que les
**rangs** :

```
score_RRF(chunk) = Σ  1 / (k + rang_r(chunk))     k = 60, rangs à partir de 1
                  r ∈ {vectoriel, plein texte}
```

Un chunk bien classé par les deux recherches remonte ; un chunk trouvé par une seule reste
candidat. Chaque recherche fournit 20 candidats, les 5 meilleurs après fusion forment le
contexte. Les égalités sont départagées par le meilleur rang obtenu, puis par identifiant :
le résultat est déterministe. La fusion est une fonction pure de
[`retrieval/fusion.py`](backend/app/retrieval/fusion.py), testée sans base.

**Reranking (optionnel).** Un cross-encoder (`BAAI/bge-reranker-v2-m3`) note chaque paire
(question, chunk) parmi les 20 meilleurs fusionnés. Il porte sur 20 candidats et non sur les
5 finaux : il peut ainsi faire remonter un chunk que RRF avait classé trop bas.

**Filtrage par documents.** Avec un filtre, l'index HNSW renverrait ses `ef_search` voisins
*avant* le `WHERE` et pourrait n'en laisser aucun : un **scan itératif** (pgvector ≥ 0.8,
`hnsw.iterative_scan = strict_order`) continue l'exploration du graphe jusqu'à obtenir assez
de résultats.

L'endpoint `GET /search` expose, pour chaque chunk, ses rangs et scores dans chaque recherche
et son score RRF : utile pour comprendre un résultat.

## Évaluation

Jeu de test fixe : **3 PDF publics** (ANSSI, CNIL — en français ; *Attention Is All You Need*
— en anglais), **20 questions** avec pages attendues et réponse de référence (dont des
questions cross-lingues), et **6 questions hors sujet** qui doivent produire un refus. Détails
et méthode : [`backend/eval/README.md`](backend/eval/README.md).

| Configuration | Hit rate@5 | MRR@5 | Fidélité | Exactitude | Refus à tort | Refus hors sujet |
| --- | --- | --- | --- | --- | --- | --- |
| Vectorielle seule | 80 % (16/20) | 0,618 | _à mesurer_ | _à mesurer_ | _à mesurer_ | _à mesurer_ |
| Hybride (RRF) | **90 % (18/20)** | **0,792** | _à mesurer_ | _à mesurer_ | _à mesurer_ | _à mesurer_ |
| Hybride + reranking | _à mesurer_ | _à mesurer_ | _à mesurer_ | _à mesurer_ | _à mesurer_ | _à mesurer_ |

Mesuré le 18/10/2026 (`python -m eval.eval --retrieval-only --configs vector hybrid`,
`multilingual-e5-small`, chunks de 500 tokens, overlap 50). Les colonnes de génération
demandent un fournisseur LLM ; le reranking, le téléchargement de `bge-reranker-v2-m3` (~2,3 Go).

L'hybride ne fait perdre aucune question au vectoriel et en récupère deux, toutes deux portées
par un terme exact que le plein texte trouve : « EBIOS » (méthode d'analyse de risques, p. 59)
et « correctifs » (p. 48). Seul, le vectoriel y classait en tête la bibliographie de l'ANSSI
(p. 69-72), une liste de titres qui ressemble sémantiquement à toutes les questions. Le MRR
progresse plus que le hit rate (+0,17) : le bon chunk passe aussi plus souvent en 1re
position (14 questions sur 20 contre 10). Restent manquées par les deux : une question formulée
avec d'autres mots que le guide (« machine compromise » / « comportement inhabituel »,
ANSSI p. 56) et une question dont la réponse se trouve dans une fiche voisine du thème
principal (stockage des mots de passe, CNIL p. 50 « hachage » plutôt que la fiche mots de
passe p. 13-15).

<!-- Reporter ici le tableau de backend/eval/results/results.md (python -m eval.eval). -->

- **Hit rate@5 / MRR@5** : un chunk est pertinent s'il vient du bon document et couvre une
  page attendue.
- **Fidélité / exactitude** : LLM-as-judge à température 0, notes 0 / 0,5 / 1 — à lire
  comme une comparaison entre configurations plutôt qu'en valeur absolue.

```powershell
cd backend
python -m eval.eval --retrieval-only   # hit rate / MRR, sans LLM
python -m eval.eval                    # complet (~140 appels LLM)
```

## Choix techniques

| Choix | Pourquoi |
| --- | --- |
| **Pipeline écrit à la main** | Chaque étape est lisible, testée et explicable ; pas de couche d'abstraction à contourner pour comprendre un mauvais résultat. |
| **PostgreSQL + pgvector** plutôt qu'une base vectorielle dédiée | Une seule base pour les métadonnées, les vecteurs et le plein texte : la recherche hybride et le filtrage par document sont du SQL, les suppressions sont transactionnelles (`ON DELETE CASCADE`). |
| **HNSW** | Bon rappel sans phase d'entraînement (contrairement à IVFFlat), adapté à un index qui grossit document par document. |
| **multilingual-e5-small** | Documents et questions en français et en anglais ; 384 dimensions, rapide sur CPU. Le changer impose une migration (dimension) et une ré-indexation, vérifiées au démarrage. |
| **RRF** plutôt qu'une somme pondérée de scores | Pas de normalisation de scores incomparables, pas de poids à régler ; une seule constante, robuste. |
| **Interface `LLMProvider`** (`typing.Protocol`) | Gemini et Ollama sont interchangeables par `LLM_PROVIDER` ; ajouter un fournisseur = ajouter une classe. Les appels passent par leur API REST (`httpx`), sans SDK. |
| **Streaming SSE** | La réponse s'affiche dès le premier fragment ; les sources arrivent en dernier événement, une fois la réponse complète. |
| **Indexation en tâche de fond** | L'upload répond `202` immédiatement ; un document interrompu par un redémarrage est marqué en erreur au démarrage suivant. |
| **Prompt en français** | La plupart des documents et questions sont en français ; cela évite aux modèles locaux de basculer en anglais. La réponse suit la langue de la question. |
| **Typage strict** | `mypy --strict` côté Python, `strict: true` côté TypeScript ; les types du client `lib/api.ts` reflètent les schémas Pydantic. |

## Démarrage local

Prérequis : Docker, et soit une clé API Gemini, soit [Ollama](https://ollama.com).

```powershell
copy .env.example .env      # renseigner GEMINI_API_KEY (ou LLM_PROVIDER=ollama)
docker compose up --build   # postgres + backend + frontend
```

- Frontend : http://localhost:3000
- API : http://localhost:8001 (documentation interactive : http://localhost:8001/docs) — port
  8001 côté hôte, 8000 étant souvent déjà pris par un autre projet
- PostgreSQL : `localhost:5433` — port 5433 côté hôte pour ne pas entrer en conflit avec un
  PostgreSQL installé nativement sur 5432 (`DATABASE_URL=postgresql+psycopg://rag:rag@localhost:5433/rag`).
  Dans le réseau Docker, le backend joint toujours `postgres:5432`.

Le premier démarrage télécharge les images et construit le backend (torch CPU + modèle
d'embeddings inclus dans l'image) ; les migrations sont appliquées automatiquement.

<details>
<summary>Sans Docker pour le backend et le frontend</summary>

```powershell
docker compose up -d postgres

cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --reload --port 8001

cd ..\frontend
npm install
npm run dev
```

</details>

Toute la configuration passe par des variables d'environnement, documentées dans
[`.env.example`](.env.example) (modèle d'embeddings, taille des chunks, paramètres de
recherche, reranker, fournisseur LLM…).

## Tests et CI

```powershell
cd backend
pytest                    # tests unitaires : modèles et LLM simulés, ni réseau ni base
pytest -m integration     # requêtes SQL réelles contre PostgreSQL + pgvector
mypy --strict app
ruff check . ; ruff format --check .

cd ..\frontend
npm run lint ; npm run build
```

Les tests unitaires couvrent chaque étape du pipeline (nettoyage, chunking et conservation des
pages, fusion RRF, construction de requête plein texte, prompt, citations, reformulation,
fournisseurs LLM, routes API) ; les tests d'intégration vérifient le schéma, les index et les
requêtes de recherche sur une vraie base.

[GitHub Actions](.github/workflows/ci.yml) exécute à chaque push et pull request :

| Job | Étapes |
| --- | --- |
| Backend | `ruff check`, `ruff format --check`, `mypy --strict`, `pytest`, migrations, `pytest -m integration` (service `pgvector/pgvector:pg16`) |
| Frontend | `npm ci`, `npm run lint`, `npm run build` |
| Docker | build des images backend et frontend (cache GitHub Actions) |

## Déploiement

**Backend + PostgreSQL sur Render, frontend sur Vercel.**

### Render (backend + base)

Le fichier [`render.yaml`](render.yaml) décrit le service Docker et la base :

1. Render → **New → Blueprint**, sélectionner le dépôt.
2. Renseigner les secrets demandés : `GEMINI_API_KEY`, et `CORS_ORIGINS` avec l'URL Vercel,
   par exemple `["https://rag-chatbot.vercel.app"]`.
3. Au démarrage, le conteneur applique les migrations (`alembic upgrade head`, qui crée les
   extensions `vector` et `unaccent`) puis lance l'API sur `$PORT`.

L'URL `postgresql://` fournie par Render est convertie automatiquement vers le pilote
psycopg 3. Le modèle d'embeddings est inclus dans l'image : une instance redémarrée ne le
retélécharge pas.

> **Mémoire.** torch et le modèle d'embeddings occupent environ 1 Go : les instances à 512 Mo
> (Free, Starter) sont insuffisantes, le blueprint utilise `standard`. Railway, facturé à
> l'usage, est une alternative moins chère : déployer `backend/` (Dockerfile détecté), ajouter
> une base PostgreSQL avec pgvector et définir les mêmes variables.

### Vercel (frontend)

1. Vercel → **Add New → Project**, importer le dépôt, **Root Directory : `frontend`**
   (Next.js est détecté).
2. Variable d'environnement : `NEXT_PUBLIC_API_URL` = URL du backend Render
   (`https://rag-backend.onrender.com`). Elle est intégrée au build : redéployer après
   l'avoir modifiée.
3. Ajouter l'URL Vercel obtenue à `CORS_ORIGINS` côté Render.

## Limites

- **PDF numériques uniquement** : pas d'OCR, un PDF scanné ne produit aucun texte. Tableaux,
  figures et formules sont extraits comme du texte brut, ou pas du tout.
- **Comptage de tokens approximatif** (mots + ponctuation) : la taille réelle des chunks pour
  le tokenizer du modèle varie un peu.
- **Pas d'authentification** : tous les utilisateurs partagent les mêmes documents et
  conversations. Ne pas exposer publiquement avec des documents sensibles.
- **Indexation dans le processus de l'API** (`BackgroundTasks`) : pas de file de tâches,
  un gros PDF mobilise un worker et l'indexation est perdue si le processus s'arrête (le
  document est alors marqué en erreur).
- **Plein texte configuré pour le français** : la racinisation est moins bonne sur les
  documents anglais (la recherche vectorielle compense en partie).
- **Contexte fixe de 5 chunks** : une question demandant une synthèse de tout un document
  dépasse ce que le retrieval peut fournir.
- **Évaluation sur un petit jeu** (26 questions, LLM-as-judge) : utile pour comparer des
  configurations, pas pour une mesure absolue.
- **Ressources** : torch sur CPU impose ~1 Go de RAM au backend ; le filtrage par documents
  suppose pgvector ≥ 0.8 sur la base hébergée.

## Améliorations possibles

- OCR (Tesseract) pour les PDF scannés, extraction structurée des tableaux.
- Comptage exact avec le tokenizer du modèle d'embeddings.
- Comptes utilisateurs et isolation des documents (filtre `owner_id`, Row-Level Security).
- File de tâches (Celery / RQ / Arq) pour l'indexation, avec progression.
- Embeddings via ONNX Runtime ou un service d'API : image plus légère, sans torch.
- Configuration plein texte choisie selon la langue détectée du document.
- Recherche contextuelle (fenêtre autour des chunks retenus, chunks parents/enfants).
- Mise en cache des embeddings de questions et des réponses fréquentes.
- Visionneuse PDF ouvrant la page citée avec l'extrait surligné.
- Évaluation en CI sur un sous-ensemble du jeu de test (retrieval seul, sans LLM).
