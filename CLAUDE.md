# CLAUDE.md

Ce fichier guide Claude Code (et tout contributeur) sur ce dépôt.

## Projet

**RAG Document Chatbot** — projet portfolio. L'utilisateur upload des PDF, pose des questions en langage naturel et reçoit des réponses générées par un LLM, **fondées uniquement sur ses documents**, avec **citations (nom du document + numéro de page)**.

Objectif pédagogique : **le pipeline RAG est implémenté à la main**. Pas de LangChain, LlamaIndex, Haystack ou équivalent. Chaque étape (extraction, chunking, embeddings, recherche, construction du prompt, génération) doit être lisible, testée et explicable. Ne jamais introduire un framework RAG "tout fait" pour gagner du temps.

## Pipeline

```
PDF → extraction (PyMuPDF) → chunking → embeddings (sentence-transformers)
    → stockage PostgreSQL/pgvector → recherche hybride (vectorielle + plein texte)
    → construction du prompt → LLM (Gemini | Ollama) → réponse sourcée
```

### Ingestion
1. **Extraction** : PyMuPDF, page par page. Le numéro de page (1-indexé, tel qu'affiché à l'utilisateur) est conservé avec chaque bloc de texte.
2. **Chunking** : découpage en chunks avec chevauchement (taille et overlap configurables, en tokens ou caractères). Un chunk ne perd jamais son rattachement `document_id` + `page` (si un chunk chevauche deux pages, conserver `page_start` / `page_end`).
3. **Embeddings** : modèle sentence-transformers configurable (privilégier un modèle multilingue, les documents pouvant être en français). La dimension du vecteur en base doit correspondre au modèle : changer de modèle implique une migration + ré-indexation.
4. **Stockage** : tables `documents` et `chunks` (texte, page(s), position, embedding `vector(N)`, colonne `tsvector` pour le plein texte). Index HNSW (ou IVFFlat) sur l'embedding, index GIN sur le `tsvector`.

### Requête
0. **Reformulation** (si la question appartient à une conversation ayant un historique) : le LLM réécrit la question de suivi en question autonome (« et son prix ? » → « Quel est le prix de l'abonnement Pro ? »). C'est cette question qui est recherchée et à laquelle le LLM répond ; l'échange (question posée, question recherchée, réponse, sources) est enregistré dans `messages` une fois la réponse complète.
1. Embedding de la question avec **le même modèle** que l'ingestion.
2. **Recherche hybride** : top-k vectoriel (distance cosinus pgvector) + top-k plein texte (`ts_rank`), fusionnés par **Reciprocal Rank Fusion (RRF)**. Les scores et la fusion sont implémentés explicitement en Python/SQL. Filtrage optionnel sur une liste de `document_id` (scan HNSW itératif, pgvector ≥ 0.8).
3. **Prompt** : contexte numéroté (`[1] doc.pdf, p. 4 — ...`), consigne stricte de répondre uniquement à partir du contexte, de citer les sources et de dire "je ne sais pas" si l'information est absente.
4. **Génération** via l'interface LLM, puis renvoi de la réponse + liste structurée des citations (document, page, extrait).

## Architecture

```
/backend      Python 3.11 — FastAPI, PyMuPDF, sentence-transformers, SQLAlchemy, psycopg 3 + pgvector
/frontend     Next.js 14 (App Router), TypeScript, Tailwind CSS
docker-compose.yml   postgres (pgvector, :5433) + backend (FastAPI, :8001) + frontend (Next.js, :3000)
```

### Backend (organisation cible)
- `app/api/` — routes FastAPI (upload, liste des documents, question/réponse). Fines : délèguent aux services.
- `app/ingestion/` — extraction PDF, chunking.
- `app/embeddings/` — encapsulation du modèle sentence-transformers.
- `app/retrieval/` — recherche vectorielle, plein texte, fusion RRF.
- `app/llm/` — interface `LLMProvider` + implémentations `GeminiProvider`, `OllamaProvider`.
- `app/rag/` — orchestration : reformulation de la question → retrieval → prompt → génération → citations.
- `app/conversations/` — conversations et messages (historique, sauvegarde des échanges).
- `app/db/` — modèles SQLAlchemy, session, migrations.
- `app/core/` — configuration (pydantic-settings), logging.
- `tests/` — miroir de `app/`.

### Interface LLM
Les fournisseurs sont interchangeables via une interface unique (`typing.Protocol` ou ABC), par exemple :

```python
class LLMProvider(Protocol):
    def generate(self, prompt: str, *, system: str | None = None) -> str: ...
```

Le choix du fournisseur se fait par configuration (`LLM_PROVIDER=gemini|ollama`), jamais par des `if` dispersés dans le code métier. Ajouter un fournisseur = ajouter une classe, sans toucher au pipeline.

### Frontend
- Upload de PDF, liste des documents indexés, interface de chat.
- Affichage des citations cliquables (document + page) sous chaque réponse.
- Appels au backend via une couche client typée (`lib/api.ts`), URL configurable par variable d'environnement.

## Conventions

### Langue
- **Code, identifiants, commentaires, docstrings, messages de commit : en anglais.**
- **Textes visibles par l'utilisateur (UI, messages d'erreur affichés) : en français.**
- Les prompts envoyés au LLM demandent une réponse dans la langue de la question.

### Python
- **Typage strict** : annotations partout, `mypy --strict` doit passer. Pas de `Any` sans justification.
- Modèles Pydantic pour les schémas d'API ; dataclasses ou Pydantic pour les objets internes (ex. `Chunk`, `Citation`, `RetrievedChunk`).
- Formatage et lint : `ruff format` + `ruff check`.
- Configuration via variables d'environnement (pydantic-settings), aucun secret en dur.
- Fonctions pures et petites pour les étapes du pipeline (chunking, RRF, construction du prompt) afin de les tester sans base ni réseau.

### Tests (pytest)
- Tout code de pipeline a des tests unitaires : chunking (taille, overlap, conservation des pages), fusion RRF, construction du prompt, extraction des citations.
- Les fournisseurs LLM et le modèle d'embeddings sont **mockés** dans les tests unitaires (pas d'appel réseau, pas de téléchargement de modèle).
- Tests d'intégration base de données marqués `@pytest.mark.integration`, exécutés contre le postgres de docker-compose.
- Petits PDF de test dans `backend/tests/fixtures/`.

### TypeScript / Frontend
- `strict: true` dans `tsconfig.json`, pas de `any`.
- Types des réponses API définis explicitement et alignés sur les schémas Pydantic.
- `npm run lint` et `npm run build` doivent passer.

## Commandes utiles

> Shell principal : PowerShell (Windows). Adapter l'activation du venv si besoin (`source .venv/bin/activate` sous bash).

### Application complète (Docker)
```powershell
docker compose up --build -d        # postgres + backend + frontend ; migrations Alembic au démarrage du backend
docker compose ps
docker compose logs -f backend frontend
```
Frontend : http://localhost:3000 — API : http://localhost:8001 (docs : http://localhost:8001/docs). Les modèles HuggingFace sont conservés dans le volume `hf-cache`.

### Base de données seule
```powershell
docker compose up -d postgres        # démarrer PostgreSQL + pgvector (localhost:5433)
docker compose logs -f postgres
docker compose down                  # arrêter (ajouter -v pour effacer les données)
```

### Backend
```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

uvicorn app.main:app --reload --port 8001   # API sur http://localhost:8001 (docs : /docs)

pytest                               # tests unitaires
pytest -m integration                # tests d'intégration (postgres requis)
pytest tests/path/test_x.py::test_y  # un test précis
mypy --strict app
ruff check . ; ruff format .
```

### Frontend
```powershell
cd frontend
npm install
npm run dev                          # http://localhost:3000
npm run lint
npm run build
```

### Ollama (si LLM_PROVIDER=ollama)
```powershell
ollama pull <model>
ollama serve
```

## Configuration (variables d'environnement)

Fichier `.env` (non versionné) avec un `.env.example` versionné :

- `DATABASE_URL` — ex. `postgresql+psycopg://rag:rag@localhost:5433/rag` (docker-compose publie postgres sur le port **5433** de l'hôte, 5432 étant souvent pris par un PostgreSQL natif)
- `EMBEDDING_MODEL` — nom du modèle sentence-transformers
- `CHUNK_SIZE`, `CHUNK_OVERLAP`
- `VECTOR_TOP_K`, `FULLTEXT_TOP_K`, `RRF_K`, `RETRIEVAL_TOP_K` — recherche hybride (candidats par recherche, constante RRF, taille finale)
- `RERANKER_ENABLED`, `RERANKER_MODEL`, `RERANK_CANDIDATES` — reranking cross-encoder optionnel
- `CONVERSATION_HISTORY_MESSAGES` — messages précédents fournis au LLM pour rendre une question de suivi autonome (0 : pas de reformulation)
- `LLM_PROVIDER` — `gemini` ou `ollama`
- `GEMINI_API_KEY`, `GEMINI_MODEL`
- `OLLAMA_BASE_URL`, `OLLAMA_MODEL`
- `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS` — communs aux deux fournisseurs
- `NEXT_PUBLIC_API_URL` — URL du backend vue par le navigateur : `http://localhost:8001` (le port 8000 de l'hôte est pris par un autre projet ; injectée au build de l'image frontend)
- `CORS_ORIGINS` — origines autorisées (liste JSON), par défaut `http://localhost:3000` et `http://127.0.0.1:3000`

## Règles pour Claude

- Ne pas ajouter LangChain / LlamaIndex ni aucune abstraction RAG tierce.
- Toute réponse du chatbot doit pouvoir être reliée à des chunks précis ; ne jamais perdre l'information document + page dans le pipeline.
- Toute nouvelle étape ou modification du pipeline s'accompagne de tests pytest.
- Garder l'interface `LLMProvider` comme unique point de contact avec les LLM.
