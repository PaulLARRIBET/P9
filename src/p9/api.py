"""API locale Puls-Events : lancer avec uvicorn p9.api:app."""
import logging
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from p9.rag import EventRAG

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=10)

    @field_validator('question')
    @classmethod
    def strip_question(cls, value):
        if not value.strip():
            raise ValueError('La question ne doit pas être vide.')
        return value.strip()


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


class IndexMetadata(BaseModel):
    created_at: str
    events: int
    vectors: int
    dimensions: int
    embedding_model: str
    corpus_sha256: str


def rebuild_index(directory):
    # Le sous-processus libère sa mémoire après la reconstruction.
    subprocess.run(
        [sys.executable, '-m', 'p9.indexing', '--output', str(directory)],
        check=True,
    )


def create_app(loader=None, builder=None, index_dir=None):
    load_dotenv()
    directory = Path(index_dir or os.getenv('P9_INDEX_DIR', 'data/index/bordeaux'))
    loader = loader or EventRAG.load
    builder = builder or rebuild_index
    operation_lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.rag = None
        try:
            app.state.rag = loader(directory)
        except Exception:
            logger.exception('Chargement initial du RAG impossible')
        yield
        app.state.rag = None

    app = FastAPI(title='Puls-Events', version='0.1.0', lifespan=lifespan,
                  description='Recommandations culturelles de Bordeaux avec un RAG local.')

    @app.get('/health', summary='Vérifier que l’index est chargé')
    def health():
        if app.state.rag is None:
            raise HTTPException(503, 'Index indisponible. Vérifier les fichiers ou utiliser /rebuild.')
        return {'status': 'ok', 'index_loaded': True}

    @app.get('/metadata', response_model=IndexMetadata, summary='Décrire l’index chargé')
    def metadata():
        rag = app.state.rag
        if rag is None or rag.manifest is None:
            raise HTTPException(503, 'Métadonnées de l’index indisponibles.')
        manifest = rag.manifest
        return IndexMetadata(
            created_at=manifest['created_at'],
            events=manifest['events'],
            vectors=manifest['vectors'],
            dimensions=manifest['dimensions'],
            embedding_model=manifest['embedding_model'],
            corpus_sha256=manifest['source_sha256'],
        )

    @app.post('/ask', response_model=AskResponse, summary='Poser une question sur les événements')
    def ask(request: AskRequest):
        if not operation_lock.acquire(blocking=False):
            raise HTTPException(503, 'Traitement en cours. Réessayer dans un instant.')
        try:
            if app.state.rag is None:
                raise HTTPException(503, 'Le RAG n’est pas prêt.')
            return app.state.rag.ask(request.question, request.k)
        except (httpx.ConnectError, ConnectionError):
            raise HTTPException(503, 'Ollama est inaccessible. Ouvrir Ollama et installer mistral.') from None
        except httpx.TimeoutException:
            raise HTTPException(504, 'Le modèle a dépassé le délai de réponse.') from None
        except HTTPException:
            raise
        except Exception:
            logger.exception('Échec de génération')
            raise HTTPException(500, 'La réponse n’a pas pu être générée. Consulter les journaux.') from None
        finally:
            operation_lock.release()

    @app.post('/rebuild', summary='Reconstruire l’index depuis les données nettoyées')
    def rebuild():
        if not operation_lock.acquire(blocking=False):
            raise HTTPException(409, 'Un traitement est déjà en cours.')
        try:
            builder(directory)
            replacement = loader(directory)
            app.state.rag = replacement
            return {'status': 'ok', 'message': 'Index reconstruit et chargé.'}
        except Exception:
            logger.exception('Échec de reconstruction ; ancien RAG conservé en mémoire')
            raise HTTPException(500, 'Reconstruction impossible. Consulter les journaux.') from None
        finally:
            operation_lock.release()

    return app


app = create_app()
