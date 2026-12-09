"""Construction reproductible d'un index FAISS pour les événements."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


def prepare_chunks(events, chunk_size=1000, chunk_overlap=150):
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Il faut 0 <= chunk_overlap < chunk_size.")
    documents = []
    seen = set()
    for event in events:
        uid = str(event['uid'])
        if uid in seen:
            raise ValueError(f"Identifiant dupliqué : {uid}")
        seen.add(uid)
        if not event.get('title', '').strip() or not event.get('description', '').strip():
            raise ValueError(f"Titre ou description vide : {uid}")
        metadata = {key: event.get(key) for key in (
            'uid', 'title', 'start_date', 'end_date', 'city', 'venue',
            'address', 'source_url', 'keywords', 'conditions', 'timings',
        )}
        text = f"{event['title']}\n{event['description']}"
        documents.append(Document(page_content=text, metadata=metadata))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for number, chunk in enumerate(chunks):
        chunk.metadata['chunk_id'] = f"{chunk.metadata['uid']}:{number}"
    if not chunks:
        raise ValueError("Aucun document à indexer.")
    return chunks


def build_index(chunks, embeddings, batch_size=32):
    if batch_size < 1 or not chunks:
        raise ValueError("Des chunks et une taille de lot positive sont nécessaires.")
    index = None
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset:offset + batch_size]
        ids = [doc.metadata['chunk_id'] for doc in batch]
        if index is None:
            index = FAISS.from_documents(batch, embeddings, ids=ids, normalize_L2=True)
        else:
            index.add_documents(batch, ids=ids)
        print(f"Indexation : {min(offset + batch_size, len(chunks))}/{len(chunks)} chunks")
    if index.index.ntotal != len(chunks):
        raise RuntimeError("Le nombre de vecteurs ne correspond pas au nombre de chunks.")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/processed/evenements_bordeaux.json'))
    parser.add_argument('--output', type=Path, default=Path('data/index/bordeaux'))
    parser.add_argument('--chunk-size', type=int, default=1000)
    parser.add_argument('--chunk-overlap', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--dry-run', action='store_true', help="Préparer les chunks sans appel Ollama.")
    args = parser.parse_args()
    load_dotenv()
    content = args.input.read_bytes()
    events = json.loads(content)
    chunks = prepare_chunks(events, args.chunk_size, args.chunk_overlap)
    print(f"{len(events)} événements → {len(chunks)} chunks")
    if args.dry_run:
        return
    from p9.local_models import local_embeddings
    model = os.getenv('HF_EMBED_MODEL', 'intfloat/multilingual-e5-small')
    embeddings = local_embeddings(model)
    index = build_index(chunks, embeddings, args.batch_size)
    manifest = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'source': str(args.input), 'source_sha256': hashlib.sha256(content).hexdigest(),
        'events': len(events), 'chunks': len(chunks), 'vectors': index.index.ntotal,
        'dimensions': index.index.d, 'embedding_model': model, 'embedding_provider': 'huggingface-local',
        'document_prefix': 'passage: ', 'query_prefix': 'query: ',
        'chunk_size': args.chunk_size, 'chunk_overlap': args.chunk_overlap,
        'normalize_L2': True, 'distance': 'squared_l2',
    }
    # Ne publier les fichiers qu'après réussite de tous les appels d'embeddings.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staging = Path(temporary)
        index.save_local(str(staging))
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        args.output.mkdir(parents=True, exist_ok=True)
        for file in staging.iterdir():
            file.replace(args.output / file.name)
    print(f"Index enregistré : {args.output}")


if __name__ == '__main__':
    main()
