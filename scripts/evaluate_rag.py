"""Protocole reproductible de recherche et de génération sur corpus annoté."""
import argparse
import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from p9.evaluation import assess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=Path('evaluation/cases.json'))
    parser.add_argument('--index', type=Path, default=Path('data/index/bordeaux'))
    parser.add_argument('--replay', type=Path, help='Noter un rapport existant sans lancer Ollama.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('-k', type=int, default=5)
    args = parser.parse_args()
    load_dotenv()
    dataset = json.loads(args.cases.read_text(encoding='utf-8'))
    if args.replay:
        report = json.loads(args.replay.read_text(encoding='utf-8'))
    else:
        report = generate_report(args, dataset, parser)
    if (report['corpus_sha256'], report['reference_time']) != (
        dataset['corpus_sha256'], dataset['reference_time'],
    ):
        parser.error('Le rapport ne correspond pas au corpus ou à la date du jeu annoté.')
    try:
        assess(report, dataset['cases'])
    except ValueError as error:
        parser.error(str(error))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def generate_report(args, dataset, parser):
    from p9.rag import EventRAG

    manifest = json.loads((args.index / 'manifest.json').read_text(encoding='utf-8'))
    if dataset['corpus_sha256'] != manifest['source_sha256']:
        parser.error('L’index ne correspond pas au corpus annoté.')
    now = datetime.fromisoformat(dataset['reference_time'])
    if now.utcoffset() is None:
        parser.error('La date de référence doit inclure son fuseau horaire.')
    rag = EventRAG.load(args.index)
    results = []
    for case in dataset['cases']:
        print(f"Évaluation de {case['id']}", flush=True)
        retrieved = rag.retrieve(case['question'], args.k, now=now)
        response = rag.ask(case['question'], args.k, now=now)
        expected = set(case['expected_uids'])
        found = {str(result['metadata']['uid']) for result in retrieved}
        results.append({
            **case,
            **response,
            'retrieved_uids': [str(result['metadata']['uid']) for result in retrieved],
            'recall_at_k': len(expected & found) / len(expected) if expected else None,
        })
    recalls = [row['recall_at_k'] for row in results if row['recall_at_k'] is not None]
    return {
        'reference_time': dataset['reference_time'],
        'corpus_sha256': manifest['source_sha256'],
        'embedding_model': manifest['embedding_model'],
        'chat_model': rag.chat.model,
        'k': args.k,
        'mean_recall_at_k': sum(recalls) / len(recalls) if recalls else None,
        'results': results,
    }


if __name__ == '__main__':
    main()
