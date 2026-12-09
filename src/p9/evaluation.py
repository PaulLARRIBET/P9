"""Notation reproductible à partir des faits annotés pour chaque question."""
import re
import unicodedata
from collections import Counter


def grade(case, response):
    answer = unicodedata.normalize('NFKD', response['answer'].casefold())
    answer = ''.join(char for char in answer if not unicodedata.combining(char))
    answer = ' '.join(re.findall(r'[a-z0-9]+', answer))
    checks = case['checks']
    missing = [pattern for pattern in checks['required'] if not re.search(pattern, answer)]
    contradictions = [pattern for pattern in checks['forbidden'] if re.search(pattern, answer)]
    expected = set(case['expected_uids'])
    references = set(re.findall(r'\[(\d+)\]', response['answer']))
    cited = {
        str(source['uid']) for source in response['sources']
        if str(source.get('reference')) in references
    }
    unrelated = sorted(cited - expected)
    if contradictions or len(missing) == len(checks['required']) or (not expected and unrelated):
        label = 'incorrecte'
    elif missing or unrelated:
        label = 'partiellement correcte'
    else:
        label = 'correcte'
    return {
        'label': label, 'missing_checks': missing,
        'contradictions': contradictions, 'unrelated_cited_uids': unrelated,
    }


def assess(report, cases):
    rows = {row['id']: row for row in report['results']}
    if len(rows) != len(report['results']) or set(rows) != {case['id'] for case in cases}:
        raise ValueError('Les identifiants du rapport et du jeu annoté doivent correspondre.')
    for case in cases:
        row = rows[case['id']]
        if row['question'] != case['question']:
            raise ValueError(f"Question différente pour {case['id']}.")
        row['automatic_grade'] = grade(case, row)
    counts = Counter(row['automatic_grade']['label'] for row in rows.values())
    report['automatic_evaluation'] = {
        'method': 'annotated_fact_patterns',
        'counts': {label: counts[label] for label in (
            'correcte', 'partiellement correcte', 'incorrecte',
        )},
        'accuracy': counts['correcte'] / len(rows) if rows else None,
    }
    return report
