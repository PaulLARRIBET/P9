"""Test fonctionnel : lancer l'API et Ollama avant ce script."""
import requests

base_url = 'http://127.0.0.1:8000'
health = requests.get(f'{base_url}/health', timeout=10)
health.raise_for_status()
response = requests.post(
    f'{base_url}/ask', json={'question': 'Quels concerts de jazz à Bordeaux ?', 'k': 3},
    timeout=300,
)
response.raise_for_status()
data = response.json()
assert isinstance(data['answer'], str) and data['answer'].strip()
assert isinstance(data['sources'], list)
print(data['answer'])
print(f"{len(data['sources'])} sources retournées")
