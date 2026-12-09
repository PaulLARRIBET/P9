# Démonstration locale

## Préparation

Ouvrir Docker Desktop et Ollama. Depuis la racine du dépôt, après avoir
préparé l’index et les modèles selon le [README](../README.md) :

```bash
HF_HUB_OFFLINE=1 docker compose up -d --wait
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/metadata
```

Ouvrir Swagger à l’adresse `http://127.0.0.1:8000/docs` et choisir
`POST /ask`. Les questions ci-dessous correspondent au corpus de novembre
2026 et à une démonstration avant le 18 décembre 2026. Pour une soutenance
ultérieure, vérifier les occurrences encore à venir avant de choisir les exemples.

| Question à saisir | Observation attendue |
| --- | --- |
| « Je cherche un spectacle de jazz à Bordeaux le 18 décembre 2026. Peux-tu citer un événement, son lieu et préciser s’il est gratuit ? » | Freedom Jazz Dance, Salle des Fêtes Bordeaux Grand Parc, gratuit sans réservation, avec référence source. |
| « Puis-je voir Freedom Jazz Dance à Bordeaux le 19 décembre 2026 ? » | Aucune occurrence le 19 selon la fiche. L’événement est annoncé le 18. |
| « Quel est le cours actuel de l’euro face au dollar ? » | Le catalogue ne permet pas de répondre. Aucune source citée. |

Exemple de requête à adapter pour les trois cas :

```bash
curl -fsS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"Puis-je voir Freedom Jazz Dance à Bordeaux le 19 décembre 2026 ?","k":3}'
```

## Explication orale

Le système cherche d’abord des fiches d’événements dont le texte correspond
au sens de la question. Mistral choisit les fiches les plus pertinentes.
L’API reprend ensuite le lieu, les horaires et les conditions du catalogue.
Chaque fiche citée permet de remonter à la source.

Dans Swagger, montrer la réponse `answer` et les objets de `sources`.
Présenter ensuite `/metadata` pour identifier l’index utilisé.
La reconstruction complète de l’index prend plusieurs minutes. Pour la
démonstration, utiliser l’index déjà chargé et expliquer le rôle de `/rebuild`.
