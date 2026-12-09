# Puls-Events — POC de recommandations culturelles

Objectif : construire un assistant RAG sur les événements culturels de Bordeaux,
avec LangChain, FAISS, Mistral et une API REST. Le projet couvre la collecte,
le nettoyage, l'indexation, la recherche et la génération locale.

## Reproduire la collecte

Installer l'environnement avec `uv sync`, puis ouvrir
`notebooks/data_collection.ipynb` en sélectionnant le noyau Python de `.venv`.
Exécuter sa cellule de code ou lancer
`uv run --no-editable python -m p9.collection` depuis la racine
(connexion Internet nécessaire dans les deux cas).

La collecte utilise l'export JSON de l'API Explore Opendatasoft, sans clé pour
cet accès public. Elle conserve Bordeaux et les événements dont la dernière
fin est postérieure ou égale au début de la journée située un an avant
l'exécution, dans le fuseau Europe/Paris. Les événements futurs sont inclus
sans borne supérieure. Cette convention traduit « un an d'historique et
événements à venir ». Elle ne correspond pas à un filtre sur une année civile.

Fichiers produits :

- `data/raw/evenements_bordeaux.json` : export brut filtré ;
- `data/processed/evenements_bordeaux.json` : données nettoyées ;
- `data/processed/collection_report.json` : date, requête, effectifs et anomalies.

Le nettoyage retire les balises HTML et les contenus script/style, normalise
les espaces et écarte les événements sans identifiant, titre, description ou
dates valides. Les doublons d'identifiant sont regroupés en conservant la
version la plus récemment mise à jour. Un lien source absent est signalé dans
le bilan, sans éliminer l'événement. Les horaires détaillés sont conservés.

`is_upcoming_at_collection` indique que la dernière occurrence n'est pas encore
terminée au moment de la collecte. Ce champ devra être recalculé au moment de
la recherche ; les horaires détaillés permettront de répondre aux questions
sur un jour ou une semaine précise. Le texte destiné à l'indexation contient
le titre et la description ; les dates et lieux sont conservés en métadonnées.

L'ancien fichier `evenements_bordeaux_2026.json` couvre seulement les dernières
fins de 2026. Il ne doit pas être utilisé comme collecte complète de la nouvelle
période. Relancer la cellule pour obtenir le corpus actualisé.

## Construire l'index FAISS

Depuis la racine du projet, après `uv sync` :

```bash
uv run python -m p9.indexing --dry-run
```

Ce mode vérifie le corpus et prépare les chunks sans requête d'embeddings.
Le corpus actuel contient 7 529 événements, soit 11 507 chunks avec les valeurs
par défaut : 1 000 caractères et 150 caractères de recouvrement. Chaque chunk
conserve l'identifiant de l'événement, les dates, le lieu, les horaires et le
lien source. Le découpage est mesuré en caractères, pas en tokens.

## Modèles locaux avec Ollama

Aucune clé API ni abonnement n'est nécessaire. Installer Ollama, puis lancer
le serveur et télécharger les modèles une première fois :

Télécharger [Ollama pour macOS](https://ollama.com/download/mac), déplacer
l’application dans Applications et l’ouvrir. Si le serveur n’est pas lancé
par l’application, exécuter `ollama serve` dans un terminal.

Dans un autre terminal :

```bash
ollama pull mistral
uv run python -m p9.local_models
uv run python -m p9.indexing
```

HuggingFaceEmbeddings (`langchain-huggingface`) calcule les embeddings avec
`intfloat/multilingual-e5-small` ; Mistral génère les réponses via Ollama.
Les deux modèles s’exécutent sur le Mac. L’indexation ne nécessite pas Ollama. Le téléchargement initial
nécessite Internet et plusieurs Go de stockage. La génération des embeddings
et les appels Mistral ne nécessitent ensuite aucun service cloud.

Les paramètres facultatifs sont décrits dans `.env.example`. Le fichier `.env`
existant peut rester vide ; les anciennes clés Mistral ne sont plus utilisées.
Laisser `OLLAMA_BASE_URL` sur localhost pour une exécution locale. Il faut
reconstruire tout l'index si le modèle d'embeddings change.

L'index est sauvegardé dans `data/index/bordeaux/` (`index.faiss`, `index.pkl`
et `manifest.json`). Le manifeste indique le modèle, les paramètres de
découpage, le nombre de vecteurs et l'empreinte du corpus. La commande permet
de reconstruire l'index ; une reconstruction recalcule tous les embeddings.
Les vecteurs sont normalisés et FAISS utilise la distance euclidienne au carré.
Sur des vecteurs normalisés, ce classement équivaut à celui de la similarité
cosinus. L'index exact convient à la taille de ce POC.

Le fichier pickle doit être rechargé uniquement s'il a été généré localement
par ce projet et est de confiance. Lors de la future recherche, utiliser le
même modèle et la même normalisation.

## Vérifications

```bash
uv run python -m unittest discover -s tests -v
```

Les tests contrôlent la couverture des événements par les chunks, les
métadonnées, les entrées invalides et la sauvegarde/recherche FAISS avec des
vecteurs déterministes locaux. Ils ne mesurent pas la qualité sémantique de
Mistral : celle-ci sera évaluée sur les questions/réponses annotées.

Le fichier `requirements.txt` est exporté du verrou `uv.lock`. Pour une
installation avec pip : `pip install -r requirements.txt` puis `pip install -e .`.

### Embeddings Hugging Face

Le premier lancement de `uv run python -m p9.indexing` télécharge le modèle
public `intfloat/multilingual-e5-small`, sans clé Hugging Face. Les calculs
suivants utilisent le cache local. Ce modèle produit des vecteurs de 384
composantes ; les textes utilisent le préfixe `passage: ` et les questions
`query: `, conformément à sa fiche modèle :
https://huggingface.co/intfloat/multilingual-e5-small.

Le calcul utilise le CPU par défaut ; sur Apple Silicon, `HF_EMBED_DEVICE=mps`
permet de demander l’accélération Metal. La fenêtre du modèle est de 512 tokens ;
les chunks actuels sont découpés en caractères, et une troncature reste donc
possible sur des textes très denses. Un index construit avec EmbeddingGemma
ou Mistral Embed doit être reconstruit intégralement avant utilisation.

## Recherche et réponse RAG

Tester d'abord la recherche sans Ollama (modèle Hugging Face déjà téléchargé) :

```bash
uv run python -m p9.rag "Quels concerts de jazz à Bordeaux ?" --search-only -k 3
```

Le résultat contient les extraits, les métadonnées et la distance FAISS
(plus petite = plus proche ; ce n'est pas une probabilité de pertinence).
Les événements terminés à la date de la question sont exclus et les résultats
sont regroupés par événement. Le filtre utilise la dernière fin globale :
il ne prouve pas qu'une occurrence est programmée à une date précise.
Pour ce petit corpus, la recherche parcourt tous les vecteurs puis filtre ;
un index plus volumineux nécessiterait une autre stratégie.

Pour générer une réponse, ouvrir Ollama, télécharger Mistral puis lancer :

```bash
ollama pull mistral
uv run python -m p9.rag "Quels concerts de jazz à Bordeaux ?"
```

Le résultat JSON contient `answer` et `sources`. Mistral sélectionne les fiches
pertinentes. Le code compose la réponse avec leurs titres, lieux, horaires,
conditions et liens. Chaque référence comme `[1]` correspond à une fiche
citée. Le code vérifie une date explicite unique dans les horaires des
candidats pour les formats `18 décembre 2026` et `2026-12-18`. Un filtre
par semaine et un seuil de pertinence calibré restent à développer.

## API REST locale

Ouvrir Ollama avec le modèle `mistral` installé, puis, depuis la racine :

```bash
uv run --no-editable uvicorn p9.api:app --host 127.0.0.1 --port 8000
```

Laisser ce terminal ouvert. La documentation interactive est accessible à
http://127.0.0.1:8000/docs une fois le chargement du modèle et de l'index terminé.
`--no-editable` évite le problème des fichiers `.pth` cachés observé sur ce Mac.
Redémarrer le serveur après une modification du code. Utiliser un seul worker.

- `GET /health` : disponibilité de l'index en mémoire (ne teste pas Ollama).
- `GET /metadata` : date de construction, nombre d'événements et de vecteurs,
  dimensions, modèle d'embeddings et empreinte du corpus de l'index chargé.
  Renvoie 503 quand l'index est indisponible.
- `POST /ask` : corps `{"question": "Quels concerts de jazz à Bordeaux ?", "k": 3}` ;
  réponse avec `answer` et `sources`.
- `POST /rebuild` : reconstruit l'index depuis le JSON nettoyé existant puis le
  recharge. Ne relance pas la collecte. Cette requête peut prendre plusieurs
  minutes ; attendre sa fin. L'ancien RAG reste en mémoire en cas d'échec.

Les questions vides ou trop longues et `k` hors de [1, 10] renvoient 422.
L'API renvoie 503 si le RAG/Ollama est indisponible ou occupé, 504 sur délai
Ollama dépassé, et 409 si une reconstruction est demandée pendant un traitement.
Les traitements sont sérialisés pour limiter la consommation mémoire locale.
L'endpoint de reconstruction n'est pas authentifié : cette version est destinée
à la démonstration sur localhost ; ajouter une protection avant exposition.
`P9_INDEX_DIR` permet de définir le dossier de l'index.

Dans un deuxième terminal, tester une vraie question :

```bash
uv run --no-editable python scripts/api_test.py
```

Les tests unitaires HTTP utilisent des doublures du RAG : ils ne consomment
aucun appel Mistral et ne remplacent pas ce test fonctionnel avec Ollama.

## Évaluer les réponses

Le protocole d’évaluation, les questions annotées et le bilan de l’essai
sont dans [evaluation/](evaluation/README.md).

## Lancer l’API dans Docker

L’API, FAISS et les embeddings tournent dans le conteneur. Ollama reste sur
le Mac pour utiliser l’accélération de la machine. Docker Compose publie
l’API uniquement sur `127.0.0.1:8000`. Sur Docker Desktop, le conteneur
contacte Ollama via `host.docker.internal:11434`.

Ouvrir Docker Desktop et Ollama, puis lancer depuis la racine du dépôt :

```bash
ollama pull mistral
docker compose build
docker compose run --rm api python -m p9.indexing
docker compose up -d --wait
```

La commande d’indexation utilise le corpus nettoyé embarqué dans l’image et
peut prendre plusieurs minutes. Docker conserve l’index FAISS et le cache du
modèle d’embeddings dans deux volumes nommés. Après cette préparation,
`docker compose up -d --wait` suffit pour les prochains démarrages. Pour une
démo hors ligne, préparer les volumes et le modèle Mistral à l’avance, puis
utiliser `HF_HUB_OFFLINE=1 docker compose up -d --wait`.

Ouvrir [Swagger](http://127.0.0.1:8000/docs) pour tester les routes. On peut
également lancer le test HTTP depuis le conteneur en cours d’exécution :

```bash
docker compose exec -T api python scripts/api_test.py
```

`POST /rebuild` reconstruit l’index dans le volume à partir du JSON embarqué.
Pour prendre en compte une nouvelle collecte, exécuter le notebook,
reconstruire l’image avec `docker compose up -d --build --wait`, puis appeler
`POST /rebuild` et attendre sa réponse avant de poser une question.

Si Ollama écoute à une autre adresse accessible depuis le conteneur,
définir `P9_DOCKER_OLLAMA_URL` avant `docker compose up`. Sur Linux avec le
moteur Docker natif, Ollama doit écouter sur une adresse accessible depuis
le pont Docker.

`docker compose down` arrête l’API et conserve les deux volumes.

## Dossier de remise

| Emplacement | Contenu |
| --- | --- |
| `src/p9/` | Collecte, indexation, modèles, RAG, notation et API |
| `notebooks/` | Notebook de collecte |
| `data/raw/` et `data/processed/` | Export OpenAgenda, corpus nettoyé et bilan |
| `scripts/` et `tests/` | Tests fonctionnels, évaluation et tests unitaires |
| `evaluation/` | Jeux annotés, rapports et protocole |
| `Dockerfile` et `compose.yaml` | Image et lancement de l’API |
| `docs/` | [Rapport UML](docs/rapport-technique.md), [PowerPoint](docs/Puls-Events-soutenance.pptx) et [guide de démonstration](docs/demonstration.md) |
