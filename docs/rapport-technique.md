# Puls-Events — Rapport technique

## Objectif métier

Puls-Events permet de poser une question en français sur les sorties à Bordeaux.
Il renvoie des événements du catalogue avec des indications vérifiables comme
le lieu, les horaires, les conditions d’entrée et le lien OpenAgenda.
L’API JSON permet à un service métier d’intégrer cette recherche.

## Architecture UML

Le diagramme représente les composants, leurs dépendances et la frontière du
conteneur. La collecte et l’indexation préparent les données en amont.

```mermaid
classDiagram
direction LR
class OpenAgenda {
  <<source externe>>
}
class Collecte {
  <<module Python>>
  +fetch_events()
  +clean_events()
}
class Corpus {
  <<JSON>>
}
namespace Docker {
  class API {
    <<FastAPI>>
    +ask()
    +health()
    +metadata()
    +rebuild()
  }
  class Indexation {
    <<module Python>>
    +prepare_chunks()
    +build_index()
  }
  class EventRAG {
    +retrieve()
    +ask()
  }
  class E5 {
    <<modèle embeddings>>
  }
  class FAISS {
    <<index persistant>>
  }
}
class Ollama {
  <<service hôte>>
  Mistral
}
class Client {
  <<application métier>>
}
Collecte ..> OpenAgenda : export public
Collecte --> Corpus : écrit
Indexation ..> Corpus : lit
Indexation ..> E5 : vectorise les extraits
Indexation --> FAISS : écrit
Client ..> API : HTTP JSON
API --> EventRAG : charge et interroge
API ..> Indexation : reconstruit
EventRAG ..> E5 : vectorise la question
EventRAG ..> FAISS : recherche
EventRAG ..> Ollama : sélection des fiches
```

| Composant | Rôle |
| --- | --- |
| OpenAgenda et collecte | L’export public via Opendatasoft alimente le corpus. Le collecteur filtre Bordeaux, conserve un an d’historique et les événements à venir, nettoie le HTML, vérifie les dates et déduplique les fiches par identifiant. |
| Corpus JSON | Le JSON brut permet de rejouer le nettoyage. Le JSON nettoyé conserve notamment le texte, les horaires, les lieux, les conditions et le lien source. |
| Indexation et E5 | LangChain découpe les textes en extraits de 1 000 caractères avec un recouvrement de 150. E5 multilingue transforme les extraits et les questions en vecteurs de 384 dimensions. |
| FAISS | La recherche exacte avec vecteurs normalisés classe les extraits par proximité. Le manifeste relie l’index au corpus et aux paramètres de construction. |
| EventRAG | Récupère des candidats, déduplique les événements, écarte les occurrences terminées et vérifie une date explicite unique parmi les candidats. |
| Mistral via Ollama | Sélectionne les fiches pertinentes dans une sortie JSON contrainte. Le code compose la réponse en Markdown à partir des champs de chaque fiche citée. |
| FastAPI et Docker | Expose les opérations HTTP. Les volumes Docker conservent l’index et le cache E5. Ollama tourne sur le Mac, auquel le conteneur accède via `host.docker.internal`. |

## Choix et compromis

E5 multilingue a été retenu pour la recherche sémantique sur le corpus
francophone, avec une exécution CPU locale. FAISS CPU permet une recherche
exacte sur un index de taille modeste, avec **11 507 extraits pour
7 529 événements**. La pertinence de ces choix est observée sur les essais
du projet. Une comparaison intermodèles ou une mesure de charge demanderait
un protocole supplémentaire.

Ollama lance Mistral localement, ce qui facilite la démonstration après
téléchargement des modèles. Le prompt est dédié aux événements culturels
de Bordeaux. La réponse structurée limite les erreurs d’attribution et la
restitution des horaires et tarifs repose sur les valeurs du catalogue.
L’API est publiée sur l’interface de boucle locale par Docker Compose.

## Contrats HTTP

| Route | Entrée | Sortie |
| --- | --- | --- |
| `POST /ask` | `question` obligatoire et `k` de 1 à 10, par défaut 5 | `answer` et liste `sources`. |
| `GET /health` | Aucune | État du chargement de l’index. |
| `GET /metadata` | Aucune | Date de construction, nombre d’événements et de vecteurs, dimensions, modèle E5 et empreinte du corpus. |
| `POST /rebuild` | Aucune | Reconstruit et recharge l’index à partir du corpus nettoyé embarqué. |

Une question invalide reçoit un statut 422. Un index ou un modèle
indisponible produit un statut 503. Le serveur traite une opération lourde
à la fois. La procédure de lancement est décrite dans le [README](../README.md).

## Résultats

Le corpus de référence provient de la collecte du **3 novembre 2026**.
Les essais annotés sont rejoués avec une date de référence fixe. Le rappel
mesure la présence de l’événement attendu parmi les candidats. Le taux de
réponses correctes mesure les réponses complètes selon la grille du pilote.

| Essai | Correctes | Partielles | Incorrectes | Rappel |
| --- | ---: | ---: | ---: | ---: |
| Version initiale, 5 candidats | 3/6 | 0/6 | 3/6 | 5/5 |
| Sélection structurée, 5 candidats | 5/6 | 1/6 | 0/6 | 5/5 |
| Sélection structurée, 3 candidats | 6/6 | 0/6 | 0/6 | 5/5 |
| Trois nouvelles questions, 5 candidats | 3/3 | 0/3 | 0/3 | 3/3 |

Le test initial a relevé un prix erroné, une mauvaise exposition et une date
inventée, alors que la bonne fiche avait été retrouvée. La version structurée
corrige ces erreurs sur le pilote. Avec cinq candidats, elle ajoute encore
une fiche hors sujet dans un des six cas initiaux. Le script peut produire
un score automatique à partir de règles par question et les tests rejouent
les rapports de référence. Voir [le protocole et les résultats](../evaluation/README.md).

## Limites et améliorations

- La couverture dépend de la fraîcheur et de la qualité du catalogue.
- Le filtrage automatique porte sur une date explicite reconnue parmi les
  fiches candidates. Des recherches comme « ce week-end » méritent un
  traitement temporel dédié.
- La taille du jeu de test limite la généralisation des scores. Les règles
  automatiques peuvent manquer des paraphrases ou des erreurs imprévues.
- La recherche exacte convient à ce corpus. Une hausse du volume justifierait
  une mesure de latence et une comparaison de stratégies d’indexation.
- Une exposition au-delà de localhost demanderait une protection de
  la route de reconstruction.

Voir aussi les [scénarios de démonstration](demonstration.md).
