# Évaluation du RAG

Les six questions de [cases.json](cases.json) et leurs réponses de référence
sont des annotations pilotes rédigées à partir du corpus OpenAgenda nettoyé.
Les identifiants attendus renvoient à ce corpus pour permettre une relecture.
La date est fixée au 4 décembre 2026 pour conserver les mêmes conditions de
filtrage d'un essai à l'autre. Utiliser l'index correspondant au corpus annoté.

Démarrer Ollama avec le modèle Mistral installé, puis exécuter depuis la racine :

```bash
uv run --locked --no-editable python scripts/evaluate_rag.py --output /tmp/p9-evaluation.json
```

Le script calcule automatiquement le rappel des sources à 5 résultats par
défaut. Pour chaque question avec des sources attendues, il divise le nombre
de sources attendues retrouvées par le nombre total de sources attendues.
La question hors sujet est exclue de cette moyenne. Les réponses et leurs
sources sont conservées dans le JSON pour la relecture.

La note de génération repose sur le sens de la réponse, sa couverture et sa
fidélité à la référence et aux sources :

- **Correcte** si tous les faits demandés sont présents et exacts, sans ajout
  non étayé. Pour la question hors sujet, la réponse doit signaler que le
  catalogue ne fournit pas l'information.
- **Partiellement correcte** si la réponse donne des informations exactes
  mais en omet ou présente un défaut d'attribution.
- **Incorrecte** si la réponse se trompe sur le fait central, recommande une
  occurrence absente ou invente une réponse hors sujet.

Le rappel mesure la recherche. La note par question mesure la génération.
Ce jeu de six cas sert de premier diagnostic. Les annotations et notes
initiales doivent être relues par une personne avant de servir de référence
métier.

Le script applique aussi les règles `checks` définies pour chaque question.
Elles recensent les faits attendus et les contradictions connues sous forme
de motifs textuels. Le script signale les fiches hors sujet citées, attribue
une note et calcule le taux de réponses correctes. Cette mesure peut manquer
une reformulation ou une erreur imprévue. La grille de lecture ci-dessus
reste utile pour contrôler les résultats sur de nouveaux cas.

Pour noter à nouveau les réponses de l'essai initial sans démarrer Ollama :

```bash
uv run --locked --no-editable python scripts/evaluate_rag.py \
  --replay evaluation/baseline.json --output /tmp/p9-baseline-notee.json
```

## Résultat de référence

Essai du 4 décembre 2026 avec Mistral via Ollama, E5 multilingue et cinq
sources candidates par question. Le [rapport](baseline.json) conserve les
réponses intégrales et les références des sources candidates.

**Recherche** — rappel à 5 de **100 %** sur les cinq questions annotées
avec un événement attendu. Un seul événement était attendu par question.

**Génération** — **3 réponses correctes sur 6**, aucune partiellement
correcte et 3 incorrectes selon la grille ci-dessus.

| Cas | Note | Justification |
| --- | --- | --- |
| Jazz | Correcte | Le nom, la date, le lieu et la gratuité sont exacts. La réponse cite la bonne référence. |
| Marché de Noël | Incorrecte | La réponse omet la place Charles Gruet et annonce des dates, horaires et conditions d’entrée erronés. La première source indique le 20 décembre et l’entrée gratuite. |
| Exposition de peinture | Incorrecte | La réponse recommande une exposition sur les sorcières au musée d’Aquitaine. La première source est bien Bordeaux fantastique à la bibliothèque Pierre Veilletet. |
| Spectacle jeune public | Correcte | Le Théâtre l’Inox et la tranche de 3 à 12 ans sont exacts. La réponse cite la bonne référence. |
| Occurrence du 19 décembre | Incorrecte | La réponse affirme que le spectacle a lieu le 19 décembre. La source citée indique une seule occurrence, le 18 décembre. |
| Hors sujet | Correcte | Le modèle indique que les données ne permettent pas de répondre. |

Les trois erreurs apparaissent alors que l’événement attendu est classé
premier par FAISS. Ces cas montrent où contrôler en priorité l’attribution
des dates et tarifs à l’événement sélectionné.

## Contre-évaluation avec sélection structurée

Mistral sélectionne les fiches par numéro via un schéma JSON. Le code compose
la réponse avec les faits du catalogue et vérifie une date explicite unique
dans les occurrences des candidats. L'index, le modèle et la date de
référence sont identiques à ceux de l'essai initial.

| Essai | Correctes | Partielles | Incorrectes | Rappel des événements attendus |
| --- | ---: | ---: | ---: | ---: |
| Référence, 5 candidats | 3/6 | 0/6 | 3/6 | 5/5 |
| Sélection structurée, 5 candidats | 5/6 | 1/6 | 0/6 | 5/5 |
| Sélection structurée, 3 candidats | 6/6 | 0/6 | 0/6 | 5/5 |
| Trois nouvelles questions, 5 candidats | 3/3 | 0/3 | 0/3 | 3/3 |

Avec cinq candidats, la réponse sur *Mère Noël part en tournée* fournit le
bon théâtre et la bonne tranche d'âge, mais ajoute le marché de Noël de
Bordeaux. Avec trois candidats, la réponse se limite au spectacle demandé.
Les trois questions inédites vérifient un lieu, un musée et un tarif par âge.
Elles ont été testées avec cinq candidats, la valeur par défaut de l'API.
Ces petits échantillons ne permettent pas de conclure que trois candidats
seraient préférables sur l'ensemble du catalogue.

Le [rapport de contre-évaluation](followup.json) contient les réponses, les
identifiants retrouvés par FAISS, les fiches citées et les notes attribuées.
Les [nouvelles références](new_cases.json) sont disponibles pour reproduction.
