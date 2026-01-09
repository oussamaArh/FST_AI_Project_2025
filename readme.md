# Snake-in-the-Box

## Description

Ce projet étudie et compare plusieurs **stratégies d’Intelligence Artificielle** pour une version **à deux joueurs** du jeu _Snake-in-the-Box_.
Le jeu est défini sur des graphes (principalement des hypercubes), et oppose deux joueurs qui construisent simultanément des chemins induits (serpents).
À chaque tour, un joueur prolonge son serpent ; lorsqu’il ne dispose plus de coup légal, il perd la partie.

Le projet met l’accent sur :

- la comparaison de stratégies adversariales,
- l’analyse expérimentale des performances,
- le compromis **qualité des décisions / coût computationnel**.

---

## Objectifs pédagogiques

- Comprendre les jeux adversariaux à **information parfaite**
- Implémenter et comparer différentes stratégies d’IA
- Étudier l’impact des heuristiques et de la recherche adversariale
- Analyser la **scalabilité** des algorithmes sur des graphes de taille croissante

---

## Structure du dépôt

```
.
├── logic.py        # Règles du jeu, GameState, coups légaux
├── game.py         # Moteur du jeu (boucle de partie)
├── strategy.py     # Stratégies IA
├── utils.py        # Génération de graphes (hypercube)
├── main.py         # Lancer une partie unique
├── evaluate.py     # Évaluation automatique sur plusieurs parties
├── report.tex      # Rapport LaTeX (PDF soumis sur Madoc)
└── README.md       # Ce fichier
```

---

## Stratégies implémentées

### RandomStrategy

- Choix uniforme parmi les coups légaux
- Sert de **baseline expérimentale**

### Greedy Heuristic Strategy

- Évalue chaque coup via une heuristique locale
- Critères : longueur du serpent, mobilité, potentiel local
- Rapide mais myope

### Minimax Strategy

- Recherche adversariale à profondeur limitée (profondeur 2)
- Anticipe la réponse de l’adversaire

### Alpha-Beta Strategy

- Optimisation de Minimax par élagage
- Réduction du nombre d’états explorés

### Monte Carlo Strategy (rollouts)

- Évalue un coup par simulation de parties complètes
- Plus robuste, mais plus coûteuse

### MCTS / UCT (bonus)

- Arbre de recherche Monte Carlo
- Équilibre exploration / exploitation

---

## Exécution

### Lancer une partie

```bash
cd FST_AI_Project_2025
python main.py --graph cube --d 5 --s0 alphabeta --s1 mcts --seed 0 --verbose
```

Paramètres clés : `--graph cube` (hypercube), `--d` dimension, `--s0`/`--s1` noms de stratégies (clés de `STRATEGIES`), `--seed` pour la reproductibilité, `--verbose` pour tracer les coups.

### Lancer une évaluation expérimentale

```bash
cd FST_AI_Project_2025
python evaluate.py --d 5 --games 50 --s0 greedy_h --s1 minimax --seed 0
```

`evaluate.py` alterne automatiquement le premier joueur et affiche le cumul des victoires. Ajustez `--games` (nombre de parties) et `--d` (dimension de l’hypercube) selon vos besoins.

```


---

## Résumé des résultats expérimentaux

- Greedy surpasse largement la stratégie aléatoire
- Minimax domine Greedy à profondeur 2
- Alpha-Beta améliore Minimax en pratique
- Monte Carlo obtient les meilleurs résultats en dimension modérée (d=5)
- En dimension 6, les coûts augmentent fortement et les performances se neutralisent

Les tableaux détaillés, temps d’exécution et analyses sont disponibles dans le rapport .
```
