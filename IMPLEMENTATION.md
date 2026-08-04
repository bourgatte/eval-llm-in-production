# Notes d'implémentation

La documentation complète des six exercices se trouve dans
**[docs/implementation.md](docs/implementation.md)** : pour chacun, le problème
identifié, la solution retenue et les commandes de vérification.

Ce fichier existe parce que `docs/EXAM.md` mentionne `IMPLEMENTATION.md` à la
racine tandis que l'énoncé demande `docs/implementation.md` ; le contenu n'est
pas dupliqué.

## Résumé

| Exercice | Sujet | Vérification |
|---|---|---|
| 1 | Configuration sécurisée | `mise run test:ex1` ✅ |
| 2 | Arrêt gracieux | `mise run test:ex2` ✅ |
| 3 | Timeouts et circuit breaker | `mise run test:ex3` ✅ |
| 4 | Gestion d'erreurs et retry | `mise run test:ex4` ✅ |
| 5 | Health checks | `mise run test:ex5` ✅ |
| 6 | Logging structuré | `mise run test:ex6` ✅ |

Tests unitaires : 111 tests, en local (`pytest tests/unit/ -v`) comme dans le
conteneur (`mise run test:unit`).

Suite complète : `mise run test:all`.

## Démarrage

```bash
cp .env.example .env
# Renseigner GROQ_API_KEY, puis générer le secret :
#   openssl rand -hex 32

docker compose up -d --build
mise run test:all
```
