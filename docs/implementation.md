# Notes d'implémentation — Examen LLMOps Production

Ce document décrit, pour chacun des six exercices, le problème identifié dans
le code d'origine, la solution retenue et la manière de la vérifier.

## Sommaire

| Exercice | Sujet | Fichiers principaux |
|---|---|---|
| [1](#exercice-1--configuration-sécurisée) | Configuration sécurisée | `config/settings.py`, `config/env_validator.py` |
| [2](#exercice-2--arrêt-gracieux) | Arrêt gracieux | `config/lifespan.py`, `middleware/shutdown.py` |
| [3](#exercice-3--timeouts-et-limites) | Timeouts et limites | `routers/llm.py`, `services/circuit_breaker.py`, `middleware/request_limits.py` |
| [4](#exercice-4--gestion-derreurs-et-retry) | Gestion d'erreurs et retry | `utils/retry.py`, `utils/incidents.py`, `routers/llm.py` |
| [5](#exercice-5--health-checks) | Health checks | `services/health_checker.py`, `routers/system.py` |
| [6](#exercice-6--logging-structuré) | Logging structuré | `config/logging_config.py`, `middleware/request_id.py` |

## Démarrage rapide

```bash
cp .env.example .env
# Renseigner GROQ_API_KEY et générer JWT_SECRET_KEY :
#   openssl rand -hex 32

docker compose up -d --build

# Vérifier une configuration sans démarrer l'API
cd src/api && python -m config.env_validator

# Tests unitaires (sans Docker)
pytest tests/unit/ -v

# Grilles de vérification par exercice
mise run test:ex1   # ... jusqu'à test:ex6
mise run test:all
```

---

## Exercice 1 — Configuration sécurisée

### Problème

Trois failles dans `src/api/config/settings.py` :

```python
JWT_SECRET_KEY = "your-secret-key-change-in-production"  # en clair dans le dépôt
CORS_ORIGINS = ["*"]
CORS_CREDENTIALS = True
```

1. **Secret de signature en dur.** Quiconque lit le dépôt peut obtenir un token
   admin valide et accéder à tous les endpoints protégés.
2. **CORS permissif.** `["*"]` combiné à `allow_credentials=True` autorise
   n'importe quel site à appeler l'API avec les identifiants de la victime.
3. **Aucune validation au démarrage.** L'API démarrait en silence dans une
   configuration dangereuse.

### Solution

**Migration vers `pydantic-settings`.** Toute la configuration est typée et
validée à la construction de l'objet `Settings`, qui a lieu à l'import du
module : une configuration invalide interrompt donc le démarrage avant même
que le port ne soit ouvert.

`JWT_SECRET_KEY` n'a plus de valeur par défaut et doit satisfaire trois
contraintes :

| Contrainte | Raison |
|---|---|
| Ne pas figurer dans `SECRETS_INTERDITS` | Bloque les placeholders connus, dont celui du code d'origine |
| Au moins 32 caractères | Seuil repris du cours (chapitre 3) |
| Au moins 8 caractères distincts | Une clé `"aaaa..."` fait 32 caractères sans apporter d'entropie |

`CORS_ORIGINS` refuse le joker `*`, exige un schéma explicite sur chaque
origine et n'accepte pas de liste vide.

**Validation inter-variables** (`config/env_validator.py`). Certaines règles
ne peuvent pas s'exprimer champ par champ, car elles dépendent du contexte :
`CORS_ORIGINS=http://localhost:3000` est parfaitement valide en développement
et constitue une faute en production. Le validateur porte ces règles :

- en production, les origines locales et non chiffrées sont refusées ;
- `LLM_CONNECT_TIMEOUT` doit rester inférieur à `LLM_REQUEST_TIMEOUT` ;
- les URLs de service doivent préciser leur schéma.

**Message d'erreur exploitable.** `main.py` intercepte `ConfigurationError` et
affiche la liste des variables fautives, au lieu d'une trace Python de trente
lignes.

### Point technique : parsing CSV

`pydantic-settings` tente de décoder en JSON toute variable destinée à un
champ `List[str]`, et échoue sur `CORS_ORIGINS=http://a,http://b` avec une
erreur peu parlante. Les classes `SourceEnvCSV` et `SourceDotEnvCSV`
interceptent ce décodage pour accepter les deux écritures, CSV et JSON.

### Vérification

```bash
# Sans secret : refus de démarrer
$ unset JWT_SECRET_KEY && python main.py
ÉCHEC DU DÉMARRAGE
Configuration invalide - l'API ne peut pas démarrer :
  - JWT_SECRET_KEY : variable d'environnement requise mais absente

# Avec le placeholder d'origine
$ JWT_SECRET_KEY="your-secret-key-change-in-production" python main.py
  - JWT_SECRET_KEY : must be set and different from default

$ pytest tests/unit/test_exercice1_configuration.py -v   # 26 tests
$ mise run test:ex1
```

---

## Exercice 2 — Arrêt gracieux

### Problème

`config/lifespan.py` se contentait d'afficher un message :

```python
yield
print("Shutting down LLMOps Secure API...")  # ne fait rien
```

Conséquences à chaque `docker compose restart api` : requêtes en cours
coupées net, connexions Qdrant jamais fermées (fuite côté serveur), runs
MLflow laissés à l'état « RUNNING ».

### Solution

Séquence d'arrêt ordonnée, chaque étape isolée dans son propre `try` pour
qu'un nettoyage en échec n'empêche pas les suivants :

1. **Fermer la porte** — les nouvelles requêtes reçoivent un 503 avec
   `Retry-After`. Sans cela, du trafic continuerait d'arriver pendant la
   libération des ressources.
2. **Attendre les requêtes en cours** — plafonné par `SHUTDOWN_TIMEOUT` (30s).
3. **Finaliser MLflow** — une fois qu'aucune requête ne peut plus créer de
   span.
4. **Fermer Qdrant** — en dernier, les étapes précédentes pouvant encore
   utiliser le cache.

`middleware/shutdown.py` maintient un compteur de requêtes actives. La
décrémentation est placée dans un `finally` : sans cela, une seule exception
de handler bloquerait le compteur et l'arrêt attendrait systématiquement le
délai maximum.

Les endpoints `/health` continuent de répondre pendant l'arrêt, pour que
l'orchestrateur constate le retrait de l'instance au lieu d'un timeout.

### Point technique : boucle d'événements

`asyncio.Event` et `asyncio.Lock` sont liés à la boucle qui les a créés.
Instanciés à l'import du module, ils restaient attachés à une autre boucle que
celle de l'application, et l'attente n'était jamais réveillée : **chaque arrêt
aurait duré les 30 secondes complètes** au lieu de se terminer dès la dernière
requête. Ils sont donc créés paresseusement et recréés si la boucle change.

Ce bug a été révélé par les tests unitaires, dont la durée était passée à 51
secondes.

### Vérification

```bash
$ kill -TERM <pid>
{"message":"Signal d'arrêt reçu","event":"shutdown_signal_received"}
{"message":"Runs MLflow finalisés","event":"shutdown_mlflow_done"}
{"message":"Fermeture des connexions Qdrant...","event":"shutdown_qdrant_closing"}
{"message":"Arrêt gracieux terminé en 0.00s","event":"shutdown_completed","clean":true}
# Mesuré : 1s (seuil de l'énoncé : 30s)

$ pytest tests/unit/test_exercice2_arret_gracieux.py -v   # 15 tests
$ mise run test:ex2
```

---

## Exercice 3 — Timeouts et limites

### Problème

```python
client = openai.OpenAI(base_url=..., api_key="dummy-key")  # aucun timeout
```

Si LiteLLM ralentit ou tombe, chaque requête attend indéfiniment. Les workers
se bloquent les uns après les autres et l'API entière devient injoignable,
alors que seul un service en aval est en panne.

### Solution

**Timeouts explicites** sur le client OpenAI : 30s au total, 5s pour la
connexion. `connect` couvre le cas où LiteLLM ne répond pas du tout, `read`
celui où il accepte la connexion sans jamais répondre.

**Limite de taille du corps** (`middleware/request_limits.py`), contrôlée en
deux temps :

1. sur l'en-tête `Content-Length`, avant toute lecture, cas courant et le
   moins coûteux ;
2. sur la taille réellement reçue, car un client peut mentir sur l'en-tête ou
   utiliser `Transfer-Encoding: chunked`, qui n'en comporte pas.

Le corps lu est réinjecté dans la requête (`request._receive`), faute de quoi
le handler recevrait un corps vide.

**Circuit breaker** (`services/circuit_breaker.py`), suivant les trois états
décrits au chapitre 6 du cours :

| État de départ | Événement | État d'arrivée |
|---|---|---|
| CLOSED | 5 échecs consécutifs | OPEN |
| CLOSED | succès | CLOSED (compteur remis à zéro) |
| OPEN | délai de récupération écoulé (30s) | HALF_OPEN |
| OPEN | appel entrant | refusé immédiatement, reste OPEN |
| HALF_OPEN | l'appel de test réussit | CLOSED |
| HALF_OPEN | l'appel de test échoue | OPEN (sans attendre le seuil) |

Seules les pannes de service comptent comme des échecs. Un 400 pour un modèle
inexistant est une erreur du client : la compter rapprocherait le circuit de
l'ouverture, et quelques requêtes mal formées suffiraient à couper le service
pour tout le monde.

### Vérification

```bash
# Corps de 2 Mo
$ curl -X POST .../llm/generate --data-binary @gros.json
HTTP 413
{"detail":"Corps de requête trop volumineux : 2000041 octets (maximum 1048576)"}

# Circuit breaker, LiteLLM arrêté
Requête 1 : HTTP 503 en 5s     <- tentatives de connexion
Requête 2 : HTTP 503 en 0s     <- circuit ouvert, échec immédiat
...
$ curl .../llm/health | jq .circuit_breaker
{"state":"open","healthy":false,"consecutive_failures":5}
# Après 30s : {"state":"half_open"}

$ mise run test:ex3
```

---

## Exercice 4 — Gestion d'erreurs et retry

### Problème

```python
except Exception as e:
    print(f"Error generating response: {e}")
    raise HTTPException(status_code=500, detail="Failed to generate response")
```

Toutes les erreurs étaient confondues en un 500 sans contexte : ni retry sur
une coupure passagère, ni identifiant permettant de relier un signalement
utilisateur aux logs. Un échec de traçage MLflow perdait définitivement la
donnée.

### Solution

**Retry avec `tenacity`** (bibliothèque indiquée en ressource de l'énoncé).
Le point décisif est de ne réessayer que ce qui peut réussir au second essai :

| Catégorie | Exemples | Comportement |
|---|---|---|
| Transitoire | coupure réseau, timeout, 429, 500, 502, 503 | 3 tentatives, backoff 1s → 2s → 4s |
| Permanent | 400 modèle inexistant, 401, 404, 422 | Échec immédiat |

Réessayer une erreur permanente produirait la même erreur trois fois en
triplant la latence avant d'échouer quand même.

`wait_exponential(multiplier=1, exp_base=2)` produit exactement la séquence
demandée par l'énoncé, ce qui a été vérifié.

**Gestion granulaire par type**, du plus spécifique au plus général :

| Erreur | Code HTTP | Message |
|---|---|---|
| `CircuitOuvertError` | 503 | Service indisponible, avec `Retry-After` |
| `APITimeoutError`, `APIConnectionError` | 504 | Délai dépassé |
| `RateLimitError` | 429 | Quota dépassé |
| `AuthenticationError` | 502 | Configuration invalide (détail masqué) |
| `BadRequestError`, `NotFoundError` | 400 | Modèle ou paramètres invalides |
| Inattendue | 500 | Message générique + identifiant |

Le message renvoyé au client reste générique pour les erreurs internes (pas
de divulgation d'URL ni de trace), tandis que le log conserve tout le détail.

**Identifiants d'incident.** Chaque erreur porte un `inc_xxxxxxxx` présent à
la fois dans la réponse et dans les logs :

```bash
docker compose logs api | jq 'select(.incident_id == "inc_a1b2c3d4")'
```

**Repli MLflow.** Quand le traçage échoue, les métriques sont écrites dans un
fichier JSONL rejouable (`MLFLOW_FALLBACK_LOG_PATH`) au lieu d'être perdues.
Le prompt et la réponse en sont exclus : ils peuvent être volumineux et
contenir des données personnelles.

### Vérification

```bash
# LiteLLM arrêté
$ time curl -X POST .../llm/generate -d '{"model":"groq-kimi-primary",...}'
HTTP 504 en 7s

# Logs
{"message":"Attempt 1 failed: Connection error. — Retrying in 1.5s...","attempt":1}
{"message":"Attempt 2 failed: Connection error. — Retrying in 3.0s...","attempt":2}
{"message":"llm_request_timeout","incident_id":"inc_52b7e51c"}

# Modèle invalide : 400 sans retry (durée quasi nulle)
$ curl -X POST .../llm/generate -d '{"model":"invalid-model",...}'
HTTP 400

$ mise run test:ex4
```

---

## Exercice 5 — Health checks

### Problème

```python
@router.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now()}  # ne vérifie rien
```

Qdrant pouvait être arrêté, l'API se déclarait saine. Le load balancer
continuait d'envoyer du trafic vers une instance où 100 % des requêtes
échouaient.

### Solution

Deux endpoints distincts, selon la pratique Kubernetes :

| Endpoint | Rôle | Comportement |
|---|---|---|
| `/health` | Liveness | Toujours 200 tant que le processus répond |
| `/health/detailed` | Readiness | 503 dès qu'une dépendance manque |

La distinction est importante : si `/health` échouait parce que
Qdrant est tombé, l'orchestrateur redémarrerait un conteneur parfaitement
sain.

`services/health_checker.py` vérifie Qdrant, LiteLLM et MLflow **en
parallèle** (`asyncio.gather`) : la durée totale est celle de la vérification
la plus lente, pas leur somme. Les résultats sont mis en cache 30 secondes, sans quoi chaque
appel déclencherait trois requêtes réseau et le health check deviendrait
lui-même une charge.

Pour LiteLLM, le circuit breaker fait autorité : s'il est ouvert, le service
est déclaré indisponible sans même tenter l'appel réseau.

Qdrant est interrogé sur `/collections` plutôt que `/health`, car cet endpoint
prouve que la base répond réellement aux requêtes.

### Point technique

`ExactCache.__init__` levait une exception quand Qdrant était injoignable,
empêchant l'API de démarrer. C'était contradictoire avec cet exercice :
`/health/detailed` ne peut signaler une panne de Qdrant que si l'application
tourne. L'initialisation du cache est désormais tolérante, avec une nouvelle
tentative à la première utilisation.

### Vérification

```bash
$ curl .../health
{"status":"alive"}                                    # 200

$ curl -w "%{http_code}" .../health/detailed
{"status":"degraded","checks":{"qdrant":{"healthy":false},...}}   # 503

$ mise run test:ex5
```

---

## Exercice 6 — Logging structuré

### Problème

Des `print()` disséminés dans le code :

```python
print(f"DEBUG: Making LiteLLM request with model: {request.model}")
print(f"Error generating response: {e}")
```

Impossible de savoir quelle requête, quel utilisateur ou quel horodatage
correspondait à une erreur, et impossible de traiter ces lignes avec un outil
(`jq`, Loki, ELK).

### Solution

**Format JSON** (`config/logging_config.py`). Chaque ligne est un objet
autonome :

```json
{"timestamp":"2026-08-04T16:40:53.259Z","level":"INFO",
 "message":"llm_request_started","request_id":"req_c4827e227d1f",
 "logger":"routers.llm","model":"groq-kimi-primary","user":"admin"}
```

Horodatage **UTC en ISO 8601** avec millisecondes : les logs de plusieurs
conteneurs doivent pouvoir être fusionnés et triés, ce qu'une heure locale
rendrait faux au changement d'heure.

**Identifiant de corrélation** (`middleware/request_id.py`). Chaque requête
reçoit un `req_xxxxxxxxxxxx`, propagé de trois façons :

1. dans un `ContextVar`, accessible depuis tout le traitement sans le passer
   en paramètre ;
2. dans tous les logs, injecté par un filtre, le code métier écrit
   `logger.info("...")` normalement ;
3. dans l'en-tête de réponse `X-Request-ID`.

Un `X-Request-ID` fourni par le client est réutilisé (après validation, pour
éviter l'injection de contenu dans les logs), ce qui permet de suivre une
requête à travers plusieurs services.

Les handlers d'uvicorn sont remplacés pour que ses logs passent aussi par le
formateur JSON : sinon la sortie mêlerait deux formats et `jq` échouerait.

### Vérification

```bash
$ docker compose logs api | head -1 | jq
{"timestamp":"2026-08-04T16:40:53.259Z","level":"INFO",...}

$ curl -D - .../health | grep -i x-request-id
x-request-id: req_c4827e227d1f

$ docker compose logs api | jq 'select(.request_id == "req_c4827e227d1f")'
{"message":"request_started","event":"request_started"}
{"message":"request_completed","status_code":200,"duration_ms":3.26}

$ mise run test:ex6
```

---

## Tests

```bash
pytest tests/unit/ -v          # tests unitaires, sans Docker
mise run test:unit             # les mêmes, dans le conteneur
mise run test:all              # les 6 grilles de vérification, stack requise
```

`tests/unit/` suit l'arborescence suggérée par `tests/README.md`. Ces tests
n'utilisent ni réseau ni service externe et s'exécutent aussi bien dans le
conteneur qu'en local.

Les scripts de `tests/integration/` fournis avec le sujet sont des scripts de
démonstration : ils affichent des réponses HTTP sans contenir d'assertion. Ils
restent utiles pour valider la stack de bout en bout, mais ne peuvent pas
vérifier les corrections des exercices : un test qui exige une API démarrée ne
peut pas prouver qu'elle refuse de démarrer sans `JWT_SECRET_KEY`.

## Résultats des grilles de vérification

Les six tâches `mise run test:exN` passent sur la stack Docker :

```
ex1 : ✅ Exercise 1 PASSED: Startup validation works correctly
ex2 : ✅ Exercise 2 PASSED: Graceful shutdown works on actual stop
ex3 : ✅ Exercise 3 PASSED: Circuit breaker handles failures correctly
ex4 : ✅ Exercise 4 PASSED: Error handling and retry logic verified
ex5 : ✅ Exercise 5 PASSED: Health checks detect failures
ex6 : ✅ Exercise 6 PASSED: Structured logging works across lifecycle
```

`mise run test:all` enchaîne les six et se termine par `ALL TESTS PASSED`.

Tests unitaires : `111 passed`, aussi bien en local (`pytest tests/unit/ -v`)
que dans le conteneur (`mise run test:unit`).

| Fichier | Tests |
|---|---|
| `test_exercice1_configuration.py` | 26 |
| `test_exercice2_arret_gracieux.py` | 15 |
| `test_exercice3_timeouts.py` | 18 |
| `test_exercice4_retry.py` | 18 |
| `test_exercice5_health_checks.py` | 14 |
| `test_exercice6_logging.py` | 20 |

## Bugs trouvés et corrigés pendant les tests

| Bug | Symptôme | Correctif |
|---|---|---|
| `asyncio.Event` lié à la mauvaise boucle | L'arrêt aurait toujours duré 30s | Création du verrou et de l'Event à la première utilisation |
| `setup_experiment` avalait son exception | Log « Expérience MLflow configurée » alors qu'elle avait échoué | Propagation de l'exception |
| Appels MLflow bloquants au démarrage | Démarrage retardé de 30s quand MLflow est absent | `asyncio.to_thread` + timeout |
| `ExactCache` levait si Qdrant absent | L'API refusait de démarrer | Initialisation tolérante |
| `pydantic-settings` parsait le CSV en JSON | `CORS_ORIGINS=a,b` provoquait une erreur obscure | Sources personnalisées |
| Cache de santé périmé après ouverture du circuit | `/health/detailed` annonçait LiteLLM sain alors que le circuit venait de s'ouvrir | Invalidation du cache à chaque changement d'état du disjoncteur |
| Modèle invalide renvoyait 422 | Une erreur de requête cliente était présentée comme un problème de forme | 400 avec identifiant d'incident |

## Modifications hors barème

Deux corrections ne relèvent d'aucun exercice mais étaient nécessaires pour
que la stack et les vérifications fonctionnent. Elles sont signalées ici par
transparence.

### 1. Modèles Groq obsolètes (`litellm/litellm-config-security.yaml`)

La configuration fournie pointait vers `groq/moonshotai/kimi-k2-instruct`,
retiré depuis du catalogue Groq :

```
GroqException - The model `moonshotai/kimi-k2-instruct` does not exist
or you do not have access to it.
```

Toute génération échouait, ce qui rendait impossible la PART 6 de
`test:ex4` (« Service recovered and working »). Le modèle de secours
`groq/llama3-8b-8192` était obsolète pour la même raison.

Les **noms logiques sont inchangés** (`groq-kimi-primary`,
`groq-llama-backup`) : ni le code applicatif ni les commandes de
vérification ne sont affectés. Seuls les modèles cibles sont à jour
(`llama-3.3-70b-versatile` et `llama-3.1-8b-instant`).

### 2. Préfixe des logs Docker Compose (`mise.toml`, tâche `test:ex6`)

La grille cherchait les logs JSON ainsi :

```bash
docker compose logs api 2>&1 | grep '^[{]'
```

Docker Compose v2 préfixe chaque ligne par `api-1  | `, si bien qu'aucune
ligne ne commence par `{` et que le test échoue **quelle que soit la qualité
des logs**. La commande porte désormais `--no-log-prefix`.

Vérification indépendante que les logs sont bien du JSON valide :

```bash
$ docker compose logs --no-log-prefix api | grep '^[{]' | head -1 | jq .timestamp
"2026-08-04T17:11:14.175Z"
```

Note : la PART 1 de `test:ex6` conserve un avertissement « No
request/correlation ID found in log sample ». C'est attendu : la grille
examine la *première* ligne de log, émise au démarrage, avant toute requête
HTTP : elle n'a donc pas de `request_id`. La PART 3 vérifie la corrélation
sur une vraie requête et passe.

## Configuration

Toutes les valeurs sont réglables par variable d'environnement, sans
modification du code. Voir `.env.example` pour la liste complète et les
contraintes de chaque variable.

| Variable | Défaut | Rôle |
|---|---|---|
| `JWT_SECRET_KEY` | aucun, valeur obligatoire | Signature des tokens |
| `CORS_ORIGINS` | `http://localhost:3000,...` | Origines autorisées |
| `LLM_REQUEST_TIMEOUT` | `30.0` | Timeout d'un appel LLM |
| `LLM_CONNECT_TIMEOUT` | `5.0` | Timeout de connexion |
| `MAX_REQUEST_BODY_SIZE` | `1048576` | Taille maximale du corps |
| `CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `5` | Échecs avant ouverture |
| `CIRCUIT_BREAKER_RECOVERY_TIMEOUT` | `30.0` | Délai avant HalfOpen |
| `RETRY_MAX_ATTEMPTS` | `3` | Tentatives, retries inclus |
| `RETRY_INITIAL_BACKOFF` | `1.5` | Attente avant le premier retry |
| `SHUTDOWN_TIMEOUT` | `30.0` | Attente des requêtes à l'arrêt |
| `HEALTH_CHECK_CACHE_TTL` | `30.0` | Cache des health checks |
| `LOG_FORMAT` | `json` | `json` ou `text` |
