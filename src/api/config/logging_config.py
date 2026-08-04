"""Configuration des logs structurés (exercice 6).

Les ``print()`` et les logs texte du code d'origine étaient inexploitables :
impossible de savoir quel utilisateur, quelle requête ou quel horodatage
exact correspondait à une erreur, et impossible de les traiter avec un outil
(``jq``, Loki, ELK).

Chaque ligne est désormais un objet JSON autonome :

    {"timestamp":"2026-08-04T15:30:00.123Z","level":"INFO",
     "message":"llm_request_started","request_id":"req_abc123",
     "logger":"routers.llm","model":"groq-kimi-primary"}

Deux choix méritent explication :

- **Horodatage UTC en ISO 8601 avec millisecondes.** Les logs de plusieurs
  conteneurs doivent pouvoir être fusionnés et triés ; une heure locale
  rendrait l'ordre chronologique faux au changement d'heure.
- **``request_id`` injecté par un filtre**, et non passé à chaque appel. Le
  code métier écrit ``logger.info("...")`` normalement, la corrélation est
  automatique.

Le format texte reste disponible (``LOG_FORMAT=text``) pour le développement
local, où le JSON est pénible à lire.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict

# Attributs internes de LogRecord : tout le reste vient du `extra=` de
# l'appelant et doit se retrouver dans le JSON.
ATTRIBUTS_STANDARD = {
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "thread",
    "threadName",
    "taskName",
    "request_id",
}


class FiltreRequestId(logging.Filter):
    """Ajoute l'identifiant de la requête courante à chaque enregistrement.

    Le filtre lit le ``ContextVar`` alimenté par le middleware, ce qui évite
    d'avoir à passer l'identifiant en paramètre dans tout le code.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            try:
                from middleware.request_id import obtenir_request_id

                record.request_id = obtenir_request_id()
            except Exception:
                # Les logs émis avant que le middleware ne soit importable
                # (démarrage) n'ont simplement pas d'identifiant.
                record.request_id = None
        return True


class FormateurJSON(logging.Formatter):
    """Sérialise chaque enregistrement en une ligne JSON."""

    def format(self, record: logging.LogRecord) -> str:
        horodatage = datetime.fromtimestamp(record.created, tz=timezone.utc)

        donnees: Dict[str, Any] = {
            # ISO 8601 UTC avec millisecondes, suffixe Z.
            "timestamp": horodatage.strftime("%Y-%m-%dT%H:%M:%S.")
            + f"{horodatage.microsecond // 1000:03d}Z",
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }

        request_id = getattr(record, "request_id", None)
        if request_id:
            donnees["request_id"] = request_id

        # Champs métier passés via `extra=`.
        for cle, valeur in record.__dict__.items():
            if cle not in ATTRIBUTS_STANDARD and not cle.startswith("_"):
                donnees[cle] = self._serialisable(valeur)

        if record.exc_info:
            donnees["exception"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                "message": str(record.exc_info[1]) if record.exc_info[1] else None,
                "traceback": self.formatException(record.exc_info),
            }

        # `default=str` garantit qu'aucun objet non sérialisable ne fait
        # échouer l'émission du log.
        return json.dumps(donnees, ensure_ascii=False, default=str)

    @staticmethod
    def _serialisable(valeur: Any) -> Any:
        """Convertit les valeurs que `json.dumps` ne gère pas nativement."""
        if isinstance(valeur, (str, int, float, bool, type(None))):
            return valeur
        if isinstance(valeur, (list, tuple)):
            return [FormateurJSON._serialisable(v) for v in valeur]
        if isinstance(valeur, dict):
            return {str(k): FormateurJSON._serialisable(v) for k, v in valeur.items()}
        if isinstance(valeur, datetime):
            return valeur.isoformat()
        return str(valeur)


class FormateurTexte(logging.Formatter):
    """Format lisible pour le développement local."""

    def format(self, record: logging.LogRecord) -> str:
        request_id = getattr(record, "request_id", None)
        prefixe = f"[{request_id}] " if request_id else ""
        base = super().format(record)
        return f"{prefixe}{base}"


def setup_logging() -> None:
    """Configure la journalisation de l'application.

    Lit ``LOG_LEVEL`` et ``LOG_FORMAT`` directement dans l'environnement :
    cette fonction est appelée avant le chargement de la configuration, pour
    que les erreurs de configuration elles-mêmes soient journalisées.
    """
    import os

    niveau_nom = os.getenv("LOG_LEVEL", "INFO").upper()
    niveau = getattr(logging, niveau_nom, logging.INFO)
    format_choisi = os.getenv("LOG_FORMAT", "json").lower()

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(FiltreRequestId())

    if format_choisi == "text":
        handler.setFormatter(
            FormateurTexte("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
        )
    else:
        handler.setFormatter(FormateurJSON())

    racine = logging.getLogger()
    racine.handlers.clear()
    racine.addHandler(handler)
    racine.setLevel(niveau)

    # Uvicorn installe ses propres handlers : on les retire pour que ses logs
    # passent aussi par le formateur JSON, sinon la sortie mêlerait deux
    # formats et `jq` échouerait sur les lignes d'uvicorn.
    for nom in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        journal = logging.getLogger(nom)
        journal.handlers.clear()
        journal.propagate = True

    # Bibliothèques bavardes : leurs logs de niveau INFO n'apportent rien et
    # noieraient les nôtres.
    for nom in ("httpx", "httpcore", "urllib3", "qdrant_client"):
        logging.getLogger(nom).setLevel(logging.WARNING)
