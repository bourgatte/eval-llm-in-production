"""Identifiant de corrélation par requête (exercice 6).

Sans identifiant, un log d'erreur isolé est inexploitable : impossible de
savoir quelle requête l'a produite, ni de retrouver les autres événements de
la même requête au milieu de milliers de lignes.

Chaque requête reçoit donc un identifiant unique, propagé de trois façons :

1. Dans un ``ContextVar``, ce qui le rend accessible depuis n'importe quelle
   fonction du traitement sans avoir à le passer en paramètre partout.
2. Dans tous les logs émis pendant la requête, via le filtre de
   ``config.logging_config``.
3. Dans l'en-tête de réponse ``X-Request-ID``, pour que le client puisse le
   citer lors d'un signalement.

Un ``X-Request-ID`` fourni par le client est réutilisé, ce qui permet de
suivre une requête à travers plusieurs services.
"""

import logging
import re
import time
import uuid
from contextvars import ContextVar
from typing import Optional

from fastapi import Request

logger = logging.getLogger(__name__)

# Accessible depuis tout le traitement de la requête, y compris les
# coroutines qu'elle lance.
request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)

# Un identifiant venant du client est repris tel quel, mais on le valide :
# il finit dans les logs, et une valeur arbitraire permettrait d'y injecter
# du contenu (sauts de ligne, faux événements JSON).
MOTIF_ID_VALIDE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def generer_request_id() -> str:
    """Génère un identifiant de requête court et lisible."""
    return f"req_{uuid.uuid4().hex[:12]}"


def obtenir_request_id() -> Optional[str]:
    """Retourne l'identifiant de la requête courante, s'il y en a une."""
    return request_id_var.get()


def _identifiant_client(request: Request) -> Optional[str]:
    """Retourne l'identifiant fourni par le client, s'il est acceptable."""
    fourni = request.headers.get("X-Request-ID")
    if fourni and MOTIF_ID_VALIDE.match(fourni):
        return fourni
    return None


async def request_id_middleware(request: Request, call_next):
    """Attribue un identifiant à la requête et journalise son cycle de vie."""
    request_id = _identifiant_client(request) or generer_request_id()
    jeton = request_id_var.set(request_id)

    # Également exposé sur l'objet request, pour les handlers qui le lisent
    # directement.
    request.state.request_id = request_id

    debut = time.monotonic()
    chemin = request.url.path
    methode = request.method

    logger.info(
        "request_started",
        extra={
            "event": "request_started",
            "method": methode,
            "path": chemin,
            "client_ip": request.client.host if request.client else None,
        },
    )

    try:
        reponse = await call_next(request)

        duree_ms = (time.monotonic() - debut) * 1000

        # L'en-tête permet au client de citer l'identifiant en cas de problème.
        reponse.headers["X-Request-ID"] = request_id

        logger.info(
            "request_completed",
            extra={
                "event": "request_completed",
                "method": methode,
                "path": chemin,
                "status_code": reponse.status_code,
                "duration_ms": round(duree_ms, 2),
            },
        )
        return reponse

    except Exception as e:
        duree_ms = (time.monotonic() - debut) * 1000
        logger.exception(
            "request_failed",
            extra={
                "event": "request_failed",
                "method": methode,
                "path": chemin,
                "duration_ms": round(duree_ms, 2),
                "error_type": type(e).__name__,
            },
        )
        raise

    finally:
        # Restauration en dernier, une fois tous les logs de la requête émis :
        # sans quoi `request_completed` perdrait son request_id. Sans cette
        # réinitialisation, l'identifiant « fuirait » vers la requête suivante
        # traitée par le même worker.
        request_id_var.reset(jeton)
