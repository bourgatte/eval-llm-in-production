"""Limites de taille des requêtes (exercice 3).

Sans plafond, un client peut envoyer un corps de plusieurs centaines de Mo :
FastAPI le charge intégralement en mémoire avant même que la validation
Pydantic n'intervienne. Quelques requêtes de ce type suffisent à saturer la
mémoire du conteneur.

Le contrôle se fait en deux temps, et les deux sont nécessaires :

1. **En-tête ``Content-Length``** — rejet immédiat, avant toute lecture du
   corps. C'est le cas courant et le moins coûteux.
2. **Lecture effective** — un client peut mentir sur l'en-tête ou utiliser
   ``Transfer-Encoding: chunked``, qui n'en comporte pas. On vérifie donc
   aussi la taille réellement reçue.

Réponse en cas de dépassement : 413 Payload Too Large.
"""

import logging

from fastapi import Request, status
from fastapi.responses import JSONResponse

from config.settings import settings

logger = logging.getLogger(__name__)

# Chemins non soumis à la limite : ils ne portent pas de corps de requête.
CHEMINS_EXEMPTES = {
    "/health",
    "/health/detailed",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/metrics",
    "/monitoring/metrics",
}


def _reponse_trop_volumineux(taille: int, limite: int) -> JSONResponse:
    """Construit la réponse 413, en indiquant la limite au client."""
    return JSONResponse(
        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        content={
            "detail": (
                f"Corps de requête trop volumineux : {taille} octets "
                f"(maximum {limite})."
            ),
            "max_body_size_bytes": limite,
        },
    )


async def request_limits_middleware(request: Request, call_next):
    """Refuse les requêtes dont le corps dépasse ``MAX_REQUEST_BODY_SIZE``."""
    if request.url.path in CHEMINS_EXEMPTES:
        return await call_next(request)

    limite = settings.MAX_REQUEST_BODY_SIZE

    # 1. Contrôle sur l'en-tête déclaré, avant toute lecture.
    entete_taille = request.headers.get("content-length")
    if entete_taille:
        try:
            taille_declaree = int(entete_taille)
        except ValueError:
            taille_declaree = 0

        if taille_declaree > limite:
            logger.warning(
                "Requête rejetée : corps trop volumineux (%d octets déclarés)",
                taille_declaree,
                extra={
                    "event": "request_body_too_large",
                    "declared_size": taille_declaree,
                    "max_size": limite,
                    "path": request.url.path,
                },
            )
            return _reponse_trop_volumineux(taille_declaree, limite)

    # 2. Contrôle sur la taille réellement reçue : l'en-tête peut être absent
    #    (Transfer-Encoding: chunked) ou mensonger.
    corps = await request.body()
    if len(corps) > limite:
        logger.warning(
            "Requête rejetée : corps trop volumineux (%d octets reçus)",
            len(corps),
            extra={
                "event": "request_body_too_large",
                "actual_size": len(corps),
                "max_size": limite,
                "path": request.url.path,
            },
        )
        return _reponse_trop_volumineux(len(corps), limite)

    # `await request.body()` consomme le flux ; sans cette réinjection, le
    # handler recevrait un corps vide.
    async def recevoir():
        return {"type": "http.request", "body": corps, "more_body": False}

    request._receive = recevoir

    return await call_next(request)
