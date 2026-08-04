"""Suivi des requêtes en cours et refus du trafic pendant l'arrêt (exercice 2).

Sans ce suivi, ``docker compose stop api`` interrompt brutalement les requêtes
en cours : le client reçoit une connexion coupée, la trace MLflow reste
incomplète et les écritures en cours sur Qdrant sont perdues.

Le principe est celui d'un compteur de requêtes actives :

1. En fonctionnement normal, chaque requête incrémente le compteur à son
   arrivée et le décrémente à sa sortie.
2. Au signal d'arrêt, ``demander_arret()`` ferme la porte : les nouvelles
   requêtes reçoivent un 503, mais celles déjà en cours vont à leur terme.
3. Le ``lifespan`` attend que le compteur retombe à zéro (avec un délai
   maximum) avant de libérer les ressources.

Les endpoints de santé continuent de répondre pendant l'arrêt : c'est ce qui
permet à un orchestrateur de constater que l'instance se retire du service.
"""

import asyncio
import logging
import time
from typing import Optional

from fastapi import Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

# Chemins qui continuent de répondre pendant l'arrêt, pour que les health
# checks de l'orchestrateur obtiennent une réponse plutôt qu'un timeout.
CHEMINS_TOUJOURS_SERVIS = {
    "/health",
    "/health/detailed",
    "/system/health",
    "/metrics",
    "/monitoring/metrics",
}


class SuiviRequetes:
    """Compteur de requêtes en cours, avec fermeture contrôlée.

    Instance unique partagée par le middleware et le cycle de vie de
    l'application.
    """

    def __init__(self) -> None:
        self._requetes_actives = 0
        self._arret_demande = False
        # L'Event et le Lock ne sont pas créés ici mais à la première
        # utilisation. Les créer maintenant les lierait à la boucle
        # d'événements active au moment de l'import du module, alors que
        # l'application (et les tests) peuvent tourner sur une autre boucle :
        # l'attente de fin des requêtes ne serait alors jamais réveillée.
        self._plus_aucune_requete: Optional[asyncio.Event] = None
        self._verrou: Optional[asyncio.Lock] = None
        self._boucle: Optional[asyncio.AbstractEventLoop] = None

    def _outils_synchronisation(self) -> "tuple[asyncio.Event, asyncio.Lock]":
        """Retourne l'Event et le Lock liés à la boucle d'événements courante.

        - Le ``Lock`` protège le compteur : sans lui, deux requêtes arrivant
          en même temps pourraient lire la même valeur et n'en enregistrer
          qu'une seule.
        - L'``Event`` réveille la procédure d'arrêt dès que le compteur
          atteint zéro, ce qui évite d'interroger le compteur en boucle.

        Les deux sont recréés si la boucle a changé depuis le dernier appel.
        """
        try:
            boucle_courante = asyncio.get_running_loop()
        except RuntimeError:
            boucle_courante = None

        if self._plus_aucune_requete is None or self._boucle is not boucle_courante:
            self._plus_aucune_requete = asyncio.Event()
            self._verrou = asyncio.Lock()
            self._boucle = boucle_courante
            if self._requetes_actives == 0:
                self._plus_aucune_requete.set()

        return self._plus_aucune_requete, self._verrou

    @property
    def requetes_actives(self) -> int:
        """Nombre de requêtes en cours de traitement."""
        return self._requetes_actives

    @property
    def arret_demande(self) -> bool:
        """Vrai si l'arrêt a été demandé et que l'API refuse le trafic."""
        return self._arret_demande

    async def entrer(self) -> None:
        """Enregistre l'entrée d'une requête."""
        evenement, verrou = self._outils_synchronisation()
        async with verrou:
            self._requetes_actives += 1
            evenement.clear()

    async def sortir(self) -> None:
        """Enregistre la sortie d'une requête."""
        evenement, verrou = self._outils_synchronisation()
        async with verrou:
            self._requetes_actives = max(0, self._requetes_actives - 1)
            if self._requetes_actives == 0:
                evenement.set()

    def demander_arret(self) -> None:
        """Ferme la porte aux nouvelles requêtes."""
        self._arret_demande = True

    def reinitialiser(self) -> None:
        """Rouvre la porte (utile aux tests et à un redémarrage à chaud)."""
        self._arret_demande = False
        self._requetes_actives = 0
        # Le verrou et l'Event seront recréés à la prochaine utilisation, sur
        # la boucle d'événements alors active.
        self._plus_aucune_requete = None
        self._verrou = None
        self._boucle = None

    async def attendre_fin_des_requetes(self, timeout: float) -> bool:
        """Attend que toutes les requêtes en cours se terminent.

        Args:
            timeout: attente maximale en secondes.

        Returns:
            ``True`` si tout s'est terminé dans le délai, ``False`` si le
            délai a expiré alors que des requêtes étaient encore actives.
        """
        if self._requetes_actives == 0:
            return True

        logger.info(
            "Attente de %d requête(s) en cours...",
            self._requetes_actives,
            extra={"event": "shutdown_waiting", "in_flight": self._requetes_actives},
        )

        evenement, _ = self._outils_synchronisation()
        debut = time.monotonic()
        try:
            await asyncio.wait_for(evenement.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "Délai d'attente dépassé : %d requête(s) toujours actives après %.1fs",
                self._requetes_actives,
                timeout,
                extra={
                    "event": "shutdown_timeout",
                    "in_flight": self._requetes_actives,
                    "timeout_s": timeout,
                },
            )
            return False

        logger.info(
            "Requêtes terminées en %.2fs",
            time.monotonic() - debut,
            extra={"event": "shutdown_requests_completed"},
        )
        return True


# Instance partagée par le middleware et le lifespan.
suivi_requetes = SuiviRequetes()


async def shutdown_middleware(request: Request, call_next):
    """Compte les requêtes en cours et refuse le trafic pendant l'arrêt.

    Placé en première position dans la chaîne de middlewares, il voit donc
    entrer et sortir toutes les requêtes.
    """
    chemin = request.url.path

    # Les health checks continuent de répondre : l'orchestrateur doit
    # pouvoir constater que l'instance se retire.
    if suivi_requetes.arret_demande and chemin not in CHEMINS_TOUJOURS_SERVIS:
        logger.info(
            "Requête refusée : arrêt en cours",
            extra={"event": "shutdown_request_rejected", "path": chemin},
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": "Le service s'arrête, réessayez dans un instant.",
                "status": "shutting_down",
            },
            # Invite le client à retenter plus tard plutôt qu'immédiatement.
            headers={"Retry-After": "5", "Connection": "close"},
        )

    await suivi_requetes.entrer()
    try:
        return await call_next(request)
    finally:
        # `finally` garantit la décrémentation même si le handler lève,
        # sans quoi le compteur ne retomberait jamais à zéro et l'arrêt
        # attendrait systématiquement le délai maximum.
        await suivi_requetes.sortir()
