"""Vérification de l'état des dépendances (exercice 5).

Le health check d'origine renvoyait toujours ``{"status": "healthy"}`` sans
rien vérifier. Un load balancer continuait donc d'envoyer du trafic à une
instance dont Qdrant ou LiteLLM était tombé, et 100 % des requêtes
échouaient.

On distingue désormais deux health checks, comme le veut la pratique
Kubernetes :

- **Liveness** (``/health``) : le processus répond-il ? Toujours 200 tant que
  l'application tourne. Une dépendance en panne ne doit surtout pas faire
  échouer ce health check, sinon Docker redémarrerait un conteneur
  parfaitement sain.
- **Readiness** (``/health/detailed``) : l'instance peut-elle traiter des
  requêtes ? Vérifie les dépendances et renvoie 503 si l'une manque.

Les résultats sont mis en cache 30 secondes (``HEALTH_CHECK_CACHE_TTL``) :
sans cela, chaque appel déclencherait trois requêtes réseau, et une
vérification toutes les 30s multipliée par plusieurs instances ferait du
health check une source de charge à lui seul.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Dict, Optional

import httpx

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class ResultatVerification:
    """Résultat de la vérification d'une dépendance.

    Attributes:
        healthy: la dépendance répond-elle correctement.
        latency_ms: temps de réponse en millisecondes.
        message: précision en cas d'échec.
    """

    healthy: bool
    latency_ms: Optional[float] = None
    message: Optional[str] = None


class HealthChecker:
    """Vérifie les dépendances externes, avec cache des résultats."""

    def __init__(self) -> None:
        self._cache: Dict[str, ResultatVerification] = {}
        self._cache_expire_a: float = 0.0
        self._verrou = asyncio.Lock()

    # ------------------------------------------------------------------
    # Vérifications individuelles
    # ------------------------------------------------------------------

    async def _verifier_http(
        self, nom: str, url: str, codes_acceptes: tuple = (200,)
    ) -> ResultatVerification:
        """Interroge un endpoint HTTP et mesure sa latence.

        Args:
            nom: nom du service, pour les logs.
            url: URL complète à interroger.
            codes_acceptes: codes HTTP considérés comme sains.
        """
        debut = time.monotonic()
        try:
            async with httpx.AsyncClient(
                timeout=settings.HEALTH_CHECK_TIMEOUT
            ) as client:
                reponse = await client.get(url)

            latence = (time.monotonic() - debut) * 1000

            if reponse.status_code in codes_acceptes:
                return ResultatVerification(healthy=True, latency_ms=latence)

            return ResultatVerification(
                healthy=False,
                latency_ms=latence,
                message=f"HTTP {reponse.status_code}",
            )

        except httpx.TimeoutException:
            latence = (time.monotonic() - debut) * 1000
            return ResultatVerification(
                healthy=False,
                latency_ms=latence,
                message=f"timeout après {settings.HEALTH_CHECK_TIMEOUT}s",
            )
        except Exception as e:
            latence = (time.monotonic() - debut) * 1000
            return ResultatVerification(
                healthy=False,
                latency_ms=latence,
                message=f"{type(e).__name__}: {str(e)[:100]}",
            )

    async def verifier_qdrant(self) -> ResultatVerification:
        """Vérifie Qdrant via la liste de ses collections.

        On interroge ``/collections`` plutôt que ``/health`` : cet endpoint
        prouve que la base répond réellement aux requêtes, pas seulement que
        le processus est en vie.
        """
        return await self._verifier_http("qdrant", f"{settings.QDRANT_URL}/collections")

    async def verifier_litellm(self) -> ResultatVerification:
        """Vérifie LiteLLM.

        Le circuit breaker fait autorité : s'il est ouvert, le service est
        déclaré indisponible sans même tenter l'appel réseau. C'est ce qui
        permet à ``/health/detailed`` de refléter l'état du disjoncteur.
        """
        from services.circuit_breaker import EtatCircuit, circuit_litellm

        if circuit_litellm.etat is EtatCircuit.OPEN:
            return ResultatVerification(
                healthy=False,
                message="circuit ouvert : trop d'échecs consécutifs",
            )

        return await self._verifier_http("litellm", f"{settings.LITELLM_URL}/health")

    async def verifier_mlflow(self) -> ResultatVerification:
        """Vérifie que le serveur de tracking MLflow répond."""
        return await self._verifier_http(
            "mlflow", f"{settings.MLFLOW_TRACKING_URI}/health"
        )

    # ------------------------------------------------------------------
    # Vérification globale
    # ------------------------------------------------------------------

    async def check_all(self, use_cache: bool = True) -> Dict[str, ResultatVerification]:
        """Vérifie toutes les dépendances, en parallèle.

        Args:
            use_cache: réutiliser un résultat récent s'il est encore valide.

        Returns:
            Un dictionnaire ``{nom_du_service: ResultatVerification}``.
        """
        maintenant = time.monotonic()

        if use_cache and self._cache and maintenant < self._cache_expire_a:
            return self._cache

        async with self._verrou:
            # Une autre coroutine a pu rafraîchir le cache pendant l'attente
            # du verrou : on le revérifie pour ne pas interroger deux fois.
            maintenant = time.monotonic()
            if use_cache and self._cache and maintenant < self._cache_expire_a:
                return self._cache

            # Les trois vérifications en parallèle : la durée totale est celle
            # de la plus lente, pas leur somme.
            qdrant, litellm, mlflow = await asyncio.gather(
                self.verifier_qdrant(),
                self.verifier_litellm(),
                self.verifier_mlflow(),
                return_exceptions=True,
            )

            def normaliser(resultat, nom: str) -> ResultatVerification:
                """Convertit une exception inattendue en résultat négatif."""
                if isinstance(resultat, ResultatVerification):
                    return resultat
                logger.warning(
                    "Vérification %s en erreur : %s",
                    nom,
                    resultat,
                    extra={"event": "health_check_error", "service": nom},
                )
                return ResultatVerification(
                    healthy=False, message=f"erreur de vérification : {resultat}"
                )

            resultats = {
                "qdrant": normaliser(qdrant, "qdrant"),
                "litellm": normaliser(litellm, "litellm"),
                "mlflow": normaliser(mlflow, "mlflow"),
            }

            self._cache = resultats
            self._cache_expire_a = time.monotonic() + settings.HEALTH_CHECK_CACHE_TTL

            en_panne = [nom for nom, r in resultats.items() if not r.healthy]
            if en_panne:
                logger.warning(
                    "Dépendances indisponibles : %s",
                    ", ".join(en_panne),
                    extra={"event": "health_check_degraded", "unhealthy": en_panne},
                )

            return resultats

    def invalider_cache(self) -> None:
        """Force la prochaine vérification à réinterroger les dépendances."""
        self._cache = {}
        self._cache_expire_a = 0.0


# Instance partagée par les routeurs.
health_checker = HealthChecker()
