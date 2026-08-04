"""Cycle de vie de l'application (exercice 2 : arrêt gracieux).

Avant correction, la phase d'arrêt se contentait d'un ``print`` : les requêtes
en cours étaient coupées net, les connexions Qdrant restaient ouvertes et les
runs MLflow actifs n'étaient jamais finalisés.

La séquence d'arrêt est désormais ordonnée, et cet ordre importe :

1. **Fermer la porte** — les nouvelles requêtes reçoivent un 503. Sans cela,
   du trafic continuerait d'arriver pendant qu'on libère les ressources.
2. **Attendre les requêtes en cours** — avec un délai maximum
   (``SHUTDOWN_TIMEOUT``, 30s par défaut). Les clients déjà servis obtiennent
   leur réponse.
3. **Finaliser MLflow** — une fois qu'aucune requête ne peut plus créer de
   span, sinon on fermerait un run encore alimenté.
4. **Fermer Qdrant** — en dernier, car les étapes précédentes peuvent encore
   avoir besoin du cache.

Chaque étape est isolée dans son propre ``try`` : l'échec d'un nettoyage ne
doit jamais empêcher les suivants de s'exécuter.
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from middleware.shutdown import suivi_requetes
from services.mlflow_service import mlflow_service

from config.settings import settings

logger = logging.getLogger(__name__)


def _configurer_mlflow_bloquant() -> None:
    """Configure l'expérience MLflow (appels synchrones).

    Exécutée dans un thread par le lifespan, pour ne pas bloquer la boucle
    d'événements pendant les tentatives de reconnexion du client MLflow.
    """
    import asyncio as _asyncio

    _asyncio.run(mlflow_service.setup_experiment())


async def _finaliser_mlflow() -> None:
    """Termine les runs MLflow encore actifs.

    Un run laissé ouvert reste marqué « RUNNING » dans l'interface MLflow et
    ses métriques ne sont jamais consolidées.
    """
    try:
        await mlflow_service.finalize_active_runs()
        logger.info("Runs MLflow finalisés", extra={"event": "shutdown_mlflow_done"})
    except Exception as e:
        logger.warning(
            "Échec de la finalisation des runs MLflow : %s",
            e,
            extra={"event": "shutdown_mlflow_failed"},
        )


def _fermer_connexions_qdrant() -> None:
    """Ferme les connexions Qdrant détenues par le cache.

    L'import est local pour éviter une dépendance circulaire au chargement du
    module, et parce que le routeur LLM peut ne pas être importé selon la
    configuration.
    """
    try:
        from routers.llm import cache

        logger.info(
            "Fermeture des connexions Qdrant...",
            extra={"event": "shutdown_qdrant_closing"},
        )
        cache.close()
    except Exception as e:
        logger.warning(
            "Échec de la fermeture des connexions Qdrant : %s",
            e,
            extra={"event": "shutdown_qdrant_failed"},
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gère le démarrage et l'arrêt de l'application."""
    # ===================== DÉMARRAGE =====================
    logger.info(
        "Démarrage de LLMOps Secure API...",
        extra={
            "event": "startup_begin",
            "environment": settings.ENVIRONMENT,
            "version": settings.API_VERSION,
        },
    )

    # Un redémarrage à chaud doit repartir d'un compteur propre.
    suivi_requetes.reinitialiser()

    try:
        # `setup_experiment` appelle des fonctions MLflow synchrones qui
        # réessaient plusieurs fois avec un backoff interne : elles bloquent
        # la boucle d'événements pendant une trentaine de secondes quand le
        # serveur est absent, et `asyncio.wait_for` seul ne peut pas les
        # interrompre. On les exécute donc dans un thread, ce qui rend le
        # timeout effectif et laisse l'API répondre pendant ce temps.
        await asyncio.wait_for(
            asyncio.to_thread(_configurer_mlflow_bloquant), timeout=10.0
        )
        logger.info(
            "Expérience MLflow configurée", extra={"event": "startup_mlflow_ready"}
        )
    except asyncio.TimeoutError:
        logger.warning(
            "MLflow n'a pas répondu en 10s, démarrage sans traçage",
            extra={"event": "startup_mlflow_timeout"},
        )
    except Exception as e:
        # MLflow indisponible ne doit pas empêcher l'API de servir : le
        # traçage est une fonction d'observabilité, pas une dépendance vitale.
        logger.warning(
            "Échec de la configuration de l'expérience MLflow : %s",
            e,
            extra={"event": "startup_mlflow_failed"},
        )

    logger.info(
        "LLMOps Secure API démarrée",
        extra={"event": "startup_completed", "shutdown_timeout": settings.SHUTDOWN_TIMEOUT},
    )

    yield

    # ===================== ARRÊT =====================
    debut_arret = time.monotonic()
    logger.info(
        "Signal d'arrêt reçu",
        extra={
            "event": "shutdown_signal_received",
            "in_flight": suivi_requetes.requetes_actives,
        },
    )

    # 1. Refuser les nouvelles requêtes.
    suivi_requetes.demander_arret()

    # 2. Laisser les requêtes en cours se terminer.
    termine_a_temps = await suivi_requetes.attendre_fin_des_requetes(
        timeout=settings.SHUTDOWN_TIMEOUT
    )

    # 3. Finaliser le traçage.
    await _finaliser_mlflow()

    # 4. Libérer les connexions externes.
    _fermer_connexions_qdrant()

    duree = time.monotonic() - debut_arret
    logger.info(
        "Arrêt gracieux terminé en %.2fs",
        duree,
        extra={
            "event": "shutdown_completed",
            "duration_s": round(duree, 2),
            "clean": termine_a_temps,
        },
    )
