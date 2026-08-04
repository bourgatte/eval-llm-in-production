"""Validation de l'environnement au démarrage (exercice 1).

Le typage et les contraintes par variable sont déjà assurés par
``config.settings.Settings``. Ce module ajoute la couche que pydantic ne peut
pas couvrir seul : les règles qui portent sur **plusieurs** variables à la fois,
et celles qui dépendent de l'environnement de déploiement.

Exemple typique : ``CORS_ORIGINS=http://localhost:3000`` est parfaitement
valide en développement, mais constitue une erreur de configuration en
production. Aucun validateur de champ isolé ne peut le détecter.

Le module est importé par ``main.py`` avant la création de l'application : si
la configuration est dangereuse, le processus s'arrête avant de servir la
moindre requête.
"""

import logging
import sys
from typing import List, Tuple

from config.settings import ConfigurationError, settings

logger = logging.getLogger(__name__)

# Hôtes considérés comme locaux : tolérés hors production, refusés en production.
HOTES_LOCAUX = ("localhost", "127.0.0.1", "0.0.0.0", "[::1]")


def _origines_locales(origines: List[str]) -> List[str]:
    """Retourne les origines CORS qui pointent vers une machine locale."""
    return [o for o in origines if any(h in o for h in HOTES_LOCAUX)]


def _origines_non_chiffrees(origines: List[str]) -> List[str]:
    """Retourne les origines CORS en http:// (hors machine locale)."""
    return [
        o
        for o in origines
        if o.startswith("http://") and not any(h in o for h in HOTES_LOCAUX)
    ]


def controler_environnement() -> Tuple[List[str], List[str]]:
    """Applique les règles de cohérence inter-variables.

    Returns:
        Un couple ``(erreurs, avertissements)``. Les erreurs empêchent le
        démarrage ; les avertissements sont seulement journalisés.
    """
    erreurs: List[str] = []
    avertissements: List[str] = []

    # --- Règles spécifiques à la production ---------------------------
    if settings.is_production:
        locales = _origines_locales(settings.CORS_ORIGINS)
        if locales:
            erreurs.append(
                f"CORS_ORIGINS contient des origines locales en production : {locales}. "
                "Renseignez les domaines réels de votre application."
            )

        non_chiffrees = _origines_non_chiffrees(settings.CORS_ORIGINS)
        if non_chiffrees:
            erreurs.append(
                f"CORS_ORIGINS contient des origines non chiffrées en production : "
                f"{non_chiffrees}. Utilisez https://."
            )

        if settings.LOG_FORMAT != "json":
            avertissements.append(
                "LOG_FORMAT n'est pas 'json' en production : les logs ne seront "
                "pas exploitables par un agrégateur (jq, Loki, ELK)."
            )

        if settings.LOG_LEVEL == "DEBUG":
            avertissements.append(
                "LOG_LEVEL=DEBUG en production : risque de fuite de données "
                "sensibles dans les logs et volume élevé."
            )

    # --- Cohérence des timeouts ---------------------------------------
    if settings.LLM_CONNECT_TIMEOUT >= settings.LLM_REQUEST_TIMEOUT:
        erreurs.append(
            f"LLM_CONNECT_TIMEOUT ({settings.LLM_CONNECT_TIMEOUT}s) doit être "
            f"strictement inférieur à LLM_REQUEST_TIMEOUT "
            f"({settings.LLM_REQUEST_TIMEOUT}s)."
        )

    # Le temps cumulé des retries doit rester compatible avec le timeout
    # d'arrêt gracieux, sinon un arrêt peut couper une requête en plein retry.
    budget_retry = settings.LLM_REQUEST_TIMEOUT * settings.RETRY_MAX_ATTEMPTS
    if budget_retry > settings.SHUTDOWN_TIMEOUT:
        avertissements.append(
            f"Le budget de retry ({budget_retry:.0f}s = "
            f"{settings.LLM_REQUEST_TIMEOUT:.0f}s x {settings.RETRY_MAX_ATTEMPTS}) "
            f"dépasse SHUTDOWN_TIMEOUT ({settings.SHUTDOWN_TIMEOUT:.0f}s) : "
            "une requête en cours de retry pourra être interrompue à l'arrêt."
        )

    # --- Services externes --------------------------------------------
    services = {
        "LITELLM_URL": settings.LITELLM_URL,
        "MLFLOW_TRACKING_URI": settings.MLFLOW_TRACKING_URI,
        "QDRANT_URL": settings.QDRANT_URL,
        "TEI_URL": settings.TEI_URL,
    }
    for nom, url in services.items():
        if not url.startswith(("http://", "https://")):
            erreurs.append(f"{nom} doit commencer par http:// ou https:// (reçu : {url!r}).")

    return erreurs, avertissements


def validate_environment_on_startup() -> None:
    """Valide la configuration et interrompt le démarrage si elle est dangereuse.

    Cette fonction est appelée par ``main.py`` avant la création de
    l'application FastAPI.

    Raises:
        ConfigurationError: si au moins une règle bloquante est violée.
    """
    erreurs, avertissements = controler_environnement()

    for avertissement in avertissements:
        logger.warning("Avertissement de configuration : %s", avertissement)

    if erreurs:
        message = "\n".join(
            ["Configuration invalide - l'API ne peut pas démarrer :"]
            + [f"  - {e}" for e in erreurs]
            + ["", "Voir .env.example pour la configuration attendue."]
        )
        logger.critical(message)
        raise ConfigurationError(message)

    logger.info(
        "Configuration validée",
        extra={
            "environment": settings.ENVIRONMENT,
            "cors_origins": settings.CORS_ORIGINS,
            "log_format": settings.LOG_FORMAT,
        },
    )


def main() -> int:
    """Point d'entrée en ligne de commande : ``python -m config.env_validator``.

    Permet de vérifier une configuration sans démarrer l'API, par exemple dans
    une CI ou juste avant un déploiement.

    Returns:
        0 si la configuration est valide, 1 sinon.
    """
    try:
        validate_environment_on_startup()
    except ConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("Configuration valide.")
    for cle, valeur in sorted(settings.dump_sans_secrets().items()):
        print(f"  {cle} = {valeur}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
