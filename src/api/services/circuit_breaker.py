"""Circuit breaker pour les appels aux services externes (exercice 3).

Quand LiteLLM tombe, chaque requête entrante tente malgré tout de le joindre,
attend le timeout complet, puis échoue. Les workers se retrouvent tous
bloqués et l'API devient injoignable alors que seul un service en aval est en
panne : c'est la défaillance en cascade.

Le disjoncteur suit les trois états décrits au chapitre 6 du cours :

- **CLOSED** : fonctionnement normal, les appels passent.
- **OPEN** : le service est considéré en panne. Les appels échouent
  immédiatement, sans attendre le timeout réseau.
- **HALF_OPEN** : après le délai de récupération, on laisse passer un appel
  de test. S'il réussit, le circuit se referme ; sinon il se rouvre.

Transitions :

===============  ====================================  ===============
État de départ   Événement                             État d'arrivée
===============  ====================================  ===============
CLOSED           ``seuil_echecs`` échecs consécutifs   OPEN
CLOSED           succès                                CLOSED (remise à zéro)
OPEN             ``delai_recuperation`` écoulé         HALF_OPEN
OPEN             appel entrant                         refusé, reste OPEN
HALF_OPEN        l'appel de test réussit               CLOSED
HALF_OPEN        l'appel de test échoue                OPEN (sans attendre le seuil)
===============  ====================================  ===============
"""

import logging
import threading
import time
from enum import Enum
from typing import Any, Callable, Optional, Tuple, Type

from config.settings import settings

logger = logging.getLogger(__name__)


class EtatCircuit(str, Enum):
    """États possibles du disjoncteur."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOuvertError(Exception):
    """Levée quand un appel est refusé parce que le circuit est ouvert.

    Attributes:
        service: nom du service protégé.
        secondes_restantes: délai avant la prochaine tentative de test.
    """

    def __init__(self, service: str, secondes_restantes: float):
        self.service = service
        self.secondes_restantes = secondes_restantes
        super().__init__(
            f"Circuit ouvert pour {service} : service indisponible. "
            f"Nouvelle tentative dans {secondes_restantes:.0f}s."
        )


class CircuitBreaker:
    """Disjoncteur protégeant les appels à un service externe.

    L'instance est sûre vis-à-vis des threads : le routeur LLM appelle le
    client OpenAI de façon synchrone, donc depuis le pool de threads de
    FastAPI.

    Args:
        nom: nom du service protégé, utilisé dans les logs.
        seuil_echecs: nombre d'échecs consécutifs avant ouverture.
        delai_recuperation: secondes avant de tester à nouveau le service.
        exceptions_surveillees: types d'exceptions comptés comme des échecs.
            Les autres (une erreur de validation, par exemple) traversent le
            disjoncteur sans l'affecter : elles n'indiquent pas une panne.
    """

    def __init__(
        self,
        nom: str,
        seuil_echecs: int = 5,
        delai_recuperation: float = 30.0,
        exceptions_surveillees: Tuple[Type[Exception], ...] = (Exception,),
    ):
        self.nom = nom
        self.seuil_echecs = seuil_echecs
        self.delai_recuperation = delai_recuperation
        self.exceptions_surveillees = exceptions_surveillees

        self._etat = EtatCircuit.CLOSED
        self._echecs_consecutifs = 0
        self._dernier_echec: Optional[float] = None
        self._verrou = threading.Lock()

    # ------------------------------------------------------------------
    # Consultation
    # ------------------------------------------------------------------

    @property
    def etat(self) -> EtatCircuit:
        """État courant, après prise en compte du délai de récupération."""
        with self._verrou:
            self._reevaluer()
            return self._etat

    @property
    def echecs_consecutifs(self) -> int:
        """Nombre d'échecs consécutifs enregistrés."""
        return self._echecs_consecutifs

    def est_disponible(self) -> bool:
        """Indique si un appel peut être tenté maintenant."""
        return self.etat is not EtatCircuit.OPEN

    def etat_detaille(self) -> dict:
        """Retourne l'état du disjoncteur, pour les health checks."""
        etat_courant = self.etat
        return {
            "service": self.nom,
            "state": etat_courant.value,
            "healthy": etat_courant is not EtatCircuit.OPEN,
            "consecutive_failures": self._echecs_consecutifs,
            "failure_threshold": self.seuil_echecs,
        }

    # ------------------------------------------------------------------
    # Transitions d'état
    # ------------------------------------------------------------------

    def _reevaluer(self) -> None:
        """Fait passer OPEN à HALF_OPEN quand le délai est écoulé.

        À appeler avec le verrou tenu.
        """
        if self._etat is not EtatCircuit.OPEN or self._dernier_echec is None:
            return

        if time.monotonic() - self._dernier_echec >= self.delai_recuperation:
            self._etat = EtatCircuit.HALF_OPEN
            logger.info(
                "Circuit %s : OPEN -> HALF_OPEN (test de récupération)",
                self.nom,
                extra={
                    "event": "circuit_breaker_half_open",
                    "service": self.nom,
                    "state": self._etat.value,
                },
            )

    def _invalider_cache_sante(self) -> None:
        """Force ``/health/detailed`` à revérifier après un changement d'état.

        Les résultats de santé sont mis en cache 30s. Quand le disjoncteur
        change d'état, on dispose d'une information fraîche et certaine sur
        le service : continuer à servir un résultat périmé ferait dire à
        ``/health/detailed`` que LiteLLM va bien alors qu'on vient de couper
        le circuit à cause de ses pannes.
        """
        try:
            from services.health_checker import health_checker

            health_checker.invalider_cache()
        except Exception:
            # L'invalidation est un confort : son échec ne doit pas empêcher
            # le disjoncteur de changer d'état.
            pass

    def _secondes_avant_test(self) -> float:
        """Temps restant avant la prochaine tentative autorisée."""
        if self._dernier_echec is None:
            return 0.0
        ecoule = time.monotonic() - self._dernier_echec
        return max(0.0, self.delai_recuperation - ecoule)

    def enregistrer_succes(self) -> None:
        """Enregistre un appel réussi : le circuit se referme."""
        with self._verrou:
            etat_precedent = self._etat
            self._echecs_consecutifs = 0
            self._dernier_echec = None
            self._etat = EtatCircuit.CLOSED

            if etat_precedent is not EtatCircuit.CLOSED:
                logger.info(
                    "Circuit %s : %s -> CLOSED (service rétabli)",
                    self.nom,
                    etat_precedent.value.upper(),
                    extra={
                        "event": "circuit_breaker_closed",
                        "service": self.nom,
                        "state": self._etat.value,
                    },
                )
                self._invalider_cache_sante()

    def enregistrer_echec(self) -> None:
        """Enregistre un appel en échec, et ouvre le circuit si besoin."""
        with self._verrou:
            self._echecs_consecutifs += 1
            self._dernier_echec = time.monotonic()

            # Un échec pendant le test de récupération rouvre immédiatement.
            if self._etat is EtatCircuit.HALF_OPEN:
                self._etat = EtatCircuit.OPEN
                logger.warning(
                    "Circuit %s : HALF_OPEN -> OPEN (le test a échoué)",
                    self.nom,
                    extra={
                        "event": "circuit_breaker_reopened",
                        "service": self.nom,
                        "state": self._etat.value,
                    },
                )
                return

            if (
                self._etat is EtatCircuit.CLOSED
                and self._echecs_consecutifs >= self.seuil_echecs
            ):
                self._etat = EtatCircuit.OPEN
                logger.error(
                    "Circuit %s : CLOSED -> OPEN après %d échecs consécutifs",
                    self.nom,
                    self._echecs_consecutifs,
                    extra={
                        "event": "circuit_breaker_opened",
                        "service": self.nom,
                        "state": self._etat.value,
                        "consecutive_failures": self._echecs_consecutifs,
                    },
                )
                self._invalider_cache_sante()

    def reinitialiser(self) -> None:
        """Remet le disjoncteur à l'état initial (tests, administration)."""
        with self._verrou:
            self._etat = EtatCircuit.CLOSED
            self._echecs_consecutifs = 0
            self._dernier_echec = None

    # ------------------------------------------------------------------
    # Exécution protégée
    # ------------------------------------------------------------------

    def verifier_disponibilite(self) -> None:
        """Lève ``CircuitOuvertError`` si le circuit est ouvert.

        Raises:
            CircuitOuvertError: le service est considéré en panne.
        """
        with self._verrou:
            self._reevaluer()
            if self._etat is EtatCircuit.OPEN:
                raise CircuitOuvertError(self.nom, self._secondes_avant_test())

    def appeler(self, fonction: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Exécute ``fonction`` sous la protection du disjoncteur.

        Args:
            fonction: l'appel à protéger.
            *args, **kwargs: ses arguments.

        Returns:
            La valeur retournée par ``fonction``.

        Raises:
            CircuitOuvertError: si le circuit est ouvert.
            Exception: toute exception levée par ``fonction``.
        """
        self.verifier_disponibilite()

        try:
            resultat = fonction(*args, **kwargs)
        except self.exceptions_surveillees:
            self.enregistrer_echec()
            raise
        except Exception:
            # Exception non surveillée (erreur de validation, par exemple) :
            # elle ne traduit pas une panne du service, on ne compte pas
            # d'échec.
            raise

        self.enregistrer_succes()
        return resultat


def _construire_circuit_litellm() -> CircuitBreaker:
    """Construit le disjoncteur protégeant les appels à LiteLLM.

    Seules les pannes de service comptent comme des échecs. Un 400 pour un
    modèle inexistant est une erreur du client : elle ne doit pas rapprocher
    le circuit de l'ouverture, sinon quelques requêtes mal formées
    suffiraient à couper le service pour tout le monde.
    """
    import openai

    return CircuitBreaker(
        nom="litellm",
        seuil_echecs=settings.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
        delai_recuperation=settings.CIRCUIT_BREAKER_RECOVERY_TIMEOUT,
        exceptions_surveillees=(
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.InternalServerError,
            ConnectionError,
            TimeoutError,
        ),
    )


# Disjoncteur partagé, protégeant les appels LiteLLM du routeur LLM.
circuit_litellm = _construire_circuit_litellm()
