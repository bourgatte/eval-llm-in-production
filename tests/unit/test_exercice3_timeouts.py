"""Tests de l'exercice 3 : timeouts, limites de taille et circuit breaker."""

import time

import pytest


# ---------------------------------------------------------------------------
# Timeouts du client LLM
# ---------------------------------------------------------------------------


class TestTimeouts:
    """Le client OpenAI ne doit jamais pouvoir attendre indéfiniment."""

    def test_timeouts_configures(self):
        from config.settings import settings

        assert settings.LLM_REQUEST_TIMEOUT > 0
        assert settings.LLM_CONNECT_TIMEOUT > 0

    def test_connexion_plus_courte_que_requete(self):
        """Détecter un service injoignable doit être plus rapide qu'attendre
        sa réponse."""
        from config.settings import settings

        assert settings.LLM_CONNECT_TIMEOUT < settings.LLM_REQUEST_TIMEOUT

    def test_timeout_conforme_a_l_enonce(self):
        """L'énoncé demande 30s de requête et 5s de connexion."""
        from config.settings import settings

        assert settings.LLM_REQUEST_TIMEOUT <= 30.0
        assert settings.LLM_CONNECT_TIMEOUT <= 5.0


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------


class TestCircuitBreaker:
    """Cycle CLOSED -> OPEN -> HALF_OPEN -> CLOSED."""

    def _disjoncteur(self, seuil=3, recuperation=0.2):
        from services.circuit_breaker import CircuitBreaker

        return CircuitBreaker(
            nom="test", seuil_echecs=seuil, delai_recuperation=recuperation
        )

    def test_etat_initial_ferme(self):
        from services.circuit_breaker import EtatCircuit

        cb = self._disjoncteur()
        assert cb.etat is EtatCircuit.CLOSED
        assert cb.est_disponible() is True

    def test_ouverture_au_seuil(self):
        from services.circuit_breaker import EtatCircuit

        cb = self._disjoncteur(seuil=3)

        for _ in range(2):
            cb.enregistrer_echec()
        assert cb.etat is EtatCircuit.CLOSED, "ne doit pas s'ouvrir avant le seuil"

        cb.enregistrer_echec()
        assert cb.etat is EtatCircuit.OPEN
        assert cb.est_disponible() is False

    def test_succes_remet_le_compteur_a_zero(self):
        """Des échecs isolés ne doivent pas s'accumuler indéfiniment."""
        from services.circuit_breaker import EtatCircuit

        cb = self._disjoncteur(seuil=3)
        cb.enregistrer_echec()
        cb.enregistrer_echec()
        cb.enregistrer_succes()
        cb.enregistrer_echec()
        cb.enregistrer_echec()

        assert cb.etat is EtatCircuit.CLOSED

    def test_passage_en_half_open(self):
        from services.circuit_breaker import EtatCircuit

        cb = self._disjoncteur(seuil=1, recuperation=0.2)
        cb.enregistrer_echec()
        assert cb.etat is EtatCircuit.OPEN

        time.sleep(0.25)
        assert cb.etat is EtatCircuit.HALF_OPEN

    def test_half_open_vers_ferme_si_succes(self):
        from services.circuit_breaker import EtatCircuit

        cb = self._disjoncteur(seuil=1, recuperation=0.2)
        cb.enregistrer_echec()
        time.sleep(0.25)
        assert cb.etat is EtatCircuit.HALF_OPEN

        cb.enregistrer_succes()
        assert cb.etat is EtatCircuit.CLOSED

    def test_half_open_vers_ouvert_si_echec(self):
        """Un échec pendant le test rouvre immédiatement, sans attendre le
        seuil."""
        from services.circuit_breaker import EtatCircuit

        cb = self._disjoncteur(seuil=5, recuperation=0.2)
        for _ in range(5):
            cb.enregistrer_echec()
        time.sleep(0.25)
        assert cb.etat is EtatCircuit.HALF_OPEN

        cb.enregistrer_echec()
        assert cb.etat is EtatCircuit.OPEN

    def test_appel_refuse_quand_ouvert(self):
        from services.circuit_breaker import CircuitOuvertError

        cb = self._disjoncteur(seuil=1, recuperation=10.0)
        cb.enregistrer_echec()

        def ne_doit_pas_etre_appele():
            pytest.fail("l'appel devait être court-circuité")

        with pytest.raises(CircuitOuvertError) as exc:
            cb.appeler(ne_doit_pas_etre_appele)

        assert exc.value.service == "test"

    def test_appel_reussi_referme(self):
        from services.circuit_breaker import EtatCircuit

        cb = self._disjoncteur(seuil=2)
        cb.enregistrer_echec()

        assert cb.appeler(lambda: "ok") == "ok"
        assert cb.etat is EtatCircuit.CLOSED

    def test_exception_non_surveillee_ne_compte_pas(self):
        """Une erreur de validation ne traduit pas une panne du service."""
        from services.circuit_breaker import CircuitBreaker, EtatCircuit

        cb = CircuitBreaker(
            nom="test",
            seuil_echecs=2,
            exceptions_surveillees=(ConnectionError,),
        )

        for _ in range(5):
            with pytest.raises(ValueError):
                cb.appeler(lambda: (_ for _ in ()).throw(ValueError("invalide")))

        assert cb.etat is EtatCircuit.CLOSED
        assert cb.echecs_consecutifs == 0

    def test_etat_detaille_expose_le_format_attendu(self):
        """Format consommé par /health/detailed."""
        cb = self._disjoncteur()
        etat = cb.etat_detaille()

        assert etat["service"] == "test"
        assert etat["state"] == "closed"
        assert etat["healthy"] is True
        assert isinstance(etat["consecutive_failures"], int)

    def test_disjoncteur_litellm_configure(self):
        from config.settings import settings
        from services.circuit_breaker import circuit_litellm

        assert circuit_litellm.nom == "litellm"
        assert (
            circuit_litellm.seuil_echecs
            == settings.CIRCUIT_BREAKER_FAILURE_THRESHOLD
        )


# ---------------------------------------------------------------------------
# Limite de taille du corps
# ---------------------------------------------------------------------------


class TestLimiteTaille:
    """Un corps trop volumineux doit être rejeté avec un 413."""

    def _requete(self, taille_declaree=None, corps=b"", chemin="/llm/generate"):
        """Construit une requête factice."""

        class FausseURL:
            def __init__(self, path):
                self.path = path

        class FausseRequete:
            def __init__(self, path, headers, body):
                self.url = FausseURL(path)
                self.headers = headers
                self._body = body

            async def body(self):
                return self._body

        entetes = {}
        if taille_declaree is not None:
            entetes["content-length"] = str(taille_declaree)

        return FausseRequete(chemin, entetes, corps)

    @pytest.mark.asyncio
    async def test_413_sur_content_length_excessif(self):
        from config.settings import settings
        from middleware.request_limits import request_limits_middleware

        async def handler(request):
            pytest.fail("le handler ne doit pas être atteint")

        limite = settings.MAX_REQUEST_BODY_SIZE
        reponse = await request_limits_middleware(
            self._requete(taille_declaree=limite + 1), handler
        )

        assert reponse.status_code == 413

    @pytest.mark.asyncio
    async def test_413_sur_corps_reel_excessif(self):
        """Un client peut mentir sur Content-Length, ou l'omettre."""
        from config.settings import settings
        from middleware.request_limits import request_limits_middleware

        async def handler(request):
            pytest.fail("le handler ne doit pas être atteint")

        limite = settings.MAX_REQUEST_BODY_SIZE
        reponse = await request_limits_middleware(
            self._requete(taille_declaree=10, corps=b"x" * (limite + 1)), handler
        )

        assert reponse.status_code == 413

    @pytest.mark.asyncio
    async def test_corps_acceptable_passe(self):
        from middleware.request_limits import request_limits_middleware

        async def handler(request):
            return "ok"

        resultat = await request_limits_middleware(
            self._requete(taille_declaree=100, corps=b"x" * 100), handler
        )

        assert resultat == "ok"

    @pytest.mark.asyncio
    async def test_health_exempte(self):
        """Les health checks ne portent pas de corps et ne doivent pas être ralentis."""
        from config.settings import settings
        from middleware.request_limits import request_limits_middleware

        async def handler(request):
            return "alive"

        resultat = await request_limits_middleware(
            self._requete(
                taille_declaree=settings.MAX_REQUEST_BODY_SIZE + 1,
                chemin="/health",
            ),
            handler,
        )

        assert resultat == "alive"
