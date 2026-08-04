"""Tests de l'exercice 5 : health checks et distinction liveness/readiness."""

from unittest.mock import AsyncMock, patch

import pytest


@pytest.fixture
def checker():
    """Health checker avec cache vidé avant et après chaque test."""
    from services.health_checker import health_checker

    health_checker.invalider_cache()
    yield health_checker
    health_checker.invalider_cache()


class TestResultatVerification:
    """Structure de résultat consommée par /health/detailed."""

    def test_resultat_sain(self):
        from services.health_checker import ResultatVerification

        r = ResultatVerification(healthy=True, latency_ms=12.5)
        assert r.healthy is True
        assert r.latency_ms == 12.5
        assert r.message is None

    def test_resultat_en_panne(self):
        from services.health_checker import ResultatVerification

        r = ResultatVerification(healthy=False, message="timeout après 5s")
        assert r.healthy is False
        assert "timeout" in r.message


class TestVerificationsIndividuelles:
    """Chaque dépendance est vérifiée individuellement."""

    @pytest.mark.asyncio
    async def test_verification_reussie(self, checker):
        import httpx

        reponse = httpx.Response(
            200, request=httpx.Request("GET", "http://qdrant:6333/collections")
        )

        with patch("httpx.AsyncClient.get", new=AsyncMock(return_value=reponse)):
            resultat = await checker.verifier_qdrant()

        assert resultat.healthy is True
        assert resultat.latency_ms is not None

    @pytest.mark.asyncio
    async def test_verification_code_http_erreur(self, checker):
        import httpx

        reponse = httpx.Response(
            503, request=httpx.Request("GET", "http://qdrant:6333/collections")
        )

        with patch("httpx.AsyncClient.get", new=AsyncMock(return_value=reponse)):
            resultat = await checker.verifier_qdrant()

        assert resultat.healthy is False
        assert "503" in resultat.message

    @pytest.mark.asyncio
    async def test_verification_service_injoignable(self, checker):
        with patch(
            "httpx.AsyncClient.get",
            new=AsyncMock(side_effect=ConnectionError("connexion refusée")),
        ):
            resultat = await checker.verifier_qdrant()

        assert resultat.healthy is False
        assert resultat.message is not None

    @pytest.mark.asyncio
    async def test_verification_timeout(self, checker):
        import httpx

        with patch(
            "httpx.AsyncClient.get",
            new=AsyncMock(side_effect=httpx.TimeoutException("délai dépassé")),
        ):
            resultat = await checker.verifier_qdrant()

        assert resultat.healthy is False
        assert "timeout" in resultat.message.lower()

    @pytest.mark.asyncio
    async def test_litellm_suit_le_circuit_breaker(self, checker):
        """Circuit ouvert : inutile de tenter l'appel réseau."""
        from services.circuit_breaker import circuit_litellm

        circuit_litellm.reinitialiser()
        for _ in range(circuit_litellm.seuil_echecs):
            circuit_litellm.enregistrer_echec()

        try:
            resultat = await checker.verifier_litellm()
            assert resultat.healthy is False
            assert "circuit" in resultat.message.lower()
        finally:
            circuit_litellm.reinitialiser()


class TestVerificationGlobale:
    """check_all agrège les vérifications et met les résultats en cache."""

    @pytest.mark.asyncio
    async def test_toutes_les_dependances_verifiees(self, checker):
        from services.health_checker import ResultatVerification

        sain = ResultatVerification(healthy=True, latency_ms=5.0)

        with patch.object(
            checker, "verifier_qdrant", new=AsyncMock(return_value=sain)
        ), patch.object(
            checker, "verifier_litellm", new=AsyncMock(return_value=sain)
        ), patch.object(
            checker, "verifier_mlflow", new=AsyncMock(return_value=sain)
        ):
            resultats = await checker.check_all(use_cache=False)

        assert set(resultats) == {"qdrant", "litellm", "mlflow"}
        assert all(r.healthy for r in resultats.values())

    @pytest.mark.asyncio
    async def test_cache_evite_de_reverifier(self, checker):
        """Sans cache, chaque appel déclencherait trois requêtes réseau."""
        from services.health_checker import ResultatVerification

        sain = ResultatVerification(healthy=True)
        verif = AsyncMock(return_value=sain)

        with patch.object(checker, "verifier_qdrant", new=verif), patch.object(
            checker, "verifier_litellm", new=AsyncMock(return_value=sain)
        ), patch.object(checker, "verifier_mlflow", new=AsyncMock(return_value=sain)):
            await checker.check_all(use_cache=True)
            await checker.check_all(use_cache=True)
            await checker.check_all(use_cache=True)

        assert verif.await_count == 1, "les appels suivants doivent provenir du cache"

    @pytest.mark.asyncio
    async def test_invalidation_force_une_nouvelle_verification(self, checker):
        from services.health_checker import ResultatVerification

        sain = ResultatVerification(healthy=True)
        verif = AsyncMock(return_value=sain)

        with patch.object(checker, "verifier_qdrant", new=verif), patch.object(
            checker, "verifier_litellm", new=AsyncMock(return_value=sain)
        ), patch.object(checker, "verifier_mlflow", new=AsyncMock(return_value=sain)):
            await checker.check_all(use_cache=True)
            checker.invalider_cache()
            await checker.check_all(use_cache=True)

        assert verif.await_count == 2

    @pytest.mark.asyncio
    async def test_une_panne_suffit_a_degrader(self, checker):
        from services.health_checker import ResultatVerification

        sain = ResultatVerification(healthy=True)
        panne = ResultatVerification(healthy=False, message="injoignable")

        with patch.object(
            checker, "verifier_qdrant", new=AsyncMock(return_value=panne)
        ), patch.object(
            checker, "verifier_litellm", new=AsyncMock(return_value=sain)
        ), patch.object(
            checker, "verifier_mlflow", new=AsyncMock(return_value=sain)
        ):
            resultats = await checker.check_all(use_cache=False)

        assert resultats["qdrant"].healthy is False
        assert not all(r.healthy for r in resultats.values())

    @pytest.mark.asyncio
    async def test_exception_de_verification_ne_casse_pas_la_verification(self, checker):
        """Une vérification en erreur doit donner un résultat négatif, pas une panne
        de l'endpoint de santé lui-même."""
        from services.health_checker import ResultatVerification

        sain = ResultatVerification(healthy=True)

        with patch.object(
            checker,
            "verifier_qdrant",
            new=AsyncMock(side_effect=RuntimeError("vérification cassée")),
        ), patch.object(
            checker, "verifier_litellm", new=AsyncMock(return_value=sain)
        ), patch.object(
            checker, "verifier_mlflow", new=AsyncMock(return_value=sain)
        ):
            resultats = await checker.check_all(use_cache=False)

        assert resultats["qdrant"].healthy is False
        assert resultats["litellm"].healthy is True


class TestConfiguration:
    """Valeurs attendues par la grille de vérification."""

    def test_ttl_de_cache(self):
        from config.settings import settings

        assert settings.HEALTH_CHECK_CACHE_TTL == 30.0

    def test_timeout_des_verifications(self):
        """Une vérification ne doit pas pouvoir bloquer l'endpoint de santé."""
        from config.settings import settings

        assert 0 < settings.HEALTH_CHECK_TIMEOUT <= 10.0
