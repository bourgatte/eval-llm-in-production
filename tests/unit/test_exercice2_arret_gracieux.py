"""Tests de l'exercice 2 : arrêt gracieux et libération des ressources.

Vérifient les points de l'énoncé :
  - suivi des requêtes en cours (in-flight)
  - attente de leur fin avant l'arrêt, avec un délai maximum
  - refus des nouvelles requêtes pendant l'arrêt
  - libération des connexions et finalisation des runs MLflow
"""

import asyncio

import pytest


@pytest.fixture
def suivi():
    """Compteur de requêtes remis à zéro pour chaque test."""
    from middleware.shutdown import suivi_requetes

    suivi_requetes.reinitialiser()
    yield suivi_requetes
    suivi_requetes.reinitialiser()


# ---------------------------------------------------------------------------
# Comptage des requêtes en cours
# ---------------------------------------------------------------------------


class TestSuiviRequetes:
    """Le compteur doit refléter fidèlement les requêtes en cours."""

    @pytest.mark.asyncio
    async def test_compteur_initial_a_zero(self, suivi):
        assert suivi.requetes_actives == 0
        assert suivi.arret_demande is False

    @pytest.mark.asyncio
    async def test_entree_et_sortie(self, suivi):
        await suivi.entrer()
        assert suivi.requetes_actives == 1

        await suivi.entrer()
        assert suivi.requetes_actives == 2

        await suivi.sortir()
        assert suivi.requetes_actives == 1

        await suivi.sortir()
        assert suivi.requetes_actives == 0

    @pytest.mark.asyncio
    async def test_compteur_jamais_negatif(self, suivi):
        """Une sortie sans entrée ne doit pas rendre le compteur négatif.

        Sans cette protection, un compteur négatif ferait croire à tort qu'il
        n'y a plus de requêtes et l'arrêt couperait les suivantes.
        """
        await suivi.sortir()
        assert suivi.requetes_actives == 0

    @pytest.mark.asyncio
    async def test_requetes_concurrentes(self, suivi):
        """Le comptage doit rester juste sous forte concurrence."""

        async def requete():
            await suivi.entrer()
            await asyncio.sleep(0.01)
            await suivi.sortir()

        await asyncio.gather(*[requete() for _ in range(50)])
        assert suivi.requetes_actives == 0


# ---------------------------------------------------------------------------
# Attente avant l'arrêt
# ---------------------------------------------------------------------------


class TestAttenteArret:
    """L'arrêt doit laisser les requêtes en cours se terminer."""

    @pytest.mark.asyncio
    async def test_retour_immediat_si_aucune_requete(self, suivi):
        termine = await suivi.attendre_fin_des_requetes(timeout=5.0)
        assert termine is True

    @pytest.mark.asyncio
    async def test_attend_la_fin_des_requetes(self, suivi):
        """L'attente doit se débloquer dès la dernière sortie."""
        await suivi.entrer()

        async def terminer_apres_delai():
            await asyncio.sleep(0.05)
            await suivi.sortir()

        asyncio.create_task(terminer_apres_delai())
        termine = await suivi.attendre_fin_des_requetes(timeout=5.0)

        assert termine is True
        assert suivi.requetes_actives == 0

    @pytest.mark.asyncio
    async def test_delai_maximum_respecte(self, suivi):
        """Une requête bloquée ne doit pas figer l'arrêt indéfiniment."""
        await suivi.entrer()  # jamais relâchée

        debut = asyncio.get_event_loop().time()
        termine = await suivi.attendre_fin_des_requetes(timeout=0.2)
        duree = asyncio.get_event_loop().time() - debut

        assert termine is False, "le délai devait expirer"
        assert 0.2 <= duree < 1.0, f"attente de {duree:.2f}s, attendu ~0.2s"


# ---------------------------------------------------------------------------
# Middleware : refus du trafic pendant l'arrêt
# ---------------------------------------------------------------------------


class TestMiddlewareArret:
    """Pendant l'arrêt, les nouvelles requêtes sont refusées."""

    def _requete(self, chemin="/llm/generate"):
        """Construit une requête factice minimale."""

        class FausseURL:
            def __init__(self, path):
                self.path = path

        class FausseRequete:
            def __init__(self, path):
                self.url = FausseURL(path)

        return FausseRequete(chemin)

    @pytest.mark.asyncio
    async def test_requete_acceptee_en_fonctionnement_normal(self, suivi):
        from middleware.shutdown import shutdown_middleware

        async def handler(request):
            return "reponse"

        resultat = await shutdown_middleware(self._requete(), handler)
        assert resultat == "reponse"
        # Le compteur doit être revenu à zéro après traitement.
        assert suivi.requetes_actives == 0

    @pytest.mark.asyncio
    async def test_503_pendant_l_arret(self, suivi):
        from middleware.shutdown import shutdown_middleware

        suivi.demander_arret()

        async def handler(request):
            pytest.fail("le handler ne doit pas être appelé pendant l'arrêt")

        reponse = await shutdown_middleware(self._requete(), handler)
        assert reponse.status_code == 503
        assert reponse.headers["Retry-After"] == "5"

    @pytest.mark.asyncio
    async def test_health_reste_servi_pendant_l_arret(self, suivi):
        """Les health checks doivent répondre pour que l'orchestrateur voie le retrait."""
        from middleware.shutdown import shutdown_middleware

        suivi.demander_arret()

        async def handler(request):
            return "alive"

        resultat = await shutdown_middleware(self._requete("/health"), handler)
        assert resultat == "alive"

    @pytest.mark.asyncio
    async def test_compteur_decremente_meme_si_erreur(self, suivi):
        """Une exception du handler ne doit pas laisser le compteur bloqué.

        C'est le point critique : sans le `finally`, une seule erreur suffirait
        à ce que l'arrêt attende systématiquement le délai maximum.
        """
        from middleware.shutdown import shutdown_middleware

        async def handler_qui_echoue(request):
            raise RuntimeError("panne du handler")

        with pytest.raises(RuntimeError):
            await shutdown_middleware(self._requete(), handler_qui_echoue)

        assert suivi.requetes_actives == 0


# ---------------------------------------------------------------------------
# Libération des ressources
# ---------------------------------------------------------------------------


class TestLiberationRessources:
    """Le cache et MLflow doivent être libérés à l'arrêt."""

    def test_cache_expose_une_methode_close(self):
        from cache.exact_cache import ExactCache

        assert hasattr(ExactCache, "close")

    def test_close_ferme_le_client_qdrant(self):
        from unittest.mock import MagicMock

        from cache.exact_cache import ExactCache

        cache = ExactCache.__new__(ExactCache)  # sans __init__ : pas de connexion
        cache.qdrant_client = MagicMock()

        cache.close()

        cache.qdrant_client.close.assert_called_once()

    def test_close_ne_leve_pas_si_qdrant_echoue(self):
        """Un échec de fermeture ne doit pas interrompre la séquence d'arrêt."""
        from unittest.mock import MagicMock

        from cache.exact_cache import ExactCache

        cache = ExactCache.__new__(ExactCache)
        cache.qdrant_client = MagicMock()
        cache.qdrant_client.close.side_effect = RuntimeError("Qdrant injoignable")

        cache.close()  # ne doit rien lever

    def test_mlflow_expose_la_finalisation(self):
        from services.mlflow_service import mlflow_service

        assert hasattr(mlflow_service, "finalize_active_runs")
