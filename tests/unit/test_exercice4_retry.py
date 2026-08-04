"""Tests de l'exercice 4 : retry, gestion d'erreurs et identifiants d'incident."""

import time

import httpx
import openai
import pytest


def _reponse(code: int) -> httpx.Response:
    """Construit une réponse HTTP factice pour instancier les erreurs OpenAI."""
    return httpx.Response(code, request=httpx.Request("POST", "http://litellm/v1"))


# ---------------------------------------------------------------------------
# Classification des erreurs
# ---------------------------------------------------------------------------


class TestClassificationErreurs:
    """Seules les erreurs passagères doivent déclencher un retry."""

    @pytest.mark.parametrize(
        "exception",
        [
            openai.APIConnectionError(request=httpx.Request("POST", "http://x")),
            openai.RateLimitError("429", response=_reponse(429), body=None),
            ConnectionError("connexion perdue"),
            TimeoutError("délai dépassé"),
        ],
    )
    def test_erreurs_transitoires(self, exception):
        from utils.retry import est_transitoire

        assert est_transitoire(exception) is True

    @pytest.mark.parametrize(
        "exception",
        [
            openai.BadRequestError("400", response=_reponse(400), body=None),
            openai.AuthenticationError("401", response=_reponse(401), body=None),
            openai.NotFoundError("404", response=_reponse(404), body=None),
            openai.UnprocessableEntityError("422", response=_reponse(422), body=None),
        ],
    )
    def test_erreurs_permanentes(self, exception):
        """Réessayer une requête fautive produirait la même erreur trois fois."""
        from utils.retry import est_transitoire

        assert est_transitoire(exception) is False


# ---------------------------------------------------------------------------
# Comportement du décorateur
# ---------------------------------------------------------------------------


class TestRetry:
    """Le décorateur doit respecter le nombre de tentatives et le backoff."""

    def test_retry_sur_erreur_transitoire(self):
        from utils.retry import avec_retry

        tentatives = {"n": 0}

        @avec_retry(max_tentatives=3, attente_initiale=0.05)
        def echoue():
            tentatives["n"] += 1
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://x"))

        with pytest.raises(openai.APIConnectionError):
            echoue()

        assert tentatives["n"] == 3

    def test_pas_de_retry_sur_erreur_permanente(self):
        """Critère de la grille : un modèle invalide ne doit pas être réessayé."""
        from utils.retry import avec_retry

        tentatives = {"n": 0}

        @avec_retry(max_tentatives=3, attente_initiale=0.05)
        def modele_invalide():
            tentatives["n"] += 1
            raise openai.BadRequestError("400", response=_reponse(400), body=None)

        with pytest.raises(openai.BadRequestError):
            modele_invalide()

        assert tentatives["n"] == 1, "aucune nouvelle tentative attendue"

    def test_arret_des_le_succes(self):
        from utils.retry import avec_retry

        tentatives = {"n": 0}

        @avec_retry(max_tentatives=3, attente_initiale=0.05)
        def reussit_au_second_essai():
            tentatives["n"] += 1
            if tentatives["n"] < 2:
                raise openai.APIConnectionError(
                    request=httpx.Request("POST", "http://x")
                )
            return "ok"

        assert reussit_au_second_essai() == "ok"
        assert tentatives["n"] == 2

    def test_backoff_exponentiel(self):
        """L'attente doit croître : ~0.1s puis ~0.2s."""
        from utils.retry import avec_retry

        @avec_retry(max_tentatives=3, attente_initiale=0.1)
        def echoue():
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://x"))

        debut = time.monotonic()
        with pytest.raises(openai.APIConnectionError):
            echoue()
        duree = time.monotonic() - debut

        # 0.1 + 0.2 = 0.3s minimum ; un backoff constant donnerait 0.2s.
        assert duree >= 0.28, f"durée de {duree:.2f}s, backoff non exponentiel"

    def test_aucune_exception_aucun_retry(self):
        from utils.retry import avec_retry

        appels = {"n": 0}

        @avec_retry(max_tentatives=3)
        def reussit():
            appels["n"] += 1
            return "ok"

        assert reussit() == "ok"
        assert appels["n"] == 1


# ---------------------------------------------------------------------------
# Identifiants d'incident
# ---------------------------------------------------------------------------


class TestIncidents:
    """Chaque erreur doit être traçable par un identifiant citable."""

    def test_format_identifiant(self):
        """Le préfixe inc_ est le motif recherché par la grille."""
        from utils.incidents import generer_incident_id

        incident = generer_incident_id()
        assert incident.startswith("inc_")
        assert len(incident) == 12

    def test_identifiants_uniques(self):
        from utils.incidents import generer_incident_id

        identifiants = {generer_incident_id() for _ in range(200)}
        assert len(identifiants) == 200

    def test_reponse_erreur_complete(self):
        """Format décrit par l'énoncé."""
        from utils.incidents import construire_reponse_erreur

        corps = construire_reponse_erreur(
            "BadRequestError",
            "Modèle introuvable",
            request_id="req_abc123",
            model="modele-inexistant",
        )

        assert corps["error"] == "BadRequestError"
        assert corps["message"] == "Modèle introuvable"
        assert corps["incident_id"].startswith("inc_")
        assert corps["request_id"] == "req_abc123"
        assert corps["model"] == "modele-inexistant"
        # Horodatage ISO 8601 UTC
        assert corps["timestamp"].endswith("Z")
        assert "T" in corps["timestamp"]

    def test_incident_id_respecte_si_fourni(self):
        from utils.incidents import construire_reponse_erreur

        corps = construire_reponse_erreur(
            "TimeoutError", "Délai dépassé", incident_id="inc_deadbeef"
        )
        assert corps["incident_id"] == "inc_deadbeef"

    def test_champs_vides_ignores(self):
        """Un détail absent ne doit pas polluer la réponse."""
        from utils.incidents import construire_reponse_erreur

        corps = construire_reponse_erreur("Erreur", "message", model=None)
        assert "model" not in corps
