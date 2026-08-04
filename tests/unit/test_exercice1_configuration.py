"""Tests de l'exercice 1 : configuration sécurisée et validation d'environnement.

Vérifient les trois points de l'énoncé :
  1. JWT_SECRET_KEY n'a plus de valeur par défaut exploitable (fail-fast)
  2. CORS_ORIGINS n'accepte plus le joker '*'
  3. L'environnement est validé au démarrage
"""

import pytest

from conftest import SECRET_VALIDE


def construire(monkeypatch, **variables):
    """Construit un objet Settings avec les variables d'environnement données."""
    for cle, valeur in variables.items():
        if valeur is None:
            monkeypatch.delenv(cle, raising=False)
        else:
            monkeypatch.setenv(cle, str(valeur))

    from config.settings import build_settings

    return build_settings()


# ---------------------------------------------------------------------------
# 1. Secret JWT : fail-fast
# ---------------------------------------------------------------------------


class TestSecretJWT:
    """Le secret de signature doit venir de l'environnement et être solide."""

    def test_secret_absent_bloque_le_demarrage(self, monkeypatch):
        from config.settings import ConfigurationError

        with pytest.raises(ConfigurationError) as exc:
            construire(monkeypatch, JWT_SECRET_KEY=None)

        assert "JWT_SECRET_KEY" in str(exc.value)

    @pytest.mark.parametrize(
        "placeholder",
        [
            "your-secret-key-change-in-production",  # valeur du code d'origine
            "your-secure-random-key-at-least-32-characters-long",  # du .env.example
            "changeme",
            "secret",
            "",
        ],
    )
    def test_placeholders_refuses(self, monkeypatch, placeholder):
        """Aucune valeur d'exemple connue ne doit être acceptée."""
        from config.settings import ConfigurationError

        with pytest.raises(ConfigurationError) as exc:
            construire(monkeypatch, JWT_SECRET_KEY=placeholder)

        assert "JWT_SECRET_KEY" in str(exc.value)

    def test_message_conforme_a_l_enonce(self, monkeypatch):
        """L'énoncé attend précisément ce message pour la valeur par défaut."""
        from config.settings import ConfigurationError

        with pytest.raises(ConfigurationError) as exc:
            construire(
                monkeypatch, JWT_SECRET_KEY="your-secret-key-change-in-production"
            )

        assert "must be set and different from default" in str(exc.value)

    def test_secret_trop_court_refuse(self, monkeypatch):
        """31 caractères : juste en dessous du seuil de 32."""
        from config.settings import ConfigurationError

        secret_31 = "b3f8c1d9e7a2f4b6c8d0e2a4f6b8c1d"
        assert len(secret_31) == 31, "le cas de test doit bien faire 31 caractères"

        with pytest.raises(ConfigurationError) as exc:
            construire(monkeypatch, JWT_SECRET_KEY=secret_31)

        assert "32" in str(exc.value)

    def test_secret_de_32_caracteres_accepte(self, monkeypatch):
        """Le seuil est inclusif : exactement 32 caractères variés doit passer."""
        secret_32 = "b3f8c1d9e7a2f4b6c8d0e2a4f6b8c1d3"
        assert len(secret_32) == 32

        parametres = construire(monkeypatch, JWT_SECRET_KEY=secret_32)
        assert parametres.JWT_SECRET_KEY == secret_32

    def test_secret_sans_entropie_refuse(self, monkeypatch):
        """32 caractères identiques : longueur suffisante mais entropie nulle."""
        from config.settings import ConfigurationError

        with pytest.raises(ConfigurationError) as exc:
            construire(monkeypatch, JWT_SECRET_KEY="a" * 32)

        assert "entropie" in str(exc.value).lower()

    def test_secret_valide_accepte(self, monkeypatch):
        parametres = construire(monkeypatch, JWT_SECRET_KEY=SECRET_VALIDE)
        assert parametres.JWT_SECRET_KEY == SECRET_VALIDE

    def test_secret_absent_du_code_source(self):
        """Le secret ne doit plus figurer en dur dans les sources."""
        from pathlib import Path

        source = Path(__file__).resolve().parents[2] / "src" / "api" / "config" / "settings.py"
        contenu = source.read_text(encoding="utf-8")

        # La chaîne ne doit apparaître que dans la liste des valeurs interdites,
        # jamais comme valeur affectée à JWT_SECRET_KEY.
        assert 'JWT_SECRET_KEY = "your-secret-key' not in contenu


# ---------------------------------------------------------------------------
# 2. CORS
# ---------------------------------------------------------------------------


class TestCORS:
    """Les origines autorisées doivent former une liste explicite."""

    def test_joker_refuse(self, monkeypatch):
        from config.settings import ConfigurationError

        with pytest.raises(ConfigurationError) as exc:
            construire(monkeypatch, CORS_ORIGINS="*")

        assert "CORS_ORIGINS" in str(exc.value)

    def test_joker_refuse_meme_parmi_d_autres(self, monkeypatch):
        """Le joker reste interdit même noyé dans une liste valide."""
        from config.settings import ConfigurationError

        with pytest.raises(ConfigurationError):
            construire(monkeypatch, CORS_ORIGINS="https://app.exemple.com,*")

    def test_liste_vide_refusee(self, monkeypatch):
        from config.settings import ConfigurationError

        with pytest.raises(ConfigurationError):
            construire(monkeypatch, CORS_ORIGINS="")

    def test_origine_sans_schema_refusee(self, monkeypatch):
        from config.settings import ConfigurationError

        with pytest.raises(ConfigurationError) as exc:
            construire(monkeypatch, CORS_ORIGINS="app.exemple.com")

        assert "schéma" in str(exc.value)

    def test_format_csv_accepte(self, monkeypatch):
        """Forme utilisée dans .env.example."""
        parametres = construire(
            monkeypatch, CORS_ORIGINS="https://a.exemple.com,https://b.exemple.com"
        )
        assert parametres.CORS_ORIGINS == [
            "https://a.exemple.com",
            "https://b.exemple.com",
        ]

    def test_format_json_accepte(self, monkeypatch):
        """Les deux écritures doivent fonctionner."""
        parametres = construire(monkeypatch, CORS_ORIGINS='["https://a.exemple.com"]')
        assert parametres.CORS_ORIGINS == ["https://a.exemple.com"]

    def test_defaut_sans_joker(self, monkeypatch):
        """Même sans configuration, la valeur par défaut reste restrictive."""
        parametres = construire(monkeypatch)
        assert "*" not in parametres.CORS_ORIGINS


# ---------------------------------------------------------------------------
# 3. Validation de l'environnement au démarrage
# ---------------------------------------------------------------------------


class TestValidationEnvironnement:
    """Règles portant sur plusieurs variables à la fois.

    Note technique : ces tests rechargent ``config.settings`` pour rejouer la
    validation de démarrage. ``importlib.reload`` recrée la classe
    ``ConfigurationError``, si bien qu'une référence capturée *avant* le
    rechargement ne correspond plus à l'exception levée *après*. On attrape
    donc ``Exception`` puis on vérifie le nom de la classe et le message.
    """

    def _attendre_echec(self, monkeypatch, motif, **variables):
        """Vérifie que la validation échoue et que le message contient `motif`."""
        with pytest.raises(Exception) as exc:
            self._valider(monkeypatch, **variables)

        assert type(exc.value).__name__ == "ConfigurationError", (
            f"exception inattendue : {type(exc.value).__name__} — {exc.value}"
        )
        assert motif in str(exc.value)
        return exc.value

    def _valider(self, monkeypatch, **variables):
        """Recharge la configuration puis lance la validation de démarrage.

        ``settings`` est un singleton construit à l'import du module : il faut
        donc recharger ``config.settings`` pour que les nouvelles variables
        soient prises en compte. Le rechargement lui-même peut lever
        ``ConfigurationError`` (validation par champ), tout comme la validation
        inter-variables qui suit : les deux étapes sont donc appelées ici, à
        l'intérieur du bloc ``pytest.raises`` du test appelant.
        """
        import importlib

        for cle, valeur in variables.items():
            monkeypatch.setenv(cle, str(valeur))

        import config.env_validator
        import config.settings

        importlib.reload(config.settings)
        importlib.reload(config.env_validator)
        config.env_validator.validate_environment_on_startup()

    def test_production_refuse_cors_localhost(self, monkeypatch):
        self._attendre_echec(
            monkeypatch,
            "locales",
            ENVIRONMENT="production",
            CORS_ORIGINS="http://localhost:3000",
        )

    def test_production_refuse_http_non_chiffre(self, monkeypatch):
        self._attendre_echec(
            monkeypatch,
            "non chiffrées",
            ENVIRONMENT="production",
            CORS_ORIGINS="http://app.exemple.com",
        )

    def test_production_accepte_https_distant(self, monkeypatch):
        # Ne doit rien lever.
        self._valider(
            monkeypatch,
            ENVIRONMENT="production",
            CORS_ORIGINS="https://app.exemple.com",
        )

    def test_developpement_tolere_localhost(self, monkeypatch):
        """La même configuration est acceptable hors production."""
        self._valider(
            monkeypatch,
            ENVIRONMENT="development",
            CORS_ORIGINS="http://localhost:3000",
        )

    def test_timeouts_incoherents_refuses(self, monkeypatch):
        self._attendre_echec(
            monkeypatch,
            "LLM_CONNECT_TIMEOUT",
            LLM_CONNECT_TIMEOUT="30.0",
            LLM_REQUEST_TIMEOUT="30.0",
        )

    def test_url_service_sans_schema_refusee(self, monkeypatch):
        self._attendre_echec(monkeypatch, "QDRANT_URL", QDRANT_URL="qdrant:6333")


# ---------------------------------------------------------------------------
# 4. Masquage des secrets
# ---------------------------------------------------------------------------


def test_dump_masque_les_secrets(monkeypatch):
    """La configuration doit pouvoir être journalisée sans fuite."""
    parametres = construire(monkeypatch, JWT_SECRET_KEY=SECRET_VALIDE)
    dump = parametres.dump_sans_secrets()

    assert dump["JWT_SECRET_KEY"] == "***MASQUE***"
    assert SECRET_VALIDE not in str(dump)
    # Les valeurs non sensibles restent lisibles.
    assert dump["ENVIRONMENT"] == "development"
