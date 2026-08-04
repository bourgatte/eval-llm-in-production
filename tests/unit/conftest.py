"""Configuration commune aux tests unitaires.

Ces tests s'exécutent sans Docker : ils importent directement les modules de
``src/api`` et n'ont besoin d'aucun service externe.
"""

import os
import sys
from pathlib import Path

import pytest

# Les modules de l'API s'importent en absolu (`from config.settings import ...`)
# car le conteneur a pour working_dir /app/src/api. On reproduit ce chemin.
RACINE_API = Path(__file__).resolve().parents[2] / "src" / "api"
if str(RACINE_API) not in sys.path:
    sys.path.insert(0, str(RACINE_API))

# Secret valide utilisé par défaut dans les tests (64 caractères hexadécimaux,
# comme le produirait `openssl rand -hex 32`).
SECRET_VALIDE = "a3f8b1c92e4d7a06f5b8c3d1e9a7420bd6c8f1e3a95b7d2c4e6f8a0b1c3d5e7f"


@pytest.fixture(autouse=True)
def env_propre(monkeypatch, tmp_path):
    """Isole chaque test de l'environnement réel de la machine.

    Sans cela, un fichier ``.env`` présent dans le dépôt ou une variable
    exportée dans le shell fausserait les assertions.
    """
    for cle in list(os.environ):
        if cle.startswith(
            (
                "JWT_",
                "CORS_",
                "LOG_",
                "LLM_",
                "RETRY_",
                "CIRCUIT_",
                "HEALTH_",
                "SHUTDOWN_",
                "MAX_REQUEST_",
                "ENVIRONMENT",
                "LITELLM_",
                "MLFLOW_",
                "QDRANT_",
                "TEI_",
                "CACHE_",
            )
        ):
            monkeypatch.delenv(cle, raising=False)

    # On se place dans un répertoire vide pour qu'aucun .env ne soit chargé.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JWT_SECRET_KEY", SECRET_VALIDE)

    yield

    # Certains tests rechargent config.settings pour éprouver la validation au
    # démarrage. On restaure ensuite un état sain, sans quoi le singleton
    # `settings` resterait figé sur la configuration du dernier test.
    import importlib
    import sys

    if "config.settings" in sys.modules:
        for cle in list(os.environ):
            if cle.startswith(("CORS_", "ENVIRONMENT", "LLM_", "QDRANT_")):
                os.environ.pop(cle, None)
        os.environ["JWT_SECRET_KEY"] = SECRET_VALIDE
        importlib.reload(sys.modules["config.settings"])
        if "config.env_validator" in sys.modules:
            importlib.reload(sys.modules["config.env_validator"])
