"""Point d'entrée de l'application FastAPI.

L'ordre des opérations est volontaire :

1. Configurer les logs en premier, pour que toute erreur ultérieure soit
   journalisée au bon format (exercice 6).
2. Charger et valider la configuration (exercice 1). Un environnement
   dangereux interrompt le démarrage ici, avant que le moindre port ne soit
   ouvert.
3. Construire l'application seulement ensuite.
"""

import sys

# 1. Les logs d'abord : tout ce qui suit doit pouvoir être tracé.
from config.logging_config import setup_logging

setup_logging()

import logging

logger = logging.getLogger(__name__)

# 2. Configuration : l'import de `settings` valide déjà chaque variable
#    (fail-fast pydantic), `validate_environment_on_startup` ajoute les
#    règles inter-variables.
try:
    from config.env_validator import validate_environment_on_startup
    from config.settings import ConfigurationError

    validate_environment_on_startup()
except Exception as exc:  # noqa: BLE001 - on veut un message lisible, pas une trace
    # ConfigurationError est levée soit à l'import de settings, soit par le
    # validateur. On l'attrape largement car l'import lui-même peut échouer.
    print(f"\nÉCHEC DU DÉMARRAGE\n\n{exc}\n", file=sys.stderr)
    raise SystemExit(1) from exc

# 3. L'application n'est construite qu'avec une configuration saine.
from config.app import create_app

app = create_app()


if __name__ == "__main__":
    import uvicorn

    from config.settings import settings

    uvicorn.run(app, host="0.0.0.0", port=8000)
