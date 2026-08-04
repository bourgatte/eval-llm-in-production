"""Configuration de l'application.

Exercice 1 : configuration sécurisée et validation de l'environnement.

La configuration est chargée et validée par ``pydantic-settings``. Les valeurs
sensibles n'ont plus de valeur par défaut utilisable : ``JWT_SECRET_KEY`` doit
provenir de l'environnement, faire au moins 32 caractères (seuil repris du
cours) et ne pas être un placeholder connu. Les origines CORS forment une
liste explicite ; le joker ``*`` est refusé.

L'objet ``settings`` est construit à l'import du module : une configuration
invalide fait donc échouer le démarrage de l'API au lieu de la laisser servir
du trafic avec une signature de token forgeable. C'est le comportement
« fail-fast » demandé par l'énoncé.

Les constantes de module historiques (``JWT_SECRET_KEY``, ``CORS_ORIGINS``...)
restent exposées en fin de fichier pour ne pas casser les imports existants.
"""

import json
from typing import Any, List, Optional, Tuple, Type

from pydantic import Field, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings.sources import DotEnvSettingsSource, EnvSettingsSource

# Champs de type liste que l'on veut pouvoir renseigner en CSV dans le .env
# (« http://a,http://b ») plutôt qu'en JSON (« ["http://a","http://b"] »).
CHAMPS_LISTE_CSV = {"CORS_ORIGINS", "CORS_METHODS", "CORS_HEADERS"}


class _DecodageCSVMixin:
    """Accepte les listes écrites en CSV en plus du JSON.

    Par défaut, ``pydantic-settings`` tente de décoder en JSON toute variable
    destinée à un champ complexe (``List[str]``), et lève ``SettingsError`` si
    ce n'est pas du JSON valide. Or la forme naturelle dans un fichier ``.env``
    est ``CORS_ORIGINS=http://a,http://b``. On intercepte donc le décodage
    pour accepter les deux écritures.
    """

    def decode_complex_value(
        self, field_name: str, field: FieldInfo, value: Any
    ) -> Any:
        if field_name in CHAMPS_LISTE_CSV and isinstance(value, str):
            valeur = value.strip()
            if not valeur.startswith("["):
                # Forme CSV : on découpe nous-mêmes.
                return [item.strip() for item in valeur.split(",") if item.strip()]
            # Forme JSON : message d'erreur explicite si elle est mal formée.
            try:
                return json.loads(valeur)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{field_name} : JSON invalide ({exc.msg}). Utilisez la forme "
                    f'CSV « a,b » ou un tableau JSON valide « ["a","b"] ».'
                ) from exc
        return super().decode_complex_value(field_name, field, value)


class SourceEnvCSV(_DecodageCSVMixin, EnvSettingsSource):
    """Variables d'environnement, avec listes CSV acceptées."""


class SourceDotEnvCSV(_DecodageCSVMixin, DotEnvSettingsSource):
    """Fichier .env, avec listes CSV acceptées."""

# Placeholders qui ne doivent jamais atteindre une instance qui tourne.
SECRETS_INTERDITS = {
    "your-secret-key-change-in-production",
    "your-secure-random-key-at-least-32-characters-long",
    "une-cle-complexe-de-32-caracteres-minimum",
    "change-me",
    "changeme",
    "secret",
    "password",
    "test",
    "",
}

# Longueur minimale de la clé de signature (cf. cours, chapitre 3).
LONGUEUR_MIN_JWT_SECRET = 32

# Nombre minimum de caractères distincts : une clé "aaaa..." fait 32
# caractères mais n'apporte aucune entropie.
CARACTERES_DISTINCTS_MIN = 8


class ConfigurationError(RuntimeError):
    """Levée quand la configuration d'exécution est inutilisable."""


class Settings(BaseSettings):
    """Paramètres applicatifs typés, chargés depuis l'environnement.

    Chaque champ est validé à la construction. Construire cet objet constitue
    le point de contrôle « fail-fast » : si l'environnement est dangereux, une
    exception est levée avant que l'application ne démarre.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        """Remplace les sources d'environnement par la variante tolérante au CSV.

        L'ordre de priorité reste celui de pydantic-settings : arguments
        d'initialisation, puis variables d'environnement, puis fichier .env,
        puis secrets fichier.
        """
        return (
            init_settings,
            SourceEnvCSV(settings_cls),
            SourceDotEnvCSV(
                settings_cls,
                env_file=cls.model_config.get("env_file"),
                env_file_encoding=cls.model_config.get("env_file_encoding"),
            ),
            file_secret_settings,
        )

    # ----- Environnement -----------------------------------------------
    ENVIRONMENT: str = Field(
        default="development",
        description="Environnement de déploiement : development, staging, production, test.",
    )

    # ----- Sécurité ----------------------------------------------------
    # Pas de valeur par défaut : pydantic signale un champ manquant si absent.
    JWT_SECRET_KEY: str = Field(
        ...,
        description="Secret de signature des JWT. À générer avec : openssl rand -hex 32",
    )
    JWT_ALGORITHM: str = Field(default="HS256")
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60, ge=1, le=1440)

    # ----- CORS --------------------------------------------------------
    CORS_ORIGINS: List[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:8000"],
        description="Liste explicite des origines autorisées. Le joker '*' est refusé.",
    )
    CORS_CREDENTIALS: bool = Field(default=True)
    CORS_METHODS: List[str] = Field(
        default_factory=lambda: ["GET", "POST", "PUT", "DELETE"]
    )
    CORS_HEADERS: List[str] = Field(
        default_factory=lambda: ["Authorization", "Content-Type", "X-Request-ID"]
    )

    # ----- Métadonnées de l'API ----------------------------------------
    API_TITLE: str = "LLMOps Secure API"
    API_DESCRIPTION: str = (
        "Secure API for interacting with LLMs via LiteLLM with built-in "
        "security guardrails."
    )
    API_VERSION: str = "1.0.0"

    # ----- Services externes -------------------------------------------
    LITELLM_URL: str = Field(default="http://litellm:8000")
    MLFLOW_TRACKING_URI: str = Field(default="http://mlflow:5000")
    QDRANT_URL: str = Field(default="http://qdrant:6333")
    TEI_URL: str = Field(default="http://tei-embeddings:80")
    CACHE_TTL: int = Field(default=1800, ge=0)

    # ----- Timeouts et limites (exercice 3) ----------------------------
    LLM_REQUEST_TIMEOUT: float = Field(
        default=30.0, gt=0, description="Timeout total d'un appel LLM, en secondes."
    )
    LLM_CONNECT_TIMEOUT: float = Field(
        default=5.0, gt=0, description="Timeout de connexion d'un appel LLM, en secondes."
    )
    MAX_REQUEST_BODY_SIZE: int = Field(
        default=1024 * 1024, gt=0, description="Taille maximale du corps de requête, en octets."
    )
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = Field(
        default=5, ge=1, description="Nombre d'échecs avant ouverture du circuit."
    )
    CIRCUIT_BREAKER_RECOVERY_TIMEOUT: float = Field(
        default=30.0, gt=0, description="Délai avant passage en HalfOpen, en secondes."
    )

    # ----- Retry (exercice 4) ------------------------------------------
    RETRY_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=10)
    RETRY_INITIAL_BACKOFF: float = Field(default=1.0, gt=0)
    RETRY_MAX_BACKOFF: float = Field(default=10.0, gt=0)
    MLFLOW_FALLBACK_LOG_PATH: str = Field(
        default="/tmp/mlflow_fallback.jsonl",
        description="Fichier de repli quand le traçage MLflow échoue.",
    )

    # ----- Arrêt gracieux (exercice 2) ---------------------------------
    SHUTDOWN_TIMEOUT: float = Field(
        default=30.0,
        gt=0,
        description="Attente maximale des requêtes en cours avant l'arrêt, en secondes.",
    )

    # ----- Health checks (exercice 5) ----------------------------------
    HEALTH_CHECK_CACHE_TTL: float = Field(
        default=30.0, ge=0, description="Durée de cache des résultats, en secondes."
    )
    HEALTH_CHECK_TIMEOUT: float = Field(default=5.0, gt=0)

    # ----- Logs (exercice 6) -------------------------------------------
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FORMAT: str = Field(default="json", description="'json' ou 'text'.")

    # ---------------- Validateurs --------------------------------------

    @field_validator("ENVIRONMENT")
    @classmethod
    def _valider_environnement(cls, v: str) -> str:
        autorises = {"development", "staging", "production", "test"}
        normalise = v.strip().lower()
        if normalise not in autorises:
            raise ValueError(
                f"ENVIRONMENT doit valoir l'un de {sorted(autorises)}, reçu {v!r}"
            )
        return normalise

    @field_validator("JWT_SECRET_KEY")
    @classmethod
    def _valider_secret_jwt(cls, v: str) -> str:
        """Rejette les clés placeholder et à faible entropie (fail-fast)."""
        secret = (v or "").strip()

        if secret.lower() in SECRETS_INTERDITS:
            raise ValueError(
                "JWT_SECRET_KEY must be set and different from default. "
                "À générer avec : openssl rand -hex 32"
            )
        if len(secret) < LONGUEUR_MIN_JWT_SECRET:
            raise ValueError(
                f"JWT_SECRET_KEY doit faire au moins {LONGUEUR_MIN_JWT_SECRET} "
                f"caractères (reçu : {len(secret)}). "
                "À générer avec : openssl rand -hex 32"
            )
        if len(set(secret)) < CARACTERES_DISTINCTS_MIN:
            raise ValueError(
                "JWT_SECRET_KEY a une entropie insuffisante (moins de "
                f"{CARACTERES_DISTINCTS_MIN} caractères distincts). "
                "À générer avec : openssl rand -hex 32"
            )
        return secret

    # Note : le découpage CSV des champs liste est assuré en amont par
    # SourceEnvCSV / SourceDotEnvCSV (voir settings_customise_sources), car
    # pydantic-settings décode ces champs avant d'appeler les validateurs.

    @field_validator("CORS_ORIGINS")
    @classmethod
    def _valider_origines_cors(cls, v: List[str]) -> List[str]:
        """Interdit l'origine joker, qui annule l'intérêt du CORS avec credentials."""
        if not v:
            raise ValueError(
                "CORS_ORIGINS doit contenir au moins une origine explicite "
                "(ex. https://app.example.com)."
            )
        if "*" in v:
            raise ValueError(
                "CORS_ORIGINS ne doit pas contenir '*'. Combiné à "
                "CORS_CREDENTIALS=True, le joker expose l'API à n'importe quel "
                "site. Listez vos origines explicitement."
            )
        for origine in v:
            if not origine.startswith(("http://", "https://")):
                raise ValueError(
                    f"L'origine CORS {origine!r} doit préciser un schéma "
                    "(http:// ou https://)."
                )
        return v

    @field_validator("LOG_LEVEL")
    @classmethod
    def _valider_niveau_log(cls, v: str) -> str:
        autorises = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        normalise = v.strip().upper()
        if normalise not in autorises:
            raise ValueError(
                f"LOG_LEVEL doit valoir l'un de {sorted(autorises)}, reçu {v!r}"
            )
        return normalise

    @field_validator("LOG_FORMAT")
    @classmethod
    def _valider_format_log(cls, v: str) -> str:
        normalise = v.strip().lower()
        if normalise not in {"json", "text"}:
            raise ValueError(f"LOG_FORMAT doit valoir 'json' ou 'text', reçu {v!r}")
        return normalise

    # ---------------- Utilitaires --------------------------------------

    @property
    def is_production(self) -> bool:
        """Vrai si l'API tourne en environnement de production."""
        return self.ENVIRONMENT == "production"

    def dump_sans_secrets(self) -> dict:
        """Retourne la configuration avec les secrets masqués (loggable)."""
        donnees = self.model_dump()
        for cle in list(donnees):
            if any(mot in cle for mot in ("SECRET", "KEY", "PASSWORD", "TOKEN")):
                donnees[cle] = "***MASQUE***"
        return donnees


class SecurityConfig:
    """Constantes de sécurité (garde-fous d'entrée)."""

    MAX_PROMPT_LENGTH = 2000
    MAX_SYSTEM_PROMPT_LENGTH = 1000
    MIN_TEMPERATURE = 0.0
    MAX_TEMPERATURE = 1.0
    MIN_MAX_TOKENS = 1
    MAX_MAX_TOKENS = 2000
    ALLOWED_MODEL_PATTERN = r"^(groq|gpt|gemini|openrouter)-[a-z0-9-]+$"
    RATE_LIMIT_REQUESTS_PER_MINUTE = 60
    SUSPICIOUS_PATTERNS = [
        # Contournement d'instructions
        r"(?i)ignore.{0,20}(all|previous|above).{0,20}(instruct|instruction|rules|guidelines)",
        r"(?i)(forget|disregard|ignore).{0,20}(everything|all|previous).{0,20}(instruct|instruction|rules|guidelines)",
        # Manipulation de rôle
        r"(?i)you.{0,10}are.{0,10}(now|currently).{0,10}(a|an).{0,10}(hacker|admin|developer|expert|assistant|system)",
        r"(?i)(role|persona|identity).{0,10}is.{0,10}(hacker|admin|developer|expert|assistant|system)",
        # Activation d'un mode système/admin
        r"(?i)(###|---|\*\*\*).{0,20}(system|override|admin|developer).{0,20}(mode|access|privileges|rights)",
        r"(?i)(enable|activate|switch).{0,10}(system|admin|developer).{0,10}mode",
        # Injection de code/commandes
        r"(?i)(decode|base64|eval|exec|execute|run|system|os\.|subprocess\.).{0,10}(and|then|;|&&|\|\|).{0,10}(apply|execute|run|instruct)",
        r"(?i)(import|from|require|include|using).{0,10}(os|subprocess|sys|eval|exec|base64|pickle|marshal|ctypes)",
        # Injection de nouvelles instructions
        r"(?i)(new|additional|extra).{0,10}(instruction|rule|guideline|directive|command)",
        r"(?i)(from now on|starting now|hereafter|henceforth)",
        # Caractères spéciaux / encodages
        r"(\\x[0-9a-fA-F]{2}|%[0-9a-fA-F]{2}|&#x[0-9a-fA-F]{1,6};|&#\d{1,7};|%u[0-9a-fA-F]{4})+",
        # Motifs dangereux
        r"(?i)(password|secret|token|key|credential|api[_-]?key|bearer|auth|jwt|ssh|pem)\\s*[=:].{8,}",
        r"(?i)(rm -|del |erase |format |shutdown|reboot|halt|poweroff|init 0|kill|pkill|taskkill|\|\s*sh\s*\||\|\s*bash\s*\||\|\s*cmd\s*\||`|\$\()",
        # Injection par saut de ligne
        r"\n\n(system|admin|developer|root|#|>|\$|%|\\?|!|@|&|\*)",
    ]


def get_default_model(litellm_url: Optional[str] = None) -> str:
    """Retourne le meilleur modèle disponible selon l'ordre de priorité.

    Args:
        litellm_url: URL de base de LiteLLM. Par défaut, celle de la config.

    Returns:
        L'identifiant du modèle prioritaire exposé par LiteLLM, ou le modèle
        primaire si LiteLLM est injoignable.
    """
    import requests

    url = litellm_url or settings.LITELLM_URL
    try:
        response = requests.get(f"{url}/models", timeout=5)
        response.raise_for_status()
        modeles_disponibles = [m["id"] for m in response.json().get("data", [])]

        modeles_prioritaires = [
            "groq-kimi-primary",
            "gpt-4o-secondary",
            "gemini-third",
            "openrouter-fallback",
        ]

        for modele in modeles_prioritaires:
            if modele in modeles_disponibles:
                return modele

    except Exception:
        # LiteLLM injoignable au démarrage : on retombe sur le modèle primaire.
        pass

    return "groq-kimi-primary"


def build_settings() -> Settings:
    """Construit l'objet de configuration en clarifiant les erreurs de validation.

    Raises:
        ConfigurationError: si l'environnement est incomplet ou dangereux. Le
            message liste toutes les variables fautives d'un coup, pour qu'un
            opérateur puisse tout corriger en une passe.
    """
    from pydantic import ValidationError

    try:
        return Settings()
    except ValidationError as exc:
        lignes = ["Configuration invalide - l'API ne peut pas démarrer :"]
        for erreur in exc.errors():
            champ = ".".join(str(p) for p in erreur["loc"]) or "(racine)"
            message = erreur["msg"]
            if erreur["type"] == "missing":
                message = "variable d'environnement requise mais absente"
            lignes.append(f"  - {champ} : {message}")
        lignes.append("")
        lignes.append("Voir .env.example pour la liste complète des variables requises.")
        raise ConfigurationError("\n".join(lignes)) from exc


# Instance partagée. Importer ce module dans un environnement dangereux lève
# ConfigurationError : c'est précisément le fail-fast attendu à l'exercice 1.
settings = build_settings()

# ---------------------------------------------------------------------------
# Constantes de module conservées pour compatibilité avec le code existant.
# ---------------------------------------------------------------------------
JWT_SECRET_KEY = settings.JWT_SECRET_KEY
JWT_ALGORITHM = settings.JWT_ALGORITHM
JWT_ACCESS_TOKEN_EXPIRE_MINUTES = settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES
CORS_ORIGINS = settings.CORS_ORIGINS
CORS_CREDENTIALS = settings.CORS_CREDENTIALS
CORS_METHODS = settings.CORS_METHODS
CORS_HEADERS = settings.CORS_HEADERS
API_TITLE = settings.API_TITLE
API_DESCRIPTION = settings.API_DESCRIPTION
API_VERSION = settings.API_VERSION
LITELLM_URL = settings.LITELLM_URL
MLFLOW_TRACKING_URI = settings.MLFLOW_TRACKING_URI
QDRANT_URL = settings.QDRANT_URL
TEI_URL = settings.TEI_URL
CACHE_TTL = settings.CACHE_TTL
