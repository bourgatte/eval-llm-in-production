"""Routeur des opérations LLM.

Ce fichier concentre les corrections des exercices 3, 4 et 6 :

- **Exercice 3** — le client OpenAI a désormais des timeouts explicites (30s
  au total, 5s pour la connexion). Sans eux, un LiteLLM lent bloquait les
  workers indéfiniment et rendait l'API entière injoignable. Les appels
  passent par un circuit breaker qui coupe court quand le service est en
  panne avérée.
- **Exercice 4** — les erreurs sont traitées par type : on réessaie les
  pannes passagères avec un backoff exponentiel, on abandonne immédiatement
  sur une requête fautive. Chaque échec porte un identifiant d'incident, et
  un échec de traçage MLflow bascule sur un fichier de repli au lieu d'être
  perdu.
- **Exercice 6** — tous les ``print()`` sont remplacés par des logs
  structurés portant le ``request_id`` de la requête.
"""

import json
import logging
import os
import time
from typing import Any, Dict, Optional

import openai
import requests
from litellm import completion_cost

from cache.exact_cache import ExactCache
from fastapi import APIRouter, Depends, HTTPException, Request, status
from models.llm_models import ModelsResponse, SecurePromptRequest, SecurePromptResponse
from services.auth_service import verify_token
from services.circuit_breaker import CircuitOuvertError, circuit_litellm
from services.mlflow_service import mlflow_service
from utils.incidents import construire_reponse_erreur, generer_incident_id
from utils.retry import avec_retry

from config.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/llm", tags=["llm"])

# Exercice 3 : timeouts explicites.
# `connect` protège du cas où LiteLLM ne répond pas du tout ; `read` du cas
# où il accepte la connexion mais ne renvoie jamais de réponse. Sans ces
# valeurs, le client attend indéfiniment et immobilise un worker.
client = openai.OpenAI(
    base_url=f"{settings.LITELLM_URL}/v1",
    api_key="dummy-key",  # LiteLLM détient les vraies clés
    timeout=openai.Timeout(
        settings.LLM_REQUEST_TIMEOUT,
        connect=settings.LLM_CONNECT_TIMEOUT,
    ),
    # Le retry est géré par utils.retry, avec journalisation de chaque
    # tentative. On désactive celui du SDK pour ne pas les cumuler.
    max_retries=0,
)

cache = ExactCache(
    qdrant_url=settings.QDRANT_URL,
    ttl_seconds=settings.CACHE_TTL,
)


@avec_retry()
def _appeler_litellm(parametres: Dict[str, Any]):
    """Appelle LiteLLM sous la protection du circuit breaker et du retry.

    L'ordre d'imbrication compte : le circuit breaker est *à l'intérieur* du
    retry, si bien qu'une fois le circuit ouvert, ``CircuitOuvertError`` est
    levée immédiatement et n'est pas réessayée (elle ne figure pas parmi les
    erreurs transitoires).

    Args:
        parametres: arguments passés à ``chat.completions.create``.

    Returns:
        La réponse de LiteLLM.

    Raises:
        CircuitOuvertError: le circuit est ouvert, LiteLLM est en panne.
        openai.APIError: erreur remontée par le fournisseur.
    """
    return circuit_litellm.appeler(client.chat.completions.create, **parametres)


def _tracer_avec_repli(incident_id: str, **donnees_trace: Any) -> None:
    """Trace la requête dans MLflow, avec repli sur fichier en cas d'échec.

    Le code d'origine se contentait d'un avertissement : la donnée était
    perdue. On écrit désormais dans un fichier JSONL rejouable, pour ne pas
    perdre l'historique des coûts et des latences quand MLflow est
    indisponible.
    """
    try:
        mlflow_service.trace_llm_request(**donnees_trace)
        return
    except Exception as e:
        logger.warning(
            "Traçage MLflow indisponible, bascule sur le fichier de repli",
            extra={
                "event": "mlflow_trace_failed",
                "incident_id": incident_id,
                "error_type": type(e).__name__,
                "error": str(e)[:200],
            },
        )

    # Repli : une ligne JSON par requête, rejouable ultérieurement.
    try:
        chemin = settings.MLFLOW_FALLBACK_LOG_PATH
        os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
        with open(chemin, "a", encoding="utf-8") as fichier:
            fichier.write(
                json.dumps(
                    {
                        "timestamp": time.time(),
                        "incident_id": incident_id,
                        **{
                            cle: valeur
                            for cle, valeur in donnees_trace.items()
                            # Le prompt et la réponse peuvent être volumineux
                            # et contenir des données personnelles : on ne
                            # conserve que les métriques.
                            if cle not in ("prompt", "response")
                        },
                    },
                    default=str,
                )
                + "\n"
            )
        logger.info(
            "Trace écrite dans le fichier de repli",
            extra={"event": "mlflow_fallback_written", "path": chemin},
        )
    except Exception as e:
        logger.error(
            "Échec de l'écriture du fichier de repli MLflow",
            extra={
                "event": "mlflow_fallback_failed",
                "error_type": type(e).__name__,
                "error": str(e)[:200],
            },
        )


@router.post("/generate", response_model=SecurePromptResponse)
async def generate_secure_prompt(
    request: SecurePromptRequest,
    http_request: Request,
    current_user: Dict[str, Any] = Depends(verify_token),
):
    """Génère une réponse avec les garde-fous de sécurité."""
    debut = time.time()
    request_id = getattr(http_request.state, "request_id", None)
    utilisateur = current_user.get("username")

    logger.info(
        "llm_request_started",
        extra={
            "event": "llm_request_started",
            "model": request.model,
            "user": utilisateur,
            "prompt_length": len(request.prompt),
            "max_tokens": request.max_tokens,
        },
    )

    messages = []
    if request.system_prompt:
        messages.append({"role": "system", "content": request.system_prompt})
    messages.append({"role": "user", "content": request.prompt})

    parametres = {
        "model": request.model,
        "messages": messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    if request.response_format:
        parametres["response_format"] = request.response_format

    prompt_complet = "\n".join(msg["content"] for msg in messages)
    reponse_en_cache = None

    try:
        # ---------- Cache ----------
        debut_cache = time.time()
        reponse_en_cache = cache.get(
            prompt=prompt_complet,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        latence_cache = (time.time() - debut_cache) * 1000

        if reponse_en_cache:
            logger.info(
                "cache_hit",
                extra={
                    "event": "cache_hit",
                    "cache_type": "exact",
                    "model": request.model,
                    "latency_ms": round(latence_cache, 2),
                },
            )
            texte = reponse_en_cache["response"]
            tokens_prompt = reponse_en_cache["prompt_tokens"]
            tokens_completion = reponse_en_cache["completion_tokens"]
            tokens_total = reponse_en_cache["total_tokens"]
            cout = reponse_en_cache["cost"]
            garde_fous = reponse_en_cache.get("guardrails_triggered", [])
        else:
            logger.debug(
                "cache_miss",
                extra={"event": "cache_miss", "model": request.model},
            )

            # ---------- Appel LLM (timeout + circuit breaker + retry) ----------
            reponse = _appeler_litellm(parametres)

            texte = reponse.choices[0].message.content
            tokens_prompt = reponse.usage.prompt_tokens
            tokens_completion = reponse.usage.completion_tokens
            tokens_total = reponse.usage.total_tokens

            try:
                modele_reel = getattr(reponse, "model", request.model)
                cout = completion_cost(completion_response=reponse, model=modele_reel)
            except Exception as e:
                # Le calcul de coût est indicatif : son échec ne doit pas
                # faire échouer la génération.
                logger.warning(
                    "cost_calculation_failed",
                    extra={
                        "event": "cost_calculation_failed",
                        "error_type": type(e).__name__,
                        "model": request.model,
                    },
                )
                cout = (tokens_prompt * 0.00001) + (tokens_completion * 0.00002)

            garde_fous = []

            cache.set(
                prompt=prompt_complet,
                model=request.model,
                response={
                    "response": texte,
                    "prompt_tokens": tokens_prompt,
                    "completion_tokens": tokens_completion,
                    "total_tokens": tokens_total,
                    "cost": cout,
                    "guardrails_triggered": garde_fous,
                },
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )

        # ---------- Traçage ----------
        _tracer_avec_repli(
            incident_id=request_id or "-",
            prompt=request.prompt,
            model=request.model,
            response=texte,
            tokens={
                "prompt_tokens": tokens_prompt,
                "completion_tokens": tokens_completion,
                "total_tokens": tokens_total,
            },
            cost=cout,
            start_time=debut,
            cache_hit=reponse_en_cache is not None,
            cache_type="exact" if reponse_en_cache else None,
            cache_latency_ms=latence_cache if reponse_en_cache else None,
        )

        duree_ms = (time.time() - debut) * 1000
        logger.info(
            "llm_request_completed",
            extra={
                "event": "llm_request_completed",
                "model": request.model,
                "user": utilisateur,
                "total_tokens": tokens_total,
                "cost_usd": cout,
                "cache_hit": reponse_en_cache is not None,
                "duration_ms": round(duree_ms, 2),
            },
        )

        return SecurePromptResponse(
            response=texte,
            model=request.model,
            prompt_tokens=tokens_prompt,
            completion_tokens=tokens_completion,
            total_tokens=tokens_total,
            cost=cout,
            security_status="protected",
            guardrails_triggered=garde_fous,
        )

    # ================= Exercice 4 : gestion granulaire =================
    # Les cas les plus spécifiques d'abord ; chaque type d'erreur a son code
    # HTTP, et le message indique à l'appelant s'il doit réessayer.

    except CircuitOuvertError as e:
        incident = generer_incident_id()
        logger.error(
            "circuit_breaker_open",
            extra={
                "event": "circuit_breaker_open",
                "incident_id": incident,
                "service": e.service,
                "retry_after_s": round(e.secondes_restantes, 1),
            },
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=construire_reponse_erreur(
                "ServiceUnavailable",
                "Le service LLM est temporairement indisponible.",
                incident_id=incident,
                request_id=request_id,
                retry_after_seconds=round(e.secondes_restantes),
            ),
            headers={"Retry-After": str(max(1, round(e.secondes_restantes)))},
        )

    except (openai.APITimeoutError, openai.APIConnectionError) as e:
        # Toutes les tentatives de retry ont échoué : le service est
        # injoignable ou trop lent.
        incident = generer_incident_id()
        logger.error(
            "llm_request_timeout",
            extra={
                "event": "llm_request_timeout",
                "incident_id": incident,
                "error_type": type(e).__name__,
                "model": request.model,
                "timeout_s": settings.LLM_REQUEST_TIMEOUT,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=construire_reponse_erreur(
                type(e).__name__,
                f"Le service LLM n'a pas répondu dans le délai imparti "
                f"({settings.LLM_REQUEST_TIMEOUT}s).",
                incident_id=incident,
                request_id=request_id,
                model=request.model,
            ),
        )

    except openai.RateLimitError as e:
        incident = generer_incident_id()
        logger.warning(
            "llm_rate_limited",
            extra={
                "event": "llm_rate_limited",
                "incident_id": incident,
                "model": request.model,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=construire_reponse_erreur(
                "RateLimitError",
                "Quota du fournisseur LLM dépassé. Réessayez dans quelques instants.",
                incident_id=incident,
                request_id=request_id,
            ),
            headers={"Retry-After": "30"},
        )

    except openai.AuthenticationError as e:
        # Problème de configuration côté serveur : on ne divulgue rien au
        # client, mais on le journalise en erreur pour alerter l'exploitant.
        incident = generer_incident_id()
        logger.error(
            "llm_authentication_failed",
            extra={
                "event": "llm_authentication_failed",
                "incident_id": incident,
                "error": str(e)[:200],
            },
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=construire_reponse_erreur(
                "UpstreamAuthenticationError",
                "Configuration du service LLM invalide. L'incident a été signalé.",
                incident_id=incident,
                request_id=request_id,
            ),
        )

    except (openai.BadRequestError, openai.NotFoundError) as e:
        # Requête fautive (modèle inexistant, paramètre invalide) : 400, et
        # surtout aucun retry — il produirait trois fois la même erreur.
        incident = generer_incident_id()
        logger.warning(
            "llm_bad_request",
            extra={
                "event": "llm_bad_request",
                "incident_id": incident,
                "model": request.model,
                "error_type": type(e).__name__,
                "error": str(e)[:200],
            },
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=construire_reponse_erreur(
                type(e).__name__,
                f"Requête refusée par le service LLM : modèle "
                f"'{request.model}' indisponible ou paramètres invalides.",
                incident_id=incident,
                request_id=request_id,
                model=request.model,
            ),
        )

    except openai.APIStatusError as e:
        incident = generer_incident_id()
        logger.error(
            "llm_upstream_error",
            extra={
                "event": "llm_upstream_error",
                "incident_id": incident,
                "status_code": e.status_code,
                "model": request.model,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=construire_reponse_erreur(
                "UpstreamError",
                f"Le service LLM a renvoyé une erreur (HTTP {e.status_code}).",
                incident_id=incident,
                request_id=request_id,
            ),
        )

    except HTTPException:
        # Déjà formatée par un bloc précédent : on la laisse passer.
        raise

    except Exception as e:
        # Filet de sécurité : cause inconnue, on journalise la trace complète
        # côté serveur et on ne renvoie qu'un identifiant au client.
        incident = generer_incident_id()
        logger.exception(
            "llm_unexpected_error",
            extra={
                "event": "llm_unexpected_error",
                "incident_id": incident,
                "error_type": type(e).__name__,
                "model": request.model,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=construire_reponse_erreur(
                "InternalServerError",
                "Erreur interne lors de la génération. "
                "Citez l'identifiant d'incident au support.",
                incident_id=incident,
                request_id=request_id,
            ),
        )


# ---------------------------------------------------------------------------
# Gestion du cache
# ---------------------------------------------------------------------------


@router.get("/cache/stats")
async def get_cache_stats(current_user: Dict[str, Any] = Depends(verify_token)):
    """Statistiques du cache exact."""
    try:
        return {"status": "success", "data": cache.get_cache_stats()}
    except Exception as e:
        incident = generer_incident_id()
        logger.error(
            "cache_stats_failed",
            extra={
                "event": "cache_stats_failed",
                "incident_id": incident,
                "error_type": type(e).__name__,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=construire_reponse_erreur(
                "CacheError",
                "Impossible de récupérer les statistiques du cache.",
                incident_id=incident,
            ),
        )


@router.delete("/cache/clear")
async def clear_cache(
    cache_type: str = "all",
    current_user: Dict[str, Any] = Depends(verify_token),
):
    """Vide les collections de cache."""
    try:
        succes = cache.clear_cache(cache_type)
        if not succes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=construire_reponse_erreur(
                    "InvalidCacheType",
                    f"Type de cache inconnu : '{cache_type}'.",
                ),
            )

        logger.info(
            "cache_cleared",
            extra={
                "event": "cache_cleared",
                "cache_type": cache_type,
                "user": current_user.get("username"),
            },
        )
        return {
            "status": "success",
            "message": f"Cache '{cache_type}' vidé.",
        }

    except HTTPException:
        raise
    except Exception as e:
        incident = generer_incident_id()
        logger.error(
            "cache_clear_failed",
            extra={
                "event": "cache_clear_failed",
                "incident_id": incident,
                "error_type": type(e).__name__,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=construire_reponse_erreur(
                "CacheError",
                "Impossible de vider le cache.",
                incident_id=incident,
            ),
        )


# ---------------------------------------------------------------------------
# Modèles disponibles
# ---------------------------------------------------------------------------


@router.get("/models", response_model=ModelsResponse)
async def list_models():
    """Liste les modèles exposés par LiteLLM."""
    try:
        reponse = requests.get(
            f"{settings.LITELLM_URL}/models",
            timeout=settings.LLM_CONNECT_TIMEOUT,
        )
        reponse.raise_for_status()
        return reponse.json()

    except requests.exceptions.Timeout:
        incident = generer_incident_id()
        logger.error(
            "models_list_timeout",
            extra={"event": "models_list_timeout", "incident_id": incident},
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=construire_reponse_erreur(
                "GatewayTimeout",
                "LiteLLM n'a pas répondu dans le délai imparti.",
                incident_id=incident,
            ),
        )
    except requests.exceptions.RequestException as e:
        incident = generer_incident_id()
        logger.error(
            "models_list_failed",
            extra={
                "event": "models_list_failed",
                "incident_id": incident,
                "error_type": type(e).__name__,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=construire_reponse_erreur(
                "UpstreamError",
                "Impossible de récupérer la liste des modèles.",
                incident_id=incident,
            ),
        )


@router.get("/v1/models", response_model=ModelsResponse)
async def list_models_v1():
    """Alias compatible OpenAI."""
    return await list_models()


@router.get("/health")
async def llm_health():
    """État du service LLM, disjoncteur compris."""
    etat = circuit_litellm.etat_detaille()
    return {
        "status": "healthy" if etat["healthy"] else "degraded",
        "service": "llm",
        "circuit_breaker": etat,
    }
