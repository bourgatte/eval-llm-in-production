"""Routeur système (exercice 5 : health checks).

Le health check d'origine renvoyait toujours ``{"status": "healthy"}`` sans
rien vérifier : un load balancer continuait d'envoyer du trafic vers une
instance dont Qdrant était tombé.

On distingue désormais deux health checks :

- ``/system/health`` — **liveness**. Le processus répond-il ? Toujours 200.
  Elle ne doit pas dépendre des services externes, sinon Docker redémarrerait
  un conteneur sain parce qu'une base de données est en panne.
- ``/system/health/detailed`` — **readiness**. Les dépendances répondent-elles ?
  Renvoie 503 dès que l'une manque, ce qui retire l'instance du pool.
"""

import logging
from datetime import datetime

from config.settings import SecurityConfig, settings
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
import httpx
from services.health_checker import health_checker
from services.security_service import security_metrics

router = APIRouter(prefix="/system", tags=["system"])
logger = logging.getLogger(__name__)


@router.get("/health")
async def health_check():
    """Health check de vivacité (liveness) : l'application répond.

    Ne vérifie volontairement aucune dépendance. Un 200 signifie « ce
    processus fonctionne », pas « tout le système va bien » : c'est
    ``/health/detailed`` qui répond à cette seconde question.
    """
    return {
        "status": "alive",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@router.get("/health/detailed")
async def health_check_detailed():
    """Health check de disponibilité (readiness) : l'instance peut-elle traiter des requêtes?

    Vérifie Qdrant, LiteLLM et MLflow en parallèle. Les résultats sont mis en
    cache pendant ``HEALTH_CHECK_CACHE_TTL`` (30s) pour que la vérification
    ne devienne pas elle-même une source de charge.

    Returns:
        200 avec ``status: healthy`` si tout répond, 503 avec
        ``status: degraded`` sinon.
    """
    resultats = await health_checker.check_all(use_cache=True)

    verifications = {
        nom: {
            "healthy": resultat.healthy,
            "latency_ms": round(resultat.latency_ms, 2)
            if resultat.latency_ms is not None
            else None,
            "message": resultat.message,
        }
        for nom, resultat in resultats.items()
    }

    tout_va_bien = all(r.healthy for r in resultats.values())

    return JSONResponse(
        status_code=200 if tout_va_bien else 503,
        content={
            "status": "healthy" if tout_va_bien else "degraded",
            "checks": verifications,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        },
    )


@router.get("/debug")
async def debug_config():
    """Debug endpoint to show current configuration (non-sensitive)."""
    return {
        "litellm_url": settings.LITELLM_URL,
        "mlflow_uri": settings.MLFLOW_TRACKING_URI,
        "qdrant_url": settings.QDRANT_URL,
        "tei_url": settings.TEI_URL,
        "cache_ttl": settings.CACHE_TTL,
        "using_litellm_proxy": True,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@router.get("/security-status")
async def security_status():
    """Security status endpoint showing current protection levels."""
    return {
        "security_features": {
            "prompt_injection_detection": True,
            "content_moderation": True,
            "rate_limiting": True,
            "input_validation": True,
            "output_filtering": True,
        },
        "security_config": {
            "max_prompt_length": SecurityConfig.MAX_PROMPT_LENGTH,
            "max_system_prompt_length": SecurityConfig.MAX_SYSTEM_PROMPT_LENGTH,
            "rate_limit_per_minute": SecurityConfig.RATE_LIMIT_REQUESTS_PER_MINUTE,
            "allowed_model_pattern": SecurityConfig.ALLOWED_MODEL_PATTERN,
            "suspicious_patterns_count": len(SecurityConfig.SUSPICIOUS_PATTERNS),
        },
        "guardrails": ["security-guard", "content-filter"],
        "status": "active",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@router.get("/security-metrics")
async def security_metrics_endpoint():
    """Security metrics endpoint showing real-time security statistics."""
    current_time = datetime.utcnow()
    uptime_seconds = (current_time - security_metrics["last_reset"]).total_seconds()

    # Calculate rates
    requests_per_minute = (
        (security_metrics["total_requests"] / uptime_seconds) * 60
        if uptime_seconds > 0
        else 0
    )
    block_rate = (
        (security_metrics["blocked_requests"] / security_metrics["total_requests"])
        * 100
        if security_metrics["total_requests"] > 0
        else 0
    )

    # Get recent incidents (last 24 hours)
    recent_incidents = [
        incident
        for incident in security_metrics["security_incidents"]
        if (
            current_time - datetime.fromisoformat(incident["timestamp"])
        ).total_seconds()
        < 86400
    ]

    return {
        "overview": {
            "total_requests": security_metrics["total_requests"],
            "blocked_requests": security_metrics["blocked_requests"],
            "success_requests": security_metrics["total_requests"]
            - security_metrics["blocked_requests"],
            "block_rate_percentage": round(block_rate, 2),
            "requests_per_minute": round(requests_per_minute, 2),
        },
        "detailed_metrics": {
            "prompt_injections_detected": security_metrics[
                "prompt_injections_detected"
            ],
            "content_moderation_triggered": security_metrics[
                "content_moderation_triggered"
            ],
            "rate_limit_violations": security_metrics["rate_limit_violations"],
            "validation_failures": security_metrics["validation_failures"],
        },
        "recent_activity": {
            "incidents_last_24h": len(recent_incidents),
            "incident_types_24h": (
                {
                    incident_type: len(
                        [i for i in recent_incidents if i["type"] == incident_type]
                    )
                    for incident_type in set(i["type"] for i in recent_incidents)
                }
                if recent_incidents
                else {}
            ),
        },
        "system_status": {
            "uptime_seconds": round(uptime_seconds),
            "uptime_hours": round(uptime_seconds / 3600, 2),
            "last_reset": security_metrics["last_reset"].isoformat(),
            "security_level": "high",
        },
        "timestamp": current_time.isoformat() + "Z",
    }


@router.get("/cache-metrics")
async def get_cache_metrics():
    """Get Qdrant cache performance metrics."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get("http://localhost:8000/llm/cache/stats")
            if response.status_code == 200:
                cache_data = response.json()
                return {
                    "message": "Cache metrics retrieved successfully",
                    "redirect_url": "/llm/cache/stats",
                    "cache_data": cache_data,
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                }
            else:
                return {
                    "message": "Cache metrics available at /llm/cache/stats",
                    "redirect_url": "/llm/cache/stats",
                    "status": "Cache service may not be ready",
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                }
    except Exception as e:
        logger.warning(f"Could not fetch cache metrics: {e}")
        return {
            "message": "Cache metrics available at /llm/cache/stats",
            "redirect_url": "/llm/cache/stats",
            "error": f"Could not fetch cache data: {str(e)[:100]}",
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }


@router.get("/security-incidents")
async def get_security_incidents(limit: int = Query(50, ge=1, le=1000)):
    """Get detailed security incidents for analysis."""
    recent_incidents = security_metrics["security_incidents"][-limit:]

    return {
        "total_incidents": len(security_metrics["security_incidents"]),
        "showing_recent": len(recent_incidents),
        "incidents": recent_incidents,
        "incident_types": (
            {
                incident_type: len(
                    [i for i in recent_incidents if i["type"] == incident_type]
                )
                for incident_type in set(i["type"] for i in recent_incidents)
            }
            if recent_incidents
            else {}
        ),
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
