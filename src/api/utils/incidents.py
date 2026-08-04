"""Identifiants d'incident et réponses d'erreur contextualisées (exercice 4).

Le code d'origine renvoyait ``{"detail": "Failed to generate response"}`` :
l'utilisateur ne pouvait rien signaler d'exploitable, et le support n'avait
aucun moyen de relier son signalement aux logs.

Chaque erreur reçoit donc un identifiant ``inc_xxxxxxxx``, présent à la fois
dans la réponse HTTP et dans les logs. L'utilisateur cite cet identifiant, on
retrouve la trace complète :

    docker compose logs api | jq 'select(.incident_id == "inc_a1b2c3d4")'

Principe de séparation : le **message** renvoyé au client reste générique
pour les erreurs internes (ne pas divulguer d'URL ni de trace), tandis que le
**log** conserve tout le détail technique.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def generer_incident_id() -> str:
    """Génère un identifiant d'incident court et citable par l'utilisateur."""
    return f"inc_{uuid.uuid4().hex[:8]}"


def horodatage_iso() -> str:
    """Retourne l'instant courant en ISO 8601 UTC."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + (
        f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"
    )


def construire_reponse_erreur(
    type_erreur: str,
    message: str,
    incident_id: Optional[str] = None,
    request_id: Optional[str] = None,
    **details: Any,
) -> Dict[str, Any]:
    """Construit le corps d'une réponse d'erreur contextualisée.

    Args:
        type_erreur: nom de la classe d'erreur (ex. ``BadRequestError``).
        message: description destinée à l'utilisateur.
        incident_id: identifiant d'incident ; généré si absent.
        request_id: identifiant de la requête, pour la corrélation.
        **details: champs additionnels (modèle concerné, délai, etc.).

    Returns:
        Le dictionnaire à renvoyer au client, au format décrit par l'énoncé.
    """
    corps: Dict[str, Any] = {
        "error": type_erreur,
        "message": message,
        "incident_id": incident_id or generer_incident_id(),
        "timestamp": horodatage_iso(),
    }

    if request_id:
        corps["request_id"] = request_id

    corps.update({cle: valeur for cle, valeur in details.items() if valeur is not None})
    return corps
