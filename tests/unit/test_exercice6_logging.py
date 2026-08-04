"""Tests de l'exercice 6 : logs structurés JSON et corrélation par request_id."""

import json
import logging
import re

import pytest


def formater(record: logging.LogRecord) -> dict:
    """Formate un enregistrement et retourne le JSON décodé."""
    from config.logging_config import FormateurJSON

    return json.loads(FormateurJSON().format(record))


def enregistrement(message="test", niveau=logging.INFO, **extra) -> logging.LogRecord:
    """Construit un LogRecord avec des champs métier."""
    record = logging.LogRecord(
        name="tests", level=niveau, pathname=__file__, lineno=1,
        msg=message, args=(), exc_info=None,
    )
    for cle, valeur in extra.items():
        setattr(record, cle, valeur)
    return record


# ---------------------------------------------------------------------------
# Format JSON
# ---------------------------------------------------------------------------


class TestFormatJSON:
    """Chaque ligne doit être un objet JSON exploitable par jq."""

    def test_sortie_json_valide(self):
        donnees = formater(enregistrement("message de test"))
        assert donnees["message"] == "message de test"
        assert donnees["level"] == "INFO"

    def test_champs_obligatoires(self):
        """Champs cherchés par la grille de vérification."""
        donnees = formater(enregistrement())
        for champ in ("timestamp", "level", "message", "logger"):
            assert champ in donnees, f"champ {champ} manquant"

    def test_horodatage_iso8601(self):
        """La grille teste : .timestamp | test("^[0-9]{4}-[0-9]{2}-[0-9]{2}T")"""
        donnees = formater(enregistrement())
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$",
                        donnees["timestamp"]), donnees["timestamp"]

    def test_horodatage_en_utc(self):
        """Le suffixe Z évite tout décalage entre conteneurs."""
        donnees = formater(enregistrement())
        assert donnees["timestamp"].endswith("Z")

    def test_champs_metier_conserves(self):
        donnees = formater(
            enregistrement("llm_request_started", model="groq-kimi-primary",
                           user="admin", total_tokens=42)
        )
        assert donnees["model"] == "groq-kimi-primary"
        assert donnees["user"] == "admin"
        assert donnees["total_tokens"] == 42

    def test_niveaux_de_log(self):
        for niveau, nom in [
            (logging.DEBUG, "DEBUG"),
            (logging.INFO, "INFO"),
            (logging.WARNING, "WARNING"),
            (logging.ERROR, "ERROR"),
        ]:
            donnees = formater(enregistrement(niveau=niveau))
            assert donnees["level"] == nom

    def test_exception_serialisee(self):
        import sys

        try:
            raise ValueError("échec de test")
        except ValueError:
            record = enregistrement("erreur", niveau=logging.ERROR)
            record.exc_info = sys.exc_info()
            donnees = formater(record)

        assert donnees["exception"]["type"] == "ValueError"
        assert "échec de test" in donnees["exception"]["message"]

    def test_objet_non_serialisable_ne_casse_pas_le_log(self):
        """Un log ne doit jamais échouer à cause d'un type inattendu."""

        class Exotique:
            def __repr__(self):
                return "<objet exotique>"

        donnees = formater(enregistrement(objet=Exotique()))
        assert "exotique" in donnees["objet"]

    def test_accents_preserves(self):
        """ensure_ascii=False garde les messages lisibles."""
        donnees = formater(enregistrement("Requête refusée"))
        assert donnees["message"] == "Requête refusée"

    def test_une_seule_ligne_par_enregistrement(self):
        """Un log multiligne casserait le parsing ligne par ligne."""
        from config.logging_config import FormateurJSON

        sortie = FormateurJSON().format(enregistrement("ligne1\nligne2"))
        assert "\n" not in sortie


# ---------------------------------------------------------------------------
# Identifiant de requête
# ---------------------------------------------------------------------------


class TestRequestId:
    """Corrélation des logs d'une même requête."""

    def test_format_identifiant(self):
        from middleware.request_id import generer_request_id

        rid = generer_request_id()
        assert rid.startswith("req_")
        assert len(rid) == 16

    def test_identifiants_uniques(self):
        from middleware.request_id import generer_request_id

        assert len({generer_request_id() for _ in range(200)}) == 200

    def test_contextvar_isole_par_defaut(self):
        from middleware.request_id import obtenir_request_id

        assert obtenir_request_id() is None

    def test_request_id_injecte_dans_les_logs(self):
        from middleware.request_id import request_id_var

        jeton = request_id_var.set("req_abc123456789")
        try:
            from config.logging_config import FiltreRequestId

            record = enregistrement()
            FiltreRequestId().filter(record)
            donnees = formater(record)
            assert donnees["request_id"] == "req_abc123456789"
        finally:
            request_id_var.reset(jeton)

    @pytest.mark.parametrize(
        "fourni,accepte",
        [
            ("req_valide123", True),
            ("mon-trace-id_42", True),
            ("avec espace", False),       # casserait le parsing
            ("saut\nligne", False),       # injection de fausse ligne de log
            ("a" * 100, False),           # longueur déraisonnable
        ],
    )
    def test_validation_identifiant_client(self, fourni, accepte):
        """Un identifiant fourni par le client finit dans les logs : il doit
        être validé pour éviter toute injection."""
        from middleware.request_id import MOTIF_ID_VALIDE

        assert bool(MOTIF_ID_VALIDE.match(fourni)) is accepte


# ---------------------------------------------------------------------------
# Absence de print()
# ---------------------------------------------------------------------------


class TestAbsenceDePrint:
    """L'énoncé demande de remplacer tous les print() par des logs."""

    def test_aucun_print_dans_le_traitement_des_requetes(self):
        """Aucun print() ne doit subsister dans le code applicatif.

        Deux usages restent légitimes et sont exclus :

        - ``main.py`` écrit sur ``stderr`` quand la configuration est invalide,
          car cela se produit avant que la journalisation ne soit utilisable ;
        - les fonctions ``main()`` des outils en ligne de commande, où écrire
          sur la sortie standard est précisément le comportement attendu.

        Le défaut visé par l'exercice concerne les ``print()`` de débogage
        dans le traitement des requêtes, où ils privent d'horodatage, de
        niveau et de ``request_id``.
        """
        from pathlib import Path

        racine = Path(__file__).resolve().parents[2] / "src" / "api"
        fautifs = []

        for fichier in racine.rglob("*.py"):
            lignes = fichier.read_text(encoding="utf-8").splitlines()
            dans_cli = False

            for numero, ligne in enumerate(lignes, 1):
                nettoyee = ligne.strip()

                # Suit l'entrée et la sortie d'une fonction main() CLI.
                if re.match(r"^def\s+main\s*\(", nettoyee):
                    dans_cli = True
                    continue
                if dans_cli and ligne and not ligne[0].isspace():
                    dans_cli = False

                if nettoyee.startswith("#") or not re.match(r"^print\s*\(", nettoyee):
                    continue
                if dans_cli:
                    continue
                if fichier.name == "main.py" and "stderr" in ligne:
                    continue

                fautifs.append(f"{fichier.relative_to(racine)}:{numero}")

        assert not fautifs, "print() restants : " + ", ".join(fautifs)
