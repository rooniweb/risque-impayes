"""Journal des expériences : une ligne JSON par exécution du pipeline (resultats/experiences.jsonl).

Volontairement simple (aucun serveur) : date, commit git, empreinte des données, paramètres et métriques.
Chaque ligne permet de retrouver avec quel code et quelles données un résultat a été obtenu.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def empreinte_fichier(chemin: Path) -> str:
    """SHA-256 du contenu, fins de ligne normalisées (le résultat ne dépend pas du système d'exploitation)."""
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc.replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def commit_git(racine: Path) -> str | None:
    try:
        sortie = subprocess.run(["git", "-C", str(racine), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=5, check=True)
        etat = subprocess.run(["git", "-C", str(racine), "status", "--porcelain", "--", "src"],
                              capture_output=True, text=True, timeout=5, check=True)
        return sortie.stdout.strip() + ("+modifs" if etat.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def journaliser(chemin: Path, entree: dict) -> dict:
    entree = {"horodatage": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entree}
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entree, ensure_ascii=False) + "\n")
    return entree


def lire(chemin: Path) -> list[dict]:
    if not chemin.exists():
        return []
    return [json.loads(l) for l in chemin.read_text(encoding="utf-8").splitlines() if l.strip()]
