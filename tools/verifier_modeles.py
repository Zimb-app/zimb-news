"""Veille des modèles gratuits d'OpenRouter utilisés par le worker (LLM_PROVIDER=openrouter).

Vérifie que les modèles de PREFERES_PRINCIPAL et PREFERES_TRI (variables du dépôt, sinon listes par défaut du
worker) sont toujours gratuits, compatibles (sortie structurée, contexte d'au moins 128 000 tokens) et sans
expiration dans les VEILLE_JOURS prochains jours (14 par défaut : la veille passe une fois par semaine, et le
worker écarte un modèle 7 jours avant son expiration).

Écrit un rapport Markdown (sortie standard, et --sortie) et, dans GitHub Actions, la sortie `probleme=true|false`
que le workflow check-free-models utilise pour ouvrir, mettre à jour ou fermer l'issue de veille.
Lecture seule du catalogue public d'OpenRouter : aucune clé n'est nécessaire.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "worker"))
import worker as w  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Veille des modèles gratuits OpenRouter du worker.")
    p.add_argument("--sortie", help="fichier Markdown du rapport")
    p.add_argument("--jours", type=int, default=int(os.environ.get("VEILLE_JOURS") or 14),
                   help="expiration jugée proche en deçà de ce nombre de jours (défaut 14)")
    args = p.parse_args()
    marge = dt.timedelta(days=args.jours)

    etats = w.etat_preferes(list(dict.fromkeys(w.PREFERES_PRINCIPAL + w.PREFERES_TRI)), marge)
    autres = {m: f for m, f in w.modeles_gratuits(marge).items() if m not in etats}
    probleme = any(etats.values())

    maintenant = dt.datetime.now(dt.timezone.utc)
    lignes = [f"Veille du {maintenant:%d/%m/%Y} : modèles gratuits d'OpenRouter retenus pour le worker "
              f"(mode actuel : `LLM_PROVIDER={w.LLM_PROVIDER}`).", ""]
    for nom, liste in (("PREFERES_PRINCIPAL", w.PREFERES_PRINCIPAL), ("PREFERES_TRI", w.PREFERES_TRI)):
        ok = [m for m in liste if etats[m] is None]
        lignes += [f"### {nom} : {len(ok)}/{len(liste)} utilisable(s)", "", "| Modèle | État |", "|---|---|"]
        lignes += [f"| `{m}` | {'utilisable' if etats[m] is None else 'à remplacer : ' + etats[m]} |" for m in liste]
        if not ok and nom == "PREFERES_PRINCIPAL":
            lignes += ["", "**Aucun modèle principal utilisable : en mode openrouter, le worker échoue à chaque passage.**"]
        elif not ok:
            lignes += ["", "Aucun modèle de tri utilisable : le tri passe par les modèles principaux."]
        lignes.append("")
    lignes += [f"### Autres modèles gratuits utilisables ({len(autres)})", ""]
    lignes += [f"- `{m}` : contexte {f.get('context_length'):,} tokens".replace(",", " ")
               + (f", expire le {f['expiration_date']}" if f.get("expiration_date") else "")
               for m, f in sorted(autres.items())] or ["- (aucun)"]
    lignes += ["", "Pour remplacer un modèle : le comparer aux autres (workflow `compare-models`, ou "
               "`python tools/compare_models.py`), puis régler les variables `PREFERES_PRINCIPAL` et "
               "`PREFERES_TRI` du dépôt (Settings → Secrets and variables → Actions → Variables). "
               "En cas d'urgence : `LLM_PROVIDER=anthropic`."]
    rapport = "\n".join(lignes)
    print(rapport)
    if args.sortie:
        Path(args.sortie).write_text(rapport + "\n", encoding="utf-8")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"probleme={'true' if probleme else 'false'}\n")
    w.log("Problème : " + (", ".join(f"{m} ({r})" for m, r in etats.items() if r) if probleme else "aucun"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
