"""Fusionne deux versions du journal de suivi du site (results/predictions_log_public.csv).

Utilisé par le déploiement automatique (.github/workflows/site.yml) quand deux exécutions se chevauchent :
chacune a ajouté ses prédictions au journal, et Git ne sait pas fusionner ces deux ajouts au même endroit.
Règle du journal : une ligne par match (championnat, date, équipes), la prédiction la plus récente gagne.

    python scripts/merge_log.py <version distante> <version locale> <sortie>
"""
import sys
from pathlib import Path

import pandas as pd

KEY = ["league", "Date", "HomeTeam", "AwayTeam"]


def merge(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths if p.exists() and p.stat().st_size]
    if not frames:
        raise SystemExit("aucun journal à fusionner")
    log = pd.concat(frames, ignore_index=True)
    # tri stable par heure de calcul : à heure égale, la version locale (lue en dernier) l'emporte
    log = log.sort_values("generated", kind="mergesort").drop_duplicates(KEY, keep="last")
    return log.sort_values(["generated", "Date", "league", "HomeTeam"], kind="mergesort")


if __name__ == "__main__":
    *sources, out = map(Path, sys.argv[1:])
    log = merge(sources)
    log.to_csv(out, index=False)
    print(f"journal fusionné : {len(log)} matchs")
