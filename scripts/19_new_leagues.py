"""Extension à quatre nouveaux championnats : test avant toute intégration à l'application.

Championnats testés : Championship (E1), Eredivisie (N1), Liga Portugal (P1), Ligue 2 (F2), avec les
cinq grands championnats comme référence. Mêmes données (football-data.co.uk), mêmes variables et même
modèle que la production (régression logistique « sans cotes », hyperparamètres réglés sur les cinq grands
championnats, calibration par température). Le modèle est appris sur les neuf championnats ensemble
(chaque championnat garde sa variable indicatrice). Fenêtre glissante : chaque saison 2017-2025 est
prédite par un modèle appris sur les saisons antérieures seulement ; la température d'une saison est
apprise sur les prédictions hors échantillon des saisons antérieures.

Pour chaque championnat, walk-forward 2020-2024 et test final 2025/26 :
- précision et log loss du modèle et des bookmakers (Shin, cotes d'avant-match) ;
- écart de log loss modèle - bookmakers, intervalle à 95 % par rééchantillonnage apparié ;
- pronostics au seuil de 60 % (part des matchs, précision ; bookmakers à la même règle) ;
- paris « valeur » (modèle au moins 5 % au-dessus de la cote) : nombre et rendement, mise fixe.

Les tirs ne sont publiés pour Eredivisie, Liga Portugal et Ligue 2 qu'à partir de 2017/18 : avant, ces
variables sont remplacées par la moyenne du championnat (comme toute valeur manquante).
Aucun fichier de production n'est modifié : tables dans data/processed/exp_new_leagues/.

    python scripts/19_new_leagues.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg

NEW = {"E1": "Championship", "N1": "Eredivisie", "P1": "Liga Portugal", "F2": "Ligue 2"}
TOP5 = list(cfg.LEAGUES)
cfg.LEAGUES.update(NEW)                                    # avant d'importer les modules qui lisent la liste
for lg in NEW:
    cfg.FALLBACK_SLUGS.setdefault(lg, "indisponible")

from src.data import load_matches
from src.features import build_features, select_features
from src.models import Model, TemperatureScaler, load_params
from src.odds import implied_shin

OUT = cfg.PROCESSED_DIR / "exp_new_leagues"
OUT.mkdir(exist_ok=True)
SEASONS = list(range(2017, 2026))
WF, FT = list(range(2020, 2025)), [2025]
TH, EDGE = cfg.PICK_THRESHOLD, 0.05
rng = np.random.default_rng(cfg.SEED)


def data():
    path = OUT / "features.pkl"
    if path.exists():
        return pd.read_pickle(path)
    report = cfg.RESULTS_DIR / "data_report.csv"
    backup = report.read_bytes() if report.exists() else None
    matches = load_matches(verbose=True)
    if backup is not None:                                  # le rapport de données de production reste intact
        report.write_bytes(backup)
    feats = build_features(matches)
    feats.to_pickle(path)
    return feats


def predictions(feats):
    path = OUT / "oos.pkl"
    if path.exists():
        return pd.read_pickle(path)
    cols = select_features(feats.columns, with_odds=False, with_cluster=False)
    played = feats["y"].notna()
    parts = []
    for s in SEASONS:
        train = feats[played & (feats.season >= cfg.FIRST_SEASON + 1) & (feats.season < s)]
        test = feats[played & (feats.season == s) & feats["odds_h"].notna()]
        m = Model("logreg", load_params("logreg", "no_odds"), cols).fit(train)
        p = m.predict_proba(test)
        part = test[["match_id", "league", "season", "y", "odds_h", "odds_d", "odds_a"]].copy()
        part[["pH", "pD", "pA"]] = p
        parts.append(part)
        print(f"  saison {s}/{(s + 1) % 100:02d} : {len(train)} matchs d'entraînement, {len(test)} prédits", flush=True)
    oos = pd.concat(parts, ignore_index=True)
    # calibration par température apprise sur les saisons antérieures (comme en production)
    for s in SEASONS[3:]:
        prior, cur = oos.season < s, oos.season == s
        ts = TemperatureScaler().fit(oos.loc[prior, ["pH", "pD", "pA"]].to_numpy(), oos.loc[prior, "y"].to_numpy(int))
        oos.loc[cur, ["tH", "tD", "tA"]] = ts.transform(oos.loc[cur, ["pH", "pD", "pA"]].to_numpy())
    oos.to_pickle(path)
    return oos


def summary(oos):
    rows = []
    groups = {**{lg: [lg] for lg in NEW}, "4 nouveaux": list(NEW), **{lg: [lg] for lg in TOP5}, "5 grands": TOP5}
    for jeu, seasons in (("walk-forward 2020-2024", WF), ("test final 2025/26", FT), ("2020-2025", WF + FT)):
        for name, lgs in groups.items():
            d = oos[oos.season.isin(seasons) & oos.league.isin(lgs)]
            if d.empty:
                continue
            P = d[["tH", "tD", "tA"]].to_numpy()
            odds = d[["odds_h", "odds_d", "odds_a"]].to_numpy(float)
            B = implied_shin(odds)
            y = d.y.to_numpy(int)
            i = np.arange(len(y))
            ll_m, ll_b = -np.log(P[i, y]), -np.log(B[i, y])
            diff = ll_m - ll_b
            boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            pick, bpick = P.max(1) >= TH, B.max(1) >= TH
            edge = P * odds - 1
            k = edge.argmax(1)
            bet = edge[i, k] > EDGE
            ret = np.where(k[bet] == y[bet], odds[i[bet], k[bet]] - 1, -1)
            rows.append({"jeu": jeu, "championnat": cfg.LEAGUES.get(name, name), "matchs": len(y),
                         "precision": (P.argmax(1) == y).mean(), "precision_book": (B.argmax(1) == y).mean(),
                         "logloss": ll_m.mean(), "logloss_book": ll_b.mean(), "ecart_logloss": diff.mean(),
                         "ic95_bas": np.quantile(boots, .025), "ic95_haut": np.quantile(boots, .975),
                         "part_pronostics_60": pick.mean(), "precision_60": (P.argmax(1) == y)[pick].mean(),
                         "part_book_60": bpick.mean(), "precision_book_60": (B.argmax(1) == y)[bpick].mean(),
                         "pronostics_par_saison": pick.sum() / len(set(d.season)),
                         "paris_valeur": int(bet.sum()), "rendement_valeur": ret.mean() if len(ret) else np.nan,
                         "marge_book": ((1 / odds).sum(1) - 1).mean()})
    return pd.DataFrame(rows)


def main():
    feats = data()
    print(f"{len(feats)} matchs, {feats.league.nunique()} championnats")
    oos = predictions(feats)
    res = summary(oos)
    res.to_csv(cfg.RESULTS_DIR / "new_leagues_experiment.csv", index=False)
    pd.set_option("display.width", 250)
    show = res.copy()
    for c in ("precision", "precision_book", "part_pronostics_60", "precision_60", "part_book_60", "precision_book_60", "rendement_valeur", "marge_book"):
        show[c] = (show[c] * 100).round(1)
    for c in ("logloss", "logloss_book", "ecart_logloss", "ic95_bas", "ic95_haut"):
        show[c] = show[c].round(4)
    show["pronostics_par_saison"] = show["pronostics_par_saison"].round(0)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
