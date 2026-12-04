"""Étape 20 : modèle de production sur sept championnats (cinq grands + Eredivisie + Liga Portugal).

Même chaîne que l'étape 16 (régression logistique « sans cotes », clustering, enjeu, calibration par
température), appliquée à l'historique des sept championnats de config.LEAGUES :
1. prédictions hors échantillon saison par saison (2017/18 -> 2025/26), chaque saison prédite par un modèle
   appris sur les saisons antérieures, clustering réajusté sur ces mêmes saisons ;
2. contrôle : précision et log loss par championnat (calibration apprise sur les saisons antérieures),
   comparées aux bookmakers ; les cinq grands doivent rester au niveau du modèle précédent ;
3. sauvegarde de models/best_pipeline.joblib (le modèle cinq championnats est conservé sous
   best_pipeline_5leagues.joblib).

Les tables de recherche (data/processed/features.pkl, folds/, oos/) ne sont pas touchées : elles restent
celles des cinq grands, sur lesquelles toutes les étapes précédentes ont été menées.

    python scripts/20_retrain_seven_leagues.py
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

import config as cfg
from src.clustering import add_cluster_features, load_k
from src.data import load_matches
from src.elo import load_elo_params
from src.features import build_features, select_features
from src.folds import split
from src.models import Model, TemperatureScaler, load_params
from src.odds import implied_shin
from src.pipeline import MatchPredictor
from src.stakes import build_stakes

OUT = cfg.PROCESSED_DIR / "prod_7"
OUT.mkdir(exist_ok=True)
KEY = "no_odds|logreg|raw"

matches = load_matches(verbose=True)
matches.to_pickle(cfg.PROCESSED_DIR / "matches.pkl")          # historique de l'application : sept championnats
elo = load_elo_params()
feats = build_features(matches, elo)
stakes = build_stakes(matches)
full = feats.merge(stakes, on="match_id", how="left")

parts = []
for season in cfg.TUNING_SEASONS + cfg.WALK_FORWARD_SEASONS + [cfg.FINAL_TEST_SEASON]:
    fold, _ = add_cluster_features(full, (full.season < season).to_numpy(), k=load_k())
    train, test = split(fold, season)
    cols = select_features(fold.columns)
    p = Model("logreg", load_params("logreg"), cols).fit(train).predict_proba(test)
    part = test[["match_id", "league", "season", "y", "odds_h", "odds_d", "odds_a"]].copy()
    part[[f"{KEY}|H", f"{KEY}|D", f"{KEY}|A"]] = p
    parts.append(part)
    print(f"saison {cfg.season_label(season)} : {len(train)} matchs d'entraînement, {len(test)} prédits", flush=True)
oos = pd.concat(parts, ignore_index=True)
oos.to_pickle(OUT / "oos.pkl")

# Contrôle par championnat (calibration apprise sur les saisons antérieures, comme en production)
cal = []
for s in cfg.WALK_FORWARD_SEASONS + [cfg.FINAL_TEST_SEASON]:
    prior, cur = oos[oos.season < s], oos[oos.season == s].copy()
    raw = lambda d: d[[f"{KEY}|H", f"{KEY}|D", f"{KEY}|A"]].to_numpy()
    cur[["pH", "pD", "pA"]] = TemperatureScaler().fit(raw(prior), prior.y.to_numpy(int)).transform(raw(cur))
    cal.append(cur)
cal = pd.concat(cal, ignore_index=True)
rows = []
for period, seasons in (("walk-forward 2020-2024", cfg.WALK_FORWARD_SEASONS), ("2025/26", [cfg.FINAL_TEST_SEASON])):
    for name, lgs in [(cfg.LEAGUES[l], [l]) for l in cfg.LEAGUES] + [("5 grands", cfg.TOP5), ("7 championnats", list(cfg.LEAGUES))]:
        d = cal[cal.season.isin(seasons) & cal.league.isin(lgs)]
        P, y = d[["pH", "pD", "pA"]].to_numpy(), d.y.to_numpy(int)
        B = implied_shin(d[["odds_h", "odds_d", "odds_a"]].to_numpy(float))
        i = np.arange(len(y))
        pick, bpick = P.max(1) >= cfg.PICK_THRESHOLD, B.max(1) >= cfg.PICK_THRESHOLD
        rows.append({"période": period, "championnat": name, "n": len(y),
                     "précision": (P.argmax(1) == y).mean(), "précision_book": (B.argmax(1) == y).mean(),
                     "logloss": -np.log(P[i, y]).mean(), "logloss_book": -np.log(B[i, y]).mean(),
                     "part_60": pick.mean(), "précision_60": (P.argmax(1) == y)[pick].mean(),
                     "précision_book_60": (B.argmax(1) == y)[bpick].mean()})
res = pd.DataFrame(rows)
res.to_csv(cfg.RESULTS_DIR / "seven_leagues_production.csv", index=False)
pd.set_option("display.width", 220)
print(res.to_string(index=False, float_format="%.4f"))

path, keep = cfg.MODELS_DIR / "best_pipeline.joblib", cfg.MODELS_DIR / "best_pipeline_5leagues.joblib"
if not keep.exists():
    shutil.copy(path, keep)
predictor = MatchPredictor("no_odds|logreg|temp").fit(feats, oos, elo, stakes=stakes)
joblib.dump(predictor, path, compress=3)
print(f"Modèle sauvegardé : {path.name} ({len(predictor.features)} variables, {predictor.n_train} matchs ; "
      f"ancien conservé : {keep.name})")
