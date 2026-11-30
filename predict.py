"""BetIQ prediction engine.

Usage:
  python predict.py                      # fetch from football-data.org (needs FD_KEY), write predictions.json
  python predict.py --local matches.json # use a saved file instead of the API (for testing)
  python predict.py --now 2026-11-30     # pretend today is this date (testing only)
"""
import argparse, json, math, os, sys, time
from datetime import datetime, timedelta, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://api.football-data.org/v4/competitions/{code}/matches"

# model settings chosen from the backtest (see notes)
HALF_LIFE_DAYS = 240
PRIOR = 4.0
WINDOW_DAYS = 7

# Over 2.5 / both-teams-to-score: the raw Poisson numbers were too extreme in the backtest,
# so they are pulled toward the average with a logistic recalibration (intercept, slope),
# fitted on Dec 2025 - Jun 2026 matches and checked on Jul 2026 onwards.
CAL = {"over25": (0.132, 0.395), "btts": (0.196, 0.492)}


def calibrate(p, kind):
    a, b = CAL[kind]
    p = min(max(p, 1e-4), 1 - 1e-4)
    z = a + b * math.log(p / (1 - p))
    return 1 / (1 + math.exp(-z))


# ---------------------------------------------------------------- data
def season_years(now):
    start = now.year if now.month >= 7 else now.year - 1
    return [start - 1, start]


def fetch_all(codes, years):
    import requests
    key = os.environ.get("FD_KEY")
    if not key:
        sys.exit("FD_KEY is not set")
    data = {}
    for code in codes:
        for y in years:
            r = requests.get(API.format(code=code), headers={"X-Auth-Token": key},
                             params={"season": y}, timeout=60)
            if r.status_code != 200:
                print(f"{code} {y} failed: {r.status_code}", file=sys.stderr)
            else:
                data[f"{code}_{y}"] = r.json()["matches"]
            time.sleep(7)  # free tier: 10 requests/minute
    return data


def flatten(data):
    rows = []
    for key, ms in data.items():
        code = key.split("_")[0]
        for m in ms:
            rows.append(dict(
                league=code,
                date=datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00")).replace(tzinfo=None),
                status=m["status"], md=m["matchday"],
                home=m["homeTeam"]["shortName"], away=m["awayTeam"]["shortName"],
                hg=m["score"]["fullTime"]["home"], ag=m["score"]["fullTime"]["away"]))
    return rows


# ---------------------------------------------------------------- model
def fit(train, now, half_life=HALF_LIFE_DAYS, prior=PRIOR, iters=15):
    w = np.array([0.5 ** ((now - r["date"]).days / half_life) for r in train])
    hg = np.array([r["hg"] for r in train], float)
    ag = np.array([r["ag"] for r in train], float)
    mu_h = (w * hg).sum() / w.sum()
    mu_a = (w * ag).sum() / w.sum()
    teams = sorted({r["home"] for r in train} | {r["away"] for r in train})
    ix = {t: i for i, t in enumerate(teams)}
    hi = np.array([ix[r["home"]] for r in train])
    ai = np.array([ix[r["away"]] for r in train])
    att = np.ones(len(teams))
    dfn = np.ones(len(teams))
    for _ in range(iters):
        num = np.zeros(len(teams)); den = np.zeros(len(teams))
        np.add.at(num, hi, w * hg); np.add.at(den, hi, w * mu_h * dfn[ai])
        np.add.at(num, ai, w * ag); np.add.at(den, ai, w * mu_a * dfn[hi])
        att = (num + prior) / (den + prior)
        num = np.zeros(len(teams)); den = np.zeros(len(teams))
        np.add.at(num, ai, w * hg); np.add.at(den, ai, w * mu_h * att[hi])
        np.add.at(num, hi, w * ag); np.add.at(den, hi, w * mu_a * att[ai])
        dfn = (num + prior) / (den + prior)
    return dict(mu_h=mu_h, mu_a=mu_a, att=dict(zip(teams, att)), dfn=dict(zip(teams, dfn)))


def predict(model, home, away, maxg=9):
    if home not in model["att"] or away not in model["att"]:
        return None
    lh = model["mu_h"] * model["att"][home] * model["dfn"][away]
    la = model["mu_a"] * model["att"][away] * model["dfn"][home]
    ph = [math.exp(-lh) * lh ** k / math.factorial(k) for k in range(maxg)]
    pa = [math.exp(-la) * la ** k / math.factorial(k) for k in range(maxg)]
    H = D = A = over25 = btts = 0.0
    best = (0, 0, -1.0)
    for i in range(maxg):
        for j in range(maxg):
            p = ph[i] * pa[j]
            if i > j: H += p
            elif i == j: D += p
            else: A += p
            if i + j > 2: over25 += p
            if i > 0 and j > 0: btts += p
            if p > best[2]: best = (i, j, p)
    s = H + D + A
    return dict(home=H / s, draw=D / s, away=A / s, xg_home=lh, xg_away=la,
                likely_score=f"{best[0]}-{best[1]}",
                over25=calibrate(over25 / s, "over25"), btts=calibrate(btts / s, "btts"))


# ---------------------------------------------------------------- selection
def pick_important(model, fixtures, n):
    """Mix of 'big teams' and 'balanced clashes between strong teams'.
    score = S * (0.5 + 0.5 * C)
      S = average strength of the two teams (relative to the league's strongest)
      C = closeness of the match (1 = even, 0 = one-sided)
    Each team appears at most once (its earliest fixture in the window)."""
    strength = {t: model["att"][t] / model["dfn"][t] for t in model["att"]}
    top = max(strength.values())
    seen, candidates = set(), []
    for r in sorted(fixtures, key=lambda r: r["date"]):
        if r["home"] in seen or r["away"] in seen:
            continue
        p = predict(model, r["home"], r["away"])
        if p is None:
            continue
        seen.update([r["home"], r["away"]])
        S = (strength[r["home"]] + strength[r["away"]]) / 2 / top
        C = 1 - abs(p["home"] - p["away"])
        candidates.append((S * (0.5 + 0.5 * C), r, p))
    candidates.sort(key=lambda x: -x[0])
    return candidates[:n]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local")
    ap.add_argument("--now")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "predictions.json"))
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(timezone.utc).replace(tzinfo=None)

    if args.local:
        data = json.load(open(args.local, encoding="utf-8"))
    else:
        data = fetch_all(list(cfg), season_years(now))
    rows = flatten(data)

    out = {"updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "leagues": []}
    for code, c in cfg.items():
        ms = [r for r in rows if r["league"] == code]
        done = [r for r in ms if r["status"] == "FINISHED" and r["hg"] is not None and r["date"] < now]
        window = [r for r in ms if r["status"] in ("TIMED", "SCHEDULED")
                  and now <= r["date"] <= now + timedelta(days=WINDOW_DAYS)]
        if len(done) < 100:
            print(f"{code}: not enough history ({len(done)}), skipped", file=sys.stderr)
            continue
        model = fit(done, now)
        picks = pick_important(model, window, c["matches"])
        out["leagues"].append({
            "code": code, "name": c["name"],
            "matches": [{
                "kickoff_utc": r["date"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "home": r["home"], "away": r["away"],
                "prob_home": round(p["home"], 3), "prob_draw": round(p["draw"], 3),
                "prob_away": round(p["away"], 3),
                "xg_home": round(p["xg_home"], 2), "xg_away": round(p["xg_away"], 2),
                "likely_score": p["likely_score"],
                "prob_over25": round(p["over25"], 3), "prob_btts": round(p["btts"], 3),
            } for _, r, p in picks]})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", args.out, "-", sum(len(l["matches"]) for l in out["leagues"]), "matches")


if __name__ == "__main__":
    main()
