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

HALF_LIFE_DAYS = 240
PRIOR = 4.0
WINDOW_DAYS = 7
RESULTS_DAYS = 21  # finished matches published so the app can score the user's picks

# Logistic recalibration (intercept, slope) per market, fitted on earlier matches and
# checked on later ones. A market that is not listed is used as the model gives it.
CAL = {
    "over25": (0.132, 0.395), "btts": (0.196, 0.492),
    "over15": (0.830, 0.387), "over35": (-0.259, 0.575),
    "cs_home": (-0.331, 0.727), "cs_away": (-0.200, 0.924),
}


def calibrate(p, kind):
    if kind not in CAL:
        return p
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
        code, season = key.split("_")[0], int(key.split("_")[1])
        for m in ms:
            rows.append(dict(
                league=code, season=season,
                date=datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00")).replace(tzinfo=None),
                status=m["status"], md=m["matchday"],
                home=m["homeTeam"]["shortName"], away=m["awayTeam"]["shortName"],
                home_crest=m["homeTeam"].get("crest"), away_crest=m["awayTeam"].get("crest"),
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


def predict(model, home, away, maxg=10, cal=True):
    if home not in model["att"] or away not in model["att"]:
        return None
    lh = model["mu_h"] * model["att"][home] * model["dfn"][away]
    la = model["mu_a"] * model["att"][away] * model["dfn"][home]
    ph = [math.exp(-lh) * lh ** k / math.factorial(k) for k in range(maxg)]
    pa = [math.exp(-la) * la ** k / math.factorial(k) for k in range(maxg)]
    H = D = A = o15 = o25 = o35 = btts = cs_h = cs_a = 0.0
    scores = []
    for i in range(maxg):
        for j in range(maxg):
            p = ph[i] * pa[j]
            if i > j: H += p
            elif i == j: D += p
            else: A += p
            if i + j > 1: o15 += p
            if i + j > 2: o25 += p
            if i + j > 3: o35 += p
            if i > 0 and j > 0: btts += p
            if j == 0: cs_h += p   # home clean sheet = away scores 0
            if i == 0: cs_a += p   # away clean sheet = home scores 0
            scores.append((p, i, j))
    s = H + D + A
    scores.sort(reverse=True)
    tot = lh + la
    any_goal = 1 - math.exp(-tot)
    out = dict(
        home=H / s, draw=D / s, away=A / s, xg_home=lh, xg_away=la,
        likely_score=f"{scores[0][1]}-{scores[0][2]}",
        top_scores=[(f"{i}-{j}", p / s) for p, i, j in scores[:3]],
        over15=o15 / s, over25=o25 / s, over35=o35 / s, btts=btts / s,
        cs_home=cs_h / s, cs_away=cs_a / s,
        first_home=lh / tot * any_goal, first_away=la / tot * any_goal, no_goal=math.exp(-tot),
        dc_1x=(H + D) / s, dc_x2=(D + A) / s, dc_12=(H + A) / s)
    if cal:
        for k in ("over15", "over25", "over35", "btts", "cs_home", "cs_away"):
            out[k] = calibrate(out[k], k)
    return out


# ---------------------------------------------------------------- team context
def form_string(team, finished, n=5):
    mine = [r for r in finished if team in (r["home"], r["away"])]
    mine.sort(key=lambda r: r["date"], reverse=True)
    letters = []
    for r in mine[:n]:
        gf, ga = (r["hg"], r["ag"]) if r["home"] == team else (r["ag"], r["hg"])
        letters.append("W" if gf > ga else ("D" if gf == ga else "L"))
    return "".join(letters)


def build_table(finished_season):
    t = {}
    for r in finished_season:
        for team, gf, ga in ((r["home"], r["hg"], r["ag"]), (r["away"], r["ag"], r["hg"])):
            x = t.setdefault(team, dict(played=0, pts=0, gf=0, ga=0))
            x["played"] += 1; x["gf"] += gf; x["ga"] += ga
            x["pts"] += 3 if gf > ga else (1 if gf == ga else 0)
    order = sorted(t, key=lambda k: (-t[k]["pts"], -(t[k]["gf"] - t[k]["ga"]), -t[k]["gf"]))
    for pos, k in enumerate(order, 1):
        t[k]["pos"] = pos
        t[k]["gd"] = t[k]["gf"] - t[k]["ga"]
    return t


def table_entry(table, team):
    x = table.get(team)
    if not x:
        return None
    return {"pos": x["pos"], "pts": x["pts"], "played": x["played"], "gd": x["gd"]}


# ---------------------------------------------------------------- selection
def pick_important(model, fixtures, n):
    """Mix of 'big teams' and 'balanced clashes between strong teams'.
    score = S * (0.5 + 0.5 * C); each team appears at most once in the window."""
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
def r3(x):
    return round(x, 3)


def update_archive(path, results):
    """Keeps every finished result we have ever seen, so the leaderboard can still score
    a pick after predictions.json has dropped the match (it only keeps the last weeks)."""
    old = []
    if os.path.exists(path):
        try:
            old = json.load(open(path, encoding="utf-8"))
        except ValueError:
            old = []
    keep = ("league", "kickoff_utc", "home", "away", "home_goals", "away_goals")
    merged = {}
    for r in old + results:
        merged[(r["league"], r["kickoff_utc"], r["home"], r["away"])] = {k: r[k] for k in keep}
    rows = sorted(merged.values(), key=lambda r: r["kickoff_utc"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local")
    ap.add_argument("--now")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "predictions.json"))
    ap.add_argument("--archive", default=os.path.join(HERE, "results_archive.json"))
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(timezone.utc).replace(tzinfo=None)
    cur_season = season_years(now)[1]

    if args.local:
        data = json.load(open(args.local, encoding="utf-8"))
    else:
        data = fetch_all(list(cfg), season_years(now))
    rows = flatten(data)

    out = {"updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "leagues": [], "results": []}
    for code, c in cfg.items():
        ms = [r for r in rows if r["league"] == code]
        done = [r for r in ms if r["status"] == "FINISHED" and r["hg"] is not None and r["date"] < now]
        window = [r for r in ms if r["status"] in ("TIMED", "SCHEDULED")
                  and now <= r["date"] <= now + timedelta(days=WINDOW_DAYS)]
        for r in done:
            if r["date"] >= now - timedelta(days=RESULTS_DAYS):
                out["results"].append({
                    "league": code, "kickoff_utc": r["date"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "home": r["home"], "away": r["away"],
                    "logo_home": r["home_crest"], "logo_away": r["away_crest"],
                    "home_goals": r["hg"], "away_goals": r["ag"]})
        if len(done) < 100:
            print(f"{code}: not enough history ({len(done)}), skipped", file=sys.stderr)
            continue
        model = fit(done, now)
        table = build_table([r for r in done if r["season"] == cur_season])
        picks = pick_important(model, window, c["matches"])
        matches = []
        for _, r, p in picks:
            matches.append({
                "kickoff_utc": r["date"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "home": r["home"], "away": r["away"],
                "logo_home": r["home_crest"], "logo_away": r["away_crest"],
                "prob_home": r3(p["home"]), "prob_draw": r3(p["draw"]), "prob_away": r3(p["away"]),
                "xg_home": round(p["xg_home"], 2), "xg_away": round(p["xg_away"], 2),
                "likely_score": p["likely_score"],
                "prob_over25": r3(p["over25"]), "prob_btts": r3(p["btts"]),
                "prob_over15": r3(p["over15"]), "prob_over35": r3(p["over35"]),
                "prob_cs_home": r3(p["cs_home"]), "prob_cs_away": r3(p["cs_away"]),
                "prob_first_home": r3(p["first_home"]), "prob_first_away": r3(p["first_away"]),
                "prob_no_goal": r3(p["no_goal"]),
                "prob_1x": r3(p["dc_1x"]), "prob_x2": r3(p["dc_x2"]), "prob_12": r3(p["dc_12"]),
                "top_scores": [{"score": s, "prob": r3(pr)} for s, pr in p["top_scores"]],
                "form_home": form_string(r["home"], done), "form_away": form_string(r["away"], done),
                "table_home": table_entry(table, r["home"]), "table_away": table_entry(table, r["away"]),
            })
        out["leagues"].append({"code": code, "name": c["name"], "matches": matches})

    total = update_archive(args.archive, out["results"])
    print("archive has", total, "results")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", args.out, "-", sum(len(l["matches"]) for l in out["leagues"]), "matches")


if __name__ == "__main__":
    main()
