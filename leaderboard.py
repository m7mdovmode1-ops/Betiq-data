"""BetIQ leaderboard.

Reads every user's picks from Firestore, scores them against results_archive.json and
writes leaderboard.json with the current week and the all-time table.

Usage:
  python leaderboard.py                       # needs FIREBASE_SERVICE_ACCOUNT (key json as text)
  python leaderboard.py --picks-file p.json   # test with a saved list of picks
  python leaderboard.py --now 2026-12-13      # pretend today is this date (testing only)
"""
import argparse, hashlib, json, os, sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = 100                            # rows kept per table
MATCH_TOLERANCE = timedelta(days=3)  # a match can be moved a little after the pick was made


# ---------------------------------------------------------------- input
def to_dt(value):
    """Firestore gives datetimes, saved test files give ISO text. Always returns UTC."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def load_picks_firestore():
    import firebase_admin
    from firebase_admin import credentials, firestore
    raw = os.environ.get("FIREBASE_SERVICE_ACCOUNT")
    if not raw:
        sys.exit("FIREBASE_SERVICE_ACCOUNT is not set")
    firebase_admin.initialize_app(credentials.Certificate(json.loads(raw)))
    db = firestore.client()
    return [doc.to_dict() for doc in db.collection("picks").stream()]


def load_archive(path):
    if not os.path.exists(path):
        sys.exit(f"{path} not found - run predict.py first")
    index = {}
    for r in json.load(open(path, encoding="utf-8")):
        r["kick"] = to_dt(r["kickoff_utc"])
        index.setdefault((r["home"], r["away"]), []).append(r)
    return index


def find_result(index, pick):
    """The finished match for this pick: same teams, closest kickoff within the tolerance."""
    try:
        wanted = to_dt(pick["kickoff"])
        candidates = index.get((pick["home"], pick["away"]), [])
    except (KeyError, ValueError, TypeError):
        return None
    best = None
    for r in candidates:
        gap = abs(r["kick"] - wanted)
        if gap < MATCH_TOLERANCE and (best is None or gap < best[0]):
            best = (gap, r)
    return best[1] if best else None


# ---------------------------------------------------------------- scoring
def score_pick(pick, res):
    """Same rules as the app: winner 3 (+2 if the AI got it wrong), first goal 2, over 2.5 = 1.
    Returns (points, winner_was_right)."""
    h, a = res["home_goals"], res["away_goals"]
    points = 0
    actual = "H" if h > a else ("A" if h < a else "D")
    right = pick.get("result") == actual
    if right:
        points += 3
        if actual != pick.get("ai_result"):
            points += 2
    # the first scorer is only known when at most one team scored
    first = "N" if h == 0 and a == 0 else ("H" if a == 0 else ("A" if h == 0 else None))
    if first is not None and pick.get("first") == first:
        points += 2
    if pick.get("goals") == ("O" if h + a >= 3 else "U"):
        points += 1
    return points, right


# ---------------------------------------------------------------- main
def blank():
    return {"points": 0, "played": 0, "correct": 0}


def add(total, points, right):
    total["points"] += points
    total["played"] += 1
    total["correct"] += 1 if right else 0


def table(users, key):
    rows = []
    for u in users.values():
        if u[key]["played"] == 0:
            continue
        rows.append({"id": u["id"], "name": u["name"], **u[key]})
    rows.sort(key=lambda r: (-r["points"], -r["correct"], r["name"].lower()))
    return rows[:TOP]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks-file")
    ap.add_argument("--now")
    ap.add_argument("--archive", default=os.path.join(HERE, "results_archive.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "leaderboard.json"))
    args = ap.parse_args()

    now = to_dt(args.now) if args.now else datetime.now(timezone.utc)
    week_start = (now - timedelta(days=now.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0)
    week_end = week_start + timedelta(days=7)

    index = load_archive(args.archive)
    if args.picks_file:
        picks = json.load(open(args.picks_file, encoding="utf-8"))
    else:
        picks = load_picks_firestore()

    users, skipped = {}, 0
    for p in picks:
        try:
            uid = p["uid"]
            created = to_dt(p["createdAt"])
        except (KeyError, ValueError, TypeError):
            skipped += 1
            continue
        res = find_result(index, p)
        if res is None:
            continue                     # match not finished yet (or not in the archive)
        if created >= res["kick"]:
            skipped += 1                 # stamped by the server after kickoff: does not count
            continue
        points, right = score_pick(p, res)

        u = users.setdefault(uid, {
            "id": hashlib.sha256(uid.encode()).hexdigest()[:12],
            "name": "", "name_at": None, "all": blank(), "week": blank()})
        name = str(p.get("name", "")).strip()[:30] or "لاعب"
        if u["name_at"] is None or created > u["name_at"]:
            u["name"], u["name_at"] = name, created
        add(u["all"], points, right)
        if week_start <= res["kick"] < week_end:
            add(u["week"], points, right)

    out = {
        "updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "week_start": week_start.strftime("%Y-%m-%d"),
        "weekly": table(users, "week"),
        "alltime": table(users, "all"),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"wrote {args.out} - {len(out['alltime'])} players, "
          f"{len(out['weekly'])} this week, {skipped} picks ignored")


if __name__ == "__main__":
    main()
