# Undervisited Radar: rank the next Roblox breakout.
#
# Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
# /input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.
# At most 10 game ids, all with visits < 25,000, likeliest breakout first.
#
# Method (fitted on the kit's 12 public practice snapshots, whose
# breakouts are known; leave-one-case-out mean DCG 0.64, 10/12 cases
# pass at the 0.4 bar):
#
#   * A logistic model scores every eligible game. Its features are
#     spike-robust: daily counts are despiked (a day over 3x the median
#     of its neighbours is replaced by that median, because one-day
#     spikes fade within days), the recent level is the median of the
#     last 5 non-zero days, and growth is the log-linear slope of the
#     despiked series plus a median-based slope. Staying power enters
#     through favorites share and session length interacted with the
#     slope; new launches (<= 5 days of history) get their own
#     level/slope terms, since a 2-day-old game at ~1000 visits/day
#     behaves nothing like a 40-day-old game at the same level.
#   * The week type is read off the established games (>= 25,000
#     visits): their total daily visits drift up in viral weeks,
#     stay flat in normal weeks, and fall in weeks where nothing
#     breaks out. When that drift is under 0.93 the answer is the
#     empty list (in the practice set the no-breakout weeks drift
#     0.85-0.88 and every breakout week drifts 0.98 or more).
#   * List length follows the drift too: 3 picks when drift < 1.0
#     (quiet weeks have only 2-4 breakouts, and extra picks dilute
#     the score), 6 when drift < 1.2, 10 in viral weeks.
#
# Names, creators and ids carry no signal (the kit says they are
# drawn at random), so none of them is used. No network, no
# randomness: the same input always produces the same bytes.
# Pure standard library; runs in well under the 2-second cap.

import json
import math
import os
import statistics
import sys

# Logistic weights fitted on all 12 practice snapshots (lambda 2.0).
# W[0] is the intercept; MU/SD standardise the 20 features in order.
W = [-4.693342304835862, 0.49452338361570164, 0.38976510781201695,
     -0.06990583017253321, 0.5844775307495834, 0.15769069728600044,
     -0.03925358441783715, 0.26070805680868525, 0.2571798728523262,
     -0.10047475924277206, -0.40380746341031754, 0.26946679725168654,
     0.38715469474000863, -0.2511811529733477, -0.4408463834566375,
     -0.4451998123596896, 0.1249939361000453, -0.24759822718545985,
     -0.04703430786939956, 0.15428310647934265, 0.34028508289331877]
MU = [2.0238086779753592, 0.020387645056476673, 0.023289216611833186,
      0.009278487947273588, 0.0020149456116663102, 0.05234153314429662,
      0.0523256063504468, 1.3718150537634402, 3.5727746340272803,
      0.3750537634408602, 0.14365591397849461, 0.3625814304637606,
      0.008502815697569027, 1.4838540903476165, 1.6207305315253617,
      3.5005397248293693, 0.05352617694944812, 0.8522580645161282,
      0.38719566717509724, 0.011854905454206208]
SD = [0.6483456869515904, 0.08391410635873967, 0.1057309634557973,
      0.04869458650545844, 0.0041141437500581916, 0.10206561624490502,
      0.029315632385092414, 0.7252476449048622, 1.5817431155028097,
      0.48413679675243665, 0.35074049147124814, 0.9016764904708928,
      0.04636374678508251, 0.6806506148237383, 2.090330181235792,
      0.5710929919093934, 0.4648348605392443, 0.2876971381497669,
      0.3344148827511941, 0.33181924617341435]

GATE_DRIFT = 0.93   # below this, answer with the empty list
BANDS = ((1.0, 3), (1.2, 6), (float("inf"), 10))


def _med(values):
    return statistics.median(values) if values else 0.0


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _despike(daily):
    """Replace a day over 3x the median of its +-2 day neighbours."""
    out = list(daily)
    for i, v in enumerate(daily):
        neighbours = [daily[j] for j in range(max(0, i - 2), min(len(daily), i + 3)) if j != i]
        m = _med(neighbours)
        if m > 0 and v > 3 * m:
            out[i] = m
    return out


def _log_slope(values):
    """Log-linear OLS slope of the positive values, plus R^2."""
    xs = [i for i, v in enumerate(values) if v > 0]
    ys = [math.log(v) for v in values if v > 0]
    if len(xs) < 3:
        return 0.0, 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
    return slope, r2


def _features(game):
    daily0 = game.get("daily_visits") or []
    daily = _despike(daily0)
    nz = [v for v in daily if v > 0]
    idx = [i for i, v in enumerate(daily) if v > 0]
    lvl5 = _med(nz[-5:])
    lvl3 = _med(nz[-3:])
    slope, r2 = _log_slope(daily)
    slope7, _ = _log_slope(daily[-7:])
    med_slope = 0.0
    if len(nz) >= 6:
        med_slope = (math.log(max(_med(nz[-5:]), 1.0))
                     - math.log(max(_med(nz[:5]), 1.0))) / max(idx[-1] - idx[0], 1)
    prev = _med(nz[-8:-3]) if len(nz) >= 6 else lvl5
    visits = game.get("visits") or 0
    req = (100000 - visits) / 30.0
    fav = (game.get("favorites") or 0) / visits if visits else 0.0
    sess = game.get("avg_session_min") or 0.0
    spike = max(daily0) / max(_med(daily0), 1.0) if daily0 else 1.0
    new = 1.0 if len(nz) <= 5 else 0.0
    sl = _clamp(slope, 0.0, 0.4)
    return [
        math.log10(lvl5 + 1.0),
        _clamp(slope, -0.1, 0.4),
        _clamp(slope7, -0.1, 0.4),
        _clamp(med_slope, -0.1, 0.4),
        sl * max(fav, 0.0),
        sl * min(sess, 30.0) / 10.0,
        min(fav, 0.15),
        min(sess, 30.0) / 10.0,
        math.log(max(game.get("days_since_release") or 1, 1)),
        1.0 if (game.get("days_since_release") or 0) >= 60 else 0.0,
        new,
        new * math.log10(lvl5 + 1.0),
        new * sl,
        math.log10(req / max(lvl5, 1.0)),
        math.log(max(spike, 1.0)),
        math.log10(visits + 1.0),
        math.log(max(lvl3 / max(prev, 1.0), 0.2)),
        len(nz) / 14.0,
        r2,
        math.log(max(daily[-1] / max(lvl5, 1.0), 0.2)) if daily else 0.0,
    ]


def _score(game):
    feats = _features(game)
    z = W[0]
    for w, mu, sd, x in zip(W[1:], MU, SD, feats):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _drift(games):
    """Last-3-days over first-3-days total visits of established games."""
    established = [g for g in games if (g.get("visits") or 0) >= 25000]
    pool = established if len(established) >= 10 else games
    if not pool:
        return 1.0
    n = min(len(g.get("daily_visits") or []) for g in pool)
    if n < 2:
        return 1.0
    first = sum(sum((g.get("daily_visits") or [])[:3]) for g in pool)
    last = sum(sum((g.get("daily_visits") or [])[-3:]) for g in pool)
    return last / first if first > 0 else 1.0


def rank(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if (g.get("visits") or 0) < 25000]
    if not eligible:
        return []
    drift = _drift(games)
    if drift < GATE_DRIFT:
        return []
    limit = 10
    for bound, size in BANDS:
        if drift < bound:
            limit = size
            break
    scored = sorted(eligible, key=_score, reverse=True)
    return [g["id"] for g in scored[:limit]]


def _process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = {"ranked": rank(snapshot)}
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")


def _has_cases(path):
    try:
        return any(f.endswith(".in") for f in os.listdir(path))
    except OSError:
        return False


def main(argv):
    if len(argv) >= 3:
        _process(argv[1], argv[2])
        return 0
    # The grader mounts one case at /input/<id>.in and collects
    # /output/<id>.out. Prefer whichever input directory actually
    # holds cases, so a stray empty /output in the environment can
    # never divert a local run into the wrong place.
    if _has_cases("/input"):
        in_dir, out_dir = "/input", "/output"
    elif _has_cases("input"):
        in_dir, out_dir = "input", "output"
    else:
        in_dir, out_dir = "/input", "/output"
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return 0
    for name in names:
        case = name[:-3]
        _process(os.path.join(in_dir, name), os.path.join(out_dir, case + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
