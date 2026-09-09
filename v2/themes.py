"""
Manual topic -> theme mapping + aggregation.

Reads rebuild_out/reviews_*.csv and filtered_*.csv (from rebuild.py) and writes
one internally consistent set of results the case study can be built on.

The maps below are a human reading of each app's BERTopic output (topic_info_*.csv
+ topics_*.json), not an automatic assignment. -1 and low-value clusters
(non-English, "zero stars" rating-meta) fall through to "Unclustered".
"""
import os, json, csv
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "rebuild_out")
DIST = os.path.join(ROOT, "site_data")
os.makedirs(DIST, exist_ok=True)

PIVOTS = {"Tinder": "2023-02-01", "Bumble": "2024-05-01"}  # Hinge: no pivot marker

THEME_MAP = {
 "Tinder": {
  0:"General Grievance", 1:"General Dating & Brand", 2:"Account Bans", 3:"Account Bans",
  4:"Monetisation", 5:"Monetisation", 6:"Verification Issues", 7:"Matching & Messaging",
  8:"Location & Distance", 9:"Monetisation", 10:"Monetisation", 11:"Monetisation",
  12:"Fake Profiles & Bots", 13:"Fake Profiles & Bots", 14:"Technical Bugs",
  15:"General Dating & Brand", 16:"Verification Issues", 17:"Verification Issues",
  18:"Gender & Trans Issues", 19:"Monetisation", 20:"Unclustered", 21:"Account Bans",
  22:"Account Bans", 23:"Technical Bugs", 24:"Account Bans", 25:"Verification Issues",
  26:"Swiping Mechanics", 27:"Technical Bugs", 28:"Matching & Messaging", 29:"Account Bans",
  30:"Account Bans", 31:"Technical Bugs", 32:"Monetisation", 33:"Monetisation",
  34:"Unclustered", 35:"Swiping Mechanics", 36:"Relationship Type & Filters",
  37:"Technical Bugs", 38:"Unclustered", 39:"Account Bans", 40:"Verification Issues",
  41:"Monetisation", 42:"Gender & Trans Issues", 43:"Fake Profiles & Bots",
  44:"Account Bans", 45:"Account Bans", 46:"Technical Bugs", 47:"Swiping Mechanics",
  48:"Gender & Trans Issues", 49:"Fake Profiles & Bots", 50:"Fake Profiles & Bots",
  51:"Gender & Trans Issues", 52:"Monetisation", 53:"Monetisation", 54:"Customer Support",
  55:"Technical Bugs", 56:"Verification Issues",
 },
 "Bumble": {
  0:"General Dating & Brand", 1:"Monetisation", 2:"Monetisation", 3:"Swiping Mechanics",
  4:"General Dating & Brand", 5:"Monetisation", 6:"Verification Issues", 7:"Verification Issues",
  8:"Account Bans", 9:"Women's Experience", 10:"Competitor Comparisons", 11:"Account Bans",
  12:"Matching & Messaging", 13:"Location & Distance", 14:"Account Bans",
  15:"Fake Profiles & Bots", 16:"Success Stories", 17:"Women's Experience",
  18:"Monetisation", 19:"Monetisation", 20:"Monetisation", 21:"Technical Bugs",
  22:"Fake Profiles & Bots", 23:"Matching & Messaging", 24:"Technical Bugs",
  25:"Relationship Type & Filters", 26:"Verification Issues", 27:"Monetisation",
  28:"Gender & Trans Issues", 29:"Unclustered", 30:"Bumble BFF", 31:"Monetisation",
  32:"Competitor Comparisons", 33:"Matching & Messaging", 34:"Technical Bugs",
  35:"Technical Bugs", 36:"Ads", 37:"Monetisation", 38:"Technical Bugs",
  39:"Relationship Type & Filters", 40:"Monetisation", 41:"Monetisation",
  42:"Verification Issues", 43:"Matching & Messaging",
 },
 "Hinge": {
  0:"General Dating & Brand", 1:"Account Bans", 2:"Account Bans", 3:"Verification Issues",
  4:"General Dating & Brand", 5:"Matching & Messaging", 6:"Designed to Be Deleted",
  7:"Likes & Daily Limits", 8:"Fake Profiles & Bots", 9:"Monetisation", 10:"Monetisation",
  11:"Account Bans", 12:"Competitor Comparisons", 13:"Location & Distance",
  14:"Gender & Trans Issues", 15:"Verification Issues", 16:"Matching & Messaging",
  17:"Success Stories", 18:"Technical Bugs", 19:"Likes & Daily Limits",
  20:"Matching & Messaging", 21:"Relationship Type & Filters", 22:"Gender & Trans Issues",
  23:"Technical Bugs", 24:"Relationship Type & Filters", 25:"Account Bans",
  26:"Matching & Messaging", 27:"Matching & Messaging", 28:"Competitor Comparisons",
  29:"Relationship Type & Filters", 30:"Likes & Daily Limits", 31:"Fake Profiles & Bots",
 },
}

APPS = ["Tinder", "Bumble", "Hinge"]

def pick_examples(sub, k=8):
    """A spread of example reviews: worst, best, and a few mid, de-duplicated."""
    sub = sub.dropna(subset=["content"]).copy()
    sub["content"] = sub["content"].str.strip()
    sub = sub[sub["content"].str.len() > 60]
    sub = sub.drop_duplicates(subset="content")
    if len(sub) == 0:
        return []
    s = sub.sort_values("sentiment")
    picks = pd.concat([s.head(3), s.tail(3),
                       s.iloc[[len(s)//2]] if len(s) > 6 else s.head(0)])
    picks = picks.drop_duplicates(subset="content")
    return [
        {"stars": int(r.score), "sentiment": round(float(r.sentiment), 3),
         "text": r.content[:600]}
        for r in picks.itertuples()
    ][:k]

def main():
    theme_rows, agg_rows, slices = [], [], {}
    app_summary, monthly, stars = {}, {}, {}

    for app in APPS:
        rv = pd.read_csv(os.path.join(OUT, f"reviews_{app}.csv"), parse_dates=["at"])
        ti = pd.read_csv(os.path.join(OUT, f"topic_info_{app}.csv"))
        name_by_id = dict(zip(ti["Topic"], ti["Name"]))
        m = THEME_MAP[app]
        rv["theme"] = rv["topic_id"].map(lambda t: m.get(int(t), "Unclustered")
                                         if t != -1 else "Unclustered")

        # transparency: topic -> theme table
        for tid, cnt in rv["topic_id"].value_counts().items():
            theme_rows.append({
                "app": app, "topic_id": int(tid),
                "topic_name": name_by_id.get(tid, ""),
                "n": int(cnt),
                "theme": "Unclustered" if tid == -1 else m.get(int(tid), "Unclustered"),
            })

        total = len(rv)
        g = rv.groupby("theme").agg(
            n=("theme", "size"),
            mean_sentiment=("sentiment", "mean"),
            mean_star=("score", "mean"),
        ).reset_index()
        g["pct_of_app"] = (g["n"] / total * 100)
        g["app"] = app
        for r in g.sort_values("n", ascending=False).itertuples():
            agg_rows.append({
                "app": app, "theme": r.theme, "n": int(r.n),
                "pct_of_app": round(float(r.pct_of_app), 2),
                "mean_sentiment": round(float(r.mean_sentiment), 3),
                "mean_star": round(float(r.mean_star), 3),
            })

        app_summary[app] = {
            "reviews": int(total),
            "mean_sentiment": round(float(rv["sentiment"].mean()), 3),
            "mean_star": round(float(rv["score"].mean()), 3),
            "one_star_pct": round(float((rv["score"] == 1).mean() * 100), 1),
            "median_star": int(rv["score"].median()),
            "clustered_pct": round(float((rv["theme"] != "Unclustered").mean() * 100), 1),
            "date_min": str(rv["at"].min().date()),
            "date_max": str(rv["at"].max().date()),
        }

        # monthly volume from the full filtered set
        fl = pd.read_csv(os.path.join(OUT, f"filtered_{app}.csv"), parse_dates=["at"])
        mo = (fl.set_index("at").resample("MS").size())
        monthly[app] = [{"month": d.strftime("%Y-%m"), "n": int(v)} for d, v in mo.items()]

        stars[app] = {str(s): int((rv["score"] == s).sum()) for s in range(1, 6)}

        # named slices with quotes
        for theme in ["Designed to Be Deleted", "Success Stories", "Women's Experience",
                      "Bumble BFF", "Competitor Comparisons"]:
            sub = rv[rv["theme"] == theme]
            if len(sub) == 0:
                continue
            slices.setdefault(theme, {})[app] = {
                "n": int(len(sub)),
                "pct_of_app": round(float(len(sub) / total * 100), 2),
                "mean_sentiment": round(float(sub["sentiment"].mean()), 3),
                "mean_star": round(float(sub["score"].mean()), 3),
                "star_dist": {str(s): int((sub["score"] == s).sum()) for s in range(1, 6)},
                "examples": pick_examples(sub),
            }

    # write everything
    pd.DataFrame(theme_rows).sort_values(["app", "n"], ascending=[True, False]) \
        .to_csv(os.path.join(DIST, "theme_map.csv"), index=False)
    json.dump(agg_rows, open(os.path.join(DIST, "theme_aggregates.json"), "w"), indent=2)
    json.dump(app_summary, open(os.path.join(DIST, "app_summary.json"), "w"), indent=2)
    json.dump(monthly, open(os.path.join(DIST, "monthly_volume.json"), "w"), indent=2)
    json.dump(stars, open(os.path.join(DIST, "star_distribution.json"), "w"), indent=2)
    json.dump(slices, open(os.path.join(DIST, "slices.json"), "w"), indent=2, ensure_ascii=False)

    # human-readable summary
    lines = ["# Digital Intimacy — clean rebuild results\n",
             f"Post-pivot (>= 2023-01-01), substantive (>100 chars), English only.\n"]
    tot = sum(v["reviews"] for v in app_summary.values())
    lines.append(f"**Total reviews analysed: {tot:,}**\n")
    for app in APPS:
        s = app_summary[app]
        lines.append(f"## {app} — {s['reviews']:,} reviews  "
                     f"({s['date_min']} to {s['date_max']})")
        lines.append(f"- mean sentiment {s['mean_sentiment']}, mean star {s['mean_star']}, "
                     f"{s['one_star_pct']}% one-star, {s['clustered_pct']}% clustered")
        ta = [r for r in agg_rows if r["app"] == app and r["theme"] != "Unclustered"]
        for r in sorted(ta, key=lambda x: -x["n"])[:12]:
            lines.append(f"  - {r['theme']:<26} {r['n']:>6}  {r['pct_of_app']:>5}%  "
                         f"sent {r['mean_sentiment']:+.3f}  star {r['mean_star']:.2f}")
        lines.append("")
    lines.append("## Key slices")
    for theme, per in slices.items():
        lines.append(f"### {theme}")
        for app, d in per.items():
            lines.append(f"- {app}: {d['n']} reviews ({d['pct_of_app']}%), "
                         f"sentiment {d['mean_sentiment']:+.3f}, mean star {d['mean_star']:.2f}, "
                         f"1-star {d['star_dist']['1']}/{d['n']}")
        lines.append("")
    open(os.path.join(DIST, "FINDINGS.md"), "w").write("\n".join(lines))
    print("\n".join(lines))

if __name__ == "__main__":
    main()
