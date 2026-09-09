"""
Web export for the portfolio case study.

Turns rebuild_out/ + site_data/ into three compact JSON files the Astro page loads:
  di_data.json    app summaries, theme aggregates (with side classification),
                  monthly volume, star distributions
  di_map.json     stratified sample of reviews for the topic-map explorer
                  {x, y, a(pp), t(heme), s(tars), v(sentiment), q(uote)}
  di_slices.json  every review in the five named finding-clusters, plus the
                  curated example quotes from site_data/slices.json
"""
import os, json, math
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "rebuild_out")
SITE = os.path.join(ROOT, "site_data")
WEB = os.path.join(ROOT, "web_export")
os.makedirs(WEB, exist_ok=True)

from themes import THEME_MAP  # same mapping used for the aggregates

APPS = ["Tinder", "Bumble", "Hinge"]

SIDE = {
    "grievance": ["General Grievance", "Account Bans", "Monetisation",
                  "Fake Profiles & Bots", "Verification Issues", "Technical Bugs",
                  "Customer Support", "Ads"],
    "mechanic": ["Swiping Mechanics", "Matching & Messaging", "Likes & Daily Limits",
                 "Location & Distance", "Relationship Type & Filters"],
    "brand": ["General Dating & Brand", "Women's Experience", "Designed to Be Deleted",
              "Success Stories", "Competitor Comparisons", "Gender & Trans Issues"],
}
SIDE_OF = {t: s for s, ts in SIDE.items() for t in ts}
SIDE_OF["Unclustered"] = "unclustered"

POSITIONING = {
    "Tinder": {"line": "It Starts With a Swipe", "year": 2023,
               "claim": "authentic connection, every kind of relationship"},
    "Bumble": {"line": "2024 relaunch / Opening Moves", "year": 2024,
               "claim": "women first, meaningful connection"},
    "Hinge": {"line": "Designed to Be Deleted", "year": 2019,
              "claim": "the app you delete when you find someone"},
}

SLICE_THEMES = ["Designed to Be Deleted", "Women's Experience", "Bumble BFF",
                "Competitor Comparisons", "Success Stories"]


def load_reviews(app):
    df = pd.read_csv(os.path.join(OUT, f"reviews_{app}.csv"))
    m = THEME_MAP[app]
    df["theme"] = df["topic_id"].map(
        lambda t: "Unclustered" if t == -1 else m.get(int(t), "Unclustered"))
    # BFF is a sub-slice of Bumble's topic 30; keep an explicit label
    if app == "Bumble":
        df.loc[df["topic_id"] == 30, "theme"] = "Bumble BFF"
    df["content"] = df["content"].fillna("").astype(str)
    return df


def main():
    # ---------- di_data.json ----------
    data = {
        "app_summary": json.load(open(os.path.join(SITE, "app_summary.json"))),
        "themes": json.load(open(os.path.join(SITE, "theme_aggregates.json"))),
        "monthly": json.load(open(os.path.join(SITE, "monthly_volume.json"))),
        "stars": json.load(open(os.path.join(SITE, "star_distribution.json"))),
        "positioning": POSITIONING,
        "pivots": {"Tinder": "2023-02", "Bumble": "2024-05"},
    }
    for row in data["themes"]:
        row["side"] = SIDE_OF.get(row["theme"], "mechanic")
    json.dump(data, open(os.path.join(WEB, "di_data.json"), "w"),
              separators=(",", ":"))

    # ---------- di_map.json ----------
    frames = [load_reviews(a) for a in APPS]
    allr = pd.concat(frames, ignore_index=True)

    # normalise coords per app to a shared -1..1 box so the three panels line up
    pts = []
    CAP = 420           # max points per (app, theme) cell
    rng = np.random.default_rng(42)
    for app, df in zip(APPS, frames):
        xs, ys = df["x"].to_numpy(), df["y"].to_numpy()
        x0, x1 = np.percentile(xs, [1, 99])
        y0, y1 = np.percentile(ys, [1, 99])
        df = df.assign(
            nx=((xs - x0) / (x1 - x0) * 2 - 1).clip(-1.15, 1.15),
            ny=((ys - y0) / (y1 - y0) * 2 - 1).clip(-1.15, 1.15),
        )
        for theme, g in df.groupby("theme"):
            if len(g) > CAP:
                g = g.iloc[rng.choice(len(g), CAP, replace=False)]
            for r in g.itertuples():
                pts.append({
                    "a": app[0],                       # T / B / H
                    "t": r.theme,
                    "s": int(r.score),
                    "v": round(float(r.sentiment), 2),
                    "x": round(float(r.nx), 2),
                    "y": round(float(r.ny), 2),
                    "q": r.content[:140],
                })
    rng.shuffle(pts)
    json.dump({"points": pts, "themes": sorted({p["t"] for p in pts}),
               "side_of": SIDE_OF},
              open(os.path.join(WEB, "di_map.json"), "w"), separators=(",", ":"))

    # ---------- di_slices.json ----------
    curated = json.load(open(os.path.join(SITE, "slices.json")))
    slices = {}
    for theme in SLICE_THEMES:
        slices[theme] = {"curated": curated.get(theme, {}), "byApp": {}}
        for app, df in zip(APPS, frames):
            g = df[df["theme"] == theme]
            if len(g) == 0:
                continue
            g = g.assign(nx=(g["x"] - g["x"].mean()) / (g["x"].std() or 1),
                         ny=(g["y"] - g["y"].mean()) / (g["y"].std() or 1))
            slices[theme]["byApp"][app] = {
                "n": int(len(g)),
                "mean_sentiment": round(float(g["sentiment"].mean()), 3),
                "mean_star": round(float(g["score"].mean()), 3),
                "star_dist": {str(s): int((g["score"] == s).sum()) for s in range(1, 6)},
                "points": [
                    {"s": int(r.score), "v": round(float(r.sentiment), 2),
                     "x": round(float(r.nx), 2), "y": round(float(r.ny), 2),
                     "q": r.content[:240]}
                    for r in g.itertuples()
                ],
            }
    json.dump(slices, open(os.path.join(WEB, "di_slices.json"), "w"),
              separators=(",", ":"), ensure_ascii=False)

    # report
    for f in ["di_data.json", "di_map.json", "di_slices.json"]:
        kb = os.path.getsize(os.path.join(WEB, f)) / 1024
        print(f"{f:16} {kb:8.0f} KB")
    print(f"map points: {len(pts):,}")


if __name__ == "__main__":
    main()
