"""Model A (random forest, no MOID/H/diameter) and Model B (depth-2 tree on MOID + H)."""
import io
from contextlib import redirect_stdout

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

PINK, INK = "#E8447A", "#3A1C2B"
plt.rcParams.update({
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
})

A_FEATS = ["miss_distance_au_min", "velocity_km_s_max", "eccentricity", "inclination",
           "semi_major_axis", "perihelion_distance", "aphelion_distance", "orbital_period"]
B_FEATS = ["minimum_orbit_intersection", "absolute_magnitude_h"]


def report(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"\n{name}  (hazardous class, test set)")
    print(f"precision={precision_score(y_true, y_pred):.3f}  recall={recall_score(y_true, y_pred):.3f}")
    print(f"confusion matrix [[TN FP] [FN TP]]:\n[[{tn} {fp}]\n [{fn} {tp}]]")


def main():
    df = pd.read_csv("asteroids.csv").dropna(subset=A_FEATS + B_FEATS + ["hazardous"])
    y = df["hazardous"].astype(int)
    print("Class balance:")
    print(pd.DataFrame({"count": y.value_counts(), "share": y.value_counts(normalize=True).round(4)}))

    # one split shared by both models so results are comparable
    tr, te = train_test_split(df.index, test_size=0.2, stratify=y, random_state=42)

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(df.loc[tr, A_FEATS], y[tr])
    report("Model A: random forest", y[te], rf.predict(df.loc[te, A_FEATS]))

    tree = DecisionTreeClassifier(max_depth=2, random_state=42)
    tree.fit(df.loc[tr, B_FEATS], y[tr])
    report("Model B: decision tree (MOID + H)", y[te], tree.predict(df.loc[te, B_FEATS]))
    print("\nTree splits:\n" + export_text(tree, feature_names=B_FEATS))

    # MOID vs H scatter
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for val, color, label in [(0, INK, "not hazardous"), (1, PINK, "hazardous")]:
        d = df[y == val]
        ax.scatter(d["minimum_orbit_intersection"], d["absolute_magnitude_h"],
                   s=8, alpha=0.5, c=color, label=label, linewidths=0)
    ax.axvline(0.05, ls="--", c=INK, lw=1)
    ax.axhline(22, ls="--", c=INK, lw=1)
    ax.set_xscale("symlog", linthresh=1e-3)  # MOID spans ~0 to tens of au
    ax.set_xlabel("MOID (au, symlog)")
    ax.set_ylabel("absolute magnitude H")
    ax.set_title("MOID vs H: hazardous = MOID ≤ 0.05 au and H ≤ 22")
    ax.legend(frameon=False, markerscale=2)
    fig.savefig("moid_vs_h.png")

    # Model A feature importance
    imp = pd.Series(rf.feature_importances_, A_FEATS).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color=PINK)
    ax.set_xlabel("importance (mean decrease in impurity)")
    ax.set_title("Model A: feature importance")
    fig.savefig("feature_importance.png")


if __name__ == "__main__":
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            import sys
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with redirect_stdout(Tee()):
        main()
    open("results.txt", "w", encoding="utf-8").write(buf.getvalue())
