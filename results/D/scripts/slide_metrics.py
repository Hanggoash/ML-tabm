"""Print the D section of the Beamer results file using the common9 paired runs."""

import csv
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "common9_15seeds"


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def macro(name, value):
    print(r"\newcommand{\resD" + name + "}{" + str(value) + "}")


def main():
    pairs = read("pairs")
    weights = read("weights")
    cmp = {r["dataset"]: r for r in read("comparison")}
    overall = {r["model"]: float(r["improvement_mean_pct"]) for r in read("overall")}
    assert len(cmp) == 9 and len(pairs) == len(weights) == 135
    assert all(int(r["strict_win"]) == int(r["strict_loss"]) == 0 for r in cmp.values())
    groups, ranked, tally = {}, {}, Counter()
    for ds, ref in cmp.items():
        def select(rows):
            data = sorted((r for r in rows if r["dataset"] == ds), key=lambda r: int(r["seed"]))
            assert [int(r["seed"]) for r in data] == list(range(15))
            return data

        groups[ds] = select(pairs)
        ranked[ds] = []
        for r, w in zip(groups[ds], select(weights)):
            values = sorted((float(w[f"w{i}"]) for i in range(32)), reverse=True)
            assert min(values) >= 0 and isclose(sum(values), 1)
            assert isclose(float(r["effective_members"]), 1 / sum(t*t for t in values))
            ranked[ds].append(values)
        delta = [float(r["score_delta"]) for r in groups[ds]]
        counts = (sum(v > 0 for v in delta), delta.count(0), sum(v < 0 for v in delta))
        assert counts == tuple(int(ref[k]) for k in ("positive", "tied", "negative"))
        tally.update(dict(zip(["Positive", "Tied", "Negative"], counts)))

    print("% D 训练后加权。由 results/D/scripts/slide_metrics.py 从 common9_15seeds 生成。")
    macro("Main", r"全部 \resDTasks{} 个任务上，加权与等权均无明显差异")
    for key, value in dict(Tasks=len(groups), Seeds=15, Runs=len(pairs), K=32,
                           Lambda="0.05", Short=5, SberbankLateCount=10, **tally).items():
        macro(key, value)
    for model, tag in [("tabm", "Tabm"), ("tabm-uniform", "TabmUniform"),
                       ("tabm-weighted", "TabmWeighted")]:
        macro(tag, f"{overall[model]:+.2f}" + r"\%")
    macro("Diff", f"{overall['tabm-weighted']-overall['tabm-uniform']:.2f}")
    cal = groups["california"]
    for key in ("uniform", "weighted"):
        macro("Cal" + key.title(), f"{mean(float(r[key]) for r in cal):.4f}")
    macro("CalWins", cmp["california"]["positive"])
    macro("CalGain", f"{float(cmp['california']['score_delta_mean']):.4f}")
    sber = [float(r["score_delta"]) for r in groups["sberbank-housing"]]
    assert mean(sber[:5]) > 0 > mean(sber[5:]) and mean(sber) > 0
    for tag, vals in [("Early", sber[:5]), ("Late", sber[5:]), ("Gain", sber)]:
        macro("Sberbank" + tag, f"{abs(mean(vals)):.4f}")

    for ds, key in [("ecom-offers", "Ecom"), ("house", "House"),
                    ("sberbank-housing", "Sberbank"), ("california", "Cal"),
                    ("diamond", "Diamond")]:
        macro(key + "Eff", f"{mean(float(r['effective_members']) for r in groups[ds]):.2f}")
        avg = list(map(mean, zip(*ranked[ds])))
        macro(key + "Max", f"{avg[0]*100:.2f}" + r"\%")
        if key in ("Ecom", "Diamond"):
            macro(key + "Rank", ",".join(f"{100*x:.5f}" for x in avg))
    # Each row gives a dataset, the number of wins, and one sign per training seed.
    matrix = []
    for ds in sorted(cmp, key=lambda k: -int(cmp[k]["positive"])):
        marks = ",".join("1" if v > 0 else "-1" if v < 0 else "0"
                         for v in (float(r["score_delta"]) for r in groups[ds]))
        matrix.append(ds + "/" + cmp[ds]["positive"] + "/{" + marks + "}")
    macro("Pairs", ",".join(matrix))


if __name__ == "__main__":
    main()
