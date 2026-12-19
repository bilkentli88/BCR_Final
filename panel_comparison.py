"""Run from the repository root with python panel_comparison.py."""
from pathlib import Path
import numpy as np
import pandas as pd

def compare(path):
    episodes = pd.read_csv(path)
    for ratio, rows in episodes.groupby("ratio"):
        for budget, cell in rows.groupby("budget"):
            paired = cell.pivot(index=["year", "rep"], columns="policy",
                                values=["k", "CGS", "queries"]).sort_index()
            assert paired.shape[0] == 90 and not paired.isna().any().any()
            assert paired["queries"].nunique(axis=1).eq(1).all()
            k, score = paired["k"], paired["CGS"]
            diff = (score.mc - score.replay) * 100
            assert k.replay.nunique() == 1
            same = k.mc.eq(k.replay)
            assert diff[same].eq(0).all()
            rng = np.random.default_rng(145)
            draws = []
            for _, group in diff.groupby(level="year"):
                assert len(group) == 30
                draws.append(rng.choice(group.to_numpy(), (5000, 30)).mean(axis=1))
            lo, hi = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
            yield dict(ratio=ratio, budget=budget, replay_k=int(k.replay.iloc[0]),
                       mc_min=int(k.mc.min()), mc_max=int(k.mc.max()),
                       changed=(~same).sum(), wins=(diff > 0).sum(),
                       ties=((~same) & diff.eq(0)).sum(), losses=(diff < 0).sum(),
                       mc_minus_point_pp=100*(score.mc-score.point).mean(),
                       replay_minus_point_pp=100*(score.replay-score.point).mean(),
                       mc_minus_replay_pp=diff.mean(), lower=lo, upper=hi)

if __name__ == "__main__":
    report = pd.DataFrame(compare(Path("panel/neural/episodes.csv")))
    print(report.to_csv(index=False, float_format="%.6f"), end="")
