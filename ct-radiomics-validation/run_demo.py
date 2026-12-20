"""Run the entire demonstration with artificial data and fixed random seeds."""

import json
from pathlib import Path

from radiomics_demo.cohorts import aggregate, check_sites, simulate_nodes
from radiomics_demo.figure import save_figure
from radiomics_demo.model import evaluate, fit_development
from radiomics_demo.readers import paired_summary, simulate_reads


def main():
    X_dev, y_dev = aggregate(simulate_nodes("A", n=500, seed=2026))
    X_ext, y_ext = aggregate(simulate_nodes("B", n=180, seed=2027))
    check_sites(X_dev, X_ext)

    # The fit function has no access to the second site's features or labels.
    model, oof, folds = fit_development(X_dev, y_dev)
    external = model.predict_proba(X_ext)[:, 1]
    reads = simulate_reads(y_ext, external)
    readers = {
        name: paired_summary(y_ext, before, after)
        for name, (before, after) in reads.items()
    }

    report = {
        "data": "Fully synthetic features, labels and reader decisions",
        "development_oof": evaluate(y_dev, oof),
        "held_out": evaluate(y_ext, external),
        "outer_folds": folds,
        "final_lr_C": model["lr"].C,
        "final_features": int(model["select"].indices_.size),
        "simulated_readers": readers,
    }
    folder = Path(__file__).resolve().parent / "results"
    folder.mkdir(exist_ok=True)
    (folder / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_figure(y_dev.to_numpy(), oof, y_ext.to_numpy(), external, readers,
                folder / "validation.png")

    print("Synthetic demonstration only")
    for key in ("development_oof", "held_out"):
        metrics = report[key]
        print(f"{key:18s} n={metrics['n']}  AUC={metrics['auc']:.3f}"
              f"  Brier={metrics['brier']:.3f}"
              f"  mean prediction={metrics['mean_probability']:.1%}"
              f"  observed={metrics['observed_fraction']:.1%}")
    for name, result in readers.items():
        print(f"{name}  wrong to right={result['corrected']}"
              f"  right to wrong={result['reversed']}"
              f"  accuracy change={100 * result['delta']:+.1f} pp")
    print("Saved results/metrics.json and results/validation.png")


if __name__ == "__main__":
    main()
