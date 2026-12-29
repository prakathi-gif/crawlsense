"""Train the predictor and both DQNs, then evaluate. About 5 minutes on a laptop CPU.

    python train.py            full run (what the shipped results come from)
    python train.py --quick    1-minute smoke run; does not overwrite your models
"""
import argparse
import json
import sys
import time

import joblib

from crawlsense import evaluate, predictor, store, trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    start = time.time()

    print("1/4  Training the change predictor")
    model, report = predictor.train()
    print(f"     accuracy {report['accuracy']:.3f}  F1 {report['f1']:.3f}  "
          f"AUC {report['roc_auc']:.3f}")

    episodes = 3 if args.quick else 50
    every = max(1, episodes // 5)

    def log(row):
        if row["episode"] % every == 0:
            print(f"     episode {row['episode']:>3}/{episodes}  reward {row['reward']:.3f}")

    print("2/4  Training the DQN scheduler")
    qnet, curve = trainer.train(model, episodes=episodes, log=log)
    print("3/4  Training the DQN without the predictor (ablation)")
    qnet_np, _ = trainer.train(model, use_predictor=False, episodes=episodes, log=log)

    if args.quick:
        print(f"Quick run finished in {time.time() - start:.0f} s. Nothing was saved.")
        return 0

    store.save(model, qnet, qnet_np)
    print("4/4  Evaluating every scheduler and checking explanations")
    models = store.Models()
    table = evaluate.sweep(models)
    explanations, bg = evaluate.explanation_report(models)
    joblib.dump(bg, store.MODELS / "explain_background.joblib", compress=3)
    store.RESULTS.mkdir(exist_ok=True)
    (store.RESULTS / "results.json").write_text(json.dumps({
        "setup": {"pages": evaluate.PAGES, "budgets": evaluate.BUDGETS,
                  "seeds": evaluate.SEEDS, "hours": evaluate.HOURS},
        "predictor": report,
        "training": curve,
        "table": table,
        "savings": evaluate.savings(table),
        "explanations": explanations,
    }, indent=1))
    print(f"Done in {time.time() - start:.0f} s. Start the dashboard:  python run.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
