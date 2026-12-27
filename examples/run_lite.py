"""Run NX-Tab on TabArena v0.1 Lite with the NX-Tab-enabled TabArena install."""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

QUICK_DATASETS = ["blood-transfusion-service-center", "QSAR_fish_toxicity", "anneal"]
LITE_COLUMNS = (
    "dataset",
    "tid",
    "fold",
    "repeat",
    "sample",
    "split_idx",
    "framework",
    "problem_type",
    "metric",
    "metric_error",
    "metric_error_val",
    "time_train_s",
    "time_infer_s",
    "validation_protocol",
)


def _write_lite_csv(results: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=LITE_COLUMNS)
        writer.writeheader()
        for item in results:
            task = item["task_metadata"]
            protocol = item.get("validation_protocol")
            protocol_key = protocol["key"] if isinstance(protocol, dict) else protocol
            writer.writerow(
                {
                    "dataset": task["name"],
                    "tid": task["tid"],
                    "fold": task["fold"],
                    "repeat": task["repeat"],
                    "sample": task["sample"],
                    "split_idx": task["split_idx"],
                    "framework": item["framework"],
                    "problem_type": item["problem_type"],
                    "metric": item["metric"],
                    "metric_error": item["metric_error"],
                    "metric_error_val": item["metric_error_val"],
                    "time_train_s": item["time_train_s"],
                    "time_infer_s": item["time_infer_s"],
                    "validation_protocol": protocol_key,
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output and resumable run cache directory.")
    parser.add_argument("--quick", action="store_true", help="Run only the three quickstart datasets.")
    parser.add_argument("--num-cpus", type=int, help="CPU budget per fit (default: auto-detect).")
    parser.add_argument("--skip-compare", action="store_true", help="Save raw results only.")
    args = parser.parse_args()
    if args.num_cpus is not None and args.num_cpus < 1:
        parser.error("--num-cpus must be positive")

    from tabarena.contexts import TabArenaContext
    from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle
    from tabarena.models import get_model_registry
    from tabarena.models.nx_tab import gen_nx_tab

    model_info = get_model_registry().get("NX-Tab")
    if model_info is None or model_info.search_space is not gen_nx_tab:
        raise SystemExit("NX-Tab must be registered with gen_nx_tab in the installed TabArena.")

    experiments = TabArenaV0pt1ExperimentBundle(models=[(gen_nx_tab, 0)]).build_experiments(
        num_gpus=1, num_cpus=args.num_cpus
    )
    if len(experiments) != 1:
        raise SystemExit("Expected exactly one NX-Tab default configuration.")

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    # Use the existing OpenML cache configuration.
    context = TabArenaContext(official_validation_protocol=True)
    results = context.build_and_run_jobs(
        experiments,
        expname=out / "runs",
        subset="lite",
        build_kwargs={"dataset_names": QUICK_DATASETS} if args.quick else None,
        debug_mode=True,
        register=False,
    )
    if not results:
        raise SystemExit("TabArena returned no NX-Tab results.")

    raw_path = out / "raw_results.pkl"
    with raw_path.open("wb") as raw_file:
        pickle.dump(results, raw_file, protocol=pickle.HIGHEST_PROTOCOL)
    _write_lite_csv(results, out / "lite.csv")
    print(f"Saved {len(results)} raw results to {raw_path}", flush=True)
    if args.skip_compare:
        return

    try:
        context.register(results, new_result_prefix="[New] ")
        leaderboard = context.compare(output_dir=None, subset="lite", plot=False)
        leaderboard.to_csv(out / "leaderboard.csv", index=False)
        if not args.quick:
            models = context.compare(
                output_dir=None,
                subset="lite",
                plot=False,
                exclude_api=True,
                exclude_systems=True,
                remove_imputed=True,
            )
            models.to_csv(out / "models.csv", index=False)
        website = context.leaderboard_to_website_format(leaderboard=leaderboard)
        website.to_csv(out / "website_leaderboard.csv", index=False)
    except Exception as exc:
        raise RuntimeError(f"TabArena comparison failed. Raw results are saved at {raw_path}.") from exc
    print(f"Saved baseline leaderboards to {out}")


if __name__ == "__main__":
    main()
