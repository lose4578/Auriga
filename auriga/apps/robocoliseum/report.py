"""Read-only fixed-denominator report after the queue completion callback."""
import argparse
import json
from pathlib import Path

from .evaluation import summarize
from .protocol import load_case


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New report file outside original run directories.")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    cases = [load_case(row["robocoliseum_case"], check_paths=False) for row in manifest["cases"]]
    if any(args.output.resolve().is_relative_to(Path(case["run_dir"]).resolve()) for case in cases):
        raise ValueError("report_must_not_write_inside_original_runs")
    result = {"manifest": str(args.manifest.resolve()), "condition_count": len({case["condition"] for case in cases}),
              "case_count": len(cases), "comparisons": summarize(cases),
              "interpretation": "small-sample system comparison; models, internal budgets and tools differ"}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
