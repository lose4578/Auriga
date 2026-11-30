"""One queue case, or a read-only frozen-case preflight."""
import argparse
import json

from .protocol import load_case
from .runner import run_case, verify_sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Absolute frozen case JSON, containing exact native identity.")
    parser.add_argument("--gpu", type=int, default=0, help="Queue-assigned host GPU index.")
    parser.add_argument("--check", action="store_true", help="Verify bindings only; do not start a model or simulator.")
    args = parser.parse_args(argv)
    if args.check:
        case = load_case(args.case)
        verify_sources(case)
        print(json.dumps({"case_id": case["case_id"], "status": "ready", "native_executed": False}))
        return 0
    return run_case(args.case, args.gpu)


if __name__ == "__main__":
    raise SystemExit(main())
