"""Command-line options shared by L2 Judge training and manifest conversion."""
import argparse


def _parse_bool(value):
    value = value.lower()
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def add_no_direct_kv_argument(parser):
    parser.add_argument("--no-direct-kv", nargs="?", type=_parse_bool, const=True, default=False,
                        metavar="{true,false}", help="prefer raw L2 replay when true, or dataset KV when false "
                        "(default); training uses the other source when the preferred inputs are missing")
