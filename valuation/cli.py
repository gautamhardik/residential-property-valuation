"""Estimate one home from the command line.

python -m valuation.cli --zipcode 98052 --bedrooms 4 --bathrooms 2.5 \
    --sqft_living 2400 --sqft_lot 8000 --floors 2 --yr_built 1995
"""

from __future__ import annotations

import argparse
import json
import sys

from valuation.model import Valuator
from valuation.schema import FIELDS, ValidationError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estimate a King County sale price (2014-15).")
    for name, rule in FIELDS.items():
        parser.add_argument(
            f"--{name}",
            type=int if rule["type"] == "integer" else float,
            required=rule.get("required", False),
            help=f"{rule['label']}, {rule['min']} to {rule['max']}",
        )
    parser.add_argument("--json", action="store_true", help="print the full response as JSON")
    args = vars(parser.parse_args(argv))
    as_json = args.pop("json")
    try:
        result = Valuator().valuate({k: v for k, v in args.items() if v is not None})
    except ValidationError as exc:
        for item in exc.details:
            print(f"{item['field']}: {item['message']}", file=sys.stderr)
        return 2
    if as_json:
        print(json.dumps(result, indent=2))
        return 0
    interval = result["interval"]
    print(f"Estimated price ({result['valued_as_of']} dollars): ${result['predicted_price']:,}")
    print(f"{interval['coverage']:.0%} interval: ${interval['low']:,} to ${interval['high']:,}")
    explanation = result["explanation"]
    print(f"Starting from the model's baseline of ${explanation['baseline_price']:,}:")
    for item in explanation["raises"] + explanation["lowers"]:
        print(f"  {item['effect']:+7.1%}  {item['label']}")
    for note in result["notes"]:
        print("Note:", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
