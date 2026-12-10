"""Validate an explicit dataset or print the scenario JSON Schema."""

import argparse
import json
from pathlib import Path

from .dataset import dataset_fingerprint, load_scenarios
from .models import DatasetSplit, Scenario


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schema", help="Print the host-side JSON Schema")
    validate = commands.add_parser("validate", help="Validate a directory of scenarios")
    validate.add_argument("directory", type=Path)
    validate.add_argument(
        "--split", type=DatasetSplit, choices=list(DatasetSplit), required=True
    )
    arguments = parser.parse_args()
    if arguments.command == "schema":
        print(json.dumps(Scenario.model_json_schema(), indent=2))
        return
    try:
        scenarios = load_scenarios(arguments.directory, split=arguments.split)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(
        json.dumps(
            {
                "split": arguments.split,
                "scenarios": len(scenarios),
                "sha256": dataset_fingerprint(scenarios),
            }
        )
    )


if __name__ == "__main__":
    main()
