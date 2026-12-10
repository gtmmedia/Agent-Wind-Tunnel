"""Local package startup check."""

import json


def main() -> None:
    """Report that the installed health entry point can start."""
    print(json.dumps({"status": "ok"}))
