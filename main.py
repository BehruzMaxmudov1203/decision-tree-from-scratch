"""Backward-compatible entry point for the decision-tree experiment."""

from decision_tree.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
