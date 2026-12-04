from __future__ import annotations

import argparse

from safe_grid_rl.chapter2_qsts import reproduce


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the best-effort Chapter 2 IEEE 123-bus QSTS reproduction."
    )
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()

    output = reproduce(days=args.days)
    print(f"Chapter 2 QSTS outputs written to {output}")


if __name__ == "__main__":
    main()
