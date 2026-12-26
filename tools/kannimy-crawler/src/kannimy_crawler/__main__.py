"""Allow running via `python -m kannimy_crawler`."""

from kannimy_crawler.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
