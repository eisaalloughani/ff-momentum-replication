"""Run the full pipeline from raw downloads to results."""

from ff_momentum_replication import (
    clean,
    download,
    momentum,
    panel,
    regressions,
    stocks,
)


def main() -> None:
    download.download_all()
    clean.build_processed()
    stocks.save_panel()
    momentum.main()
    regressions.main()
    panel.main()


if __name__ == "__main__":
    main()
