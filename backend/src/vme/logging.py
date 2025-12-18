"""Logging setup."""

import logging


def configure_logging(level: str, as_json: bool) -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("vme").setLevel(level.upper())
