"""Command line entry point.

Imports that lead to FAISS stay inside functions: this can be the `__main__` module,
which the inference process imports again on start (see `vme.vision.process`).
"""

import argparse
import sys
from pathlib import Path

from vme.config import Settings

_REPOSITORY_FRONTEND = Path(__file__).resolve().parents[3] / "frontend" / "dist"


def main() -> None:
    parser = argparse.ArgumentParser(prog="vme", description="Visual Memory Engine")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="run the local server")
    commands.add_parser("download-models", help="fetch the active model weights")
    args = parser.parse_args()

    settings = Settings()
    if args.command == "serve":
        serve(settings)
    else:
        sys.exit(download_models(settings))


def serve(settings: Settings) -> None:
    import uvicorn

    from vme.api.app import create_app
    from vme.logging import configure_logging

    configure_logging(settings.log_level, settings.log_json)
    if settings.frontend_dist is None and _REPOSITORY_FRONTEND.is_dir():
        settings.frontend_dist = _REPOSITORY_FRONTEND
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="warning")


def download_models(settings: Settings) -> int:
    from vme.db.models import ModelRole
    from vme.db.preferences import PreferenceStore
    from vme.db.session import Database
    from vme.errors import ModelsUnavailableError
    from vme.vision.catalog import get_spec
    from vme.vision.downloads import ModelStore

    settings.paths.create()
    database = Database(settings.paths.database)
    database.initialize()
    active = PreferenceStore(database).get().models
    store = ModelStore(settings.paths.models)
    for spec in (
        get_spec(active.embedder, ModelRole.EMBEDDER),
        get_spec(active.detector, ModelRole.DETECTOR),
    ):
        if store.is_ready(spec):
            print(f"{spec.name}: already downloaded")
            continue

        def report(done: int, name: str = spec.name, total: int = spec.size_bytes) -> None:
            print(f"\r{name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)

        try:
            store.fetch(spec, report)
        except ModelsUnavailableError as error:
            print(f"\n{error}", file=sys.stderr)
            return 1
        print()
    return 0
