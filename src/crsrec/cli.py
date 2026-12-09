"""Console entry points: ``crsrec ingest`` and ``crsrec serve``.

Both delegate to the server module so the CLI and the HTTP surface can never
drift apart: ingest calls :func:`crsrec.server.ingest_all`, serve hands
:data:`crsrec.server.app` to uvicorn.
"""

from __future__ import annotations

import argparse

import uvicorn

from . import config, db, index, server


def _cmd_ingest(args: argparse.Namespace) -> int:
    conn = db.connect(config.DB_PATH)
    report = server.ingest_all(conn, delay=args.delay)
    print(
        "catalog: {catalog_done} subjects done, failed: {catalog_failed}".format(
            **report
        )
    )
    print(
        "offerings: {offerings_done} done, failed: {offerings_failed}".format(
            **report
        )
    )
    print(
        "programs: {programs_done} done, failed: {programs_failed}".format(**report)
    )
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    conn = db.connect(config.DB_PATH)
    qdrant = server._qdrant()
    try:
        count = index.build_index(conn, qdrant)
    finally:
        # qdrant-client's __del__ races interpreter shutdown; closing here
        # keeps the CLI exit clean.
        qdrant.close()
    print(f"embedded {count} courses into {config.QDRANT_PATH}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run(server.app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crsrec")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="crawl the catalog")
    ingest_parser.add_argument("--delay", type=float, default=1.0)
    ingest_parser.set_defaults(func=_cmd_ingest)

    serve_parser = subparsers.add_parser("serve", help="run the web app")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.set_defaults(func=_cmd_serve)

    index_parser = subparsers.add_parser(
        "index", help="embed catalog courses into the local vector index"
    )
    index_parser.set_defaults(func=_cmd_index)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())