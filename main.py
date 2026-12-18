"""CLI entry point for ARBITER: train the 5-phase pipeline or serve the FastAPI app."""

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="ARBITER Credit-Risk Decision Intelligence CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run Phases 1-5 and log to MLflow")
    train_parser.add_argument(
        "--no-register",
        action="store_true",
        help="Skip MLflow Model Registry registration",
    )

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI inference server")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port")

    args = parser.parse_args()

    if args.command == "train":
        from src.pipeline import train_and_log_pipeline

        summary = train_and_log_pipeline(register_model=not args.no_register)
        print(json.dumps(summary, indent=2))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
