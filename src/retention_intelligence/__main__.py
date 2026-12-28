"""python -m retention_intelligence read | airline | tune | groups | size | race | learn | exam | clock | explain | persuade | campaign | decide | worth | plan | evals | all | serve"""

import argparse
import logging


def main() -> None:
    from . import pipeline

    parser = argparse.ArgumentParser(prog="retention_intelligence", description="Who is about to leave, and who would stay if asked?")
    parser.add_argument("job", nargs="+", choices=[*pipeline.STEPS, "all", "serve"], help="steps, or the web service")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if args.job == ["serve"]:
        import uvicorn

        uvicorn.run("retention_intelligence.api:app", host=args.host, port=args.port)
        return
    for step in pipeline.STEPS if args.job == ["all"] else args.job:
        pipeline.run(step)


if __name__ == "__main__":
    main()
