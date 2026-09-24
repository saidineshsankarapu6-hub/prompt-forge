"""
Start the PromptForge server.

    python serve.py                 # http://127.0.0.1:8000
    python serve.py --port 9000 --threads 4

Works before the model is trained: the API falls back to the teacher engine
and reports which generator produced each prompt.
"""
from __future__ import annotations

import argparse
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threads", type=int, default=4,
                    help="torch CPU threads for inference; measured best at 4 "
                         "on a 4-core/8-thread CPU (SMT hurt throughput)")
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()

    if args.threads:
        os.environ["PROMPTFORGE_THREADS"] = str(args.threads)

    import uvicorn

    from promptforge.model import get_model
    info = get_model().info()
    if info["available"]:
        print("trained model found at %s" % info["model_dir"])
    else:
        print("no trained model yet - serving teacher-engine prompts")
        print("   run: python train.py")

    print("\n  ->  http://%s:%d\n" % (args.host, args.port))
    uvicorn.run("promptforge.api:app", host=args.host, port=args.port,
                reload=args.reload, log_level="info")


if __name__ == "__main__":
    main()
