#!/usr/bin/env python3
"""Small JSON-lines adapter for the supported WanGP Python API.

Run with the Python interpreter from the WanGP installation. H3Studio never
imports model code itself; WanGP remains responsible for loading and inference.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def emit(kind: str, **payload) -> None:
    print(json.dumps({"kind": kind, **payload}, ensure_ascii=False, default=str), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="WanGP installation directory")
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--resolution", default="832x480")
    parser.add_argument("--duration", default="5s")
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not (root / "shared" / "api.py").is_file():
        emit("error", message=f"WanGP API not found under {root}")
        return 2

    try:
        sys.path.insert(0, str(root))
        from shared.api import init

        emit("status", message="Initializing WanGP session")
        session = init(root=root, console_output=False)
        model = session.get_model_schema(args.model_type)
        if not model:
            emit("error", message=f"WanGP does not expose model type: {args.model_type}")
            return 3

        settings = session.get_default_settings(args.model_type)
        settings["model_type"] = args.model_type
        settings["prompt"] = args.prompt
        settings["resolution"] = args.resolution
        settings["video_length"] = args.duration
        settings["force_fps"] = args.fps

        emit("status", message=f"Submitting {args.model_type}")
        job = session.submit_task(settings)
        for event in job.events.iter(timeout=0.2):
            kind = getattr(event, "kind", "event")
            data = getattr(event, "data", None)
            if kind == "progress":
                emit("progress",
                     phase=str(getattr(data, "phase", "") or ""),
                     status=str(getattr(data, "status", "") or ""),
                     progress=float(getattr(data, "progress", 0) or 0),
                     current_step=int(getattr(data, "current_step", 0) or 0),
                     total_steps=int(getattr(data, "total_steps", 0) or 0))
            elif kind in ("status", "info", "stream"):
                emit("status", message=str(data))
            elif kind == "error":
                emit("status", message=str(data))

        result = job.result()
        if not result.success:
            for error in result.errors:
                emit("error", message=str(getattr(error, "message", error)))
            return 4

        emit("completed", files=[str(path) for path in result.generated_files])
        return 0
    except Exception as exc:
        emit("error", message=str(exc), traceback=traceback.format_exc())
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
