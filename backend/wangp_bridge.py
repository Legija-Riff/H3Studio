#!/usr/bin/env python3
"""JSON-lines adapter between H3Studio and the WanGP in-process API.

WanGP owns model loading, CUDA execution, sampling, VAEs, audio/video muxing,
and memory management. This adapter only validates settings and forwards jobs.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any


def emit(kind: str, **payload: Any) -> None:
    print(json.dumps({"kind": kind, **payload}, ensure_ascii=False, default=str), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--settings", required=True, help="JSON object containing WanGP task settings")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    settings_path = Path(args.settings).expanduser().resolve()
    if not (root / "shared" / "api.py").is_file():
        emit("error", message=f"WanGP API not found: {root / 'shared' / 'api.py'}")
        return 2
    if not settings_path.is_file():
        emit("error", message=f"Settings file not found: {settings_path}")
        return 2

    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("Settings JSON root must be an object")
        model_type = str(settings.get("model_type", "")).strip()
        if not model_type:
            raise ValueError("Settings must include model_type")

        sys.path.insert(0, str(root))
        from shared.api import init

        emit("status", message="Initializing WanGP runtime")
        session = init(root=root, output_dir=args.output_dir or None, console_output=False)
        try:
            schema = session.get_model_schema(model_type)
            if schema is None:
                raise ValueError(f"WanGP does not expose model type: {model_type}")

            merged = session.merge_settings_with_defaults(settings)
            emit("status", message=f"Submitting {schema['metadata'].get('name', model_type)}")
            job = session.submit_task(merged)

            for event in job.events.iter(timeout=0.25):
                data = event.data
                if event.kind == "progress":
                    emit(
                        "progress",
                        phase=str(getattr(data, "phase", "") or ""),
                        status=str(getattr(data, "status", "") or ""),
                        progress=int(getattr(data, "progress", 0) or 0),
                        current_step=getattr(data, "current_step", None),
                        total_steps=getattr(data, "total_steps", None),
                    )
                elif event.kind == "stream":
                    emit("log", stream=str(getattr(data, "stream", "")), message=str(getattr(data, "text", "")))
                elif event.kind in ("status", "info", "preview"):
                    emit("status", message=str(data))
                elif event.kind == "error":
                    emit("log", message=str(data), level="error")

            result = job.result()
            if not result.success:
                for error in result.errors:
                    emit("error", message=str(error))
                return 4

            emit("completed", files=result.generated_files)
            return 0
        finally:
            session.close()
    except Exception as exc:
        emit("error", message=str(exc), traceback=traceback.format_exc())
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
