from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from ct_preprocess_patch.single_case_ui import build_app


def _env_str(name: str, default: str = "") -> str:
    return str(os.environ.get(name, default)).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name, "")
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"Environment variable {name} must be an integer, got: {raw!r}") from exc


def _default_workspace_arg() -> str:
    env_value = _env_str("CT_UI_WORKSPACE_DEFAULT", "")
    if env_value:
        return env_value
    container_default = Path("/data/workspace")
    if container_default.parent.exists():
        return str(container_default)
    return str(Path.home() / ".lungct" / "single_case_ui")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the single-case CT review UI.")
    parser.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "localhost"))
    parser.add_argument("--port", type=int, default=_env_int("CT_UI_PORT", int(_env_int("PORT", 8765))))
    parser.add_argument(
        "--workspace-default",
        default=_default_workspace_arg(),
        help="Parent of the temporary local case directory.",
    )
    args = parser.parse_args()

    default_workspace = None
    if str(args.workspace_default).strip():
        default_workspace = Path(args.workspace_default).expanduser().resolve()
        default_workspace.mkdir(parents=True, exist_ok=True, mode=0o700)

    app = build_app(default_workspace_dir=default_workspace)
    uvicorn.run(app, host="127.0.0.1", port=int(args.port), log_level="info",
                access_log=False, proxy_headers=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
