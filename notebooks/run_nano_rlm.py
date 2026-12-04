"""Subprocess runner for the Prime Intellect RLM (`nano-rlm`) arm.

Run this with `.venv-nanorlm`'s interpreter, NOT the project venv.

nano-rlm's distribution is named `rlm` and installs a top-level `rlm` package, which
collides with this repo's base RLM fork (dist `rlms` -> `rlm/rlm`). Installing it into
the project venv would break `import rlm` for nb2/nb3/SNIAH_Benchmark, so the Prime arm
lives in its own venv and is driven across a process boundary instead.

Protocol: a JSON job on stdin, a JSON result written to job["out"].
    job  = {"prompt": str, "cwd": str, "out": str}
    result = {"answer", "prompt_tokens", "completion_tokens", "turns", "session_dir", "error"}

The result goes to a file rather than stdout because nano-rlm logs to stdout/stderr and
would otherwise interleave with the payload.

Configuration is entirely by environment variable (see rlm/client.py resolve_provider and
rlm/engine.py RLMEngine.__init__): RLM_MODEL, RLM_BASE_URL, RLM_API_KEY, RLM_MAX_DEPTH,
RLM_MAX_OUTPUT, RLM_EXEC_TIMEOUT.
"""

import asyncio
import json
import os
import sys
import traceback


def _patch_kernel_transport_for_windows() -> str | None:
    """nano-rlm hardcodes ZMQ `ipc://` for its IPython kernel; Windows has no such transport.

    `rlm/tools/ipython.py` does:
        self._km = KernelManager(transport="ipc", ip=os.path.join(self._ipc_dir, "kernel"))
    with a comment about macOS Unix-socket path limits. On Windows that raises
    `ZMQError: Protocol not supported`, so nano-rlm cannot start at all.

    It imports `KernelManager` from `jupyter_client` inside `start()`, so swapping the
    attribute beforehand is enough. We force TCP on loopback and drop the ipc `ip` path;
    nothing else about the scaffold changes. No-op off Windows.
    """
    if not sys.platform.startswith("win"):
        return None

    import jupyter_client

    original = jupyter_client.KernelManager

    class TcpKernelManager(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.pop("ip", None)
            kwargs["transport"] = "tcp"
            kwargs["ip"] = "127.0.0.1"
            super().__init__(*args, **kwargs)

    jupyter_client.KernelManager = TcpKernelManager
    notes = ["forced jupyter_client.KernelManager to tcp://127.0.0.1 (windows has no zmq ipc)"]

    # nano-rlm writes session metadata with the POSIX atomic-replace idiom
    # (`rlm/session.py:38`: `tmp.rename(meta_path)`). POSIX rename() overwrites an
    # existing target; the Windows API refuses with WinError 183, so finalize() dies
    # after the run has already completed. Restoring POSIX semantics for this
    # short-lived, single-purpose process is the faithful fix -- os.replace is exactly
    # what `Path.rename` means everywhere nano-rlm is developed and deployed.
    from pathlib import Path

    def _posix_rename(self, target):
        os.replace(self, target)
        return Path(target)

    Path.rename = _posix_rename  # type: ignore[method-assign]
    notes.append("Path.rename -> os.replace (posix overwrite semantics)")
    return "; ".join(notes)


def main() -> int:
    job = json.loads(sys.stdin.read())
    out_path = job["out"]
    result = {
        "answer": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "turns": 0,
        "session_dir": None,
        "error": None,
        "platform_patch": None,
    }
    try:
        result["platform_patch"] = _patch_kernel_transport_for_windows()
        import rlm.api

        # Guard against being launched with the wrong interpreter: the project venv's
        # `rlm` is the base fork and has no `api` module, but fail loudly either way.
        if not hasattr(rlm.api, "run"):
            raise RuntimeError(f"`rlm` at {rlm.__file__} is not nano-rlm (no api.run)")

        res = asyncio.run(rlm.api.run(job["prompt"], cwd=job["cwd"]))
        result.update(
            answer=res.answer,
            prompt_tokens=res.usage.prompt_tokens,
            completion_tokens=res.usage.completion_tokens,
            turns=res.turns,
            session_dir=str(res.session_dir) if res.session_dir else None,
        )
    except Exception:
        result["error"] = traceback.format_exc()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return 1 if result["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
