"""HTTP health probe for the Streamlit container."""

from __future__ import annotations

import sys
import urllib.request

HEALTH_URL = "http://127.0.0.1:8501/_stcore/health"


def main() -> int:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=3) as response:
            if 200 <= response.status < 300:
                return 0
            print(f"Unexpected health status: {response.status}", file=sys.stderr)
            return 1
    except Exception as exc:  # pragma: no cover - exercised inside Docker/runtime.
        print(f"Health check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
