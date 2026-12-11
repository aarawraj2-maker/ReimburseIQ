"""Cross-platform Phase 1 health verification script for running services."""

import json
import sys
import urllib.error
import urllib.request

ENDPOINTS = [
    ("Application", "http://localhost:8000/api/v1/health"),
    ("PostgreSQL", "http://localhost:8000/api/v1/health/database"),
    ("Redis", "http://localhost:8000/api/v1/health/redis"),
]


def main() -> int:
    all_healthy = True
    for name, url in ENDPOINTS:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                body = json.loads(response.read().decode("utf-8"))
                print(f"[PASS] {name} ({response.status}): {json.dumps(body)}")
        except urllib.error.HTTPError as exc:
            all_healthy = False
            body = exc.read().decode("utf-8", errors="replace")
            print(f"[FAIL] {name} ({exc.code}): {body}")
        except Exception as exc:
            all_healthy = False
            print(f"[FAIL] {name}: {exc}")

    return 0 if all_healthy else 1


if __name__ == "__main__":
    sys.exit(main())
