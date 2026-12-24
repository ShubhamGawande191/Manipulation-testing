"""Known security holes in uv.lock, from PyPI's own records. Exit 1 if one has a fix.

    python -I _tools/audit.py [other.lock]

GitHub's Dependabot reads only the default branch; this reads the lock file you actually work with.
"""

import json
import sys
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "uv.lock"


def check(package):
    name, version = package
    url = f"https://pypi.org/pypi/{name}/{version.split('+')[0]}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as reply:
            holes = json.load(reply)["vulnerabilities"]
    except OSError as exc:
        return name, version, None, str(exc)
    return name, version, [h for h in holes if not h.get("withdrawn")], ""


def main() -> int:
    lock = Path(sys.argv[1]) if len(sys.argv) > 1 else LOCK
    packages = tomllib.loads(lock.read_text())["package"]
    pinned = sorted({(p["name"], p["version"]) for p in packages if "registry" in p["source"]})
    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(check, pinned))
    fixable = 0
    for name, version, holes, why in rows:
        if holes is None:
            print(f"{name} {version}: NOT CHECKED ({why})")
        elif holes:
            # one hole is often listed twice, under a PYSEC and a GHSA id
            ids = {min([h["id"], *h["aliases"]]) for h in holes}
            fixes = sorted({v for h in holes for v in h["fixed_in"]})
            fixable += bool(fixes)
            where = ", ".join(fixes) or "nothing yet"
            print(f"{name} {version}: {len(ids)} known, fixed in {where}")
    unchecked = sum(r[2] is None for r in rows)
    print(f"{len(rows)} packages, {fixable} with a fix available, {unchecked} not checked")
    return 1 if fixable or unchecked else 0


if __name__ == "__main__":
    sys.exit(main())
