"""Find GPU records by model, codename or key while preserving source fields and units."""
import argparse
import json
from pathlib import Path


def meaningful(value):
    return value is not None and str(value).strip().casefold() not in {
        "", "nan", "none", "null", "nat", "<na>", "n/a"
    }


def model_names(record):
    """Wikipedia table headers vary between vendors and snapshots."""
    for name, value in record.items():
        if name.casefold().startswith(("model", "code name", "codename", "branding and model", "gpu code name")):
            if isinstance(value, (str, int, float)) and not isinstance(value, bool) and meaningful(value):
                yield str(value).strip()


def find_gpus(data, query, exact=False):
    needle = query.strip().casefold()
    if not needle:
        raise ValueError("enter a model, key or codename")
    for key, record in data.items():
        if not isinstance(record, dict):
            continue
        names = list(model_names(record))
        if not names:
            continue
        candidates = [s.casefold() for s in [key, *names]]
        if needle in candidates or (not exact and any(needle in s for s in candidates)):
            yield key, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--file", type=Path, default=Path(__file__).with_name("gpu.json"))
    parser.add_argument("--exact", action="store_true", help="match a complete name or key, ignoring case")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        with args.file.open(encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("expected a GPU object keyed by identifier")
        matches = list(find_gpus(data, args.query, args.exact))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(matches[:args.limit]), ensure_ascii=False, indent=2))
    if not matches:
        parser.exit(1, "No matching GPUs. Try a shorter name or remove --exact.\n")
    if len(matches) > args.limit:
        parser.exit(0, f"Showing {args.limit} of {len(matches)} matches. Increase --limit for more.\n")


if __name__ == "__main__":
    main()
