"""Print every stored profile, section by section.

  docker compose -f docker-compose.yml -f compose.extra.yml exec memory python scripts/show_profiles.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `import store` works

from extract import SECTIONS  # noqa: E402
from store import Store  # noqa: E402


def main() -> None:
    store = Store(wait_seconds=10)
    people = sorted(store.all("person"), key=lambda p: (p["person_id"] != "me", p["person_id"]))
    records = sorted(store.all("record"), key=lambda r: r["message_time"])
    groups = [(p["person_id"], p) for p in people] + [("unassigned", None)]
    for pid, p in groups:
        mine = [r for r in records if pid in r["person_ids"]]
        if p is None and not mine:
            continue
        details = "" if p is None else "  ".join(
            x for x in (p["full_name"] or p["name"], p["slack"], ", ".join(p["emails"]), p["role"]) if x)
        print(f"\n=== {pid}  {details}")
        for section in SECTIONS:
            rows = [r for r in mine if r["section"] == section]
            if not rows:
                continue
            print(f"  [{section}]")
            for r in rows:
                flags = "" if r["status"] == "current" else f" <{r['status']}>"
                flags += " <needs confirmation>" if r["needs_confirmation"] else ""
                flags += f" <clashes with {len(r['clash_ids'])}>" if r.get("clash_ids") else ""
                with_ = [x for x in r["person_ids"] if x != pid]
                print(f"    {r['text']}{flags}  ({r['source_message_id']}, said by {r['said_by']}"
                      f"{', with ' + ', '.join(with_) if with_ else ''})")
    for q in store.all("question"):
        print(f"\nPENDING: {q['text']}")
    print(f"\n{len(people)} profile(s), {len(records)} record(s)")


if __name__ == "__main__":
    main()
