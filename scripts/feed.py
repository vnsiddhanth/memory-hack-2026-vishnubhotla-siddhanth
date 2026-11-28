"""Send a stream file to the running service, one message at a time, to fill memory for a demo.

  python scripts/feed.py data/dev/persona_a/stream.jsonl [http://localhost:8000]

It wipes the stored memory first.
"""
import json
import sys
import urllib.request


def post(base: str, path: str, body: dict) -> None:
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    urllib.request.urlopen(request, timeout=40).read()


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    base = (sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000").rstrip("/")
    with open(sys.argv[1], encoding="utf-8") as f:
        messages = [json.loads(line) for line in f if line.strip()]
    post(base, "/reset", {})
    for n, message in enumerate(messages, 1):
        post(base, "/message", {"message": message})
        print(f"\r{n}/{len(messages)} messages", end="", flush=True)
    print(f"\ndone. Open {base}/app")
    return 0


if __name__ == "__main__":
    sys.exit(main())
