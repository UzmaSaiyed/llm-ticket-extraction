import argparse
import json
import statistics
import time
import urllib.request


def timed_request(url: str, text: str) -> float:
    body = json.dumps({"text": text}).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        response.read()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/extract")
    parser.add_argument("--file", default="eval_sets/stress_test_messages.jsonl")
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as handle:
        texts = [json.loads(line)["text"] for line in handle][: args.count]

    timed_request(args.url, texts[0])  # warm-up request, not counted

    times = [timed_request(args.url, text) for text in texts]
    print(f"requests: {len(times)}")
    print(f"median:   {statistics.median(times):.2f} s")
    print(f"mean:     {statistics.mean(times):.2f} s")
    print(f"slowest:  {max(times):.2f} s")


if __name__ == "__main__":
    main()