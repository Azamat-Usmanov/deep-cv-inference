import argparse
from urllib.request import urlopen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8002/metrics")
    args = parser.parse_args()

    with urlopen(args.url, timeout=5) as response:
        metrics = response.read().decode("utf-8")

    interesting = [
        line
        for line in metrics.splitlines()
        if "image_stats_processing_time_seconds_total" in line
        or "image_stats_inflight_requests" in line
    ]
    print("\n".join(interesting))


if __name__ == "__main__":
    main()
