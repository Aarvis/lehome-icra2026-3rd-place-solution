import argparse
import time
from collections import deque
from pathlib import Path


def _tail_last_lines(path: Path, num_lines: int) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return list(deque(f, maxlen=max(1, num_lines)))


def _find_worker_log(run_dir: Path, worker_id: int) -> Path:
    workers_dir = run_dir / "workers"
    if not workers_dir.exists():
        raise FileNotFoundError(f"workers directory not found: {workers_dir}")
    pattern = f"worker_{worker_id:03d}_*.log"
    matches = sorted(workers_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No log found for worker_id={worker_id} in {workers_dir}")
    return matches[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tail a parallel_eval worker log by worker id.")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to run_*/ directory.")
    parser.add_argument("--worker_id", type=int, required=True, help="Worker id (e.g. 2).")
    parser.add_argument("--lines", type=int, default=80, help="Initial number of lines to print.")
    parser.add_argument(
        "--follow",
        action="store_true",
        default=False,
        help="Continue streaming appended log lines.",
    )
    parser.add_argument(
        "--poll_sec",
        type=float,
        default=0.5,
        help="Polling period for --follow mode.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_dir = Path(args.run_dir)
    log_path = _find_worker_log(run_dir, args.worker_id)

    print(f"[tail_log] worker_id={args.worker_id}")
    print(f"[tail_log] log={log_path}")

    for line in _tail_last_lines(log_path, args.lines):
        print(line, end="")

    if not args.follow:
        return

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(0, 2)
        try:
            while True:
                line = f.readline()
                if line:
                    print(line, end="")
                    continue
                time.sleep(max(0.1, float(args.poll_sec)))
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
