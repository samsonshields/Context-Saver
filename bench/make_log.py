"""Generate a synthetic application log with three planted problems.

Usage: uv run python bench/make_log.py samples/app.log [--lines 20000]

Planted issues (the "known correct answer" for benchmarks):
  1. Database connection timeouts to db-1, starting 25% of the way in (frequent)
  2. KeyError 'customer_id' tracebacks in /api/orders, starting 50% in (occasional)
  3. Payment gateway 502 errors, starting 80% in (rare)
Plus noise: INFO/DEBUG requests and a recurring slow-query WARN.
"""

import argparse
import random
from datetime import datetime, timedelta

RED, YELLOW, RESET = "\x1b[31m", "\x1b[33m", "\x1b[0m"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--lines", type=int, default=20_000)
    args = parser.parse_args()

    rng = random.Random(42)  # fixed seed: the same log every time
    t = datetime(2026, 12, 1, 8, 0, 0)
    n = args.lines
    out = []
    for i in range(n):
        t += timedelta(milliseconds=rng.randint(50, 900))
        ts = t.strftime("%Y-%m-%d %H:%M:%S,") + f"{t.microsecond // 1000:03d}"
        r = rng.random()
        if i > n * 0.25 and r < 0.03:
            out.append(f"{ts} {RED}ERROR{RESET} db.pool - Database connection failed: "
                       f"timeout after 30s (host=db-1, attempt={rng.randint(1, 5)})")
        elif i > n * 0.50 and r < 0.035:
            out.append(f"{ts} {RED}ERROR{RESET} api.orders - Unhandled exception in /api/orders "
                       f"(request_id={rng.getrandbits(32):08x})")
            out.append("Traceback (most recent call last):")
            out.append('  File "/srv/app/orders.py", line 88, in create_order')
            out.append('    customer = payload["customer_id"]')
            out.append("KeyError: 'customer_id'")
        elif i > n * 0.80 and r < 0.037:
            out.append(f"{ts} ERROR payments - Payment gateway returned 502 for order "
                       f"{rng.randint(10000, 99999)}")
        elif r < 0.10:
            out.append(f"{ts} {YELLOW}WARN{RESET} db.query - Slow query took {rng.randint(1000, 5000)}ms: "
                       f"SELECT * FROM orders WHERE id = {rng.randint(1, 99999)}")
        elif r < 0.30:
            out.append(f"{ts} DEBUG cache - cache miss for key user:{rng.randint(1, 5000)}")
        else:
            path = rng.choice(["/api/orders", "/api/users", "/health", "/api/cart"])
            out.append(f"{ts} INFO http - GET {path} 200 {rng.randint(3, 250)}ms")
    with open(args.out, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {len(out):,} lines to {args.out}")


if __name__ == "__main__":
    main()