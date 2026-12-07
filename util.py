"""Small shared helpers."""
import os
import sys
import time


def ensure_parent_dir(file_path):
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def progress(iterable, desc, total=None, every=2000):
    """Yield from `iterable`, printing a one-line progress counter.

    A dependency-free stand-in for a progress bar: the view computations run
    over tens of thousands of windows and are otherwise silent for minutes.
    """
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = 0
    t0 = time.time()
    for i, item in enumerate(iterable, 1):
        yield item
        if i % every == 0 or i == total:
            dt = time.time() - t0
            pct = f"{100.0 * i / total:5.1f}%" if total else ""
            rate = f"{i / dt:,.0f}/s" if dt > 0 else ""
            print(f"\r  {desc}: {i:,}/{total:,} {pct}  {rate}   ",
                  end="", flush=True)
    if total:
        print(f"\r  {desc}: {total:,} done in {time.time() - t0:.1f}s"
              f"{' ' * 20}", flush=True)
    sys.stdout.flush()
