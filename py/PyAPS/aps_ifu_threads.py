"""Threads for the IFU preparation. Its long steps are the same numpy or scipy call on many arrays, which leaves the
interpreter lock: `run` does them side by side. The answers and their order are those of a plain loop."""
from concurrent.futures import ThreadPoolExecutor

MOST = 16
_threads = 1        # a run without the preparation (tests, notebooks, the lanes of the patches) stays serial


def allow(n):
    """number of threads from here on: the CPUs of the job"""
    global _threads
    _threads = min(max(int(n or 1), 1), MOST)


def run(work, items, most=MOST):
    """[work(item) for item in items], at most `most` at a time (large arrays: the memory of each counts)"""
    items = list(items)
    n = min(_threads, most, len(items))
    if n < 2:
        return [work(item) for item in items]
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(work, items))


def parts(n, least=1):
    """slices that cover range(n), for `run`: up to four for each thread, none shorter than `least`"""
    size = max(-(-n // (4 * _threads)) if _threads > 1 else n, least, 1)
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]
