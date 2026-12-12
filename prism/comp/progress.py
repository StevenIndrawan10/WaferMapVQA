"""Dependency-free progress bar for long training runs.

In a terminal: one live line  [#####.....] 12345/40000 31% | 9.8 it/s | ETA 47m | loss 2.31 | best val 0.8373
In a log file (nohup / redirect): one plain line every `log_every` steps, so logs stay readable.
"""
import sys
import time


def _fmt_time(s):
    s = int(max(s, 0))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


class Progress:
    def __init__(self, total, desc="train", log_every=200, width=28):
        self.total, self.desc, self.width, self.log_every = total, desc, width, log_every
        self.t0 = time.time()
        self.last_draw = 0.0
        self.tty = sys.stdout.isatty()
        self.info = {}

    def set(self, **kw):
        self.info.update(kw)

    def _line(self, step):
        el = time.time() - self.t0
        rate = step / max(el, 1e-9)
        eta = (self.total - step) / max(rate, 1e-9)
        frac = step / self.total
        bar = "#" * int(frac * self.width) + "." * (self.width - int(frac * self.width))
        extra = " | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in self.info.items())
        return (f"[{self.desc}] [{bar}] {step}/{self.total} {100 * frac:3.0f}% | {rate:5.1f} it/s | "
                f"elapsed {_fmt_time(el)} | ETA {_fmt_time(eta)}" + (f" | {extra}" if extra else ""))

    def update(self, step):
        if self.tty:
            now = time.time()
            if now - self.last_draw > 0.5 or step == self.total:
                sys.stdout.write("\r" + self._line(step)[:200].ljust(200))
                sys.stdout.flush()
                self.last_draw = now
        elif step % self.log_every == 0 or step == self.total:
            print(self._line(step), flush=True)

    def message(self, text):
        """Print a full line (e.g. a validation result) without breaking the bar."""
        if self.tty:
            sys.stdout.write("\r" + " " * 200 + "\r")
        print(text, flush=True)

    def close(self):
        if self.tty:
            sys.stdout.write("\n")
            sys.stdout.flush()
