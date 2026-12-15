"""Optional progress bars (tqdm) for long loops, drawn on the terminal and never written to the logs.

- Output redirected to a file (run-speck.sh, `>> log`): the bar is drawn on the controlling terminal (/dev/tty), so the
  log keeps only its own lines.
- Interactive terminal: the bar goes to stderr, only for loops that print nothing else (quiet=True); loops with their
  own progress lines keep just those lines.
- Output through a pipe (`| tee log`): no bar, since tee already shows the log on the same terminal.
- tty=False: interactive terminal only (e.g. training workers, which share a terminal and redirect to their logs).
- No bar without tqdm, without a terminal or with NO_PROGRESS=1. A failed write to the terminal (e.g. it was closed)
  only turns the bar off; it never stops the script. The tqdm monitor thread is disabled, so nothing is drawn while a
  measurement window runs unless the loop itself calls update().
"""
import os
import stat
import sys


class Bar:
    def __init__(self, total, desc, unit="it", quiet=False, tty=True):
        self.bar, self._tty, self.postfix = None, None, {}
        if os.environ.get("NO_PROGRESS"):
            return
        try:
            from tqdm import tqdm
        except ImportError:
            return
        try:
            if sys.stdout.isatty():
                if not quiet:
                    return
                out = sys.stderr
            elif tty and stat.S_ISREG(os.fstat(sys.stdout.fileno()).st_mode):
                out = self._tty = open("/dev/tty", "w")
            else:
                return
            tqdm.monitor_interval = 0
            self.bar = tqdm(total=total, desc=desc, unit=unit, file=out, leave=False, dynamic_ncols=True, mininterval=1.0)
        except Exception:
            self.close()

    def update(self, n=1, **postfix):
        """Advances n and updates the given postfix fields (the others are kept)."""
        if self.bar is None:
            return
        try:
            if postfix:
                self.postfix.update(postfix)
                self.bar.set_postfix(self.postfix, refresh=False)
            self.bar.update(n)
        except Exception:
            self.close()

    def close(self):
        for obj in (self.bar, self._tty):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        self.bar, self._tty = None, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
