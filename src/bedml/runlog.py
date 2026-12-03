"""
runlog.py -- keep a log file of every terminal run (M1)
=======================================================
Used by: scripts/run_pipeline.py, scripts/compare_timing.py.
Writes: logs/<timestamp>_<name>.log

Everything the run prints still appears live in the terminal, and the same
lines are also written to a log file, so a run started before bed can be read
the next morning even without `| tee`. Error messages (tracebacks) go to the
log as well, because both stdout and stderr are copied.

    with run_log(cfg, "region,patches"):
        run(cfg, "region,patches")

M5 fix (the "Exception ignored in atexit callback ... I/O operation on closed
file" message at the end of a run): some libraries (colorama, imported by
skgstat) wrap whatever sys.stdout is *at import time*, which during a run is
our _Tee, and write through it again when Python exits. So closing now
(1) puts the real sys.stdout/sys.stderr back BEFORE closing the file, (2) is
safe to call twice, and (3) a _Tee whose file is closed just writes to the
terminal, for anyone who kept a reference to it.
"""
import contextlib
import re
import sys
import time

from .config import resolve_path


class _Tee:
    """A stand-in for sys.stdout / sys.stderr that writes to two places."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.stream.write(text)
        if not self.file.closed:       # after the run: terminal only (see module docstring)
            self.file.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        if not self.file.closed:
            self.file.flush()

    def isatty(self):                  # progress output may ask whether it is a terminal
        return self.stream.isatty()

    def __getattr__(self, name):       # anything else (encoding, fileno, ...) from the real stream
        return getattr(self.stream, name)


class RunLog:
    """Copies stdout + stderr into a log file until close() is called."""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", buffering=1)        # line-buffered: readable while running
        self._old = (sys.stdout, sys.stderr)
        self._tees = (_Tee(sys.stdout, self.file), _Tee(sys.stderr, self.file))
        sys.stdout, sys.stderr = self._tees
        self._closed = False

    def close(self):
        """Restore the real streams first, then close the file. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        # Only put back what we replaced (someone else may have swapped the stream since)
        if sys.stdout is self._tees[0]:
            sys.stdout = self._old[0]
        if sys.stderr is self._tees[1]:
            sys.stderr = self._old[1]
        self.file.close()


def log_path(cfg, name):
    """logs/<YYYYmmdd-HHMMSS>_<name>.log; the name is made safe for a file name."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "run"
    return resolve_path(cfg, "logs_dir") / f"{time.strftime('%Y%m%d-%H%M%S')}_{safe}.log"


@contextlib.contextmanager
def run_log(cfg, name):
    """Copy everything printed inside the `with` block into a new log file."""
    rl = RunLog(log_path(cfg, name))
    try:
        print(f"log file: {rl.path}")
        print(f"command:  {' '.join(sys.argv)}")
        print(f"started:  {time.strftime('%Y-%m-%d %H:%M:%S')}")
        yield rl.path
        print(f"finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    except BaseException:
        # Write the traceback into the log, then let the error continue as usual
        import traceback
        traceback.print_exc(file=rl.file)
        rl.file.write(f"FAILED:   {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        raise
    finally:
        rl.close()
