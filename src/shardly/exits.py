"""Process exit codes, defined once.

Two modules return them (`cli.py` for the command surface, `media.py` for the
one-shot runtimes). A second copy of `2` is how "usage error" quietly becomes
"failure" in one path and not the other.
"""

from __future__ import annotations

OK = 0
FAIL = 1
USAGE = 2
