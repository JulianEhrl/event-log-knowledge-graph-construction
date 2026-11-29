#!/bin/sh
# Linux (and macOS via start.command): set up on first start and open the tool.
# Run as `sh start.sh` from a terminal; that works without the executable bit,
# which a ZIP download may drop. Everything else happens in elkg/launcher.py;
# this only finds a Python that is new enough to run it.
cd "$(dirname "$0")" || exit 1

PYTHON=""
FOUND=""
for candidate in python3.12 python3 python; do
    command -v "$candidate" >/dev/null 2>&1 || continue
    FOUND="$candidate"
    # the launcher itself needs 3.10; an old `python` may still be Python 2
    if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    if [ -n "$FOUND" ]; then
        echo "Python is too old ($("$FOUND" --version 2>&1)), the tool needs at least 3.10."
    else
        echo "Python is missing."
    fi
    echo "Please install Python 3.12: https://www.python.org/downloads/"
    echo "(on Linux through the package manager, e.g. 'sudo apt install python3 python3-venv')"
    status=1
else
    "$PYTHON" -m elkg.launcher "$@"
    status=$?
fi

if [ "$status" -ne 0 ]; then
    echo
    printf "Press Enter to close the window."
    read -r _
fi
exit "$status"
