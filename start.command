#!/bin/sh
# macOS: double-click to set up (first start) and open the tool.
# Finder opens .command files in Terminal; the work is done by start.sh,
# which Linux uses directly.
exec sh "$(dirname "$0")/start.sh" "$@"
