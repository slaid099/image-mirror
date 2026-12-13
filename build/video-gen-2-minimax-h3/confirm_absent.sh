#!/bin/bash
# Wait until every given image reference stops resolving.
#
# GHCR is eventually consistent about tag deletion: a tag can keep resolving
# for a short while after its package version is gone, and an immediate check
# fails the job on a promotion that actually succeeded. Poll each reference
# for a bounded time and fail only when it still resolves at the deadline.
#
#   ATTEMPTS (default 24)  how many checks per reference
#   DELAY    (default 5)   seconds between checks
set -uo pipefail

if [ "$#" -eq 0 ]; then
    echo "usage: $0 <image-reference>..." >&2
    exit 2
fi

attempts=${ATTEMPTS:-24}
delay=${DELAY:-5}
failed=0

for reference in "$@"; do
    still_there=1
    for _ in $(seq 1 "$attempts"); do
        if ! docker buildx imagetools inspect "$reference" >/dev/null 2>&1; then
            still_there=0
            break
        fi
        sleep "$delay"
    done
    if [ "$still_there" -ne 0 ]; then
        echo "::error::$reference still resolves after $attempts checks" >&2
        failed=1
    else
        echo "absent: $reference"
    fi
done

exit "$failed"
