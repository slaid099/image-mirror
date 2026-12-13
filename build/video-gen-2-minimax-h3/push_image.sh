#!/bin/bash
# Build and push one MiniMax H3 image with a bounded retry.
#
# GHCR occasionally answers the final blob PUT of a multi-gigabyte layer with
# 400/502. The layers stay in the BuildKit cache of the job, so a retry only
# re-sends the blobs that are still missing; a real configuration error fails
# every attempt and still exits non-zero.
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <image-reference> <dockerfile>" >&2
    exit 2
fi

reference=$1
dockerfile=$2
attempts=3

for attempt in $(seq 1 "$attempts"); do
    echo "build ${reference} from ${dockerfile} (attempt ${attempt}/${attempts})"
    if docker buildx build --platform linux/amd64 \
        --provenance=false --sbom=false --push \
        -t "$reference" -f "$dockerfile" .; then
        exit 0
    fi
    if [ "$attempt" -lt "$attempts" ]; then
        delay=$((attempt * 30))
        echo "push of ${reference} failed; retrying in ${delay}s" >&2
        sleep "$delay"
    fi
done

echo "push of ${reference} failed after ${attempts} attempts" >&2
exit 1
