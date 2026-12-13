#!/bin/bash
# Container entrypoint. The real logic lives in /opt/h3/boot.sh so a Vast
# onstart command can run the same boot path when the entrypoint is overridden.
set -euo pipefail
exec /opt/h3/boot.sh "$@"
