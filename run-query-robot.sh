#!/usr/bin/env bash
# (Re)build and start the GAMI query-set robot.
# Queries live in .configs/queries/<label>.txt (mounted, so edits only need: docker restart gami-query-robot)
set -e
cd "$(dirname "$0")"
docker build -q -f Dockerfile.query -t gami-query-robot . >/dev/null
docker rm -f gami-query-robot >/dev/null 2>&1 || true
docker run -d --name gami-query-robot --restart unless-stopped --network host \
  --env-file .env.gami-query \
  -v "$PWD/state:/state" \
  -v "$PWD/.configs/queries:/app/.configs/queries:ro" \
  gami-query-robot
