#!/usr/bin/env bash
# Installed ON THE VM as /opt/artha/bin/artha-deploy (root-owned). The GitHub
# deploy key can run nothing else: its authorized_keys entry forces
# /opt/artha/bin/ssh-gate, which only dispatches the commands below.
#   ssh vm <command> [args]
#
# Commands:
#   ping            succeed (connectivity check)
#   login USER      docker login to ghcr.io with a token read from stdin
#   logout          docker logout from ghcr.io
#   logs            last 80 lines of the app container's log
#   snapshot        tag the running app image as :previous (local only) and
#                   print the tag it was deployed as; prints nothing if no app
#                   container exists (first deploy)
#   up TAG          point tag.env at TAG, pull it, recreate the stack
#   rollback        point tag.env at :previous (no pull) and recreate
#   check PATH      HTTP status of PATH from inside the app container
#   prune           remove unused images older than 10 days
set -Eeuo pipefail

ARTHA_DIR=/opt/artha
IMAGE=ghcr.io/assxmption/artha
COMPOSE=(docker compose --env-file "$ARTHA_DIR/tag.env" -f "$ARTHA_DIR/docker-compose.prod.yml")

note() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" >> "$ARTHA_DIR/deploy.log"; }

set_tag() { # atomically rewrite tag.env
  printf 'ARTHA_TAG=%s\n' "$1" > "$ARTHA_DIR/tag.env.tmp"
  mv -f "$ARTHA_DIR/tag.env.tmp" "$ARTHA_DIR/tag.env"
}

cmd="${1:-}"; shift || true
case "$cmd" in
  ping)
    true
    ;;
  login)
    user="${1:?usage: login USER}"
    [[ "$user" =~ ^[A-Za-z0-9-]{1,39}(\[bot\])?$ ]] || { echo "bad user: $user" >&2; exit 2; }
    docker login ghcr.io -u "$user" --password-stdin >/dev/null
    ;;
  logout)
    docker logout ghcr.io >/dev/null || true
    ;;
  logs)
    "${COMPOSE[@]}" logs --no-color --tail 80 app || true
    ;;
  snapshot)
    cid="$("${COMPOSE[@]}" ps -aq app 2>/dev/null | head -n 1 || true)"
    if [[ -n "$cid" ]]; then
      docker tag "$(docker inspect --format '{{.Image}}' "$cid")" "$IMAGE:previous"
      docker inspect --format '{{.Config.Image}}' "$cid" | sed 's/.*://'
    fi
    ;;
  up)
    tag="${1:?usage: up TAG}"
    [[ "$tag" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad tag: $tag" >&2; exit 2; }
    # Pull first (shell env beats --env-file), so a failed pull leaves
    # tag.env and the running stack untouched.
    ARTHA_TAG="$tag" "${COMPOSE[@]}" pull --quiet app
    set_tag "$tag"
    "${COMPOSE[@]}" up -d --remove-orphans
    note "up $tag"
    ;;
  rollback)
    docker image inspect "$IMAGE:previous" >/dev/null
    set_tag previous
    "${COMPOSE[@]}" up -d --remove-orphans
    note "rollback to previous image"
    ;;
  check)
    path="${1:-/api/health/ready}"
    [[ "$path" =~ ^/[A-Za-z0-9/_.-]*$ ]] || { echo "bad path: $path" >&2; exit 2; }
    "${COMPOSE[@]}" exec -T app curl -s -o /dev/null -w '%{http_code}' --max-time 10 \
      "http://localhost:8000$path" || true   # curl prints 000 when unreachable
    ;;
  prune)
    docker image prune -af --filter "until=240h" >/dev/null
    ;;
  *)
    echo "usage: $0 ping|login USER|logout|logs|snapshot|up TAG|rollback|check PATH|prune" >&2
    exit 2
    ;;
esac
