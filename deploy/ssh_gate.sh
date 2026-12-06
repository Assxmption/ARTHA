#!/usr/bin/env bash
# Forced command for the GitHub deploy key (/opt/artha/bin/ssh-gate).
#
# authorized_keys entry:
#   command="/opt/artha/bin/ssh-gate",restrict ssh-ed25519 AAAA... artha-github-deploy
#
# Whatever the client asks to run arrives in SSH_ORIGINAL_COMMAND; only the
# named deploy commands are dispatched to /opt/artha/bin/artha-deploy (which
# validates every argument). No shell, no port forwarding, no PTY: a leaked
# deploy key can redeploy an image from this repo's registry and nothing else.
set -euo pipefail
read -r -a args <<< "${SSH_ORIGINAL_COMMAND:-}"
case "${args[0]:-}" in
  ping|login|logout|logs|snapshot|up|rollback|check|prune)
    logger -t artha-ssh-gate -- "deploy key: ${args[0]}" || true
    exec /opt/artha/bin/artha-deploy "${args[@]}"
    ;;
  *)
    logger -t artha-ssh-gate -- "deploy key: refused '${args[0]:-<empty>}'" || true
    echo "artha: command not allowed for this key" >&2
    exit 126
    ;;
esac
