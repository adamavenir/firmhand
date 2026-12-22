#!/bin/sh
# Only live execute can pin @mlld/run outside the installed agent's project root.
set -eu
agent=$(CDPATH='' cd -P "$(dirname "$0")" && pwd -P)
bin=${FIRMHAND_MLLD_BIN:-mlld}
workspace=$(pwd -P)

# A workspace binding does not perform Firmhand's project session preflight check.
dir=$workspace
while :; do
    if [ -e "$dir/mlld-config.json" ] || [ -L "$dir/mlld-config.json" ]; then
        echo 'Use firmhand -p for workspaces with an mlld project policy session.' >&2
        exit 1
    fi
    [ "$dir" != / ] || break
    dir=$(dirname "$dir")
done

# The child shares the interpreter process. Do not rely on command-only secret scrubbing.
request=$(MLLD_FIRMHAND_WORKSPACE="$workspace" "$bin" --no-checkpoint "$agent/launch.mld" "$@")
reply=$(printf '%s' "$request" | tr -d '\n' | env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
    MLLD_BOX="${MLLD_BOX:-on}" FIRMHAND_MLLD_BIN="$bin" "$bin" serve live --stdio | tail -n 1)
# The CLI only waits briefly for stdin, so start it once the response is ready.
printf '%s' "$reply" | "$bin" --no-checkpoint "$agent/reply.mld"
