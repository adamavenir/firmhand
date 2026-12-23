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

# Only the selected variable name travels with the request. Keep the key out of argv and live protocol data.
launch=$(MLLD_FIRMHAND_WORKSPACE="$workspace" "$bin" --no-checkpoint "$agent/launch.mld" "$@")
newline='
'
credential=${launch%%"$newline"*}
request=$(printf '%s' "${launch#*"$newline"}" | tr -d '\n')
case $credential in
    OPENAI_API_KEY) key=${OPENAI_API_KEY:?Set OPENAI_API_KEY for standalone API key execution} ;;
    ANTHROPIC_API_KEY) key=${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY for standalone API key execution} ;;
    none) key='' ;;
    *) echo 'Invalid standalone credential selection' >&2; exit 1 ;;
esac
unset OPENAI_API_KEY ANTHROPIC_API_KEY
case $key in *"$newline"*) echo 'Expected a single-line API key' >&2; exit 1 ;; esac

# Read a private pipe in a clean shell and close it before starting the interpreter.
reply=$(printf '%s\n' "$key" | env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
    MLLD_BOX="${MLLD_BOX:-on}" FIRMHAND_MLLD_BIN="$bin" /bin/sh -ec '
        if [ "$1" != none ]; then
            IFS= read -r "$1" <&3
            export "$1"
        fi
        exec "$FIRMHAND_MLLD_BIN" serve live --stdio 3<&-
    ' sh "$credential" 3<&0 <<EOF | tail -n 1
$request
EOF
)
unset key
# The CLI only waits briefly for stdin, so start it once the response is ready.
printf '%s' "$reply" | "$bin" --no-checkpoint "$agent/reply.mld"
