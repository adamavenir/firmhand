#!/bin/sh
# Only live execute can pin @mlld/run outside the installed agent's project root.
set -eu
# No provider credentials in helpers, discovery, replay, or the launcher interpreter.
unset openai anthropic key
openai=${OPENAI_API_KEY-}
anthropic=${ANTHROPIC_API_KEY-}
unset OPENAI_API_KEY ANTHROPIC_API_KEY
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

umask 077
# mlld reserves --resume for unfinished program runs; this flag names a Firmhand conversation instead.
for arg do
    shift
    case $arg in
        --resume) arg=--session ;;
        --resume=*) arg=--session=${arg#*=} ;;
    esac
    set -- "$@" "$arg"
done
launch=$(MLLD_FIRMHAND_WORKSPACE="$workspace" MLLD_FIRMHAND_DATE=$(date +%Y%m%d-%H%M%S) \
    "$bin" --no-checkpoint "$agent/launch.mld" "$@")
newline='
'
IFS=' ' read -r credential mode sid provider base <<EOF
${launch%%"$newline"*}
EOF
launch=${launch#*"$newline"}
case $credential in
    OPENAI_API_KEY) key=${openai:?Set OPENAI_API_KEY for standalone API key execution} ;;
    ANTHROPIC_API_KEY) key=${anthropic:?Set ANTHROPIC_API_KEY for standalone API key execution} ;;
    none) key='' ;;
    *) echo 'Invalid standalone credential selection' >&2; exit 1 ;;
esac
unset openai anthropic
case $key in *"$newline"*) echo 'Expected a single-line API key' >&2; exit 1 ;; esac

sessions=${FIRMHAND_HOME:-"$HOME/.firmhand"}/sessions
mkdir -p "$sessions"
dir=$(cd -P "$sessions" && pwd -P)/$sid
if [ "$mode" = new ]; then
    mkdir "$dir" "$dir/.state"
    cp "$agent/prompt.md" "$dir/prompt.md"
    # Anchor history here even when FIRMHAND_HOME is inside a checkout.
    printf '{}\n' > "$dir/mlld-config.json"
elif [ ! -d "$dir/.state" ] || [ -L "$dir" ] || [ -L "$dir/.state" ]; then
    echo 'Unknown session ID' >&2; exit 1
fi
exec 9>>"$dir/.state/session.lock"
if command -v flock >/dev/null 2>&1; then
    flock -n 9 || { echo 'Session is busy' >&2; exit 1; }
else
    # macOS ships the flock system call but not the flock utility. The shell keeps descriptor 9 open.
    perl -e 'open my $f, ">&=9" or die; flock($f, 6) or die "Session is busy\n"'
fi
printf 'Session: %s\n' "$sid" >&2
tmp=$(mktemp -d "$dir/.state/save.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export MLLD_FIRMHAND_SESSION="$dir" MLLD_FIRMHAND_HISTORY="$tmp/history.json" MLLD_FIRMHAND_TMP="$tmp"
plan() {
    printf '%s\n' "$launch" | "$bin" --no-checkpoint "$agent/session-request.mld" "$@"
}
tape() {
    "$bin" tape "$@" --name history --host firmhand --session "$history" --base-path "$dir" --json || {
        echo "Session tape $1 failed" >&2; exit 1
    }
}
wire() { printf '%s' "$1" | tr -d '\n'; printf '\n'; }
history=$sid
if [ "$mode" = resume ]; then
    replay=$(plan --read)
    history=${replay%%"$newline"*}
    tape verify > "$tmp/verified.json"
    wire "${replay#*"$newline"}" | "$bin" serve live --stdio | tail -n 1 > "$tmp/history.json"
else
    mkdir "$tmp/context"
    ( . "$agent/discover.sh" )
fi
MLLD_FIRMHAND_ACCOUNT=$(printf '%s\n%s\n%s\n%s.' "$history" "$provider" "$base" "$key" |
    env -i HOME="$HOME" PATH="$PATH" "$bin" --no-checkpoint "$agent/session-identity.mld" 9>&-)
export MLLD_FIRMHAND_ACCOUNT
transcript_sha() {
    if [ -L "$dir/transcript.json" ]; then echo 'Refusing linked transcript' >&2; exit 1; fi
    [ -f "$dir/transcript.json" ] || return 0
    # Hash the exact bytes even when the working copy is not valid JSON.
    if command -v sha256sum >/dev/null 2>&1; then sum=$(sha256sum < "$dir/transcript.json")
    else sum=$(shasum -a 256 < "$dir/transcript.json"); fi
    printf '%s\n' "${sum%% *}"
}
expected=$(transcript_sha)
request=$(plan)
# Raw skill excerpts must be gone before the first model-authored script can run.
if [ "$mode" = new ]; then rm -rf "$tmp/context"; fi

# Keep the credentialed process isolated from history, including the lock descriptor and all host callbacks.
mkfifo "$tmp/input" "$tmp/output"
(
    printf '%s\n' "$key" | env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
        MLLD_BOX="${MLLD_BOX:-on}" FIRMHAND_MLLD_BIN="$bin" /bin/sh -ec '
            if [ "$1" != none ]; then
                IFS= read -r "$1" <&3
                export "$1"
            fi
            exec "$FIRMHAND_MLLD_BIN" serve live --stdio 3<&-
        ' sh "$credential" 3<&0 < "$tmp/input" > "$tmp/output"
) 9>&- &
pid=$!
unset key
exec 4>"$tmp/input" 5<"$tmp/output"
wire "$request" >&4
# session-store emits a closed vocabulary of operations, followed by the response body. No paths,
# commands or operation names come from record content or from files found in the staging directory.
set -f
export MLLD_FIRMHAND_OPEN=no
while IFS= read -r frame <&5; do
    case $frame in
        *'"host:call"'*) MLLD_FIRMHAND_CURRENT=$(transcript_sha); export MLLD_FIRMHAND_CURRENT ;;
    esac
    packet=$(printf '%s\n' "$frame" | "$bin" --no-checkpoint "$agent/session-store.mld")
    for op in ${packet%%"$newline"*}; do
        case $op in
            skip) continue 2 ;;
            read) expected=$MLLD_FIRMHAND_CURRENT ;;
            check)
                current=$(transcript_sha)
                if [ "$current" != "$expected" ]; then
                    echo 'Transcript changed during save. Resume to load the edit.' >&2; exit 1
                fi ;;
            open) tape open >/dev/null; MLLD_FIRMHAND_OPEN=yes ;;
            record)
                cut -c 2- "$tmp/records" > "$tmp/batch"
                tape record --batch - < "$tmp/batch" >/dev/null
                rm "$tmp/records" "$tmp/batch" ;;
            journal)
                if [ -L "$dir/log" ] || [ -L "$dir/log/journal.jsonl" ]; then
                    echo 'Refusing linked journal' >&2; exit 1
                fi
                mkdir -p "$dir/log"
                cut -c 2- "$tmp/journal" >> "$dir/log/journal.jsonl"
                rm "$tmp/journal" ;;
            session.json|config.json|task.md) mv "$tmp/$op" "$dir/$op" ;;
            transcript:*) mv "$tmp/transcript.json" "$dir/transcript.json"; expected=${op#*:} ;;
            meta) mv "$tmp/meta.json" "$dir/.state/meta.json" ;;
            image)
                result=$(printf '%s\n' "${packet#*"$newline"}" | \
                    /bin/sh "$agent/image.sh" "$workspace" "$dir" "$tmp" "${TMPDIR:-/tmp}") ||
                    result='could not read image.'
                reply=$(printf '%s' "$result" | "$bin" --no-checkpoint "$agent/session-store.mld" --image-reply)
                wire "$reply" >&4
                unset result reply ;;
            reply) wire "${packet#*"$newline"}" >&4 ;;
            wait) exec 4>&-; wait "$pid" ;;
            close) tape close >/dev/null ;;
            done) printf '%s\n' "${packet#*"$newline"}"; exit 0 ;;
            *) echo 'Invalid session callback' >&2; exit 1 ;;
        esac
    done
done
echo 'Standalone workspace launch failed' >&2
exit 1
