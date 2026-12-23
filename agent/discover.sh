# Sourced in a subshell by direct.sh, after removing provider credentials and only for new sessions.
# Keep the OS probes separate from the mlld process, whose project is the installed agent.
export LC_ALL=C
os=$(uname -s)
case $os in
    Darwin) os="macOS $(sw_vers -productVersion)" ;;
    *) os="$os $(uname -r)" ;;
esac
shell=${SHELL:-sh}
repo=$(git -c core.fsmonitor=false rev-parse --show-toplevel 2>/dev/null) || repo=''
home=$(cd -P "${FIRMHAND_HOME:-$HOME/.firmhand}" && pwd -P)
mcp=no
if command -v firmhand >/dev/null 2>&1; then mcp=yes; fi
export MLLD_FIRMHAND_HOME="$home" MLLD_FIRMHAND_SHELL="${shell##*/}" MLLD_FIRMHAND_OS="$os ($(uname -m))"
export MLLD_FIRMHAND_REPO="$repo" MLLD_FIRMHAND_TODAY="$(date +%Y-%m-%d)" MLLD_FIRMHAND_MCP="$mcp"
stage=$tmp/context
plan --discover > "$stage/roots"

# Check the resolved file before reading, including intermediate skill directories. Never open a pipe or
# interpret the requested path as a glob in mlld. Bound the copy even for four-byte UTF-8 and CRLF text.
index=0
copy_context() {
    [ -f "$1" ] && [ "$(realpath "$1")" = "$1" ] || return 0
    case $1 in *"$newline"*) return 0 ;; esac
    head -c "$2" < "$1" > "$stage/excerpt"
    # The byte ceiling may leave a partial UTF-8 character after the last character we need.
    iconv -c -f UTF-8 -t UTF-8 < "$stage/excerpt" > "$stage/$index.txt" 2>/dev/null || [ -s "$stage/$index.txt" ]
    printf '%s %s\n' "$tag" "$1"
    index=$((index + 1))
}
while IFS= read -r entry || [ -n "$entry" ]; do
    tag=${entry%% *}
    base=${entry#* }
    case $tag in
        skill)
            [ -d "$base" ] && [ "$(realpath "$base")" = "$base" ] || continue
            for path in "$base"/*/SKILL.md; do copy_context "$path" 32004; done ;;
        user_instructions) copy_context "$base/AGENTS.md" 160004 ;;
        project_instructions)
            if [ -f "$base/AGENTS.md" ]; then copy_context "$base/AGENTS.md" 160004
            else copy_context "$base/CLAUDE.md" 160004; fi ;;
        *) echo 'Invalid context source' >&2; exit 1 ;;
    esac
done < "$stage/roots" > "$stage/index.txt"
