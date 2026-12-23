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

project=${repo:-$workspace}
cr=$(printf '\r')
# The settings directory itself also holds credentials and session history. Only personal Markdown
# instructions and the personal skills subtree are context sources, even inside a trusted checkout.
approved() {
    # Command substitution would otherwise strip trailing newlines from the resolved filename.
    resolved=$(realpath "$1" 2>/dev/null && printf .) || return 1
    target=${resolved%"$newline".}
    case $target in "$boundary"|"$boundary"/*) ;; *) return 1 ;; esac
    case $target in "$home"/sessions|"$home"/sessions/*) return 1 ;; esac
    if [ "$tag" = user_instructions ]; then
        case $target in "$home"/worktrees/*|"$home"/workspaces/*) return 1 ;; *.md) ;; *) return 1 ;; esac
    else
        # Worktrees are often rooted under Firmhand home, but can't reach outside their own boundary.
        case $boundary in "$home"/*) return 0 ;; esac
        case $target in "$home"|"$home"/*) return 1 ;; esac
    fi
}

# Check the resolved file before reading, including intermediate skill directories. Never open a pipe or
# interpret the requested path as a glob in mlld. Bound the copy even for four-byte UTF-8 and CRLF text.
index=0
copy_context() {
    case $1 in *"$newline"*|*"$cr"*) return 1 ;; esac
    [ -f "$1" ] && approved "$1" && [ -f "$target" ] || return 1
    head -c "$2" < "$target" > "$stage/excerpt" || return 1
    # The byte ceiling may leave a partial UTF-8 character after the last character we need.
    iconv -c -f UTF-8 -t UTF-8 < "$stage/excerpt" > "$stage/$index.txt" 2>/dev/null ||
        [ -s "$stage/$index.txt" ] || return 1
    printf '%s %s\n' "$tag" "$1"
    index=$((index + 1))
}
while IFS= read -r entry || [ -n "$entry" ]; do
    tag=${entry%% *}
    rest=${entry#* }
    names=${rest%% *}
    base=${rest#* }
    boundary=$project
    case $tag in
        skill)
            if [ "$base" = "$home/skills" ]; then boundary=$base; fi
            [ -d "$base" ] && approved "$base" || continue
            for path in "$base"/*/"$names"; do copy_context "$path" 32004 || :; done ;;
        user_instructions|project_instructions)
            if [ "$tag" = user_instructions ]; then boundary=$home; fi
            if ! copy_context "$base/${names%%:*}" 160004 && [ "$names" != "${names#*:}" ]; then
                copy_context "$base/${names#*:}" 160004 || :
            fi ;;
        *) echo 'Invalid context source' >&2; exit 1 ;;
    esac
done < "$stage/roots" > "$stage/index.txt"
