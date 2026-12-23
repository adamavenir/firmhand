#!/bin/sh
# Only the uncredentialed session writer invokes this binary-file adapter.
set -eu
umask 077
export LC_ALL=C
workspace=$1
session=$2
stage=$3
scratch=$4
IFS= read -r mode
IFS= read -r limit
IFS= read -r source
blobs=$session/image-blobs
reject() { printf '%s\n' "$1"; exit 0; }
invalid() { reject 'invalid image snapshot.'; }
[ ! -L "$blobs" ] || invalid
case $mode in
    expand)
        case $source in ''|*[!0-9a-f]*) invalid ;; esac
        [ "${#source}" = 64 ] || invalid
        path=$blobs/$source
        [ ! -L "$path" ] || invalid
        limit=20000000 ;;
    capture)
        case $limit in ''|*[!0-9]*) exit 1 ;; esac
        [ "$limit" -gt 0 ] && [ "$limit" -le 20000000 ] || exit 1
        case $source in
            [Ff][Ii][Ll][Ee]:*)
                source=$(perl -e '
                    $_ = shift;
                    s/^file://i;
                    s/[?#].*//;
                    if (m{^//}) { s{^//(?:localhost)?(?=/)}{}i or exit 1 }
                    m{^/} or exit 1;
                    s/%([0-9a-f]{2})/chr(hex $1)/egi;
                    exit 1 if /[\0\r\n]/;
                    print;
                ' "$source") || reject 'not a local file URL.' ;;
        esac
        case $source in
            /*) path=$source ;;
            '~/'*) path=$HOME/${source#*/} ;;
            *) path=$workspace/$source ;;
        esac
        path=$(realpath "$path" 2>/dev/null) || reject 'image does not exist or is not a regular file.'
        temp=$(realpath /tmp)
        scratch=$(realpath "$scratch" 2>/dev/null) || scratch=$temp
        case $path in
            "$workspace"/*|"$temp"/*|"$scratch"/*) ;;
            "$session/images"/*) [ ! -L "$session/images" ] || invalid ;;
            *) reject 'image is outside the working, attachment and temporary directories.' ;;
        esac ;;
    *) exit 1 ;;
esac
[ -f "$path" ] || reject 'image does not exist or is not a regular file.'
# Hash, sniff and encode the same bounded copy, even when the workspace file changes during the request.
file=$(mktemp "$stage/image.XXXXXX")
trap 'rm -f "$file"' EXIT
head -c "$((limit + 1))" < "$path" > "$file"
[ "$(wc -c < "$file")" -le "$limit" ] || reject 'image is too large.'
case $(od -An -tx1 -N12 "$file" | tr -d ' \n') in
    89504e470d0a1a0a*) mime=image/png ;;
    ffd8ff*) mime=image/jpeg ;;
    474946383761*|474946383961*) mime=image/gif ;;
    52494646????????57454250*) mime=image/webp ;;
    *) reject 'not a supported PNG, JPEG, GIF or WEBP image.' ;;
esac
if command -v sha256sum >/dev/null 2>&1; then sum=$(sha256sum < "$file"); else sum=$(shasum -a 256 < "$file"); fi
hash=${sum%% *}
if [ "$mode" = expand ]; then
    [ "$source" = "$hash" ] || reject 'image snapshot has changed.'
    printf 'data:%s;base64,' "$mime"
    encoded=$(base64 < "$file")
    printf '%s' "$encoded" | tr -d '\n'
else
    mkdir -p "$blobs"
    [ ! -L "$blobs/$hash" ] || invalid
    if [ ! -e "$blobs/$hash" ]; then mv "$file" "$blobs/$hash"; fi
    printf 'firmhand-image:%s\n' "$hash"
fi
