#!/bin/sh
# Build on each target OS/architecture. Never copy a developer's home, settings or credentials into the bundle.
set -eu
cd "$(dirname "$0")/../.."
uv run --with pyinstaller pyinstaller --noconfirm --clean --onedir --name firmhand \
  --distpath desktop/runtime --workpath desktop/.pyinstaller --specpath desktop/.pyinstaller \
  --collect-all firmhand --collect-all anthropic --collect-all prompt_toolkit --collect-all rich \
  --hidden-import firmhand.terminal_child --hidden-import firmhand.__main__ desktop/bundle_entry.py
FIRMHAND_HOME="$(mktemp -d)" desktop/runtime/firmhand/firmhand --version
