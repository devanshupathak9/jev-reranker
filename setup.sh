#!/usr/bin/env bash
# Create .venv, install everything, run the offline tests.
#
#   source setup.sh     # also leaves the venv activated in your shell
#   bash setup.sh       # same, but you activate it yourself afterwards
#
# No `set -e`: this file is meant to be sourced, and exiting would close your shell.

_jev_setup() {
    local root
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    cd "$root" || return 1

    # A venv only works at the path it was created in; rebuild it if it was moved or copied.
    if [ -d .venv ] && ! grep -q "VIRTUAL_ENV=['\"]\?$root/.venv" .venv/bin/activate 2>/dev/null; then
        echo "Existing .venv was created somewhere else, rebuilding it"
        rm -rf .venv
    fi
    if [ ! -d .venv ]; then
        python3 -m venv .venv || { echo "venv failed; on Ubuntu/Debian run: sudo apt install python3-venv"; return 1; }
    fi

    # shellcheck disable=SC1091
    source .venv/bin/activate
    python -m pip install -q --upgrade pip &&
        python -m pip install -q -r requirements.txt &&
        python -m pip install -q -e . || { echo "pip install failed"; return 1; }

    [ -f .env ] || { cp .env.example .env && echo "Created .env from .env.example: add your API keys"; }

    python -m pytest -q tests || return 1
    echo "Ready. Python: $(command -v python)"
}

_jev_setup
_status=$?
unset -f _jev_setup
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    # executed, not sourced: the activation above dies with this process
    [ $_status -eq 0 ] && echo "Now run: source .venv/bin/activate"
    exit $_status
fi
return $_status
