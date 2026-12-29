#!/bin/bash
# Double-click this file on a Mac to set up and start the NBA Co-Manager server.
# It only installs into the .venv folder next to this file.

stop() {
  echo
  echo "$1"
  echo
  read -r -p "Press Return to close this window."
  exit 1
}

cd "$(dirname "$0")" || stop "Couldn't open the project folder."

echo "NBA Fantasy Co-Manager (read-only)"
echo

# Already running in another window?
if curl -fs -m 2 http://127.0.0.1:8765/health 2>/dev/null | grep -q nba-co-manager; then
  stop "The server is already running in another window. You're all set."
fi

# Use the newest Python we can find. 3.9 is the oldest that works.
PYTHON=""
for name in python3.13 python3.12 python3.11 python3.10 python3 \
            /usr/local/bin/python3 /opt/homebrew/bin/python3 /usr/bin/python3; do
  if "$name" -c 'import sys; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
    PYTHON="$name"
    break
  fi
done

if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "" >/dev/null 2>&1; then
  [ -n "$PYTHON" ] || stop "Python isn't installed. Get Python 3.12 from https://www.python.org/downloads/ then double-click start.command again."
  echo "First-time setup (this can take a few minutes)..."
  "$PYTHON" -m venv --clear .venv || stop "Couldn't create the .venv folder. Install Python 3.12 from https://www.python.org/downloads/ and try again."
fi
source .venv/bin/activate

if python -c 'import sys; sys.exit(sys.version_info >= (3, 12))'; then
  echo "Note: you're on $(python -V). It works, but some features need Python 3.12."
  echo "To get them: install it from python.org, delete the .venv folder, run this again."
  echo "(.venv is hidden. In Finder, press Command + Shift + . to see it.)"
  echo
fi

echo "Checking the required packages..."
python -m pip install --quiet --disable-pip-version-check --upgrade pip \
  || echo "Couldn't update pip. Carrying on."
python -m pip install --quiet --disable-pip-version-check -r requirements.txt \
  || stop "Installing failed. Check your internet connection, then run start.command again."

# The shot model needs a library called libomp. scikit-learn ships a copy, so
# point the Mac at it instead of asking you to install Homebrew.
OMP_DIR="$(python -c 'import os, sklearn; print(os.path.join(os.path.dirname(sklearn.__file__), ".dylibs"))' 2>/dev/null)"
if [ -f "$OMP_DIR/libomp.dylib" ]; then
  export DYLD_LIBRARY_PATH="$OMP_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi

echo
echo "============================================================"
echo "  LEAVE THIS WINDOW OPEN while you use the Chrome extension."
echo "  To stop the server, close this window."
echo "============================================================"
echo
# Hide library version warnings that look alarming but are harmless.
export PYTHONWARNINGS="ignore::UserWarning"
python -m api.server
stop "The server stopped. Run start.command to start it again."
