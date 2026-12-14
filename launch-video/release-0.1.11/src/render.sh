#!/bin/sh
# Render infographic.html to ../infographic.png (1920x1080) with headless Chrome.
#   sh render.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
profile=$(mktemp -d)
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --user-data-dir="$profile" --no-first-run --disable-extensions \
  --hide-scrollbars --window-size=1920,1080 --force-device-scale-factor=1 \
  --screenshot="$here/../infographic.png" "file://$here/infographic.html" 2>/dev/null
rm -rf "$profile"
sips -g pixelWidth -g pixelHeight "$here/../infographic.png" | tail -2
