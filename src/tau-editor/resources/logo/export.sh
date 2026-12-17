#!/bin/sh
# re-exports the logo from tau.svg after an edit: tau.png (512 px, the editor resamples it to each size it draws) and
# tau.ico (the Windows exe's icon, tau-editor.rc); through Inkscape only, the disc's mesh gradient is lost elsewhere
set -e
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

inkscape tau.svg --export-type=png --export-width=512 --export-filename=tau.png

# Windows' icon sizes: 100-250 % small icons, Explorer's views
sizes="16 20 24 32 40 48 64 256"
for s in $sizes; do
    inkscape tau.svg --export-type=png --export-width="$s" --export-filename="$tmp/$s.png"
done
magick $(for s in $sizes; do printf '%s ' "$tmp/$s.png"; done) tau.ico
