#!/usr/bin/env bash
# Build the hosted demo and push it to the gh-pages branch.
# To change the photos, first run: python -m dump_worker export <sorted dump> web/public/demo --mosaic <photo id>
# Without web/public/demo, the photos that are already online are used again.
set -euo pipefail
cd "$(dirname "$0")/.."
photos=web/public/demo
git fetch -q origin gh-pages 2>/dev/null && live=$(git rev-parse FETCH_HEAD) || live=""

if [ ! -f "$photos/layout.json" ]; then
  [ -n "$live" ] || { echo "no photos: run the export first" >&2; exit 1; }
  mkdir -p web/public
  git archive "$live" demo | tar -x -C web/public
fi
(cd web && npm run build:demo)
touch web/out/.nojekyll # or Pages would skip the _next folder

# commit web/out as the whole branch, through a separate index so your checkout stays as it is
export GIT_INDEX_FILE; GIT_INDEX_FILE=$(mktemp -u)
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git --work-tree=web/out add -A -f .
tree=$(git write-tree)
if [ -n "$live" ] && [ "$tree" = "$(git rev-parse "$live^{tree}")" ]; then echo "already up to date"; exit; fi
commit=$(git commit-tree "$tree" ${live:+-p "$live"} -m "${1:-Publish the demo from $(git rev-parse --short HEAD)}")
git push origin "$commit:refs/heads/gh-pages"
