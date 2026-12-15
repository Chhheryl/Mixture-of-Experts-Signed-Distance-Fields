#!/bin/sh
# Build docs/report.pdf from docs/report.md: pandoc renders styled HTML
# (docs/report.css), then headless Chrome prints it to PDF. Figures are read
# from docs/figures/; links stay clickable. Math ($...$, $$...$$) is typeset
# with KaTeX, which pandoc downloads and embeds, so the build needs network.
#
# Usage: ./scripts/build_report_pdf.sh
# Needs: pandoc >= 3, Google Chrome (or set CHROME=/path/to/chrome).
set -eu

cd "$(dirname "$0")/.."
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
HTML=docs/report.html

pandoc docs/report.md \
  --from markdown-implicit_figures+lists_without_preceding_blankline \
  --to html5 --standalone --embed-resources --math-method=katex \
  --resource-path=docs \
  --css docs/report.css \
  --metadata title="Mixture-of-Experts Signed Distance Fields" \
  --variable pagetitle="Mixture-of-Experts Signed Distance Fields" \
  --variable title="" \
  --output "$HTML"

"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=docs/report.pdf "file://$PWD/$HTML" 2>/dev/null

rm -f "$HTML"
echo "wrote docs/report.pdf"
