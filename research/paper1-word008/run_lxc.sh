#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
py=${PAPER1_PYTHON:-/home/lbx/hsi-pioneer271828/envs/hsi/bin/python}
out=${1:?choose a new output directory}
mkdir "$out"
exec > >(tee "$out/pipeline.log") 2>&1
hostname
systemd-detect-virt
"$py" --version
soffice --version
name=008_Paper1_Residual_Deployment_and_Mechanism
"$py" word008.py inputs "$out"
"$py" negative.py inputs "$out/$name.docx" | tee "$out/negative.json"
mkdir "$out/render"
profile=$(mktemp -d "$out/lo-profile.XXXXXX")
soffice "-env:UserInstallation=file://$(realpath "$profile")" --headless \
    --convert-to pdf:writer_pdf_Export --outdir "$out/render" "$out/$name.docx" > "$out/render.log" 2>&1
pdftoppm -r 144 -png "$out/render/$name.pdf" "$out/render/page" >> "$out/render.log" 2>&1
pdfinfo "$out/render/$name.pdf" > "$out/pdfinfo.txt"
pdftotext -layout "$out/render/$name.pdf" "$out/render-layout.txt"
"$py" render_qa.py "$out"
(cd "$out" && sha256sum "$name.docx" "render/$name.pdf" structural-qa.json negative.json render-qa.json > SHA256SUMS.txt)
