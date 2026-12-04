"""Verify PDF page anchors and prepare page-by-page visual review sheets."""
import json
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw

ANCHORS = ("Figure 4.", "Appendix H", "Appendix I", *(f"Table H{i}." for i in range(1,4)),
           *(f"Table I{i}." for i in range(1,6)), "110.75", "Conclusion")


def main(out):
    raw = (out/"render-layout.txt").read_text()
    pages = raw.split("\f")
    if not pages[-1].strip():
        pages.pop()
    matches = {anchor:[i+1 for i,page in enumerate(pages) if anchor in page] for anchor in ANCHORS}
    if not all(matches.values()) or any(not p.strip() for p in pages):
        raise ValueError("missing exhibit or blank page")
    images = sorted((out/"render").glob("page-*.png"), key=lambda p:int(re.search(r"(\d+)$",p.stem)[1]))
    if len(images)!=len(pages):
        raise ValueError("mismatch between PNG and PDF page inventories")
    for group in range(0,len(images),6):
        sheet = Image.new("RGB",(1260,1190),"#ebeff4")
        labels = ImageDraw.Draw(sheet)
        for j,path in enumerate(images[group:group+6]):
            with Image.open(path) as pg:
                pg.thumbnail((392,552),Image.Resampling.LANCZOS)
                xx,yy = (j % 3)*420,(j//3)*595
                sheet.paste(pg,(xx+(420-pg.width)//2,yy+30))
                labels.text((xx+12,yy+9),f"Page {group+j+1}",fill="#17304d")
        sheet.save(out/f"sheet-{group//6+1:02}.png")
    (out/"render-qa.json").write_text(json.dumps({"pages":len(pages),"anchors":matches},indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
