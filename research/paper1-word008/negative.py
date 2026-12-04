"""Prove that the Word 008 checks reject scientific and package regressions."""
import copy
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from lxml import etree

import evidence as e
import word008 as w


def reject(label, operation, expected):
    try:
        operation()
    except ValueError as exc:
        e.require(expected in str(exc), f"wrong failure for {label}: {exc}")
        return label
    raise ValueError(f"accepted negative case: {label}")


def modify_docx(src, out, mutation):
    with ZipFile(src) as source, ZipFile(out,"x") as target:
        document = w.tree(source,w.DOC)
        mutation(document)
        for part in source.infolist():
            data = etree.tostring(document) if part.filename==w.DOC else source.read(part.filename)
            target.writestr(copy.copy(part),data)


def change_our_table(d):
    w.find(d,"w:body/w:tbl[24]//w:t")[8].text = "110.75 ms full transaction"


def change_old_formula(d):
    w.find(d,".//m:oMath//m:t")[0].text = "changed"


def detach_svg(d):
    svg = next(d.iter(w.SVG+"svgBlip"))
    svg.getparent().remove(svg)


def main(source, output):
    exhibits = w.collect(source)
    negatives = []
    with TemporaryDirectory() as tmp:
        temp = Path(tmp)
        for name,mutation,expected in (
            ("changed editable timing cell",change_our_table,"editable exhibit"),
            ("changed inherited equation",change_old_formula,"changed"),
            ("deleted vector relationship",detach_svg,"missing SVG"),
        ):
            mutant = temp/(str(len(negatives))+".docx")
            modify_docx(output,mutant,mutation)
            negatives.append(reject(name,lambda:w.validate(source,mutant,exhibits),expected))
        copied = temp/"copy"
        shutil.copytree(source,copied)
        provenance = copied/"session-graph-replay.json"
        mutant = e.read(provenance)
        target = mutant["warm"][1]["scans"]["int8-reuse"]
        target["head_hashes"][0]["fused"] = "a"*64
        provenance.write_text(json.dumps(mutant))
        negatives.append(reject("changed pinned receipt",lambda:e.inputs(copied),"source pin"))
        negatives.append(reject("within-route probability drift",lambda:e.recompute_wp10(copied),"endpoint drift"))
        subset = copied/"wp06-release/seed-64/classes.csv"
        text = subset.read_text()
        before = next(line for line in text.splitlines()
                      if ",diagnostic_direct,150,fused,7,0,0," in line)
        subset.write_text(text.replace(before,before.replace(",fused,7,0,0,",",fused,7,0,1,0"),1))
        negatives.append(reject("changed directly reached denominator",
                                lambda:e.recompute_wp06(copied),"paired class denominators"))
    print(json.dumps({"passed":len(negatives),"negative_cases":negatives},indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
