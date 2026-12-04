"""Assemble and validate Paper 1 Word 008 without rewriting Word 007 package parts."""
import argparse
from copy import copy, deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree as x

from evidence import inputs, recompute_wp06, recompute_wp10, require
import manuscript as prose
from tables import tables

NAME = "008_Paper1_Residual_Deployment_and_Mechanism"
FIGURE = "F4-deployment-and-journal-175mm"
DOC = "word/document.xml"
RELS = "word/_rels/document.xml.rels"
TYPES = "[Content_Types].xml"
CT = "{http://schemas.openxmlformats.org/package/2006/content-types}"
PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
PIC = "{http://schemas.openxmlformats.org/drawingml/2006/picture}"
SVG = "{http://schemas.microsoft.com/office/drawing/2016/SVG/main}"
NS = dict(w=W[1:-1], wp=WP[1:-1], m="http://schemas.openxmlformats.org/officeDocument/2006/math")
IMAGE = R[1:-1] + "/image"
FORMULA = "[[formula]]"
PRESERVED = (".//m:oMath", ".//m:oMathPara", ".//w:fldSimple", ".//w:instrText",
             ".//w:fldChar", ".//w:bookmarkStart", ".//w:bookmarkEnd", ".//w:sectPr")


def tree(package, part):
    return x.fromstring(package.read(part))


def find(node, path):
    return node.xpath(path, namespaces=NS)


def text(node):
    return "".join(t.text or "" for t in find(node, ".//w:t"))


def rich_text(node):
    return "".join(t.text or "" for t in find(node, ".//w:t | .//m:t"))


def serial(node):
    return x.tostring(node, method="c14n", exclusive=True)


def exact_nodes(a, b, path):
    return [serial(node) for node in find(a,path)] == [serial(node) for node in find(b,path)]


def anchor(body, prefix):
    matches = [p for p in find(body,"w:p") if text(p).startswith(prefix)]
    require(len(matches) == 1, f"ambiguous manuscript anchor {prefix}")
    return matches[0]


def fill_slots(nodes, content):
    slot, *others = nodes
    slot.text = content
    if content.strip() != content:
        slot.set("{http://www.w3.org/XML/1998/namespace}space","preserve")
    for other in others:
        other.text = None


def set_text(node, content):
    forbidden = ".//w:fldSimple | .//w:instrText | .//w:drawing | .//w:bookmarkStart"
    require(not find(node,forbidden), "plain-text edit crossed a retained field or drawing")
    elements = find(node,".//w:t | .//m:oMath")
    math = find(node,".//m:oMath")
    if not math:
        require(FORMULA not in content,"missing inherited equation in placement")
        fill_slots(elements,content)
        return
    require(len(math)==1 and content.count(FORMULA)==1,"formula placement mismatch")
    index = elements.index(math[0])
    before,after = content.split(FORMULA)
    fill_slots(elements[:index],before)
    fill_slots(elements[index+1:],after)


def paragraph(template, content, after=False):
    p = x.Element(W+"p")
    style = template.find(W+"pPr")
    if style is not None:
        p.append(deepcopy(style))
        if after and style.find(W+"keepNext") is not None:
            p.find(W+"pPr").remove(p.find(W+"pPr").find(W+"keepNext"))
    r = x.SubElement(p,W+"r")
    x.SubElement(r,W+"t").text = content
    return p


def matrix(table):
    return [[text(cell) for cell in find(row,"w:tc")] for row in find(table,"w:tr")]


def make_table(template, widths, rows):
    require(sum(widths) == 9790, f"table width {sum(widths)}")
    table = x.Element(W+"tbl")
    table.append(deepcopy(template.find(W+"tblPr")))
    grid = x.SubElement(table,W+"tblGrid")
    for width in widths:
        x.SubElement(grid,W+"gridCol",{W+"w":str(width)})
    header, example, *_ = find(template,"w:tr")
    for i, values in enumerate(rows):
        row = x.SubElement(table,W+"tr")
        defaults = header if i == 0 else example
        prior = defaults.find(W+"trPr")
        properties = x.SubElement(row,W+"trPr") if prior is None else deepcopy(prior)
        if prior is not None:
            row.append(properties)
        if properties.find(W+"cantSplit") is None:
            x.SubElement(properties,W+"cantSplit")
        if i == 0 and properties.find(W+"tblHeader") is None:
            x.SubElement(properties,W+"tblHeader")
        slots = find(defaults,"w:tc")
        for col,(value,width) in enumerate(zip(values,widths,strict=True)):
            cell = deepcopy(slots[min(col,len(slots)-1)])
            cell.find(f"{W}tcPr/{W}tcW").set(W+"w",str(width))
            set_text(cell,value)
            if i+1 < len(rows):
                for p in find(cell,"w:p"):
                    ppr = p.find(W+"pPr")
                    if ppr.find(W+"keepNext") is None:
                        ppr.insert(0,x.Element(W+"keepNext"))
            row.append(cell)
    require(matrix(table) == [list(r) for r in rows], "new table has hidden template text")
    return table


def figure(body, relationships, types):
    numbers = [int(m[1]) for e in relationships if (m := re.fullmatch(r"rId(\d+)",e.get("Id","")))]
    image_ids = [f"rId{max(numbers)+j}" for j in (1,2)]
    for rid,suffix in zip(image_ids,("png","svg"),strict=True):
        target = f"media/{FIGURE}.{suffix}"
        x.SubElement(relationships,PR+"Relationship",Id=rid,Type=IMAGE,Target=target)
    if not any(e.get("Extension")=="svg" for e in types):
        x.SubElement(types,CT+"Default",Extension="svg",ContentType="image/svg+xml")
    p = x.Element(W+"p")
    props = x.SubElement(p,W+"pPr")
    x.SubElement(props,W+"keepNext")
    x.SubElement(props,W+"spacing",{W+"before":"130", W+"after":"0"})
    x.SubElement(props,W+"jc",{W+"val":"center"})
    drawing = x.SubElement(x.SubElement(p,W+"r"),W+"drawing")
    inline = x.SubElement(drawing,WP+"inline",distT="0",distB="0",distL="0",distR="0")
    extent = dict(cx="6300000",cy="2808000")
    x.SubElement(inline,WP+"extent",**extent)
    docpr = max(int(n.get("id")) for n in find(body,".//wp:docPr")) + 1
    x.SubElement(inline,WP+"docPr",id=str(docpr),name="Figure 4",descr=prose.FIGURE_ALT)
    nv = x.SubElement(inline,WP+"cNvGraphicFramePr")
    x.SubElement(nv,A+"graphicFrameLocks",noChangeAspect="1")
    g = x.SubElement(x.SubElement(inline,A+"graphic"),A+"graphicData",uri=PIC[1:-1])
    pic = x.SubElement(g,PIC+"pic")
    nv = x.SubElement(pic,PIC+"nvPicPr")
    x.SubElement(nv,PIC+"cNvPr",id="0",name=FIGURE+".svg")
    x.SubElement(nv,PIC+"cNvPicPr")
    fill = x.SubElement(pic,PIC+"blipFill")
    blip = x.SubElement(fill,A+"blip",{R+"embed":image_ids[0]})
    svg_ext = x.SubElement(x.SubElement(blip,A+"extLst"),A+"ext",
                          uri="{96DAC541-7B7A-43D3-8B79-37D633B846F1}")
    x.SubElement(svg_ext,SVG+"svgBlip",{R+"embed":image_ids[1]},nsmap={"asvg":SVG[1:-1]})
    x.SubElement(x.SubElement(fill,A+"stretch"),A+"fillRect")
    shape = x.SubElement(pic,PIC+"spPr")
    transform = x.SubElement(shape,A+"xfrm")
    x.SubElement(transform,A+"off",x="0",y="0")
    x.SubElement(transform,A+"ext",**extent)
    x.SubElement(x.SubElement(shape,A+"prstGeom",prst="rect"),A+"avLst")
    return p


def collect(root):
    inputs(root)
    timing, paired = recompute_wp10(root)
    engineering, counts, deltas, storage = recompute_wp06(root)
    return list(tables(timing, paired, engineering, counts, deltas, storage))


def add(before, template, *contents):
    for content in contents:
        before.addprevious(paragraph(template,content))


def update(root, replacement_list, document, relationships, content_types):
    body = document.find(W+"body")
    body_style = anchor(body,"Relative to local-G2C")
    appendix = anchor(body,"Appendix E Scene contrasts")
    caption = anchor(body,"Table 10.")
    heading = anchor(body,"Historical classical two-branch comparison")
    template_table = find(body,"w:tbl")[9]
    for prefix,new in replacement_list:
        set_text(anchor(body,prefix),new)

    anchor_wp10 = anchor(body,"We next tested controlled composition")
    anchor_wp10.addprevious(figure(body,relationships,content_types))
    anchor_wp10.addprevious(paragraph(caption,prose.FIGURE,after=True))
    add(anchor_wp10,heading,"Five-tile Xuzhou precision and graph replay")
    add(anchor_wp10,body_style,*prose.WP10)
    add(anchor_wp10,heading,"Physical compaction and fixed-graph feasibility")

    scope = anchor(body,"External comparison and independent confirmation")
    add(scope,heading,"Compact journal and fixed-graph retraining")
    add(scope,body_style,*prose.WP06)
    add(anchor(body,"References"),body_style,
        "For the new deployment and recovery receipts [W,Y,Z], see the provenance note after Table I5.")

    end = body.find(W+"sectPr")
    for i,(label,widths,rows) in enumerate(root):
        if i in (0,3):
            heading_text = ("Appendix H Real Xuzhou transaction factorials" if i == 0 else
                            "Appendix I WP06 compact journal and real Pavia University retraining")
            title = paragraph(appendix,heading_text)
            prop = title.find(W+"pPr")
            old_break = prop.find(W+"pageBreakBefore")
            if i == 0 and old_break is None:
                x.SubElement(prop,W+"pageBreakBefore")
            elif i == 3 and old_break is not None:
                prop.remove(old_break)
            end.addprevious(title)
        end.addprevious(paragraph(caption,label))
        end.addprevious(make_table(template_table,widths,rows))
    add(end,body_style,prose.PROVENANCE)


REPLACEMENTS = [
    ("30 November 2026",prose.DATE),
    ("We study region-relative pixel residuals and auxiliary supervision",prose.ABSTRACT),
    ("WP08 replaced edges within a fixed neighbor budget",prose.SCOPE_FROZEN),
    ("Deployment and mechanism additions in version 007",prose.LIMIT),
    ("Frozen M3 and WP06 interventions demonstrate",prose.DISCUSSION),
    ("On the historical fixed-split S2 test",prose.CONCLUSION),
    ("Word version 007 builds",prose.VERSION),
]


def build(source, output, exhibits):
    with ZipFile(source/"base007.docx") as original:
        d,r,c = (tree(original,key) for key in (DOC,RELS,TYPES))
        update(exhibits, REPLACEMENTS, d, r, c)
        edits = {key:x.tostring(value,encoding="UTF-8",xml_declaration=True,standalone=True)
                 for key,value in ((DOC,d),(RELS,r),(TYPES,c))}
        with ZipFile(output,"x",compression=ZIP_DEFLATED) as result:
            for part in original.infolist():
                result.writestr(copy(part),edits.get(part.filename,original.read(part.filename)))
            for ext in ("svg","png"):
                asset = f"{FIGURE}.{ext}"
                result.writestr(f"word/media/{asset}",(source/asset).read_bytes())


def validate(source, output, exhibits):
    with ZipFile(source/"base007.docx") as old, ZipFile(output) as new:
        d0,d1 = tree(old,DOC),tree(new,DOC)
        require(new.testzip() is None and len(new.namelist())==len(set(new.namelist())), "valid unique zip members")
        asset_set = {f"word/media/{FIGURE}.{ext}" for ext in ("png","svg")}
        require(set(new.namelist())-set(old.namelist()) == asset_set, "extra media inventory")
        changed = {name for name in old.namelist() if old.read(name)!=new.read(name)}
        require(changed == {DOC,RELS,TYPES}, "unrelated package part changed")
        inherited = find(d0,"w:body/w:tbl")
        result = find(d1,"w:body/w:tbl")
        require(len(inherited)==23 and len(result)==23+len(exhibits), "inherited and added table counts")
        require([serial(p) for p in inherited] == [serial(p) for p in result[:23]], "retained table changed")
        require([matrix(p) for p in result[23:]] == [[list(r) for r in rows] for _,_,rows in exhibits],
                "editable exhibit content changed")
        for rule in PRESERVED:
            require(exact_nodes(d0,d1,rule), f"inherited {rule} changed")
        old_drawings = [serial(p) for p in find(d0,".//w:drawing")]
        added = find(d1,".//w:drawing")
        new_drawings = [p for p in added if next(p.iter(WP+"docPr")).get("name")!="Figure 4"]
        require(len(added)==5 and [serial(p) for p in new_drawings]==old_drawings,"inherited drawings changed")
        [figure4] = [p for p in added if p not in new_drawings]
        blip = next(figure4.iter(A+"blip"))
        svg = next(iter(figure4.iter(SVG+"svgBlip")),None)
        require(svg is not None, "missing SVG source link")
        r0,r1 = (tree(p,RELS) for p in (old,new))
        byid = {e.get("Id"):e for e in r1}
        require(len(byid)==len(r1) and all(serial(e)==serial(byid[e.get("Id")]) for e in r0),
                "inherited image relationships changed")
        for item,suffix in ((svg,"svg"),(blip,"png")):
            target = f"media/{FIGURE}.{suffix}"
            require(byid[item.get(R+"embed")].get("Target")==target, "wrong image target")
            require(new.read("word/"+target)==(source/f"{FIGURE}.{suffix}").read_bytes(), "embedded bytes differ")
        require(any(e.get("Extension")=="svg" and e.get("ContentType")=="image/svg+xml" for e in tree(new,TYPES)),
                "missing SVG MIME registration")
        p = figure4.getparent().getparent()
        require(text(p.getnext())==prose.FIGURE and text(p.getprevious()).startswith("To quantify deployment efficiency"),
                "Figure 4 is not inline in the body")
        body = d1.find(W+"body")
        for phrase in (prose.ABSTRACT,prose.CONCLUSION,prose.LIMIT,prose.VERSION,prose.DISCUSSION,*prose.WP10,*prose.WP06):
            section = anchor(body,phrase[:70])
            inline = "".join(e.text or "" for e in find(section,".//m:oMath//m:t"))
            require(rich_text(section)==phrase.replace(FORMULA,inline),"missing manuscript revision")
        require(not any("queued for remote execution" in text(e) for e in find(body,"w:p")), "stale WP10/WP06 task")
        return {
            "retained_tables":23, "added_editable_tables":len(exhibits), "retained_fields":
            len(find(d0,".//w:instrText")) + len(find(d0,".//w:fldSimple")),
            "retained_omml":len(find(d0,".//m:oMath")), "figure_count":len(added),
            "inline_svg_and_png":True, "unchanged_package_parts":len(old.namelist())-len(changed),
            "docx_sha256":sha256(output.read_bytes()).hexdigest()
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    exhibits = collect(args.inputs)
    args.out.mkdir(exist_ok=True)
    result = args.out/(NAME+".docx")
    build(args.inputs,result,exhibits)
    quality = validate(args.inputs,result,exhibits)
    (args.out/"structural-qa.json").write_text(json.dumps(quality,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(quality))

if __name__ == "__main__":
    main()
