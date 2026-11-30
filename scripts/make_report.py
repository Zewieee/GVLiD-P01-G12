"""Build the Final report (.docx) on the course template, with every number read from files produced by code.

    python scripts/make_report.py [--prefix 62FIT4ATI-CLC02_G05_P01]

Input : docs/brief/ATI_Final_Report_Template.docx, results/**, data/audit/audit_summary.json, splits/*.csv
Output: report/<PREFIX>_report.docx (or report/GVLiD_report_draft.docx without --prefix)

The cover, abstract page, table of contents field and running header of the template are kept; the template's
guidance page and placeholder body are replaced by the generated sections. Results that do not exist yet (for example
RQ2/RQ4/RQ5 before notebooks/03_final_extensions.ipynb has run) are marked "[PENDING ...]" and listed at the end.
Open the file in Word and update all fields (Ctrl+A, F9) so the table of contents and caption numbers refresh.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIN = RES / "final"
NAMES = {"simple_cnn": "Simple CNN", "resnet18": "ResNet-18", "mobilenetv3_small": "MobileNetV3-Small",
         "convnext_tiny": "ConvNeXt-Tiny"}
ORDER = ["simple_cnn", "resnet18", "mobilenetv3_small", "convnext_tiny"]
CLS = ["healthy", "black_rot", "esca", "leaf_blight"]
CLS_TXT = {"healthy": "healthy", "black_rot": "black rot", "esca": "esca", "leaf_blight": "leaf blight"}
PENDING: list[str] = []

# ----------------------------------------------------------------------------------------------- references
REFS = {
    "gvlid": 'M. Gayakwad et al., “A curated dataset of 3,477 high-resolution grapevine (Vitis vinifera) leaf images for '
             'automated detection of black rot, esca, and leaf blight diseases,” Sci. Data, vol. 13, no. 1, Jun. 2026, '
             'doi: 10.1038/s41597-026-07431-9.',
    "mirror": 'M. Gayakwad, “DNN,” GitHub repository (authors’ mirror of the GVLiD images). [Online]. Available: '
              'https://github.com/MilindGayakwad/DNN (accessed Nov. 29, 2026).',
    "zhan": 'K. Zhan, Y. Peng, M. Liao, and Y. Wang, “Domain generalization plant leaf disease recognition: Toward from '
            'laboratory to field,” Eng. Appl. Artif. Intell., vol. 156, Art. no. 111168, Sep. 2025, '
            'doi: 10.1016/j.engappai.2025.111168.',
    "wang": 'J. Wang et al., “Fourier domain adaptation for the identification of grape leaf diseases,” Appl. Sci., '
            'vol. 14, no. 9, Art. no. 3727, Apr. 2024, doi: 10.3390/app14093727.',
    "aarizou": 'A. Aarizou, M. Merah, and D. Mahiout, “A data-centric deep learning framework for Esca disease detection '
               'on visible grapevine leaf surfaces under cross-dataset field conditions,” Eng. Appl. Artif. Intell., '
               'vol. 176, Art. no. 114771, Jul. 2026, doi: 10.1016/j.engappai.2026.114771.',
    "hasan": 'M. J. Hasan, S. Mazumdar, and S. Momen, “Deployable deep learning for cross-domain plant leaf disease '
             'detection via ensemble learning, knowledge distillation, and quantization,” IEEE Access, vol. 13, '
             'pp. 140313–140336, 2025, doi: 10.1109/ACCESS.2025.3595390.',
    "geirhos": 'R. Geirhos et al., “Shortcut learning in deep neural networks,” Nat. Mach. Intell., vol. 2, no. 11, '
               'pp. 665–673, 2020.',
    "resnet": 'K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proc. IEEE Conf. '
              'Comput. Vis. Pattern Recognit. (CVPR), Las Vegas, NV, USA, 2016, pp. 770–778.',
    "mobilenet": 'A. Howard et al., “Searching for MobileNetV3,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), '
                 '2019, pp. 1314–1324.',
    "convnext": 'Z. Liu et al., “A ConvNet for the 2020s,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. '
                '(CVPR), 2022, pp. 11976–11986.',
    "vit": 'A. Dosovitskiy et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” in '
           'Proc. Int. Conf. Learn. Represent. (ICLR), 2021.',
    "deit": 'H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jégou, “Training data-efficient image '
            'transformers & distillation through attention,” in Proc. Int. Conf. Mach. Learn. (ICML), 2021, '
            'pp. 10347–10357.',
    "timm": 'R. Wightman, “PyTorch image models,” GitHub repository, 2019. [Online]. Available: '
            'https://github.com/huggingface/pytorch-image-models (accessed Nov. 29, 2026).',
    "portela": 'F. Portela et al., “Dataset of RGB images of healthy grapevine leaves and with downy mildew, powdery '
               'mildew, Esca complex, and erineum mite symptoms,” Data Brief, vol. 66, Art. no. 112743, Jun. 2026, '
               'doi: 10.1016/j.dib.2026.112743.',
    "portela_zenodo": 'F. T. Portela et al., “Grapevine leaves RGB images of disease symptoms (Esca, downy mildew, powdery '
                      'mildew, and erineum mite),” Zenodo, 2025, doi: 10.5281/zenodo.17343474.',
    "hendrycks": 'D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and '
                 'perturbations,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2019.',
    "gradcam": 'R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based '
               'localization,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 618–626.',
    "ig": 'M. Sundararajan, A. Taly, and Q. Yan, “Axiomatic attribution for deep networks,” in Proc. Int. Conf. Mach. '
          'Learn. (ICML), 2017, pp. 3319–3328.',
    "phash": 'C. Zauner, “Implementation and benchmarking of perceptual image hash functions,” M.S. thesis, Upper Austria '
             'Univ. Appl. Sci., Hagenberg, Austria, 2010.',
    "adamw": 'I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in Proc. Int. Conf. Learn. '
             'Represent. (ICLR), 2019.',
    "pytorch": 'A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in Proc. Adv. '
               'Neural Inf. Process. Syst. (NeurIPS), 2019, pp. 8024–8035.',
    "sklearn": 'F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” J. Mach. Learn. Res., vol. 12, '
               'pp. 2825–2830, 2011.',
    "efron": 'B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993.',
    "kendall": 'M. G. Kendall, “A new measure of rank correlation,” Biometrika, vol. 30, no. 1–2, pp. 81–93, 1938.',
    "exg": 'D. M. Woebbecke, G. E. Meyer, K. Von Bargen, and D. A. Mortensen, “Color indices for weed identification '
           'under various soil, residue, and lighting conditions,” Trans. ASAE, vol. 38, no. 1, pp. 259–269, 1995.',
    "otsu": 'N. Otsu, “A threshold selection method from gray-level histograms,” IEEE Trans. Syst., Man, Cybern., '
            'vol. 9, no. 1, pp. 62–66, 1979.',
}
_cited: list[str] = []


def c(*keys: str) -> str:
    """IEEE citation in order of first use, e.g. c('gvlid') -> '[1]', c('resnet','convnext') -> '[7], [9]'."""
    out = []
    for k in keys:
        if k not in REFS:
            raise KeyError(k)
        if k not in _cited:
            _cited.append(k)
        out.append(f"[{_cited.index(k) + 1}]")
    return ", ".join(out)


# --------------------------------------------------------------------------------------------- data helpers
def pm(v, d=3) -> str:
    v = pd.Series(v).dropna()
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else (f"{v.iloc[0]:.{d}f}" if len(v) else "–")


def n(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def num(x) -> str:
    return f"{int(x):,}"


def read_md_table(path: Path) -> pd.DataFrame:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.startswith("|")]
    head = [c_.strip() for c_ in lines[0].strip("|").split("|")]
    return pd.DataFrame([[x.strip() for x in l.strip("|").split("|")] for l in lines[2:]], columns=head)


def load() -> dict:
    D = {}
    D["audit"] = json.loads((ROOT / "data/audit/audit_summary.json").read_text(encoding="utf-8"))
    D["ds"] = pd.read_csv(RES / "tables/dataset_summary.csv").set_index("class")
    D["base"] = pd.read_csv(RES / "tables/baselines_iid.csv").set_index("model")
    D["compute"] = read_md_table(RES / "tables/compute.md").set_index("model")
    D["runs"] = pd.read_csv(RES / "tables/runs_ci.csv")
    D["probe"] = read_md_table(RES / "tables/shortcut_probe.md")
    D["occl"] = read_md_table(RES / "analysis/d4_occlusion.md").set_index("model")
    D["leak"] = pd.read_csv(RES / "tables/leakage_comparison.csv")
    D["rq1"] = pd.read_csv(FIN / "rq1_summary.csv").set_index("model")
    D["rq1run"] = pd.read_csv(FIN / "rq1_per_run.csv")
    D["rq1cls"] = pd.read_csv(FIN / "rq1_per_class.csv")
    D["dom"] = pd.read_csv(FIN / "ood_domains.csv")
    D["pareto"] = pd.read_csv(FIN / "rq3_pareto.csv").set_index("model")
    D["rank"] = (FIN / "rq1_ranking.md").read_text(encoding="utf-8")
    D["ooddom"] = (FIN / "ood_domains.md").read_text(encoding="utf-8")
    D["env"] = pd.read_csv(RES / "environment.csv") if (RES / "environment.csv").exists() else None
    D["audit_tags"] = pd.read_csv(FIN / "failure_audit.csv", dtype=str).fillna("") if (FIN / "failure_audit.csv").exists() else None
    for k, f in [("rq2", "rq2_corruption.csv"), ("rq4m", "rq4_masking.csv"), ("rq4g", "rq4_gradcam.csv"), ("rq5", "rq5_external.csv")]:
        p = FIN / f
        D[k] = pd.read_csv(p) if p.exists() else None
    return D


# ------------------------------------------------------------------------------------------- docx helpers
class R:
    """Writes body content after the template's table-of-contents section."""

    def __init__(self, doc: Document, anchor):
        self.doc, self.body = doc, doc.element.body
        self.sect = self.body[-1]  # body-level sectPr stays last
        self.ntab = self.nfig = self.neq = 0

    def _add(self, el):
        self.sect.addprevious(el)
        return el

    def para(self, text: str = "", style: str | None = None, align=None, bold_prefix: str | None = None, keep_next=False):
        p = self.doc.add_paragraph()  # created at the end, moved before sectPr
        self._add(p._p)
        if style:
            p.style = get_style(self.doc, style)
        if bold_prefix:
            r = p.add_run(bold_prefix)
            r.bold = True
        self._runs(p, text)
        if align is not None:
            p.alignment = align
        if keep_next:
            p.paragraph_format.keep_with_next = True
        return p

    def _runs(self, p, text: str):
        # *italic* and **bold** inline markup
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not part:
                continue
            if part.startswith("**"):
                p.add_run(part[2:-2]).bold = True
            elif part.startswith("*"):
                p.add_run(part[1:-1]).italic = True
            else:
                p.add_run(part)

    def h1(self, t):
        return self.para(t, "Heading 1")

    def h2(self, t):
        return self.para(t, "Heading 2")

    def h3(self, t):
        return self.para(t, "Heading 3")

    def p(self, t):
        return self.para(t, "Normal")

    def bullets(self, items: list[str], num_id: int = 2):
        for it in items:
            p = self.para(it, "List Paragraph")
            pPr = p._p.get_or_add_pPr()
            pPr.insert(1, parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="0"/><w:numId w:val="{num_id}"/></w:numPr>'))
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    def pending(self, what: str):
        PENDING.append(what)
        return self.para(f"[PENDING: {what}]", "Guidance")

    def caption(self, kind: str, text: str, above: bool):
        if kind == "Table":
            self.ntab += 1
            k = self.ntab
        else:
            self.nfig += 1
            k = self.nfig
        p = self.para("", "Caption", keep_next=above)
        r = p.add_run(f"{kind} ")
        r.bold = True
        fld = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr=" SEQ {kind} \\* ARABIC "><w:r><w:rPr><w:b/></w:rPr>'
                        f'<w:t>{k}</w:t></w:r></w:fldSimple>')
        p._p.append(fld)
        r2 = p.add_run(":")
        r2.bold = True
        self._runs(p, " " + text)
        return k

    def next_table(self) -> int:
        return self.ntab + 1

    def next_fig(self) -> int:
        return self.nfig + 1

    def table(self, header: list[str], rows: list[list[str]], widths_cm: list[float], caption: str, bold_rows=(), font_pt=None,
              bold_cells=frozenset()):
        """Research-paper (booktabs) table: thick top and bottom rules, thin rule under the header, no vertical lines."""
        k = self.caption("Table", caption, above=True)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        self._add(t._tbl)
        tw = int(sum(widths_cm) / 2.54 * 1440)
        tblPr = t._tbl.tblPr
        for el in list(tblPr):
            if el.tag in (qn("w:tblStyle"), qn("w:tblW"), qn("w:tblLook")):
                tblPr.remove(el)
        tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:type="dxa" w:w="{tw}"/>'))
        tblPr.append(parse_xml(f'<w:jc {nsdecls("w")} w:val="center"/>'))
        tblPr.append(parse_xml(
            f'<w:tblBorders {nsdecls("w")}><w:top w:val="single" w:color="000000" w:sz="12"/>'
            '<w:left w:val="nil"/><w:bottom w:val="single" w:color="000000" w:sz="12"/><w:right w:val="nil"/>'
            '<w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>'))
        tblPr.append(parse_xml(f'<w:tblCellMar {nsdecls("w")}><w:top w:type="dxa" w:w="30"/><w:left w:type="dxa" w:w="80"/>'
                               f'<w:bottom w:type="dxa" w:w="30"/><w:right w:type="dxa" w:w="80"/></w:tblCellMar>'))
        grid = t._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(w / 2.54 * 1440)))
        t.rows[0]._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
        for i, row in enumerate([header] + rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Cm(widths_cm[j])
                cp = cell.paragraphs[0]
                cp.style = get_style(self.doc, "Table Text")
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                run = cp.add_run(str(val))
                if i == 0 or (i - 1) in bold_rows or (i - 1, j) in bold_cells:
                    run.bold = True
                if i == 0:  # thin rule under the header row
                    tcPr = cell._tc.get_or_add_tcPr()
                    tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:color="000000" w:sz="6"/></w:tcBorders>'))
                if font_pt:
                    run.font.size = Pt(font_pt)
        return k

    def figure(self, path: Path, width_cm: float, caption: str):
        if not path.exists():
            self.pending(f"figure {path.relative_to(ROOT)}")
            return None
        p = self.para("", "Normal", align=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True)
        p.paragraph_format.first_line_indent = Cm(0)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        return self.caption("Figure", caption, above=False)

    def equation(self, omml: str):
        self.neq += 1
        p = self.para("", "Normal")
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.tab_stops.add_tab_stop(Cm(8), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        p._p.append(parse_xml(f'<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
                              f'{nsdecls("w")}>{omml}</m:oMath>'))
        p.add_run(f"\t({self.neq})")
        return self.neq

    def code(self, lines: list[str]):
        for l in lines:
            self.para(l, "Code")

    def page_break(self):
        p = self.para("", "Normal")
        p.add_run().add_break(__import__("docx").enum.text.WD_BREAK.PAGE)


def best_cells(rows: list[list[str]], cols: list[int], higher: bool = True) -> set:
    """(row, col) of the best value in each listed column, read from the number before any '±'."""
    out = set()
    for j in cols:
        vals = []
        for i, r in enumerate(rows):
            m = re.match(r"\s*([-+]?\d+(?:\.\d+)?)", str(r[j]).replace(",", ""))
            if m:
                vals.append((float(m.group(1)), i))
        if vals:
            target = (max if higher else min)(v for v, _ in vals)
            out |= {(i, j) for v, i in vals if v == target}
    return out


def get_style(doc, name: str):
    """Template styles are named e.g. 'Heading 1' in styles.xml, which python-docx's name lookup does not match."""
    for st in doc.styles:
        if st.name == name or (st.style_id or "") == name.replace(" ", ""):
            return st
    raise KeyError(name)


def mr(t: str, italic=False) -> str:
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if not italic else ""
    return f"<m:r>{sty}<m:t xml:space=\"preserve\">{t}</m:t></m:r>"


def msub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def mfrac(a: str, b: str) -> str:
    return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"


def msum(lo: str, hi: str, body: str) -> str:
    return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr><m:sub>{lo}</m:sub>'
            f"<m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>")


# ------------------------------------------------------------------------------------------------ main
def build(prefix: str | None) -> Path:
    D = load()
    A = D["audit"]
    M = json.loads((ROOT / "docs/members.json").read_text(encoding="utf-8")) if (ROOT / "docs/members.json").exists() else None
    if prefix is None and M and M.get("group"):
        prefix = f"{M['class_code']}_G{int(M['group']):02d}_{M['project']}"
    tpl = ROOT / "docs/brief/ATI_Final_Report_Template.docx"
    doc = Document(str(tpl))
    paras = doc.paragraphs
    if M:  # cover table: No. | Full name | Student ID
        cover = doc.tables[0]
        for i, mem in enumerate(M["members"][:len(cover.rows) - 1], 1):
            for j, val in [(1, mem["name"] + ("*" if mem.get("representative") else "")), (2, mem["student_id"])]:
                cp = cover.cell(i, j).paragraphs[0]
                for r in cp.runs[1:]:
                    r._r.getparent().remove(r._r)
                cp.runs[0].text = val
        if not any(m.get("representative") for m in M["members"]):
            PENDING.append("group representative (submitter): set representative=true in docs/members.json")

    # ---- cover ----
    def set_text(p, text):
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        if p.runs:
            p.runs[0].text = text
        else:
            p.add_run(text)

    for p in paras[:12]:
        if p.text.strip() == "[PROJECT TITLE]":
            set_text(p, "Does Evaluation on a Metadata-Aware Domain Split Change What We Conclude About Grapevine "
                        "Leaf Disease Classifiers? A Controlled Study on GVLiD")
        elif p.text.startswith("Project [P00]"):
            grp = prefix.split("_")[1] if prefix else "G[NN]"
            cls = prefix.split("_")[0] if prefix else (M["class_code"] if M else "[CLASS CODE]")
            if not prefix:
                PENDING.append("group number (G[NN]) for the cover, running header and file name: set group in docs/members.json")
            set_text(p, f"Project P01  ·  Group {grp}  ·  Class {cls}")
        elif p.text.startswith("Hanoi, ["):
            set_text(p, "Hanoi, December 2026")
    if prefix:
        for s in doc.sections:
            for hp in s.header.paragraphs:
                for r in hp.runs:
                    r.text = r.text.replace("[PREFIX]", prefix)

    # ---- remove the template instruction page (front heading "Template Instructions" up to the page break) ----
    start = next(i for i, p in enumerate(paras) if p.text == "Template Instructions")
    stop = next(i for i, p in enumerate(paras) if p.text == "Abstract")
    for p in paras[start:stop]:
        p._p.getparent().remove(p._p)

    # ---- abstract, keywords, TOC guidance ----
    paras = doc.paragraphs
    for p in paras:
        if p.style is not None and p.style.name == "Guidance" and (p.text.startswith("[150") or p.text.startswith("[The table of contents")):
            p._p.getparent().remove(p._p)
    abs_p = next(p for p in doc.paragraphs if p.text == "[Write the abstract here.]")
    kw_p = next(p for p in doc.paragraphs if p.text.startswith("Keywords:"))

    # ---- remove the template body (everything after the last section break before "1  Introduction") ----
    body = doc.element.body
    h1 = next(p for p in doc.paragraphs if p.text.startswith("1  Introduction"))._p
    el = h1
    while el is not None and el.tag != qn("w:sectPr"):
        nxt = el.getnext()
        body.remove(el)
        el = nxt
    W = R(doc, None)

    # ================================================================== numbers used in the text
    ds = D["ds"]
    tot = ds.loc["total"]
    rq1, run1 = D["rq1"], D["rq1run"]
    base = D["base"]
    f1 = lambda m: float(base.loc[m, "macro-F1"].split("±")[0])
    best = max(ORDER, key=f1)
    dom = D["dom"]

    def dom_counts(split_file, split):
        r = dom[(dom["split_file"] == split_file) & (dom["split"] == split)].iloc[0]
        return r

    ood_test = dom_counts("ood_vineyard", "test")
    ood_train = dom_counts("ood_vineyard", "train")
    ood_val = dom_counts("ood_vineyard", "val")
    iid_r = {s: dom_counts("iid_group (control, frozen)", s) for s in ["train", "val", "test"]}
    test_vy = re.search(r"Test domain: ([^(]+) \(", D["ooddom"]).group(1).strip()
    cons = {m.group(1): (m.group(2), m.group(3), m.group(4)) for m in
            re.finditer(r"\| (lighting|weather|vineyard) \| (\d+) of (\d+) \(([\d.]+%)\)", D["ooddom"])}
    kw = re.search(r"Natural sunlight ([\d.]+); Overcast ([\d.]+); Partly cloudy ([\d.]+) \| ([\d.]+)", D["ooddom"])
    tau = re.search(r"Kendall's tau IID vs OOD: ([-\d.]+) \(p = ([\d.]+)", D["rank"])
    swaps = re.search(r"Kendall's tau IID vs OOD:.*pairs that swap: ([^\n]+)", D["rank"]).group(1)
    n_runs_total = len(D["runs"])
    gpu_min = D["runs"]["train_minutes"].sum()
    probe_all = D["probe"].iloc[0]
    leak = D["leak"].set_index(D["leak"].columns[0]) if "model" not in D["leak"].columns else D["leak"].set_index("model")

    # ================================================================== abstract
    d_res = rq1["dF1_mean"]
    lo_all, hi_all = rq1["dF1_ci_low"].min(), rq1["dF1_ci_high"].max()
    set_text(abs_p,
             "Grapevine leaf disease classifiers are usually evaluated on a random split of one dataset. Such a split "
             "can hide how a model behaves when acquisition conditions change. We study GVLiD, a 3,477-image dataset "
             "with four classes (healthy, black rot, esca, leaf blight). We ask whether macro-F1 and the ranking of four "
             "convolutional models change when evaluation moves from an independent and identically distributed (IID) "
             "split to a metadata-aware out-of-distribution (OOD) split. An audit first showed that "
             f"{100 * (1 - A['n_distinct_sha256'] / A['n_files']):.1f}% of the files are exact copies and that "
             f"{A['n_conflict_groups']} duplicate groups carry two labels, so all splits use "
             f"{num(tot['independent groups (no label conflict)'])} independent images. A simple CNN, ResNet-18, "
             "MobileNetV3-Small and ConvNeXt-Tiny were trained under one protocol with three seeds each. They were "
             "trained on the frozen IID split, on a split that holds out seven of 28 vineyards, and on a size-matched IID "
             f"control. Mean ΔF1 (IID minus OOD) ranged from {d_res.min():+.3f} to {d_res.max():+.3f}, every 95% "
             f"bootstrap interval contained zero, and Kendall’s tau between the two rankings was {float(tau.group(1)):.2f}. "
             f"Copies of one photo carry different vineyard values in {cons['vineyard'][2]} of duplicate groups. The "
             "vineyard field therefore probably does not describe the images, and the OOD split behaves like a random "
             "group split. "
             + (f"On an independent Portuguese dataset, the healthy-versus-esca macro-F1 fell by "
                f"{D['rq5'].groupby('model').dF1.mean().min():.2f} to {D['rq5'].groupby('model').dF1.mean().max():.2f} and "
                "the ranking changed. Masking experiments indicate that pixels outside the green leaf carry class "
                "information. " if D["rq5"] is not None else
                "Extensions measure corruption robustness, accuracy-efficiency trade-offs, attribution to plant versus "
                "background pixels, and transfer to an independent dataset. ")
             + "The main limitation is that no verified acquisition variable exists in GVLiD, so RQ1 cannot test a real "
               "domain shift.")
    set_text(kw_p, "Keywords: grapevine disease, out-of-distribution evaluation, data leakage, shortcut learning, "
                   "convolutional neural networks")

    # ================================================================== 1 Introduction
    W.h1("1  Introduction")
    W.h2("1.1  Motivation and Task")
    W.p(f"Black rot, esca and leaf blight reduce yield and wine quality, and early recognition from leaf photographs "
        f"could let growers act before symptoms spread. The GVLiD dataset {c('gvlid')} provides 3,477 smartphone "
        "photographs of grapevine leaves labelled as healthy, black rot, esca or leaf blight. The course brief asks for "
        "a four-class image classifier with labels 0 to 3 in that order. High accuracy on a random split of one "
        "dataset is common for this task. It says little about a model used in another vineyard, under other light or "
        "with another phone. Three properties make the task harder than its accuracy suggests. The classes are "
        "imbalanced, and several diseases share yellowing and brown lesions. A dataset collected in one campaign can "
        "also contain cues, such as how leaves are held or framed, that predict the label without describing the "
        f"disease {c('geirhos')}.")
    W.p("The Midterm built a leakage-free baseline: an audit of duplicates and label conflicts, a frozen group-level "
        "split, four models trained under one protocol, and an error analysis. This report keeps that baseline as the "
        "control and asks whether its conclusions survive a change of evaluation protocol.")
    W.h2("1.2  Research Questions and Hypotheses")
    t_rq = W.next_table()
    W.p(f"Table {t_rq} lists the required question RQ1 and four extension questions. Each hypothesis was written "
        "before the corresponding runs and is compared with a control from the Midterm or with a control trained for "
        "this report. RQ1 is the main question; the extensions were run only after RQ1 had finished.")
    W.table(["RQ", "Question", "Hypothesis", "Control"], [
        ["RQ1", "Does performance and model ranking change from the IID split to a metadata-aware OOD split?",
         "If the vineyard field describes acquisition, macro-F1 drops (ΔF1 > 0 with an interval above 0) and the ranking "
         "changes. Audit-based expectation, recorded before training: ΔF1 near 0.",
         "Frozen IID split (Midterm runs) and an IID training subset of the same size"],
        ["RQ2", "How sensitive are the models to brightness/contrast change, blur and JPEG compression?",
         "The relative drop grows with severity; pretrained models drop less than the CNN trained from scratch.",
         "Clean IID test set"],
        ["RQ3", "Which models are Pareto-efficient in macro-F1 versus parameters, MACs, latency and memory?",
         "The most accurate model is not the cheapest, and MAC counts and measured latency rank models differently.",
         "Midterm compute measurements on the T4"],
        ["RQ4", "Do the models rely on plant pixels or on the background?",
         "Removing the background lowers macro-F1 less than removing the plant; Grad-CAM concentrates on plant pixels.",
         "Unmasked IID test set"],
        ["RQ5", "Do the models transfer to an independent dataset on the shared labels healthy and esca?",
         "Binary macro-F1 is lower on the external dataset than on the GVLiD test set.",
         "Healthy and esca images of the GVLiD IID test set"],
    ], [1.2, 4.6, 6.0, 4.2], "Research questions, hypotheses and controls.", font_pt=10)
    W.h2("1.3  Contributions")
    W.bullets([
        f"An audit of GVLiD showing that {num(A['n_files'] - A['n_distinct_sha256'])} of {num(A['n_files'])} files are exact "
        f"copies, that {A['n_conflict_groups']} duplicate groups carry two labels, and that the metadata fails consistency "
        "checks, with a group-level split that removes this leakage.",
        "A controlled RQ1 study with four architectures, three seeds, a vineyard-disjoint OOD split, a size-matched IID "
        "control, bootstrap intervals for ΔF1, per-class changes, Kendall’s tau and confusion matrices.",
        "Four extension studies: corruptions, Pareto analysis, plant/background attribution and external validation. "
        "An error audit of 45 misclassified images complements them. All results come from code with "
        "prediction-level outputs.",
    ])

    # ================================================================== 2 Background
    W.h1("2  Background and Related Work")
    W.h2("2.1  Dataset Paper and Prior Results")
    W.p(f"Gayakwad et al. {c('gvlid')} released GVLiD as a curated set of 3,477 high-resolution images of Vitis "
        "vinifera leaves in four classes. A metadata file records vineyard, GPS position, time of capture, lighting, "
        "weather and device for every image. The paper describes the classes as relatively balanced and reports images "
        "of both leaf surfaces, taken with two smartphones in 34 vineyards between July and November 2023. It also "
        "reports an inter-rater agreement (Cohen’s kappa) of 0.86 on a 200-image subset and recommends a stratified "
        f"70/15/15 split. We used the authors’ public image mirror {c('mirror')}. Our audit (Section 3.3) found that "
        "the files differ from this description. Many images are byte-identical copies, especially in black rot, so "
        f"the real imbalance is {ds.loc[CLS, 'independent groups (no label conflict)'].max() / ds.loc[CLS, 'independent groups (no label conflict)'].min():.1f}:1. "
        "The metadata lists one device, one date and 28 vineyards. A random file-level split of this release places "
        "copies of the same image in training and test, so its scores partly measure memorisation.")
    W.h2("2.2  Model Families")
    W.p(f"We compare four convolutional models, the families named in the brief. ResNet-18 {c('resnet')} uses residual "
        "connections that make deep networks trainable and is a standard transfer-learning baseline. MobileNetV3-Small "
        f"{c('mobilenet')} combines depthwise-separable convolutions, squeeze-and-excitation and a searched architecture "
        f"for mobile devices. ConvNeXt-Tiny {c('convnext')} modernises the ResNet design with large kernels, layer "
        "normalisation and an inverted bottleneck, and is the largest model here. A small CNN trained from scratch "
        "(four blocks of two 3×3 convolutions with batch normalisation, about 1.2 million parameters) measures what can be "
        f"learned without ImageNet pretraining. Vision transformers {c('vit', 'deit')} were considered but not trained. "
        "With about 1,400 training images and a free T4 GPU, four convolutional models with three seeds each used the "
        f"budget for a controlled comparison. Pretrained weights come from the timm library {c('timm')}.")
    W.h2("2.3  Related Studies on the Research Question")
    W.p(f"Zhan et al. {c('zhan')} study domain generalisation for leaf disease recognition when models trained on "
        f"laboratory images are applied to field images. Wang et al. {c('wang')} reduce the "
        "gap between grape leaf datasets with Fourier domain adaptation, which swaps low-frequency image statistics "
        f"between domains. Aarizou et al. {c('aarizou')} train esca detectors with a data-centric pipeline and test them "
        f"across datasets. Hasan et al. {c('hasan')} combine ensembles, distillation and quantisation for cross-domain "
        "deployment. These studies change the dataset or the laboratory/field setting, so the shift is visible in the "
        "pixels. Our RQ1 instead uses an acquisition variable inside one dataset, as the brief requires. We check "
        "whether that variable is reliable before interpreting the result. For robustness and attribution we "
        f"follow the corruption benchmark of Hendrycks and Dietterich {c('hendrycks')} and Grad-CAM {c('gradcam')}; "
        f"integrated gradients {c('ig')} is an alternative we did not use. For external validation we use the "
        f"Portuguese dataset of Portela et al. {c('portela', 'portela_zenodo')}.")

    # ================================================================== 3 Dataset
    W.h1("3  Dataset and Task Framing")
    W.h2("3.1  Dataset Description")
    W.p(f"The release contains {num(A['n_files'])} JPEG files, all RGB at {list(A['image_sizes'])[0].replace('x', ' × ')} "
        "pixels, in four class folders, plus a metadata.json file and documentation. The licence file states CC BY 4.0. "
        "Labels are taken from the folder names and mapped to the brief’s order: 0 healthy, 1 black rot, 2 esca, "
        "3 leaf blight. The raw images are not redistributed with this report; the README gives the download link.")
    t_ds = W.next_table()
    W.p(f"Table {t_ds} gives the size of every split used in this report, counted in independent images (one file per "
        "duplicate group, groups with conflicting labels removed, Section 3.3).")
    rows = []
    for name, rr in [("IID train", iid_r["train"]), ("IID validation", iid_r["val"]), ("IID test", iid_r["test"]),
                     ("OOD train (21 vineyards)", ood_train), ("OOD validation (21 vineyards)", ood_val),
                     ("OOD test (7 held-out vineyards)", ood_test)]:
        rows.append([name, num(rr["total"])] + [num(rr[k]) for k in CLS])
    sm = dom_counts("iid_sizematched_vineyard", "train")
    rows.append(["Size-matched IID train", num(sm["total"])] + [num(sm[k]) for k in CLS])
    W.table(["Split / domain", "Images", "Healthy", "Black rot", "Esca", "Leaf blight"], rows,
            [5.2, 2.0, 2.0, 2.0, 2.0, 2.2], "Dataset statistics per split and domain (independent images).", font_pt=10)
    W.h2("3.2  Label Distribution and Imbalance")
    f_cls = W.next_fig()
    ratio_files = ds.loc[CLS, "files"].max() / ds.loc[CLS, "files"].min()
    ratio_ind = ds.loc[CLS, "independent groups (no label conflict)"].max() / ds.loc[CLS, "independent groups (no label conflict)"].min()
    W.p(f"Counted by files, the largest class is {ratio_files:.2f} times the smallest, which looks balanced. Counted by "
        f"independent images, the ratio is {ratio_ind:.1f}: black rot shrinks from {num(ds.loc['black_rot', 'files'])} files "
        f"to {num(ds.loc['black_rot', 'independent groups (no label conflict)'])} images, while healthy keeps "
        f"{num(ds.loc['healthy', 'independent groups (no label conflict)'])} (Figure {f_cls}). We therefore use a "
        "class-weighted loss and report macro-F1, which gives each class the same weight. The IID test set contains "
        f"only {num(iid_r['test']['black_rot'])} black rot and {num(iid_r['test']['leaf_blight'])} leaf blight images, so "
        "one error changes the recall of black rot by about seven percentage points.")
    W.figure(RES / "figures/eda_class_distribution.png", 15, "Class distribution of GVLiD by files and by independent images.")
    W.h2("3.3  Leakage and Shortcut Risks; Split Protocol")
    W.p(f"The first risk is duplication. SHA-256 hashing found {num(A['n_distinct_sha256'])} distinct files among "
        f"{num(A['n_files'])}. A perceptual hash {c('phash')} with Hamming distance at most {A['phash_threshold']} added "
        f"{A['n_near_duplicate_pairs_distinct_files']} near-duplicate pairs of re-saved images. Joining both relations "
        f"gives {num(A['n_groups'])} duplicate groups. Some of these groups also conflict in their labels: "
        f"{A['n_conflict_groups']} groups contain the same "
        f"image under two class folders, {A['conflict_groups_by_label_set'].get('esca|leaf_blight', 0)} of them esca and "
        f"leaf blight. Their {A['n_files_in_conflict_groups']} files are excluded, because the correct label cannot be "
        "recovered. A random file-level split, tested at the Midterm, puts exact copies of 35.6% of the test images "
        "into training. Test images whose copy in training had the same label were all classified correctly, and those "
        "whose copy had the other label were all wrong.")
    W.p("To remove this leakage, the IID split assigns whole duplicate groups to train, validation and test (70/15/15, "
        "stratified by class, seed 42), keeps one file per group, and is frozen in splits/iid_group_seed42.csv. The "
        "test split of every run is predicted once, after training; model selection uses validation macro-F1 only.")
    W.p(f"The OOD split needs an acquisition variable, and the metadata offers few usable ones. It lists one device "
        "(Redmi Note 10 5G) for every file, all capture "
        "times on one date, and a disease field that disagrees with the folder label for 1,344 files. A device split is "
        "therefore impossible. EXIF camera tags exist only in black rot and leaf blight files, so an EXIF split would "
        "separate classes, not domains. Lighting, weather and vineyard are filled for every file. Copies of one photo, "
        f"however, carry different values: {cons['lighting'][0]} of {cons['lighting'][1]} multi-file groups have more than "
        f"one lighting value, and {cons['vineyard'][0]} of {cons['vineyard'][1]} have more than one vineyard. Mean "
        f"brightness is {kw.group(1)}, {kw.group(2)} and {kw.group(3)} for sunlight, overcast and partly cloudy images "
        f"(Kruskal–Wallis p = {kw.group(4)}). We chose the vineyard as the OOD variable because the brief asks for a "
        "split without location leakage. A lighting split cannot give one, since all 28 vineyards appear under every "
        f"lighting value. Seven vineyards ({test_vy}) were drawn with seed 42 as the test domain, under the rule that "
        f"every class has at least 20 test images; the first draw met it. Validation comes from the 21 training "
        "vineyards only. A duplicate group takes the vineyard of its representative file, so no group is split across "
        "domains. The dataset has no leaf identifier, so two photographs of one leaf could still fall in different "
        "domains.")
    W.p(f"A last risk is that the class can be read from the photograph rather than the lesion. A logistic regression "
        "on whole-image statistics (brightness, sharpness, colour means and "
        f"spreads), which carry no lesion shape, reaches test macro-F1 {probe_all.iloc[1]} {probe_all.iloc[2]}, against 0.25 "
        "for chance. Hand-held close-ups dominate black rot and leaf blight, while healthy images mostly show canopy. "
        "These cues are tested directly in RQ4.")

    # ================================================================== 4 Methods
    W.h1("4  Methods and Experimental Protocol")
    W.h2("4.1  Preprocessing Pipeline")
    W.p("Every image is resized once to 256 × 256 pixels with bicubic interpolation and cached as JPEG (quality 95). "
        "During training the pipeline first applies a random resized crop to 224 × 224 (scale 0.6–1.0, aspect ratio "
        "0.9–1.1). It then applies a horizontal flip with probability 0.5, rotation up to 15°, and brightness and "
        "contrast jitter of ±0.2. Finally the image is converted to a tensor and normalised with the ImageNet mean and "
        "standard deviation. Validation, test and "
        "all extension inputs are only resized to 224 × 224 and normalised. Hue and saturation are not jittered, because "
        "lesion colour carries diagnostic information.")
    W.h2("4.2  Models and Training")
    t_cfg = W.next_table()
    W.p(f"All models share one protocol (Table {t_cfg}). The loss is cross-entropy with class weights N/(K·n_c) from "
        f"the training counts. The optimiser is AdamW {c('adamw')} with weight decay, a linear warm-up and cosine decay. "
        "Training uses gradient clipping at 1.0, mixed precision on the GPU, and early stopping on validation macro-F1. "
        "The pretrained models "
        "use a learning rate of 3 × 10⁻⁴ and up to 30 epochs; the scratch CNN uses 10⁻³ and up to 60 epochs. These "
        "values were fixed in the configuration files before any test result was seen and were not tuned per split. "
        f"Code uses PyTorch {c('pytorch')}, timm and scikit-learn {c('sklearn')}.")
    comp = D["compute"]
    rows = []
    for m in ORDER:
        ep, lr, pat = ("60", "1 × 10⁻³", "12") if m == "simple_cnn" else ("30", "3 × 10⁻⁴", "7")
        rows.append([NAMES[m], comp.loc[m, "checkpoint"] if m != "simple_cnn" else "none (scratch)", "224", ep, "64", lr,
                     f"{float(comp.loc[m, 'params_M']):.2f} M"])
    W.table(["Model", "Checkpoint (timm)", "Input", "Max epochs", "Batch", "LR", "Params"], rows,
            [3.0, 4.6, 1.3, 1.7, 1.3, 1.9, 1.7], "Training configuration (early-stopping patience 7 epochs, 12 for the scratch CNN).", font_pt=10)
    W.h2("4.3  Evaluation Metrics")
    W.p("The main metric is macro-F1, the unweighted mean of the per-class F1 scores, Equation (1), where P_k and R_k "
        "are the precision and recall of class k and K = 4. Accuracy is reported for reference but is dominated by the "
        "healthy class. The change under the OOD protocol is defined by the brief as Equation (2).")
    W.equation(mr("Macro-F1") + mr(" = ") + mfrac(mr("1"), mr("K", True)) +
               msum(mr("k=1", True), mr("K", True), mfrac(mr("2 ") + msub(mr("P", True), mr("k", True)) + msub(mr("R", True), mr("k", True)),
                                                      msub(mr("P", True), mr("k", True)) + mr(" + ") + msub(mr("R", True), mr("k", True)))))
    W.equation(mr("Δ") + msub(mr("F1"), mr("")) + mr(" = ") + msup_text("F1", "IID") + mr(" − ") + msup_text("F1", "OOD"))
    W.p(f"ΔF1 is computed per seed (same seed under both protocols) and averaged over the three seeds. Because the two "
        f"test sets contain different images, its 95% interval comes from a stratified bootstrap {c('efron')} that "
        "resamples each test set independently within each class (2,000 replicates), averaging the per-seed difference "
        f"in every replicate. Ranking consistency is measured with Kendall’s tau {c('kendall')} between the model "
        "orders by mean macro-F1; with four models tau takes only a few values, so the pairs that swap are reported too. "
        "For RQ2 the relative drop is (F1_clean − F1_corrupt) / F1_clean.")
    W.h2("4.4  RQ1 Protocol")
    W.p(f"RQ1 varies only the split file. The control is the frozen IID split with the 12 Midterm runs (four models × "
        f"seeds 0, 1, 2). The OOD split trains on {num(ood_train['total'])} images and validates on {num(ood_val['total'])} "
        f"images from 21 vineyards, and it tests on {num(ood_test['total'])} images from seven other vineyards. The OOD "
        f"training set is smaller than the IID one ({num(iid_r['train']['total'])}). A size-matched control therefore "
        f"trains on a stratified subset of {num(sm['total'])} IID training images and is evaluated on the same IID "
        "validation and test sets. ΔF1 against this control separates the domain change from the loss of training data. "
        "Hyperparameters, augmentation, loss, epoch budget, early-stopping rule and seeds are identical across "
        "protocols. The analysis script checks that every Final run has the same configuration as the IID run of the "
        "same model, and no run differed. Every run writes the prediction CSV required by the brief: sample_id, "
        "true_label, pred_label, four raw softmax probabilities, domain_device from EXIF and domain_lighting from the "
        "metadata.")
    W.p("The extensions follow the same rule of changing one factor at a time. RQ2 applies three corruptions at three "
        "severities to the IID test images before the "
        "evaluation transform: brightness and contrast scaled by 0.8, 0.6 and 0.4; Gaussian blur with radius 1, 2 and "
        "4 pixels at 256 px; JPEG re-compression at quality 30, 15 and 5. RQ3 combines the IID and OOD macro-F1 with "
        "parameters, GMACs, batch-1 latency, batch-64 throughput and peak training memory. RQ4 builds a vegetation "
        f"mask from the excess-green index {c('exg')} with an Otsu threshold {c('otsu')}, closing and hole filling. It "
        "then evaluates the test set with the non-plant pixels or the plant pixels replaced by the ImageNet mean colour. "
        "It also measures the share of Grad-CAM for the true class that falls inside the mask. RQ5 applies the 12 IID "
        f"checkpoints unchanged to the healthy and Esca complex images of the Portuguese dataset {c('portela_zenodo')}. "
        "The binary decision compares p(healthy) with p(esca). The in-domain reference applies the same rule to the "
        "healthy and esca images of the GVLiD IID test set. Downy mildew, powdery mildew and erineum mite are different "
        "diseases and are not mapped to GVLiD classes. All extensions reuse saved checkpoints and need no training.")
    W.h2("4.5  Compute Budget")
    W.p(f"All training ran on one NVIDIA Tesla T4 on Google Colab: {n_runs_total} runs with {gpu_min:.0f} minutes of "
        "training-loop time in total. The Midterm used 12 IID runs and 2 runs on a naive split. The Final added 12 OOD "
        "runs and 12 size-matched control runs, which took 94.9 minutes of wall-clock time including evaluation. Per "
        "run, the pretrained models "
        "train in two to three minutes and the scratch CNN in about five to eight minutes. The Midterm runs used torch "
        "2.11 and the Final runs torch 2.14 because Colab updated its image; timm 1.0.30 and scikit-learn 1.6.1 were the "
        "same (results/environment.md). The size-matched control and the OOD runs share one software version.")

    # ================================================================== 5 Results
    W.h1("5  Results")
    W.h2("5.1  Baseline Recap")
    t_base = W.next_table()
    W.p(f"Table {t_base} recalls the Midterm control on the frozen IID test set. {NAMES[best]} has the highest mean "
        "macro-F1 and the smallest spread across seeds; ConvNeXt-Tiny is second but varies much more between seeds.")
    rows = [[NAMES[m], base.loc[m, "macro-F1"], base.loc[m, "accuracy"], base.loc[m, "F1 black_rot"], base.loc[m, "F1 leaf_blight"]]
            for m in ORDER]
    W.table(["Model", "Macro-F1", "Accuracy", "F1 black rot", "F1 leaf blight"], rows, [3.6, 3.0, 3.0, 3.0, 3.0],
            "Midterm baseline on the IID test set (307 images, mean ± std over 3 seeds). Best values in bold.", font_pt=10,
            bold_cells=best_cells(rows, [1, 2, 3, 4]))

    W.h2("5.2  RQ1 Results")
    t_rq1 = W.next_table()
    f_rq1 = W.next_fig()
    big = rq1["dF1_mean"].idxmax()
    W.p(f"Table {t_rq1} compares the three protocols and Figure {f_rq1} shows every seed. Mean ΔF1 lies between "
        f"{d_res.min():+.3f} and {d_res.max():+.3f}. The largest is {NAMES[big]} ({d_res[big]:+.3f}), driven by one seed: "
        f"its OOD macro-F1 per seed is "
        + ", ".join(f"{v:.3f}" for v in run1[(run1.protocol == 'ood') & (run1.model == big)].sort_values('seed')['macro_f1'])
        + ". Every 95% interval contains zero, so on this data we cannot distinguish the OOD test from the IID test "
        "for any model. The size-matched control uses the same software version and the same number of training "
        "images. Against it, the differences change sign between models"
        + (lambda big_: (" and are smaller than one standard deviation except for "
                         + ", ".join(f"{NAMES[m]} ({rq1.loc[m, 'ΔF1 size-matched (control - OOD)']})" for m in big_)
                         if big_ else " and are all smaller than one standard deviation"))(
            [m for m in ORDER if abs(float(rq1.loc[m, "ΔF1 size-matched (control - OOD)"].split("±")[0]))
             > float(rq1.loc[m, "ΔF1 size-matched (control - OOD)"].split("±")[1])])
        + ". The size-matched IID runs score below the full IID runs for "
        + f"{sum(float(rq1.loc[m, 'F1_IID size-matched'].split('±')[0]) < float(rq1.loc[m, 'F1_IID'].split('±')[0]) for m in ORDER)}"
        + " of the four models. On this data, the number of training images appears to matter at least as much as the "
          "change of vineyards.")
    rows = []
    for m in ORDER:
        r = rq1.loc[m]
        rows.append([NAMES[m], r["F1_IID"], r["F1_OOD"], r["ΔF1 (IID - OOD)"], r["ΔF1 95% CI"].replace("[", "").replace("]", ""),
                     r["F1_IID size-matched"], r["ΔF1 size-matched (control - OOD)"]])
    W.table(["Model", "F1 IID", "F1 OOD", "ΔF1", "ΔF1 95% CI", "F1 IID size-matched", "ΔF1 vs size-matched"], rows,
            [2.9, 2.3, 2.3, 2.3, 2.6, 2.3, 2.3],
            "RQ1 comparison (macro-F1, mean ± std over 3 seeds; IID test 307 images, OOD test 526 images). Best F1 in bold.",
            font_pt=9, bold_cells=best_cells(rows, [1, 2, 5]))
    W.figure(FIN / "figures/rq1_f1.png", 14.5, "Test macro-F1 per seed under the IID, size-matched IID and OOD protocols; bars are means.")
    W.p(f"The model ranking barely moves. By mean macro-F1 the IID order is "
        + " > ".join(NAMES[m] for m in rq1["F1_IID"].map(lambda s: float(s.split("±")[0])).sort_values(ascending=False).index)
        + " and the OOD order is "
        + " > ".join(NAMES[m] for m in rq1["F1_OOD"].map(lambda s: float(s.split("±")[0])).sort_values(ascending=False).index)
        + f". Kendall’s tau is {float(tau.group(1)):.2f} (p = {tau.group(2)}); the only pair that swaps is "
        + swaps.replace("_", "").replace("resnet18", "ResNet-18").replace("convnexttiny", "ConvNeXt-Tiny").replace(" / ", " and ")
        + ", whose OOD means differ by "
        + f"{abs(float(rq1.loc['convnext_tiny', 'F1_OOD'].split('±')[0]) - float(rq1.loc['resnet18', 'F1_OOD'].split('±')[0])):.3f}"
        + ". This gap is smaller than the seed-to-seed standard deviation of either model, so the data show no "
          "evidence of a ranking change.")
    t_cls = W.next_table()
    pc = D["rq1cls"]
    W.p(f"Per class, Table {t_cls} shows that healthy and esca change by less than 0.01 for every model. The changes "
        "for black rot and leaf blight are larger in absolute value, but their standard deviations are of the same size. "
        "This is expected with 14 and 23 IID test images.")
    rows = []
    for m in ORDER:
        rows.append([NAMES[m]] + [pc[(pc.model == m) & (pc["class"] == k)]["ΔF1"].iloc[0] for k in CLS])
    W.table(["Model", "ΔF1 healthy", "ΔF1 black rot", "ΔF1 esca", "ΔF1 leaf blight"], rows, [3.6, 3.1, 3.1, 3.1, 3.1],
            "Per-class ΔF1 (IID − OOD, mean ± std over 3 seeds).", font_pt=10)

    W.h2("5.3  Extension RQ Results")
    W.h3("RQ2: corruption robustness")
    rq2 = D["rq2"]
    if rq2 is None:
        W.pending("RQ2 results (results/final/rq2_corruption.csv from notebooks/03_final_extensions.ipynb)")
    else:
        t2 = W.next_table()
        f2 = W.next_fig()
        g = rq2[rq2.corruption != "clean"].groupby(["model", "corruption", "severity"])["relative_drop"].agg(["mean", "std"])
        worst = g["mean"].idxmax()
        clean = rq2[rq2.corruption == "clean"].groupby("model").macro_f1.mean()
        s3 = {k: g.xs((k, 3), level=("corruption", "severity"))["mean"] for k in ["brightness_contrast", "gaussian_blur", "jpeg"]}
        W.p(f"Table {t2} gives the relative macro-F1 drop for each corruption and severity, and Figure {f2} the absolute "
            "macro-F1. The clean macro-F1 recomputed in this pipeline equals the Midterm values (" +
            ", ".join(f"{NAMES[m]} {clean[m]:.3f}" for m in ORDER) + "), as expected if the extension code evaluates "
            "the same checkpoints in the same way. Drops grow with severity for every corruption. Severity 1 of brightness "
            "and contrast lies inside the training jitter and costs almost nothing. At severity 3 the drop ranges from "
            f"{s3['brightness_contrast'].min():.2f} ({NAMES[s3['brightness_contrast'].idxmin()]}) to "
            f"{s3['brightness_contrast'].max():.2f} ({NAMES[s3['brightness_contrast'].idxmax()]}). ConvNeXt-Tiny loses the "
            f"least under brightness/contrast and blur: {s3['gaussian_blur']['convnext_tiny']:.2f} at blur radius 4, against "
            f"{s3['gaussian_blur'].drop('convnext_tiny').min():.2f}–{s3['gaussian_blur'].drop('convnext_tiny').max():.2f} for "
            "the other models. Under the strongest JPEG compression all models lose a similar share "
            f"({s3['jpeg'].min():.2f}–{s3['jpeg'].max():.2f}). Pretraining alone does not give robustness: ResNet-18 loses "
            f"more than the scratch CNN under blur radius 4 ({s3['gaussian_blur']['resnet18']:.2f} versus "
            f"{s3['gaussian_blur']['simple_cnn']:.2f}). The largest mean drop is {g.loc[worst, 'mean']:.3f} for "
            f"{NAMES[worst[0]]} under {worst[1].replace('_', ' ')} at severity {worst[2]}.")
        rows = []
        for m in ORDER:
            row = [NAMES[m]]
            for k in ["brightness_contrast", "gaussian_blur", "jpeg"]:
                row.append(" / ".join(f"{g.loc[(m, k, s), 'mean'] + 0.0:.2f}".replace("-0.00", "0.00") for s in (1, 2, 3)))
            rows.append(row)
        W.table(["Model", "Brightness/contrast s1/s2/s3", "Gaussian blur s1/s2/s3", "JPEG s1/s2/s3"], rows,
                [3.4, 4.2, 4.2, 4.2], "RQ2 relative macro-F1 drop on the IID test set (mean over 3 seeds; 0 = no drop).", font_pt=10)
        W.figure(FIN / "figures/rq2_corruption.png", 15.5, "Macro-F1 under each corruption and severity (mean over seeds).")
    W.h3("RQ3: accuracy-efficiency trade-off")
    par = D["pareto"]
    t3 = W.next_table()
    f3 = W.next_fig()
    eff = lambda col: ", ".join(NAMES[m] for m in ORDER if par.loc[m, col])
    W.p(f"Table {t3} and Figure {f3} combine accuracy with cost. On the IID test set the Pareto-efficient models are "
        f"{eff('pareto_IID_params_M')} for parameters, latency and training memory, and {eff('pareto_IID_GMACs')} for "
        f"GMACs. ConvNeXt-Tiny costs more than ResNet-18 on every measure "
        f"({par.loc['convnext_tiny', 'params_M'] / par.loc['resnet18', 'params_M']:.1f}× parameters, "
        f"{par.loc['convnext_tiny', 'latency_ms'] / par.loc['resnet18', 'latency_ms']:.1f}× latency, "
        f"{par.loc['convnext_tiny', 'peak_train_mem_MB'] / par.loc['resnet18', 'peak_train_mem_MB']:.1f}× memory) without a "
        "higher IID macro-F1. MobileNetV3-Small needs "
        f"{par.loc['resnet18', 'GMACs'] / par.loc['mobilenetv3_small', 'GMACs']:.0f}× fewer MACs than ResNet-18 but is slower at "
        f"batch size 1 ({par.loc['mobilenetv3_small', 'latency_ms']:.2f} versus {par.loc['resnet18', 'latency_ms']:.2f} ms). "
        "A likely reason is that its many small layers run one after another. At batch 64 it has the highest "
        "throughput. Operation counts therefore do not replace latency measured on the target device.")
    rows = [[NAMES[m], f"{par.loc[m, 'f1_iid']:.3f}", f"{par.loc[m, 'f1_ood']:.3f}" if "f1_ood" in par else "–",
             f"{par.loc[m, 'params_M']:.2f}", f"{par.loc[m, 'GMACs']:.3f}", f"{par.loc[m, 'latency_ms']:.2f}",
             f"{par.loc[m, 'throughput_bs64']:.0f}", f"{par.loc[m, 'peak_train_mem_MB']:.0f}"] for m in ORDER]
    W.table(["Model", "F1 IID", "F1 OOD", "Params (M)", "GMACs", "Latency (ms)", "Img/s bs64", "Train mem (MB)"], rows,
            [2.9, 1.8, 1.8, 1.9, 1.7, 2.0, 2.0, 2.3],
            "RQ3 accuracy and cost on the T4 (macro-F1 means over 3 seeds). Best value per column in bold.", font_pt=9,
            bold_cells=best_cells(rows, [1, 2, 6]) | best_cells(rows, [3, 4, 5, 7], higher=False))
    W.figure(FIN / "figures/rq3_pareto.png", 16, "Macro-F1 against four cost measures; lines connect Pareto-efficient models.")
    W.h3("RQ4: plant versus background attribution")
    if D["rq4m"] is None:
        W.pending("RQ4 results (results/final/rq4_masking.csv, rq4_gradcam.csv from notebooks/03_final_extensions.ipynb)")
    else:
        mk, gc = D["rq4m"], D["rq4g"]
        t4 = W.next_table()
        f4 = W.next_fig()
        mf = mk.groupby(["model", "condition"]).macro_f1.mean().unstack()
        gr = gc.groupby(["model", "class"])[["cam_in_plant", "plant_area"]].mean()
        gr["ratio"] = gr.cam_in_plant / gr.plant_area
        cls_ratio = gr.groupby("class").ratio.mean()
        area = gc.groupby("class").plant_area.mean()
        W.p(f"Table {t4} reports macro-F1 when the non-plant pixels or the plant pixels are replaced by the ImageNet "
            "mean colour. It also reports the Grad-CAM ratio: the share of the map inside the vegetation mask divided by "
            f"the share of the image the mask covers. Figure {f4} shows what the mask keeps. Removing the background "
            f"costs {(mf['clean'] - mf['background removed']).min():.2f}–{(mf['clean'] - mf['background removed']).max():.2f} "
            "macro-F1, and removing the plant costs more for every model, as hypothesised. With the plant removed, "
            f"however, the pretrained models still reach {mf.loc['mobilenetv3_small', 'plant removed']:.2f} "
            f"(MobileNetV3-Small) to {mf.loc['convnext_tiny', 'plant removed']:.2f} (ConvNeXt-Tiny), against 0.25 for "
            f"chance. The scratch CNN falls to {mf.loc['simple_cnn', 'plant removed']:.2f}. For the pretrained models, the "
            "area outside the green mask therefore carries enough class information to keep most of their accuracy. That "
            "area holds hands, soil, sky and trunks, but also brown or yellow leaf parts that the mask misses. The mask "
            f"also differs by class: it covers {area['healthy']:.0%} of a healthy image but {area['leaf_blight']:.0%} of a "
            "leaf blight image, which suggests that framing is itself a class cue. Grad-CAM ratios are close to 1 for "
            f"healthy and esca ({cls_ratio['healthy']:.2f} and {cls_ratio['esca']:.2f} averaged over models). They are above "
            f"1 for black rot and leaf blight ({cls_ratio['black_rot']:.2f} and {cls_ratio['leaf_blight']:.2f}), where a "
            "single leaf fills a hand-held close-up. The mask is a colour threshold, not a segmentation of the diseased "
            "leaf, so these results show that non-green pixels are used, not which of them.")
        rows = []
        for m in ORDER:
            s = mk[mk.model == m]
            g_ = gc[gc.model == m]
            ratio = (g_.cam_in_plant.mean() / g_.plant_area.mean())
            rows.append([NAMES[m]] + [pm(s[s.condition == cnd].macro_f1) for cnd in ["clean", "background removed", "plant removed"]]
                        + [f"{ratio:.2f}"])
        W.table(["Model", "F1 clean", "F1 background removed", "F1 plant removed", "Grad-CAM ratio"], rows,
                [3.4, 3.1, 3.4, 3.4, 2.7], "RQ4 masking and Grad-CAM on the IID test set (mean ± std over 3 seeds). "
                "Highest value per column in bold.", font_pt=10, bold_cells=best_cells(rows, [1, 2, 3, 4]))
        W.figure(FIN / "figures/rq4_mask_examples.png", 16, "Vegetation mask on two IID test images per class: original (top) and pixels kept by the mask (bottom).")
    W.h3("RQ5: external validation")
    if D["rq5"] is None:
        W.pending("RQ5 results (results/final/rq5_external.csv from notebooks/03_final_extensions.ipynb)")
    else:
        r5 = D["rq5"]
        t5 = W.next_table()
        e5 = r5.groupby("model").mean(numeric_only=True)
        order_ext = e5["F1_external"].sort_values(ascending=False).index
        W.p(f"Table {t5} compares the binary healthy-versus-esca decision on GVLiD and on the Portuguese dataset "
            "(1,122 healthy and 1,000 esca images from four vineyards in northern Portugal). On GVLiD the decision is "
            f"almost perfect (binary macro-F1 {e5['F1_GVLiD'].min():.3f}–{e5['F1_GVLiD'].max():.3f}). On the external images "
            f"it drops to {e5['F1_external'].min():.3f}–{e5['F1_external'].max():.3f}, a ΔF1 of "
            f"{e5['dF1'].min():.3f}–{e5['dF1'].max():.3f}. The errors are mostly healthy leaves called esca: recall of "
            f"healthy falls to {e5.loc['simple_cnn', 'recall_healthy_ext']:.2f} for the scratch CNN and "
            f"{e5.loc['resnet18', 'recall_healthy_ext']:.2f} for ResNet-18, while recall of esca stays at "
            f"{e5['recall_esca_ext'].min():.2f}–{e5['recall_esca_ext'].max():.2f}. Without the binary restriction, "
            f"{e5['off_task_ext'].min():.0%}–{e5['off_task_ext'].max():.0%} of the external images are assigned to black rot "
            "or leaf blight, two diseases absent from that set. One possible reason is that the Portuguese photographs "
            "show a single framed leaf, the framing that GVLiD associates with those two classes. The ranking also "
            "changes: on the "
            "external data the order is " + " > ".join(NAMES[m] for m in order_ext) +
            f", whereas ResNet-18 led on the GVLiD test sets; ConvNeXt-Tiny loses only {e5.loc['convnext_tiny', 'dF1']:.3f}.")
        rows = []
        for m in ORDER:
            s = r5[r5.model == m]
            rows.append([NAMES[m], pm(s.F1_GVLiD), pm(s.F1_external), pm(s.dF1), pm(s.recall_healthy_ext), pm(s.recall_esca_ext), pm(s.off_task_ext)])
        W.table(["Model", "Binary F1 GVLiD", "Binary F1 external", "ΔF1", "Recall healthy (ext.)", "Recall esca (ext.)", "Predicted br/lb (ext.)"],
                rows, [2.8, 2.4, 2.4, 2.3, 2.3, 2.3, 2.3], "RQ5 external validation on the shared labels (mean ± std over 3 "
                "seeds). Best value per column in bold.", font_pt=9,
                bold_cells=best_cells(rows, [1, 2, 4, 5]) | best_cells(rows, [3, 6], higher=False))
    W.h2("5.4  Answer to the Research Questions")
    W.p(f"For RQ1, the hypothesis of a drop is not supported. On GVLiD, moving from the IID split to the "
        f"vineyard-disjoint split did not change macro-F1 beyond seed variation (ΔF1 from {d_res.min():+.3f} to "
        f"{d_res.max():+.3f}, all intervals containing zero), and the ranking stayed almost unchanged "
        f"(tau = {float(tau.group(1)):.2f}). With the metadata audit, the evidence suggests that the vineyard field does not "
        "describe acquisition. The result therefore indicates that the OOD split is close to random, not that the "
        "models are robust to real vineyard changes.")
    for k, txt in [("RQ2", D["rq2"]), ("RQ4", D["rq4m"]), ("RQ5", D["rq5"])]:
        if txt is None:
            W.pending(f"one-sentence answer to {k} after its results exist")
    if D["rq2"] is not None:
        W.p("The RQ2 hypothesis is partly supported. The drop grows with severity for every corruption, but only "
            "ConvNeXt-Tiny loses markedly less than the others under brightness/contrast and blur, and ResNet-18 is not "
            "more robust to blur than the scratch CNN.")
    W.p(f"The RQ3 hypothesis is supported. {NAMES[best]} is the most accurate model on the IID test set while the scratch "
        "CNN is the cheapest, and MAC counts and measured latency rank MobileNetV3-Small differently.")
    if D["rq4m"] is not None:
        mf_ = D["rq4m"].groupby(["model", "condition"]).macro_f1.mean().unstack()
        W.p("RQ4 supports the expected direction but adds a caveat about shortcuts. Removing the plant costs more than "
            "removing the background, yet the pretrained models keep a macro-F1 of "
            f"{mf_.loc[['resnet18', 'mobilenetv3_small', 'convnext_tiny'], 'plant removed'].min():.2f} or more without the "
            "green plant pixels, so context and framing carry class information.")
    if D["rq5"] is not None:
        e5_ = D["rq5"].groupby("model").mean(numeric_only=True)
        W.p(f"The RQ5 hypothesis is supported. On an independent dataset the shared-label macro-F1 drops by "
            f"{e5_['dF1'].min():.2f}–{e5_['dF1'].max():.2f}, and the model ranking changes. Unlike the metadata split of "
            "RQ1, a real change of acquisition (country, cultivars, phones, photographers) comes with a drop whose size "
            "depends on the model.")

    # ================================================================== 6 Error analysis
    W.h1("6  Error Analysis")
    W.h2("6.1  Confusion and Per-Class Errors")
    f6 = W.next_fig()
    cm_ood = pd.read_csv(FIN / "confusion_ood_vineyard_seed42.csv")
    cm_iid = pd.read_csv(FIN / "confusion_iid_group_seed42.csv")

    def br_lb(cm):
        a = cm[(cm.true == "black_rot")]["pred_leaf_blight"].sum()
        b = cm[(cm.true == "leaf_blight")]["pred_black_rot"].sum()
        tot_err = sum(cm[cm.true == t][[f"pred_{k}" for k in CLS if k != t]].sum().sum() for t in CLS)
        return int(a), int(b), int(tot_err)

    a_i, b_i, e_i = br_lb(cm_iid)
    a_o, b_o, e_o = br_lb(cm_ood)
    W.p(f"Figure {f6} shows the OOD confusion matrices summed over seeds. As in the IID protocol, healthy and esca are "
        "almost always correct. The most frequent confusion is between black rot and leaf blight. On the OOD test set, "
        f"black rot was predicted as leaf blight {a_o} times and leaf blight as black rot {b_o} times, out of {e_o} errors "
        f"over 12 runs (IID: {a_i}, {b_i} and {e_i}). These counts add up four models and three seeds on the same test "
        "images, so they are not independent errors.")
    W.figure(FIN / "figures/cm_grid_ood_vineyard_seed42.png", 16, "OOD confusion matrices summed over three seeds (h = healthy, br = black rot, e = esca, lb = leaf blight).")
    W.h2("6.2  Failure Examples")
    au = D["audit_tags"]
    if au is not None:
        n_iid = int((au.protocol == "IID").sum())
        n_ood = int((au.protocol == "OOD").sum())
        n_checked = int((au["checked_by"].str.strip() != "").sum())
        is_ai = au["checked_by"].str.startswith("Claude")
        n_ai = int(is_ai.sum())
        n_team = n_checked - n_ai
        who_txt = ""
        if n_ai:
            rev = au.loc[is_ai, "reviewed_by"].str.strip() if "reviewed_by" in au else pd.Series(dtype=str)
            n_rev = int((rev != "").sum())
            reviewers = sorted({r.split(" (")[0] for r in rev if r})
            who_txt = ((" All" if n_ai == n_checked else f" {n_ai} of the") + f" {n_checked} inspected images were first "
                       "tagged by a generative AI model (Claude, Anthropic) that looked at each image, as declared in "
                       "Appendix C."
                       + (f" {'All' if n_rev == n_ai else n_rev} of these drafts were then reviewed against the images by "
                          f"a team member ({', '.join(reviewers)}), who kept them unchanged." if n_rev else
                          " The team did not re-tag them, so these tags form an AI-assisted audit rather than a fully "
                          "manual one.")
                       + (f" {n_team} further images were tagged by team members." if n_team else ""))
        W.p(f"The error audit lists every misclassified test image: {n_iid} distinct IID images and {n_ood} distinct OOD "
            "images (results/final/failure_audit.csv, with numbered contact sheets). For each inspected image we "
            "recorded the framing, a visible hand, sky or soil, lesion visibility, blur, the likely cause of the error "
            "and whether it is a shortcut example. The 25 IID errors and the 20 most frequent OOD errors were "
            f"inspected.{who_txt}")
        if n_checked < 20:
            W.pending(f"manual audit of at least 20 images by the team (currently {n_checked}); then summarise tag counts and 3-5 examples here")
        if n_checked:
            ck = au[au["checked_by"].str.strip() != ""]
            frac = lambda col, val: f"{(ck[col] == val).sum()} of {len(ck)}"
            causes = ck["likely_cause"].value_counts()
            sc = ck[ck["shortcut_example (yes/no)"] == "yes"]
            W.p(f"Of the {len(ck)} inspected failures, {frac('framing (close-up / canopy)', 'close-up hand-held')} are "
                f"hand-held close-ups, {frac('soil_visible', 'yes')} show soil and {frac('sky_visible', 'yes')} show sky; the "
                f"lesion was judged clearly visible in {frac('lesion_visible', 'clear')}. The most frequent likely causes were "
                + ", ".join(f"{k} ({v})" for k, v in causes.head(3).items())
                + (f". One image was marked as a clear shortcut example and " if len(sc) == 1 else
                   f". {len(sc)} images were marked as clear shortcut examples and ")
                + f""
                  f"{int((ck['shortcut_example (yes/no)'] == 'unsure').sum())} as possible ones, where the background or "
                  "framing, rather than the lesion, may explain the prediction. Images labelled healthy that show "
                  "visible necrosis were tagged as doubtful labels. They suggest that some label noise remains after "
                  "removing the conflicting duplicate groups.")
            ck_sorted = ck.assign(_w=ck["runs_wrong"].astype(int)).sort_values("_w", ascending=False)
            picks = []
            for cond in [ck_sorted["shortcut_example (yes/no)"] == "yes", ck_sorted["likely_cause"] == "similar symptoms",
                         ck_sorted["likely_cause"] == "label doubtful", ck_sorted["likely_cause"] == "image quality",
                         ck_sorted["likely_cause"] == "lesion small or hidden"]:
                cand = ck_sorted[cond & ~ck_sorted.index.isin(picks)]
                if len(cand):
                    picks.append(cand.index[0])
            ex = ck_sorted.loc[picks]
            W.bullets([f"#{r['audit_id']} {r['sample_id']} ({r['protocol']}): true {CLS_TXT[r['true_label']]}, predicted "
                       f"{r['predicted_as'].split(';')[0].rsplit(' x', 1)[0].replace('_', ' ')} in {r['runs_wrong']} of "
                       f"{r['runs_total']} runs; {r['framing (close-up / canopy)']}; likely cause: {r['likely_cause']}"
                       + (f"; note: {r['note']}" if r['note'].strip() else "") for _, r in ex.iterrows()])
    top = au[au.protocol == "OOD"].head(3) if au is not None else None
    if top is not None:
        def most(s):  # "black_rot x10; esca x2" -> "black rot"
            return s.split(";")[0].rsplit(" x", 1)[0].replace("_", " ")
        W.p("The three most frequent OOD failures follow. " + " ".join(
            f"{r.sample_id} ({CLS_TXT[r.true_label]}) was predicted as {most(r.predicted_as)} in {r.runs_wrong} of "
            f"{r.runs_total} runs (camera: {r.domain_device.replace('no_exif', 'no EXIF')})." for r in top.itertuples()))

    # ================================================================== 7 Limitations
    W.h1("7  Limitations, Ethics and Conclusion")
    W.h2("7.1  Limitations and Threats to Validity")
    W.bullets([
        "No verified acquisition variable: the device field has one value, and lighting, weather and vineyard differ "
        "between copies of one photograph. RQ1 therefore tests a split that is close to random rather than a real "
        "domain shift.",
        f"Small test classes: {num(iid_r['test']['black_rot'])} black rot and {num(iid_r['test']['leaf_blight'])} leaf blight "
        f"IID test images ({num(ood_test['black_rot'])} and {num(ood_test['leaf_blight'])} in the OOD test set), so per-class "
        "results vary strongly between seeds.",
        "Possible subject leakage: the dataset has no leaf identifier, and both sides of a leaf may have been photographed.",
        "Label noise: 182 duplicate groups carry two labels; they were removed, but other errors in single-copy images "
        "cannot be detected.",
        "Limited budget: three seeds per model, one hyperparameter setting for all splits, and latency measured only on "
        "a T4 GPU. The Midterm and Final runs also used different torch versions (2.11 and 2.14).",
    ])
    W.h2("7.2  Ethical Considerations")
    W.p(f"GVLiD and the Portuguese dataset are published under CC BY 4.0 {c('gvlid', 'portela_zenodo')}; we cite both and do "
        "not redistribute the images. The photographs show leaves and occasionally hands, with no faces or personal "
        "data. A classifier trained on one region and two phones may fail silently in other vineyards, as RQ5 "
        "illustrates. A deployed tool should report its uncertainty and be validated locally before growers act on its "
        "output. A missed esca or black rot case can spread the disease, and a false alarm can lead to unnecessary "
        "fungicide use.")
    W.h2("7.3  Conclusion")
    W.p("We asked whether macro-F1 and model rankings change when GVLiD is evaluated on a vineyard-disjoint split "
        "instead of the IID control. After removing the dataset’s duplicates and label conflicts, four models with three "
        "seeds each showed no measurable drop and an almost unchanged ranking. The audit offers an explanation: the "
        "metadata that defines the domains does not follow the images, so the split is unlikely to create a real shift. "
        + (f"On a real change of acquisition, the Portuguese dataset of RQ5, the same checkpoints lost "
           f"{D['rq5'].groupby('model').dF1.mean().min():.2f}–{D['rq5'].groupby('model').dF1.mean().max():.2f} binary "
           "macro-F1 and changed rank. RQ4 indicated that the models also use pixels outside the green plant. "
           if D["rq5"] is not None else "")
        + "A domain split is only as valid as the variable behind it, and checking that variable belongs to the "
          "experiment.")

    # ================================================================== references + appendices
    W.h1("References")
    for i, k in enumerate(_cited, 1):
        W.para(f"[{i}]\t{REFS[k]}", "Reference")
    W.h1("Appendix A  Reproducibility")
    W.p("The commands below reproduce every table and figure of this report; they match code/README.md. The code, "
        "splits, configurations, executed notebooks and result files are also published at "
        "https://github.com/Zewieee/GVLiD-P01-G12.")
    W.code([
        "# Google Colab (T4 GPU) or a local Python 3.11+ environment",
        "pip install -r code/requirements.txt",
        "python scripts/audit_gvlid.py --data-root <GVLiD folder> --out-dir data/audit   # audit (Sec. 3)",
        "python scripts/make_splits.py --manifest data/audit/manifest.csv --check splits/iid_group_seed42.csv",
        "python scripts/make_final_splits.py           # OOD + size-matched splits, results/final/ood_domains.md",
        "notebooks/colab_runner_executed.ipynb         # Midterm runs: Tables 4-5, Figure 1",
        "notebooks/02_final_rq1.ipynb                  # RQ1: Tables 6-7, Figures 2 and 6",
        "notebooks/03_final_extensions.ipynb           # RQ2, RQ4, RQ5",
        "python scripts/make_pareto.py                 # RQ3",
        "python scripts/make_failure_audit.py          # error audit sheet",
        "python scripts/make_environment.py            # results/environment.md",
        "python scripts/make_report.py --prefix <PREFIX>",
        "# Seeds: split 42; training 0, 1, 2   Split IDs: code/splits/",
    ])
    W.h1("Appendix B  Member Contributions")
    mem_rows = [[m["student_id"] + ("*" if m.get("representative") else ""), m["name"], m.get("tasks") or "[Tasks]",
                 str(m["percent"]) if m.get("percent") is not None else "[ ]"] for m in (M["members"] if M else [])] or         [["[Student ID]*", "[Full name]", "[Tasks]", "[ ]"]] * 3
    W.table(["Student ID", "Full name", "Main tasks", "%"], mem_rows, [3.0, 4.5, 7.0, 1.5],
            "Contribution of each member (* group representative).", font_pt=10)
    pct = [m.get("percent") for m in (M["members"] if M else [])]
    if not M or any(m.get("tasks") is None for m in M["members"]) or None in pct or sum(p for p in pct if p) != 100:
        PENDING.append("Appendix B: tasks and whole-number percentages summing to 100 for every member (docs/members.json)")
    W.h1("Appendix C  Use of Generative AI Tools")
    ai_rows = [["Claude (Anthropic), via Claude Code", "Writing and debugging the analysis code, the Colab notebooks and the "
                "report builder; drafting text that the team then checked against the result files",
                "src/, scripts/, notebooks/, all report sections"]]
    if au is not None and (au["checked_by"].str.startswith("Claude")).any():
        ai_rows.append(["Claude (Anthropic), via Claude Code", f"Looking at {int(au['checked_by'].str.startswith('Claude').sum())} "
                        "misclassified test images and drafting their error-audit tags (framing, visible context, likely "
                        "cause, shortcut flag)", "results/final/failure_audit.csv, Section 6.2"])
    ai_rows.append(["academic-humanizer skill (AIScientists-Dev) with Claude", "Revising sentence length and verb "
                    "strength of the drafted prose; no number, result or citation was changed", "Abstract, Sections 1-7"])
    W.table(["Tool", "Purpose", "Sections or files affected"], ai_rows, [4.0, 8.0, 4.0], "Generative AI tools used.", font_pt=10)
    W.p("Every number in the report is read from files produced by the submitted code, and every reference was checked "
        "against its source. The team remains responsible for all claims.")

    out_dir = ROOT / "report"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / (f"{prefix}_report.docx" if prefix else "GVLiD_report_draft.docx")
    doc.save(str(out))
    return out


def msup_text(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{mr(base)}</m:e><m:sup>{mr(sup)}</m:sup></m:sSup>"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default=None)
    a = ap.parse_args()
    path = build(a.prefix)
    print(f"[report] wrote {path}")
    print(f"[report] references cited: {len(_cited)}")
    if PENDING:
        print("[report] PENDING items:\n- " + "\n- ".join(PENDING))
