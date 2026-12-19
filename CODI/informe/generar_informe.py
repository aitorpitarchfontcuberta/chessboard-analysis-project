"""Genera un document Word (i, opcionalment, PDF) a partir d'un fitxer Markdown.

La font de cada document és el Markdown (fàcil d'editar i de versionar amb git); el Word es regenera sempre
des d'aquí. No editeu el .docx a mà: els canvis es perdrien en la següent generació.

Ús (des de l'arrel del projecte):
    python -m CODI.informe.generar_informe <font.md> [<sortida.docx>] [--pdf]
Sense arguments, genera el .docx de l'informe de treball (INFORME/informe.md) o, si no hi és, el de
l'informe d'entrega (INFORME/informe_AitorPitarch_MiquelNavarro.md). Amb --pdf, també exporta el PDF
(amb Microsoft Word a Windows o, si no hi és, amb LibreOffice), que actualitza l'índex i els números de pàgina.

Markdown admès (subconjunt deliberadament petit):
    Bloc inicial de metadades entre línies '---' (titol, subtitol, autors, assignatura, centre, curs,
    versio: text de la portada, per defecte «Versió de treball»; format: compacte → capçalera breu, sense
    portada ni índex, per a documents curts com la guia de l'oral; nivells_index: nivells de títol de l'índex,
    per defecte 1-3)
    # / ## / ### / ####          títols de nivell 1-4
    paràgrafs                    línies consecutives s'uneixen en un sol paràgraf
    - element / 1. element       llistes (un nivell; amb dos espais davant, segon nivell)
    > text                       explicació de concepte (paràgraf normal: **Terme.** explicació)
    | a | b |                    taules (la segona fila amb --- és el separador)
    ![peu de figura](ruta)       imatge (ruta relativa a l'arrel del projecte), amb peu numerat; per defecte fa
                                 15 cm d'amplada, i amb {amplada=12} al final de la línia, 12 cm
    ```                          blocs de codi
    [[SALT]]                     salt de pàgina
    **negreta**, *cursiva*, `codi`, [text](url)
"""
import io
import re
import sys
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ARREL = Path(__file__).resolve().parents[2]
# Per defecte: l'informe llarg de treball si hi és (no es publica al repositori); si no, l'informe d'entrega
FONT_MD = next((f for f in [ARREL / "INFORME" / "informe.md", ARREL / "INFORME" / "informe_AitorPitarch_MiquelNavarro.md"]
                if f.exists()), ARREL / "INFORME" / "informe.md")
SORTIDA = FONT_MD.with_suffix(".docx")

COLOR_TITOL = RGBColor(0x1F, 0x3A, 0x5F)
COLOR_REQUADRE = "EAF1F8"
COLOR_CAPCALERA = "D9E2EC"
AMPLADA_UTIL_CM = 16.0  # A4 (21 cm) amb marges de 2,5 cm
AMPLADA_MAX_PX = 1800   # les figures es redueixen a aquesta amplada abans d'inserir-les (≈ 300 dpi a 15 cm)


# ---------------------------------------------------------------- utilitats XML

def _ombrejat(cel_o_par, color_hex):
    """Color de fons per a una cel·la de taula o un paràgraf."""
    propietats = cel_o_par._tc.get_or_add_tcPr() if hasattr(cel_o_par, "_tc") else cel_o_par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color_hex)
    propietats.append(shd)


def _vora_esquerra(paragraf, color_hex="1F3A5F", gruix=18):
    pPr = paragraf._p.get_or_add_pPr()
    vores = OxmlElement("w:pBdr")
    esq = OxmlElement("w:left")
    esq.set(qn("w:val"), "single")
    esq.set(qn("w:sz"), str(gruix))
    esq.set(qn("w:space"), "8")
    esq.set(qn("w:color"), color_hex)
    vores.append(esq)
    shd = pPr.find(qn("w:shd"))  # l'esquema exigeix <w:pBdr> abans de <w:shd>
    if shd is not None:
        shd.addprevious(vores)
    else:
        pPr.append(vores)


def _camp(paragraf, instruccio, text_provisional=""):
    """Insereix un camp de Word (índex, número de pàgina...)."""
    run = paragraf.add_run()
    inici = OxmlElement("w:fldChar"); inici.set(qn("w:fldCharType"), "begin"); inici.set(qn("w:dirty"), "true")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = instruccio
    sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
    run._r.append(inici); run._r.append(instr); run._r.append(sep)
    run_text = paragraf.add_run(text_provisional)
    final = OxmlElement("w:fldChar"); final.set(qn("w:fldCharType"), "end")
    run_text._r.append(final)


def _hipervincle(paragraf, url, text):
    rel_id = paragraf.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                                     is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rel_id)
    r = OxmlElement("w:r"); rPr = OxmlElement("w:rPr")
    c = OxmlElement("w:color"); c.set(qn("w:val"), "1F5FA8"); rPr.append(c)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rPr.append(u)
    r.append(rPr)
    t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = text; r.append(t)
    h.append(r)
    paragraf._p.append(h)


# ---------------------------------------------------------------- text en línia

PATRO_INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def afegir_text(paragraf, text, mida=None):
    for tros in PATRO_INLINE.split(text):
        if not tros:
            continue
        if tros.startswith("**") and tros.endswith("**"):
            run = paragraf.add_run(tros[2:-2]); run.bold = True
        elif tros.startswith("`") and tros.endswith("`"):
            run = paragraf.add_run(tros[1:-1]); run.font.name = "Consolas"; run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0x8B, 0x1A, 0x1A)
        elif tros.startswith("[") and "](" in tros:
            etiqueta, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tros).groups()
            if url.startswith("http"):
                _hipervincle(paragraf, url, etiqueta); continue
            run = paragraf.add_run(etiqueta); run.font.name = "Consolas"; run.font.size = Pt(9.5)
        elif tros.startswith("*") and tros.endswith("*") and len(tros) > 2:
            run = paragraf.add_run(tros[1:-1]); run.italic = True
        else:
            run = paragraf.add_run(tros)
        if mida:
            run.font.size = mida


# ---------------------------------------------------------------- estils

def preparar_estils(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"; normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for nivell, mida in [(1, 16), (2, 13.5), (3, 12), (4, 11)]:
        est = doc.styles[f"Heading {nivell}"]
        est.font.name = "Calibri"; est.font.size = Pt(mida); est.font.bold = True
        est.font.color.rgb = COLOR_TITOL
        est.paragraph_format.space_before = Pt(18 if nivell == 1 else 12)
        est.paragraph_format.space_after = Pt(6)
        est.paragraph_format.keep_with_next = True
    for sec in doc.sections:
        sec.top_margin = sec.bottom_margin = Cm(2.5)
        sec.left_margin = sec.right_margin = Cm(2.5)


def capcalera_compacta(doc, meta):
    """Títol i autors en una capçalera breu, sense portada ni índex (documents de poques pàgines)."""
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta.get("titol", "")); r.bold = True; r.font.size = Pt(18); r.font.color.rgb = COLOR_TITOL
    linia = " · ".join(meta[c] for c in ["subtitol", "assignatura", "autors"] if meta.get(c))
    if linia:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(linia); r.font.size = Pt(10); r.italic = True


def portada(doc, meta):
    if meta.get("format") == "compacte":
        capcalera_compacta(doc, meta)
        return
    for _ in range(6):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta.get("assignatura", "")); r.font.size = Pt(12); r.font.color.rgb = COLOR_TITOL
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta.get("titol", "Informe")); r.bold = True; r.font.size = Pt(26); r.font.color.rgb = COLOR_TITOL
    if meta.get("subtitol"):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(meta["subtitol"]); r.font.size = Pt(14); r.italic = True
    for _ in range(8):
        doc.add_paragraph()
    for clau in ["autors", "centre", "curs"]:
        if meta.get(clau):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(meta[clau]); r.font.size = Pt(12); r.bold = clau == "autors"
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{meta.get('versio', 'Versió de treball')} · generada el {date.today().strftime('%d/%m/%Y')}")
    r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    p.add_run().add_break(WD_BREAK.PAGE)

    doc.add_paragraph("Índex", style="Heading 1")
    p = doc.add_paragraph()
    nivells = meta.get("nivells_index", "1-3")
    _camp(p, f'TOC \\o "{nivells}" \\h \\z \\u',
          "L'índex es genera en obrir el document a Word (responeu «Sí» quan pregunti si voleu actualitzar els camps).")
    p.add_run().add_break(WD_BREAK.PAGE)


def peu_de_pagina(doc):
    for sec in doc.sections:
        p = sec.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _camp(p, "PAGE", "1")


# ---------------------------------------------------------------- blocs

def taula(doc, files):
    capcalera = [c.strip() for c in files[0].strip().strip("|").split("|")]
    cos = [[c.strip() for c in f.strip().strip("|").split("|")] for f in files[2:]]
    t = doc.add_table(rows=1 + len(cos), cols=len(capcalera))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    # amplada de cada columna proporcional al text més llarg del cos (de la capçalera, només la paraula més
    # llarga, perquè pot ocupar diverses línies), entre 10 i 40 caràcters: així les columnes de text llarg no
    # queden estretes i altes, i les de xifres no es parteixen
    pesos = []
    for j in range(len(capcalera)):
        llargs = [len(re.sub(r"[`*]", "", f[j])) for f in cos if j < len(f)]
        llargs += [len(p) for p in capcalera[j].split()]
        pesos.append(min(max(max(llargs + [0]), 10), 40))
    amplades = [Cm(AMPLADA_UTIL_CM * p / sum(pesos)) for p in pesos]
    for i, fila in enumerate([capcalera] + cos):
        # la taula no es parteix entre pàgines (si hi cap): cap fila no es divideix i cada fila va amb la següent
        tr_pr = t.rows[i]._tr.get_or_add_trPr()
        no_partir = OxmlElement("w:cantSplit"); tr_pr.append(no_partir)
        for j in range(len(capcalera)):
            cel = t.rows[i].cells[j]; cel.width = amplades[j]
            par = cel.paragraphs[0]; par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.keep_with_next = i < len(cos)
            afegir_text(par, fila[j] if j < len(fila) else "", mida=Pt(9.5))
            if i == 0:
                for run in par.runs:
                    run.bold = True
                _ombrejat(cel, COLOR_CAPCALERA)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


class Comptador:
    figures = 0


def _imatge_reduida(ruta):
    """Redueix la figura a AMPLADA_MAX_PX d'amplada (si cal) i la retorna en memòria.

    Les figures de matplotlib i els panells de fotos poden fer milers de píxels i diversos MB; inserides a mida
    original fan el .docx enorme i Word es bloqueja en paginar o en actualitzar l'índex.
    """
    im = Image.open(ruta)
    if im.width > AMPLADA_MAX_PX:
        im = im.resize((AMPLADA_MAX_PX, round(im.height * AMPLADA_MAX_PX / im.width)), Image.LANCZOS)
    if im.mode in ("RGBA", "LA", "P"):  # matplotlib desa amb canal alfa: el posem sobre fons blanc
        im = im.convert("RGBA")
        fons = Image.new("RGB", im.size, "white")
        fons.paste(im, mask=im.split()[-1])
        im = fons
    im = im.convert("RGB")
    # gràfics (pocs colors) en PNG, que manté les línies nítides; fotos en JPEG, molt més lleuger
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    if buf.tell() > 400_000:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85, optimize=True)
    buf.seek(0)
    return buf


def _actualitzar_camps_en_obrir(doc):
    """Demana a Word que actualitzi els camps (índex, números de pàgina) en obrir el document."""
    settings = doc.settings.element
    zoom = settings.find(qn("w:zoom"))  # la plantilla de python-docx no porta l'atribut obligatori percent
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    camp = OxmlElement("w:updateFields"); camp.set(qn("w:val"), "true")
    # l'esquema fixa l'ordre dels fills de <w:settings>: updateFields va just abans d'aquests elements
    seguents = ["w:hdrShapeDefaults", "w:footnotePr", "w:endnotePr", "w:compat", "w:docVars", "w:rsids",
                "m:mathPr", "w:attachedSchema", "w:themeFontLang", "w:clrSchemeMapping", "w:decimalSymbol",
                "w:listSeparator"]
    for fill in settings:
        if any(fill.tag == qn(t) for t in seguents):
            fill.addprevious(camp)
            return
    settings.append(camp)


def imatge(doc, peu, ruta, amplada_cm=15):
    ruta_abs = (ARREL / ruta).resolve()
    if not ruta_abs.exists():
        p = doc.add_paragraph(); r = p.add_run(f"[Figura pendent: {ruta}]"); r.italic = True
        r.font.color.rgb = RGBColor(0xB0, 0x00, 0x00)
        return
    Comptador.figures += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(_imatge_reduida(ruta_abs), width=Cm(amplada_cm))
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0  # amb interlineat múltiple, Word també allarga la línia de la imatge
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"Figura {Comptador.figures}. "); r.bold = True; r.font.size = Pt(9.5)
    afegir_text(p, peu, mida=Pt(9.5))


def requadre(doc, linies):
    for k, linia in enumerate(linies):
        # Explicació de concepte: paràgraf normal (el terme en negreta ja ve del Markdown), sense fons ni vora
        p = doc.add_paragraph()
        afegir_text(p, linia)


def codi(doc, linies):
    p = doc.add_paragraph(); _ombrejat(p, "F3F3F3")
    for k, l in enumerate(linies):
        r = p.add_run(l); r.font.name = "Consolas"; r.font.size = Pt(9)
        if k < len(linies) - 1:
            r.add_break()


# ---------------------------------------------------------------- parser

def llegir_metadades(linies):
    meta = {}
    if linies and linies[0].strip() == "---":
        fi = linies.index("---", 1)
        for l in linies[1:fi]:
            if ":" in l:
                k, v = l.split(":", 1); meta[k.strip()] = v.strip()
        linies = linies[fi + 1:]
    return meta, linies


def generar(font=FONT_MD, sortida=SORTIDA):
    linies = Path(font).read_text(encoding="utf-8").splitlines()
    linies = [l.rstrip() for l in linies]
    meta, linies = llegir_metadades(linies)

    doc = Document()
    preparar_estils(doc)
    portada(doc, meta)
    peu_de_pagina(doc)
    _actualitzar_camps_en_obrir(doc)

    i, paragraf = 0, []

    def buidar():
        if paragraf:
            text = " ".join(paragraf)
            p = doc.add_paragraph()
            if text.startswith("*Taula"):                # el peu d'una taula va a la mateixa pàgina que la taula
                p.paragraph_format.keep_with_next = True
            afegir_text(p, text); paragraf.clear()

    while i < len(linies):
        l = linies[i]
        if l.startswith("<!--"):                         # comentaris HTML: no es mostren al document
            while "-->" not in linies[i]:
                i += 1
            i += 1; continue
        if not l.strip():
            buidar(); i += 1; continue
        if l.strip() == "[[SALT]]":
            buidar(); doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE); i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)", l)
        if m:
            buidar(); doc.add_heading(m.group(2), level=len(m.group(1))); i += 1; continue
        if l.startswith("```"):
            buidar(); bloc = []; i += 1
            while not linies[i].startswith("```"):
                bloc.append(linies[i]); i += 1
            codi(doc, bloc); i += 1; continue
        if l.startswith(">"):
            buidar(); bloc = []
            while i < len(linies) and linies[i].startswith(">"):
                bloc.append(linies[i][1:].strip()); i += 1
            # línies buides dins del requadre separen paràgrafs
            paragrafs, actual = [], []
            for b in bloc:
                if b:
                    actual.append(b)
                elif actual:
                    paragrafs.append(" ".join(actual)); actual = []
            if actual:
                paragrafs.append(" ".join(actual))
            requadre(doc, paragrafs); continue
        if l.startswith("|"):
            buidar(); bloc = []
            while i < len(linies) and linies[i].startswith("|"):
                bloc.append(linies[i]); i += 1
            taula(doc, bloc); continue
        m = re.match(r"^!\[(.*)\]\(([^)]*)\)\s*(?:\{amplada=([\d.]+)\})?\s*$", l)
        if m:
            buidar(); imatge(doc, m.group(1), m.group(2), float(m.group(3) or 15)); i += 1; continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", l)
        if m:
            buidar()
            nivell = 2 if len(m.group(1)) >= 2 else 1
            numerat = m.group(2)[0].isdigit()
            text = m.group(3); i += 1
            while i < len(linies) and linies[i].startswith("   ") and not re.match(r"^\s*([-*]|\d+\.)\s", linies[i]):
                text += " " + linies[i].strip(); i += 1
            if numerat:
                # numeració escrita a mà: els estils de llista numerada de Word continuen el comptatge
                # d'una llista a la següent, i així cada llista comença pel número que diu el Markdown
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.63 * nivell)
                p.paragraph_format.first_line_indent = Cm(-0.63)
                p.add_run(m.group(2) + "\t")
            else:
                p = doc.add_paragraph(style="List Bullet" if nivell == 1 else "List Bullet 2")
            p.paragraph_format.space_after = Pt(2)
            afegir_text(p, text); continue
        paragraf.append(l.strip()); i += 1
    buidar()

    sortida = Path(sortida)
    sortida.parent.mkdir(parents=True, exist_ok=True)
    doc.save(sortida)
    return sortida


def exportar_pdf(docx, pdf=None) -> Path:
    """Converteix el .docx a PDF. Fa servir Microsoft Word (Windows) si hi és, i si no, LibreOffice (soffice)."""
    import shutil
    import subprocess
    docx = Path(docx).resolve()
    pdf = Path(pdf).resolve() if pdf else docx.with_suffix(".pdf")
    if sys.platform == "win32" and shutil.which("powershell"):
        script = (
            "$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
            f"$d = $w.Documents.Open('{docx}', $false, $true); "
            "$d.Fields.Update() | Out-Null; if ($d.TablesOfContents.Count -gt 0) { $d.TablesOfContents(1).Update() }; "
            f"$d.ExportAsFixedFormat('{pdf}', 17); $d.Close($false); $w.Quit()")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True)
        if r.returncode == 0 and pdf.exists():
            return pdf
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        raise RuntimeError("Per exportar a PDF cal Microsoft Word (Windows) o LibreOffice (soffice)")
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pdf.parent), str(docx)], check=True)
    sortida_lo = pdf.parent / (docx.stem + ".pdf")
    if sortida_lo != pdf:
        sortida_lo.replace(pdf)
    return pdf


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--pdf"]
    font = Path(arguments[0]) if arguments else FONT_MD
    sortida = Path(arguments[1]) if len(arguments) > 1 else (font.with_suffix(".docx") if arguments else SORTIDA)
    print("Document generat a", generar(font, sortida))
    if "--pdf" in sys.argv[1:]:
        print("PDF generat a", exportar_pdf(sortida))
