"""Helpers that build slides on the KADA template with python-pptx.

Every slide uses the template's "Title Only" layout, so it carries the template background
(top and bottom blue strips, logo, olive rule). Content is placed on a fixed grid below the rule.
Text boxes are checked against Arial metrics at build time; overflows are printed as warnings.
"""
from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lxml import etree  # noqa: E402
from PIL import Image, ImageFont  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import XyChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

# ---------------------------------------------------------------- palette (template colours)
GREEN = "539E39"        # template's green text
DARK_GREEN = "3F7A2B"   # table headers
LIGHT_GREEN = "EEF5EA"  # table banding, callouts
NAVY = "0B3068"         # template strip
BLUE = "1F6BB0"         # template strip
TEXT = "1A1A1A"
GREY = "666666"
LIGHT_GREY = "F3F4F6"
LINE_GREY = "BFC5CC"
S_BLUE, S_ORANGE, S_TEAL, S_RED = "257DE0", "F47230", "00B894", "D64545"   # series colours of the figures
WHITE = "FFFFFF"

# ---------------------------------------------------------------- slide grid (inches)
SLIDE_W, SLIDE_H = 13.333, 7.5
LEFT, RIGHT = 0.5, 12.85
TOP, BOTTOM = 1.0, 6.92
CONTENT_W = RIGHT - LEFT

FONT_DIR = Path("C:/Windows/Fonts")
_FONTS: dict = {}
WARNINGS: list[str] = []


def rgb(hex_colour: str) -> RGBColor:
    return RGBColor.from_string(hex_colour)


def _font(bold: bool, italic: bool = False) -> ImageFont.FreeTypeFont:
    name = {(False, False): "arial.ttf", (True, False): "arialbd.ttf",
            (False, True): "ariali.ttf", (True, True): "arialbi.ttf"}[(bold, italic)]
    if name not in _FONTS:
        _FONTS[name] = ImageFont.truetype(str(FONT_DIR / name), 1000)
    return _FONTS[name]


def text_width_pt(text: str, size_pt: float, bold=False, italic=False) -> float:
    return _font(bold, italic).getlength(text) * size_pt / 1000.0


# ---------------------------------------------------------------- markup
_MARK = re.compile(r"(\*\*.+?\*\*|!!.+?!!|__.+?__)")


def parse_runs(text: str):
    """'**x**' = green bold emphasis, '!!x!!' = black bold, '__x__' = italic. Returns [(text, style)]."""
    runs = []
    for part in _MARK.split(text):
        if not part:
            continue
        if part.startswith("**"):
            runs.append((part[2:-2], "green"))
        elif part.startswith("!!"):
            runs.append((part[2:-2], "bold"))
        elif part.startswith("__"):
            runs.append((part[2:-2], "italic"))
        else:
            runs.append((part, "plain"))
    return runs


def _lines_needed(runs, size, width_pt) -> int:
    """Greedy word wrap of a paragraph made of styled runs."""
    words = []
    for text, style in runs:
        bold = style in ("green", "bold")
        italic = style == "italic"
        for i, w in enumerate(re.split(r"(\s+)", text)):
            if w:
                words.append((w, bold, italic))
    lines, current = 1, 0.0
    for w, bold, italic in words:
        wl = text_width_pt(w, size, bold, italic)
        if w.isspace():
            current += wl
            continue
        if current + wl > width_pt and current > 0:
            lines += 1
            current = wl
        else:
            current += wl
    return lines


def _split_lines(items):
    """A newline inside a paragraph becomes separate paragraphs with the same formatting."""
    out = []
    for item in items:
        if isinstance(item, str):
            item = {"text": item}
        parts = item["text"].split("\n")
        for k, part in enumerate(parts):
            d = dict(item, text=part)
            if k < len(parts) - 1:
                d["space_after"] = 0
            out.append(d)
    return out


class Deck:
    def __init__(self, template: Path, eq_dir: Path):
        self.prs = Presentation(str(template))
        self.eq_dir = eq_dir
        self.eq_dir.mkdir(parents=True, exist_ok=True)
        self._clean_template()
        self.layout = next(l for l in self.prs.slide_layouts if l.name == "Title Only")
        self.count = 0
        self.current_title = ""

    # ------------------------------------------------------------ template
    def _clean_template(self):
        prs = self.prs
        # Delete the template's sample slide(s).
        sld_ids = prs.slides._sldIdLst
        for sld_id in list(sld_ids):
            prs.part.drop_rel(sld_id.rId)
            sld_ids.remove(sld_id)
        master = prs.slide_master
        # Remove the ghost word left from the PDF conversion ("bg object 20", a grey image on the master).
        for shape in list(master.shapes):
            if shape.name == "bg object 20":
                rid = shape._element.blipFill.blip.rEmbed
                shape._element.getparent().remove(shape._element)
                master.part.drop_rel(rid)
        # Widen the master title so titles stay on one line above the rule (stops short of the logo).
        for shape in master.placeholders:
            if shape.placeholder_format.type is not None and "TITLE" in str(shape.placeholder_format.type):
                shape.left, shape.top, shape.width, shape.height = Emu(450291), Emu(149174), Emu(10500000), Emu(452120)

    # ------------------------------------------------------------ slides
    def slide(self, title: str, notes: str, title_size: float = 28):
        s = self.prs.slides.add_slide(self.layout)
        self.count += 1
        self.current_title = title
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Emu(450291), Emu(149174), Emu(10500000), Emu(452120)
        tf = t.text_frame
        tf.word_wrap = True
        size = title_size
        while text_width_pt(title, size, bold=True) > 10500000 / 12700 - 4 and size > 22:
            size -= 1
        if size != title_size:
            WARNINGS.append(f"slide {self.count}: title shrunk to {size} pt")
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.name = "Arial"
        r.font.color.rgb = rgb("000000")
        # Remove footer/date/slide-number placeholders python-pptx may not create; add our own slide number.
        self._slide_number(s)
        s.notes_slide.notes_text_frame.text = notes.strip()
        return s

    def _slide_number(self, s):
        box = s.shapes.add_textbox(Inches(12.2), Inches(7.03), Inches(0.9), Inches(0.3))
        box.name = "Slide number"
        tf = box.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        fld = etree.SubElement(p._p, qn("a:fld"))
        fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
        fld.set("type", "slidenum")
        rpr = etree.SubElement(fld, qn("a:rPr"))
        rpr.set("lang", "en-US")
        rpr.set("sz", "1200")
        fill = etree.SubElement(rpr, qn("a:solidFill"))
        etree.SubElement(fill, qn("a:srgbClr")).set("val", "888888")
        etree.SubElement(rpr, qn("a:latin")).set("typeface", "Arial")
        etree.SubElement(fld, qn("a:t")).text = str(self.count)

    # ------------------------------------------------------------ text
    def text(self, s, x, y, w, h, items, size=15, color=TEXT, align="l", anchor="t", space_after=5,
             line_spacing=1.0, name=None, bullets=False, fill=None, line=None, inset=0.06, shape=None, check=True):
        """Text box. items: list of str or dict(text, bullet, level, size, color, align, bold, space_before)."""
        if shape is None:
            box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        else:
            box = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
            box.shadow.inherit = False
        if name:
            box.name = name
        if fill:
            box.fill.solid()
            box.fill.fore_color.rgb = rgb(fill)
        elif shape is not None:
            box.fill.background()
        if line:
            box.line.color.rgb = rgb(line)
            box.line.width = Pt(1)
        elif shape is not None:
            box.line.fill.background()
        tf = box.text_frame
        tf.word_wrap = True
        tf.auto_size = None
        tf.margin_left = tf.margin_right = Inches(inset)
        tf.margin_top = tf.margin_bottom = Inches(0.03)
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        if isinstance(items, str):
            items = [items]
        items = _split_lines(items)
        used = 0.0
        for i, item in enumerate(items):
            if isinstance(item, str):
                item = {"text": item}
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            psize = item.get("size", size)
            pcolor = item.get("color", color)
            palign = item.get("align", align)
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[palign]
            bullet = item.get("bullet", bullets)
            level = item.get("level", 0)
            sa = item.get("space_after", space_after)
            p.space_after = Pt(sa)
            if item.get("space_before"):
                p.space_before = Pt(item["space_before"])
            if line_spacing != 1.0:
                p.line_spacing = line_spacing
            indent_pt = 0.0
            if bullet:
                indent_pt = self._bullet(p, level, psize)
            for text, style in parse_runs(item["text"]):
                r = p.add_run()
                r.text = text
                r.font.size = Pt(psize)
                r.font.name = "Arial"
                r.font.bold = item.get("bold", False) or style in ("green", "bold")
                r.font.italic = item.get("italic", False) or style == "italic"
                r.font.color.rgb = rgb(GREEN if style == "green" else pcolor)
            width_pt = (w - 2 * inset) * 72 - indent_pt
            runs = parse_runs(item["text"])
            if item.get("bold"):
                runs = [(t, "bold") for t, _ in runs]
            n = _lines_needed(runs, psize, width_pt)
            used += n * psize * 1.17 * line_spacing + sa + item.get("space_before", 0)
        if check and used > (h - 0.06) * 72 + 1:
            WARNINGS.append(f"slide {self.count} '{self.current_title}': text box '{(items[0] if isinstance(items[0], str) else items[0]['text'])[:40]}' "
                            f"needs {used / 72:.2f} in, has {h:.2f} in")
        return box

    @staticmethod
    def _bullet(p, level, size):
        ppr = p._p.get_or_add_pPr()
        mar = int((0.22 + 0.25 * level) * 914400)
        ppr.set("marL", str(mar))
        ppr.set("indent", str(-int(0.2 * 914400)))
        clr = etree.SubElement(ppr, qn("a:buClr"))
        etree.SubElement(clr, qn("a:srgbClr")).set("val", GREEN if level == 0 else GREY)
        etree.SubElement(ppr, qn("a:buSzPct")).set("val", "100000")
        etree.SubElement(ppr, qn("a:buFont")).set("typeface", "Wingdings")
        etree.SubElement(ppr, qn("a:buChar")).set("char", "\uf0a7" if level == 0 else "\uf09f")
        return mar / 12700

    def caption(self, s, x, y, w, text, h=0.3, align="l"):
        return self.text(s, x, y, w, h, [{"text": text, "italic": True}], size=11, color=GREY, align=align, space_after=0)

    def callout(self, s, x, y, w, h, text, size=14, label="Key point: "):
        return self.text(s, x, y, w, h, [f"**{label}**{text}" if label else text], size=size, fill=LIGHT_GREEN,
                         shape=MSO_SHAPE.RECTANGLE, anchor="m", inset=0.14, space_after=0)

    def stat(self, s, x, y, w, value, label, value_size=34, color=GREEN, label_size=12, h=1.15):
        self.text(s, x, y, w, 0.62, [{"text": value, "bold": True, "color": color, "size": value_size, "align": "c"}],
                  space_after=0, check=False)
        self.text(s, x, y + 0.62, w, h - 0.62, [{"text": label, "align": "c"}], size=label_size, color=GREY, space_after=0)

    # ------------------------------------------------------------ pictures
    def image(self, s, path, x, y, w, h, align="c", valign="t", alt=""):
        """Fit an image inside the box (keeps aspect ratio)."""
        with Image.open(path) as im:
            iw, ih = im.size
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        px = x + {"l": 0, "c": (w - pw) / 2, "r": w - pw}[align]
        py = y + {"t": 0, "m": (h - ph) / 2, "b": h - ph}[valign]
        pic = s.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
        pic._element.nvPicPr.cNvPr.set("descr", alt or Path(path).stem.replace("_", " "))
        return pic, (px, py, pw, ph)

    EQ_LINE_GAP = 0.09   # inches between stacked equation lines

    def render_line(self, line, size=16, color="#1A1A1A"):
        """One equation line in Computer Modern, cropped to its ink (no clipping of tall fractions)."""
        # Display-style fractions (\frac renders text-style in mathtext); \sfrac keeps a small one.
        line = line.replace(r"\frac", r"\dfrac").replace(r"\sdfrac", r"\frac")
        line = line.replace(r"^\circ", r"\degree").replace(r"^{\circ}", r"\degree")
        line = line.replace(r"\genfrac{}{}{0}{}", r"\genfrac{}{}{0}{0}")
        key = hashlib.md5(f"{line}|{size}|{color}".encode()).hexdigest()[:12]
        out = self.eq_dir / f"eq_{key}.png"
        if not out.exists():
            plt.rcParams["mathtext.fontset"] = "cm"
            fig = plt.figure(figsize=(16, 3.2))
            fig.text(0.02, 0.5, f"${line}$", fontsize=size, ha="left", va="center", color=color)
            fig.savefig(out, dpi=300, transparent=True)
            plt.close(fig)
            with Image.open(out) as im:
                im.load()
                box = im.getchannel("A").getbbox()
                pad = 10
                box = (max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height))
                if box[0] == 0 or box[1] == 0 or box[2] == im.width or box[3] == im.height:
                    WARNINGS.append(f"equation touches the render frame: {line[:50]}")
                cropped = im.crop(box)
            cropped.save(out)
        return out

    def _eq_parts(self, lines, size, max_w):
        if isinstance(lines, str):
            lines = [lines]
        sizes = []
        for line in lines:
            with Image.open(self.render_line(line, size)) as im:
                sizes.append((im.size[0] / 300, im.size[1] / 300))
        widest = max(w for w, _ in sizes)
        scale = min(1.0, max_w / widest) if max_w else 1.0
        return lines, sizes, scale

    def eq_extent(self, lines, size, max_w=None):
        lines, sizes, scale = self._eq_parts(lines, size, max_w)
        return scale * (sum(h for _, h in sizes) + self.EQ_LINE_GAP * (len(sizes) - 1))

    def eq(self, s, lines, x, y, size=16, max_w=None, align="l", alt=None):
        """Equation lines at their natural size (size pt), stacked left-aligned; shrunk only to fit max_w."""
        lines, sizes, scale = self._eq_parts(lines, size, max_w)
        if scale < 0.8:
            WARNINGS.append(f"slide {self.count} '{self.current_title}': equation shrunk to {scale:.2f}")
        cy = y
        for line, (w, h) in zip(lines, sizes):
            w, h = w * scale, h * scale
            px = x if align == "l" else x - w / 2 if align == "c" else x - w
            pic = s.shapes.add_picture(str(self.render_line(line, size)), Inches(px), Inches(cy), Inches(w), Inches(h))
            pic.name = "Equation"
            pic._element.nvPicPr.cNvPr.set("descr", alt or line)
            cy += h + self.EQ_LINE_GAP * scale
        return cy - y - self.EQ_LINE_GAP * scale

    # ------------------------------------------------------------ tables
    def table(self, s, x, y, w, rows, col_w=None, size=12, header=True, row_h=0.3, align=None, bold_first_col=False,
              highlight_rows=(), header_fill=DARK_GREEN):
        nr, nc = len(rows), len(rows[0])
        gf = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
        tbl = gf.table
        tblpr = tbl._tbl.tblPr
        for attr in ("bandRow", "firstRow"):
            tblpr.set(attr, "0")
        # Plain table (no theme style) so our fills are the only fills.
        style = tblpr.find(qn("a:tableStyleId"))
        if style is not None:
            style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # "No Style, Table Grid"
        col_w = col_w or [w / nc] * nc
        total = sum(col_w)
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Inches(w * cw / total)
        for i, row in enumerate(rows):
            tbl.rows[i].height = Inches(row_h)
            for j, value in enumerate(row):
                cell = tbl.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.025)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                is_head = header and i == 0
                cell.fill.solid()
                if is_head:
                    cell.fill.fore_color.rgb = rgb(header_fill)
                elif i in highlight_rows:
                    cell.fill.fore_color.rgb = rgb("DCEBD5")
                else:
                    cell.fill.fore_color.rgb = rgb(LIGHT_GREEN if (i % 2 == 0) else WHITE)
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                a = (align[j] if align else ("l" if j == 0 else "c"))
                p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[a]
                for text, st in parse_runs(str(value)):
                    r = p.add_run()
                    r.text = text
                    r.font.size = Pt(size)
                    r.font.name = "Arial"
                    r.font.bold = is_head or st in ("green", "bold") or (bold_first_col and j == 0)
                    r.font.italic = st == "italic"
                    r.font.color.rgb = rgb(WHITE if is_head else (GREEN if st == "green" else TEXT))
                # Fit check: a cell must fit on the row height or the row grows (pushes the table down).
                cw_pt = w * col_w[j] / total * 72 - 9
                n = _lines_needed(parse_runs(str(value)), size, cw_pt)
                if n * size * 1.2 + 4 > row_h * 72 + 1:
                    WARNINGS.append(f"slide {self.count} '{self.current_title}': table cell '{str(value)[:30]}' wraps to {n} lines")
            # thin borders
        self._table_borders(tbl)
        return gf

    @staticmethod
    def _table_borders(tbl):
        for row in tbl.rows:
            for cell in row.cells:
                tcPr = cell._tc.get_or_add_tcPr()
                for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                    ln = tcPr.find(qn(tag))
                    if ln is None:
                        ln = etree.SubElement(tcPr, qn(tag))
                    ln.set("w", "6350")
                    for child in list(ln):
                        ln.remove(child)
                    fill = etree.SubElement(ln, qn("a:solidFill"))
                    etree.SubElement(fill, qn("a:srgbClr")).set("val", "C9D6C3")
                # schema order: borders must come before the fill in tcPr
                fills = [c for c in tcPr if c.tag in (qn("a:solidFill"), qn("a:noFill"))]
                for f in fills:
                    tcPr.remove(f)
                    tcPr.append(f)

    # ------------------------------------------------------------ diagrams
    def box(self, s, x, y, w, h, text, fill=WHITE, line=GREEN, size=13, color=TEXT, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            bold=False, align="c", line_w=1.25, inset=0.06):
        items = text if isinstance(text, list) else [{"text": t} for t in text.split("\n")]
        items = [dict(i, align=i.get("align", align), bold=i.get("bold", bold)) if isinstance(i, dict) else
                 {"text": i, "align": align, "bold": bold} for i in items]
        b = self.text(s, x, y, w, h, items, size=size, color=color, anchor="m", fill=fill, shape=shape,
                      space_after=1, inset=inset)
        b.line.color.rgb = rgb(line)
        b.line.width = Pt(line_w)
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            b.adjustments[0] = 0.12
        return b

    def arrow(self, s, x1, y1, x2, y2, color=GREY, width=1.5, head=True, dash=False):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = rgb(color)
        c.line.width = Pt(width)
        ln = c.line._get_or_add_ln()
        if dash:
            etree.SubElement(ln, qn("a:prstDash")).set("val", "dash")
        if head:
            t = etree.SubElement(ln, qn("a:tailEnd"))
            t.set("type", "triangle")
            t.set("w", "med")
            t.set("len", "med")
        return c

    def polyline_arrow(self, s, points, **kw):
        for (x1, y1), (x2, y2) in zip(points[:-2], points[1:-1]):
            self.arrow(s, x1, y1, x2, y2, head=False, **kw)
        (x1, y1), (x2, y2) = points[-2], points[-1]
        self.arrow(s, x1, y1, x2, y2, head=True, **kw)

    def rect(self, s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
        r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        r.shadow.inherit = False
        r.fill.solid()
        r.fill.fore_color.rgb = rgb(fill)
        if line:
            r.line.color.rgb = rgb(line)
        else:
            r.line.fill.background()
        return r

    # ------------------------------------------------------------ native charts
    def xy_chart(self, s, x, y, w, h, series, title=None, x_title=None, y_title=None, x_range=None, y_range=None,
                 x_major=None, y_major=None, legend=True, size=11, x_reverse=False):
        """series: list of dict(name, x, y, color, width=2.25, dash=False, markers=False)."""
        cd = XyChartData()
        for ser in series:
            sd = cd.add_series(ser["name"])
            for a, b in zip(ser["x"], ser["y"]):
                if b is not None:
                    sd.add_data_point(a, b)
        gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(x), Inches(y), Inches(w), Inches(h), cd)
        ch = gf.chart
        ch.font.size = Pt(size)
        ch.font.name = "Arial"
        ch.font.color.rgb = rgb("404040")
        if title:
            ch.has_title = True
            ch.chart_title.text_frame.text = title
            for p in ch.chart_title.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size + 1)
                    r.font.bold = True
                    r.font.color.rgb = rgb(TEXT)
        else:
            ch.has_title = False
        ch.has_legend = legend
        if legend:
            ch.legend.position = XL_LEGEND_POSITION.BOTTOM
            ch.legend.include_in_layout = False
            ch.legend.font.size = Pt(size)
        for plot in ch.plots:
            for ser, spec in zip(plot.series, series):
                ser.smooth = False
                ln = ser.format.line
                if spec.get("markers_only"):
                    ln.fill.background()
                else:
                    ln.color.rgb = rgb(spec["color"])
                    ln.width = Pt(spec.get("width", 2.25))
                    if spec.get("dash"):
                        ln.dash_style = 4  # MSO_LINE.DASH
                if spec.get("markers") or spec.get("markers_only"):
                    ser.marker.style = XL_MARKER_STYLE.CIRCLE
                    ser.marker.size = 8
                    ser.marker.format.fill.solid()
                    ser.marker.format.fill.fore_color.rgb = rgb(WHITE)
                    ser.marker.format.line.color.rgb = rgb(spec["color"])
                    ser.marker.format.line.width = Pt(1.75)
                else:
                    ser.marker.style = XL_MARKER_STYLE.NONE
        for axis, ttl, rng, major in ((ch.category_axis, x_title, x_range, x_major), (ch.value_axis, y_title, y_range, y_major)):
            axis.has_major_gridlines = axis is ch.value_axis or axis is ch.category_axis
            axis.major_gridlines.format.line.color.rgb = rgb("E3E6EA")
            axis.major_gridlines.format.line.width = Pt(0.75)
            axis.format.line.color.rgb = rgb("9AA3AD")
            axis.tick_labels.font.size = Pt(size)
            if rng:
                axis.minimum_scale, axis.maximum_scale = rng
            if major:
                axis.major_unit = major
            if ttl:
                axis.has_title = True
                axis.axis_title.text_frame.text = ttl
                for p in axis.axis_title.text_frame.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(size)
                        r.font.bold = False
                        r.font.color.rgb = rgb("404040")
        # Axis labels at the low end, so negative values do not drag the labels into the plot.
        for ax in (ch.category_axis, ch.value_axis):
            el = ax._element
            pos = el.find(qn("c:tickLblPos"))
            if pos is None:
                pos = etree.SubElement(el, qn("c:tickLblPos"))
            pos.set("val", "low")
        if x_reverse:
            orient = ch.category_axis._element.find(qn("c:scaling")).find(qn("c:orientation"))
            orient.set("val", "maxMin")
        gf.name = title or "Chart"
        return ch

    # ------------------------------------------------------------ vertical flow of headings, equations, bullets
    def measure(self, items, w, size=15, space_after=5, inset=0.06):
        if isinstance(items, str):
            items = [items]
        items = _split_lines(items)
        used = 0.0
        for item in items:
            if isinstance(item, str):
                item = {"text": item}
            psize = item.get("size", size)
            indent = (0.22 + 0.25 * item.get("level", 0)) * 72 if item.get("bullet") else 0
            runs = parse_runs(item["text"])
            if item.get("bold"):
                runs = [(t, "bold") for t, _ in runs]
            n = _lines_needed(runs, psize, (w - 2 * inset) * 72 - indent)
            used += n * psize * 1.17 + item.get("space_after", space_after) + item.get("space_before", 0)
        return used / 72 + 0.08

    def flow(self, s, x, y, w, h, blocks, max_gap=0.32, min_gap=0.06):
        """Stack blocks top to bottom and spread the spare height evenly between them.
        blocks: ("h", text) heading · ("eq", lines[, size]) equation · ("b", items[, size]) bullets/text."""
        heights = []
        for b in blocks:
            kind = b[0]
            if kind == "h":
                heights.append(0.36)
            elif kind == "eq":
                heights.append(self.eq_extent(b[1], b[2] if len(b) > 2 else 16, max_w=w - 0.1))
            else:
                heights.append(self.measure(b[1], w, size=b[2] if len(b) > 2 else 13.5))
        # Gaps: none inside a heading→content pair; even spacing between groups.
        groups = sum(1 for i in range(1, len(blocks)) if blocks[i - 1][0] != "h")
        spare = h - sum(heights)
        gap = max(min_gap, min(max_gap, spare / max(groups, 1)))
        if spare < 0:
            WARNINGS.append(f"slide {self.count} '{self.current_title}': flow column overflows by {-spare:.2f} in")
        cy = y
        for i, (b, bh) in enumerate(zip(blocks, heights)):
            if i > 0:
                cy += 0.04 if blocks[i - 1][0] == "h" else gap
            kind = b[0]
            if kind == "h":
                self.text(s, x, cy, w, 0.36, f"!!{b[1]}!!", size=14)
            elif kind == "eq":
                self.eq(s, b[1], x + 0.1, cy, size=b[2] if len(b) > 2 else 16, max_w=w - 0.1)
            else:
                self.text(s, x, cy, w, bh, b[1], size=b[2] if len(b) > 2 else 13.5)
            cy += bh
        return cy

    def save(self, path: Path):
        self.prs.save(str(path))
