"""
FISPresentation - Generátor prezentací dle fakultní šablony VŠE FIS.

Podporuje:
- Vkládání textu s odrážkami (včetně více úrovní a formátování **bold**, *italic*)
- Vkládání obrázků a grafů (soubory, PIL Image, matplotlib Figure) s automatickým škálováním a centrováním
- Dvousloupcové rozvržení (text + text, text + obrázek, obrázek + obrázek)
- Srovnávací snímky a tabulky
- Úvodní, sekční (předělové) a závěrečné snímky
"""

import io
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_AUTO_SIZE
from PIL import Image

try:
    import matplotlib.figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent / "FIS_CZ_16_9.pptx"

# Výchozí fakultní barvy (FIS VŠE)
FIS_BLUE = RGBColor(0, 47, 108)      # Tmavě modrá FIS
FIS_LIGHT_BLUE = RGBColor(0, 169, 224) # Světle modrá akcent
TEXT_DARK = RGBColor(30, 41, 59)     # Tmavý text


def _parse_markdown_runs(paragraph, text: str, font_size_pt: Optional[float] = None):
    """
    Rozparsuje jednoduchý Markdown (**bold**, *italic*, `code`)
    a vloží formátované runy do zadaného odstavce.
    """
    token_pattern = re.compile(r'(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)')
    tokens = token_pattern.split(text)

    for token in tokens:
        if not token:
            continue
        run = paragraph.add_run()
        if font_size_pt:
            run.font.size = Pt(font_size_pt)
        if token.startswith('**') and token.endswith('**') and len(token) >= 4:
            run.text = token[2:-2]
            run.font.bold = True
        elif token.startswith('*') and token.endswith('*') and len(token) >= 2:
            run.text = token[1:-1]
            run.font.italic = True
        elif token.startswith('`') and token.endswith('`') and len(token) >= 2:
            run.text = token[1:-1]
            run.font.name = "Consolas"
        else:
            run.text = token



def _prepare_image_source(image_input: Any) -> Tuple[Union[str, io.BytesIO], Tuple[int, int]]:
    """
    Převede vstup obrázku (soubor, Path, PIL Image, Matplotlib Figure, BytesIO)
    na formát vhodný pro python-pptx a vrátí (image_stream_or_path, (width_px, height_px)).
    """
    if HAS_MATPLOTLIB and isinstance(image_input, matplotlib.figure.Figure):
        buf = io.BytesIO()
        image_input.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        buf.seek(0)
        im = Image.open(buf)
        size = im.size
        buf.seek(0)
        return buf, size

    if isinstance(image_input, Image.Image):
        buf = io.BytesIO()
        image_input.save(buf, format="PNG")
        buf.seek(0)
        return buf, image_input.size

    if isinstance(image_input, io.BytesIO):
        image_input.seek(0)
        im = Image.open(image_input)
        size = im.size
        image_input.seek(0)
        return image_input, size

    path = str(image_input)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Obrázek nebyl nalezen: {path}")

    with Image.open(path) as im:
        size = im.size
    return path, size


class FISPresentation:
    """
    Třída pro snadné vytváření prezentací ve fakultní šabloně FIS VŠE 16:9.
    """

    def __init__(
        self,
        template_path: Optional[Union[str, Path]] = None,
        author: str = "",
        department: str = "Katedra statistiky a pravděpodobnosti",
        email: str = "",
    ):
        path = Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
        if not path.exists():
            raise FileNotFoundError(f"Šablona nebyla nalezena na cestě: {path}")

        self.prs = pptx.Presentation(str(path))
        self.default_author = author
        self.default_department = department
        self.default_email = email

        # Zmapujeme layouty
        # Master 0: Úvodní snímek
        self.master_title = self.prs.slide_masters[0].slide_layouts[0]
        # Master 1: Předěl / Závěr (tmavší modré pozadí)
        self.master_section = self.prs.slide_masters[1].slide_layouts[0]
        # Master 2: Standardní obsahové layouty
        m2_layouts = self.prs.slide_masters[2].slide_layouts
        self.layout_title_and_content = m2_layouts[0]   # Nadpis a obsah
        self.layout_two_content = m2_layouts[3]         # Dva obsahy
        self.layout_comparison = m2_layouts[4]          # Porovnání
        self.layout_title_only = m2_layouts[5]          # Jenom nadpis
        self.layout_blank = m2_layouts[6]               # Prázdný
        self.layout_picture_caption = m2_layouts[8]     # Obrázek s titulkem

    def _set_notes(self, slide, notes: Optional[str]):
        """Pomocná metoda pro nastavení poznámek řečníka (speaker notes)."""
        if notes:
            slide.notes_slide.notes_text_frame.text = notes.strip()

    @staticmethod
    def _estimate_title_lines(title: str, max_chars_per_line: int = 38) -> int:
        """Odhadne počet řádků nadpisu při výchozím 40pt písmu šablony."""
        lines = 1
        current_len = 0
        for word in title.split():
            w_len = len(word)
            if current_len == 0:
                current_len = w_len
            elif current_len + 1 + w_len <= max_chars_per_line:
                current_len += 1 + w_len
            else:
                lines += 1
                current_len = w_len
        return lines

    def _set_slide_title(self, slide, title: str) -> float:
        """
        Nastaví nadpis snímku se zachováním původní velikosti písma (40 pt)
        a v případě víceřádkového nadpisu posune začátek obsahu pod ním níže.
        Vrací doporučenou Y pozici (v palcích) pro začátek obsahu pod nadpisem.
        """
        title_ph = None
        for ph in slide.placeholders:
            if ph.placeholder_format.idx == 0:
                title_ph = ph
                break

        num_lines = self._estimate_title_lines(title)
        extra_in = max(0, num_lines - 1) * 0.55
        content_top_in = 2.10 + extra_in

        if title_ph is None:
            return content_top_in

        title_ph.text = title

        if num_lines > 1:
            try:
                t_left, t_top, t_w, t_h = title_ph.left, title_ph.top, title_ph.width, title_ph.height
                title_ph.left = t_left
                title_ph.top = t_top
                title_ph.width = t_w
                title_ph.height = Inches(0.75 + extra_in)

                # Posuneme obsahové placeholdery pod víceřádkový nadpis
                for ph in slide.placeholders:
                    if ph.placeholder_format.idx in (1, 2, 3, 4) and ph.top < Inches(content_top_in):
                        p_left, p_top, p_w, p_h = ph.left, ph.top, ph.width, ph.height
                        new_top = Inches(content_top_in)
                        delta = new_top - p_top
                        ph.left = p_left
                        ph.top = new_top
                        ph.width = p_w
                        if p_h > delta:
                            ph.height = p_h - delta
            except Exception:
                pass

        return content_top_in

    def add_title_slide(
        self,
        title: str,
        subtitle: Optional[str] = None,
        author: Optional[str] = None,
        department: Optional[str] = None,
        notes: Optional[str] = None,
    ):
        """Vytvoří úvodní titulní snímek prezentace."""
        slide = self.prs.slides.add_slide(self.master_title)

        for ph in slide.placeholders:
            idx = ph.placeholder_format.idx
            if idx == 0:  # Nadpis
                ph.text = title
            elif idx == 1 and subtitle:  # Podnadpis
                ph.text = subtitle
            elif idx == 13:  # Autor
                ph.text = author if author is not None else self.default_author
            elif idx == 14:  # Katedra / oddělení
                ph.text = department if department is not None else self.default_department

        self._set_notes(slide, notes)
        return slide

    def add_section_slide(
        self,
        title: str,
        subtitle: Optional[str] = None,
        notes: Optional[str] = None,
    ):
        """Vytvoří předělový snímek oddílu (mezititulek na modrém pozadí)."""
        slide = self.prs.slides.add_slide(self.master_section)

        for ph in slide.placeholders:
            idx = ph.placeholder_format.idx
            if idx == 0:
                ph.text = title
            elif idx == 1 and subtitle:
                ph.text = subtitle
            elif idx in (15, 16):
                # Vyprázdnit nepotřebné zástupné texty z masteru
                ph.text = ""

        self._set_notes(slide, notes)
        return slide

    def add_closing_slide(
        self,
        title: str = "Děkuji za pozornost",
        author: Optional[str] = None,
        email: Optional[str] = None,
        notes: Optional[str] = None,
    ):
        """Vytvoří závěrečný snímek s poděkováním a kontaktem."""
        slide = self.prs.slides.add_slide(self.master_section)

        auth = author if author is not None else self.default_author
        mail = email if email is not None else self.default_email

        for ph in slide.placeholders:
            idx = ph.placeholder_format.idx
            if idx == 0:
                ph.text = title
            elif idx == 1:
                ph.text = ""
            elif idx == 15:
                ph.text = auth
            elif idx == 16:
                ph.text = mail

        self._set_notes(slide, notes)
        return slide


    @staticmethod
    def _calculate_optimal_font_size(
        flattened_items: Sequence[Tuple[str, int]],
        box_width_in: float = 11.34,
        box_height_in: float = 4.8,
        max_font_size: int = 20,
        min_font_size: int = 11,
    ) -> int:
        """
        Vypočítá optimální velikost písma (v Pt) tak, aby se odrážky vešly
        do vymezené výšky a šířky snímku bez přetečení přes okraj.
        """
        box_w_pt = box_width_in * 72
        box_h_pt = box_height_in * 72

        for fs in range(max_font_size, min_font_size - 1, -1):
            total_h = 0
            for text, level in flattened_items:
                avail_w = max(box_w_pt - (level * 28) - 24, 72)
                char_w = 0.50 * (fs if level == 0 else max(fs - 2, 9))
                chars_per_line = max(15, int(avail_w / max(char_w, 1)))
                num_lines = math.ceil(len(text) / chars_per_line)
                line_h = (fs if level == 0 else max(fs - 2, 9)) * 1.25
                space_after = fs * 0.35
                total_h += (num_lines * line_h) + space_after

            if total_h <= box_h_pt:
                return fs

        return min_font_size

    def _fill_text_frame(
        self,
        tf,
        items: Union[str, Sequence[Any]],
        box_width_in: float = 11.34,
        box_height_in: float = 4.8,
        auto_fit: bool = True,
    ):
        """Pomocná funkce pro naplnění textového rámce odrážkami s dynamickým škálováním a Markdownem."""
        tf.text = ""  # Vyčistit výchozí text
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE

        if isinstance(items, str):
            items = [line for line in items.split("\n") if line.strip()]

        def flatten_items(raw_items, current_level=0):
            flat = []
            for item in raw_items:
                if isinstance(item, str):
                    stripped = item.lstrip()
                    indent = len(item) - len(stripped)
                    lvl = current_level + min(indent // 2, 4)
                    # Odstranit případnou odrážku (- , • , * ), ale zachovat **bold** a *italic*
                    cleaned = re.sub(r"^(?:[-•]|\*(?!\*))\s+", "", stripped)
                    flat.append((cleaned, lvl))
                elif isinstance(item, tuple) and len(item) >= 2:
                    flat.append((str(item[0]), int(item[1])))
                elif isinstance(item, dict):
                    if "text" in item:
                        txt = str(item.get("text", ""))
                        lvl = int(item.get("level", current_level))
                        flat.append((txt, lvl))
                        subs = item.get("items") or item.get("subitems") or item.get("sub") or []
                        if subs:
                            flat.extend(flatten_items(subs, current_level=lvl + 1))
                    else:
                        # Mapování typu {"Hlavní bod": ["Podbod 1", "Podbod 2"]}
                        for k, v in item.items():
                            flat.append((str(k), current_level))
                            if isinstance(v, (list, tuple)):
                                flat.extend(flatten_items(v, current_level=current_level + 1))
                            elif isinstance(v, str):
                                flat.append((str(v), current_level + 1))
                else:
                    flat.append((str(item), current_level))
            return flat

        flattened = flatten_items(items)
        if not flattened:
            return

        opt_fs = None
        if auto_fit:
            opt_fs = self._calculate_optimal_font_size(flattened, box_width_in, box_height_in)

        first = True
        for text, level in flattened:
            if not text.strip():
                continue
            if first:
                p = tf.paragraphs[0]
                first = False
            else:
                p = tf.add_paragraph()

            p.level = min(max(level, 0), 4)
            if opt_fs:
                p.space_after = Pt(opt_fs * 0.35)
                level_fs = opt_fs if level == 0 else max(opt_fs - 2, 9)
                _parse_markdown_runs(p, text, font_size_pt=level_fs)
            else:
                _parse_markdown_runs(p, text)



    def _insert_fitted_image(
        self,
        slide,
        image_input: Any,
        left: Inches,
        top: Inches,
        max_width: Inches,
        max_height: Inches,
    ):
        """Vloží obrázek a proporčně ho vycentruje do zadaného obdélníku."""
        img_src, (img_w, img_h) = _prepare_image_source(image_input)
        aspect = img_w / img_h
        box_aspect = max_width / max_height

        if aspect > box_aspect:
            width = max_width
            height = max_width / aspect
        else:
            height = max_height
            width = max_height * aspect

        offset_x = left + (max_width - width) / 2
        offset_y = top + (max_height - height) / 2

        return slide.shapes.add_picture(img_src, offset_x, offset_y, width=width, height=height)

    def add_content_slide(
        self,
        title: str,
        items: Optional[Union[str, Sequence[Any]]] = None,
        image: Optional[Any] = None,
        image_side: str = "right",
        image_caption: Optional[str] = None,
        notes: Optional[str] = None,
    ):
        """
        Vytvoří standardní obsahový snímek.
        - Pokud je zadán pouze text/odrážky: celá šířka snímku.
        - Pokud je zadán i obrázek: rozdělí snímek na text a obrázek (vlevo/vpravo).
        - Pokud je zadán pouze obrázek: vycentruje velký obrázek přes obsahovou část.
        """
        # Případ 1: Pouze obrázek bez textu
        if image and not items:
            return self.add_image_slide(title=title, image=image, caption=image_caption, notes=notes)

        # Případ 2: Pouze text/odrážky
        if items and not image:
            slide = self.prs.slides.add_slide(self.layout_title_and_content)
            self._set_slide_title(slide, title)
            for ph in slide.placeholders:
                if ph.placeholder_format.idx == 1:
                    box_h = ph.height.inches if ph.height else 4.8
                    self._fill_text_frame(ph.text_frame, items, box_width_in=11.34, box_height_in=box_h)
            self._set_notes(slide, notes)
            return slide

        # Případ 3: Text i obrázek dohromady (dvousloupcový layout)
        slide = self.prs.slides.add_slide(self.layout_two_content)
        self._set_slide_title(slide, title)

        # Placeholder 1 (levý), Placeholder 2 (pravý)
        ph_left = slide.placeholders[1]
        ph_right = slide.placeholders[2]

        if image_side == "right":
            text_ph = ph_left
            img_box = (ph_right.left, ph_right.top, ph_right.width, ph_right.height)
            # Odebereme pravý placeholder, abychom do něj čistě vložili obrázek
            sp = ph_right._element
            sp.getparent().remove(sp)
        else:
            text_ph = ph_right
            img_box = (ph_left.left, ph_left.top, ph_left.width, ph_left.height)
            sp = ph_left._element
            sp.getparent().remove(sp)

        box_h = text_ph.height.inches if text_ph.height else 4.8
        self._fill_text_frame(text_ph.text_frame, items, box_width_in=5.67, box_height_in=box_h)
        self._insert_fitted_image(slide, image, *img_box)

        if image_caption:
            self._add_caption(slide, image_caption, img_box[0], img_box[1] + img_box[3], img_box[2])

        self._set_notes(slide, notes)
        return slide

    def add_two_column_slide(
        self,
        title: str,
        left_items: Optional[Union[str, Sequence[Any]]] = None,
        right_items: Optional[Union[str, Sequence[Any]]] = None,
        left_image: Optional[Any] = None,
        right_image: Optional[Any] = None,
        left_title: Optional[str] = None,
        right_title: Optional[str] = None,
        notes: Optional[str] = None,
    ):
        """Vytvoří dvousloupcový snímek s nezávislým obsahem (text, odrážky nebo obrázky)."""
        if left_title or right_title:
            slide = self.prs.slides.add_slide(self.layout_comparison)
            self._set_slide_title(slide, title)
            for ph in slide.placeholders:
                idx = ph.placeholder_format.idx
                if idx == 1 and left_title:
                    ph.text = left_title
                elif idx == 2 and left_items:
                    self._fill_text_frame(ph.text_frame, left_items, box_width_in=5.67, box_height_in=4.2)
                elif idx == 3 and right_title:
                    ph.text = right_title
                elif idx == 4 and right_items:
                    self._fill_text_frame(ph.text_frame, right_items, box_width_in=5.67, box_height_in=4.2)
            self._set_notes(slide, notes)
            return slide

        slide = self.prs.slides.add_slide(self.layout_two_content)
        self._set_slide_title(slide, title)

        ph_left = slide.placeholders[1]
        ph_right = slide.placeholders[2]

        if left_image:
            img_box = (ph_left.left, ph_left.top, ph_left.width, ph_left.height)
            sp = ph_left._element
            sp.getparent().remove(sp)
            self._insert_fitted_image(slide, left_image, *img_box)
        elif left_items:
            self._fill_text_frame(ph_left.text_frame, left_items, box_width_in=5.67, box_height_in=4.8)

        if right_image:
            img_box = (ph_right.left, ph_right.top, ph_right.width, ph_right.height)
            sp = ph_right._element
            sp.getparent().remove(sp)
            self._insert_fitted_image(slide, right_image, *img_box)
        elif right_items:
            self._fill_text_frame(ph_right.text_frame, right_items, box_width_in=5.67, box_height_in=4.8)


        self._set_notes(slide, notes)
        return slide

    def add_image_slide(
        self,
        title: str,
        image: Any,
        caption: Optional[str] = None,
        notes: Optional[str] = None,
    ):
        """Vloží velký obrázek nebo graf na střed snímku s volitelným popiskem."""
        slide = self.prs.slides.add_slide(self.layout_title_and_content)
        content_top_in = self._set_slide_title(slide, title)
        for ph in list(slide.placeholders):
            if ph.placeholder_format.idx == 1:
                ph._element.getparent().remove(ph._element)

        # Využitelná plocha: šířka ~11.5", výška dle počtu řádků nadpisu
        left = Inches(0.92)
        top = Inches(content_top_in)
        max_w = Inches(11.5)
        avail_h = max(2.5, (6.5 if caption else 6.85) - content_top_in)
        max_h = Inches(avail_h)

        pic = self._insert_fitted_image(slide, image, left, top, max_w, max_h)

        if caption:
            # Umístění popisku pod obrázek
            cap_top = pic.top + pic.height + Inches(0.08)
            self._add_caption(slide, caption, pic.left, cap_top, pic.width)

        self._set_notes(slide, notes)
        return slide

    def _add_caption(self, slide, text: str, left, top, width):
        """Pomocná metoda pro přidání popisku obrázku."""
        txBox = slide.shapes.add_textbox(left, top, width, Inches(0.4))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = text
        run.font.size = Pt(11)
        run.font.italic = True
        run.font.color.rgb = RGBColor(100, 116, 139)

    def add_table_slide(
        self,
        title: str,
        headers: Sequence[str],
        rows: Sequence[Sequence[Any]],
        col_widths: Optional[Sequence[float]] = None,
        notes: Optional[str] = None,
    ):
        """Vloží tabulku s daty a hlavičkou."""
        slide = self.prs.slides.add_slide(self.layout_title_and_content)
        content_top_in = self._set_slide_title(slide, title)
        for ph in list(slide.placeholders):
            if ph.placeholder_format.idx == 1:
                ph._element.getparent().remove(ph._element)

        num_rows = len(rows) + 1
        num_cols = len(headers)

        table_left = Inches(0.92)
        table_top = Inches(content_top_in)
        table_width = Inches(11.5)
        table_height = Inches(0.5 * num_rows)

        shape = slide.shapes.add_table(num_rows, num_cols, table_left, table_top, table_width, table_height)
        table = shape.table

        # Nastavení šířek sloupců
        if col_widths and len(col_widths) == num_cols:
            for c_idx, w in enumerate(col_widths):
                table.columns[c_idx].width = Inches(w)

        # Hlavička
        for c_idx, header_text in enumerate(headers):
            cell = table.cell(0, c_idx)
            cell.text = str(header_text)
            p = cell.text_frame.paragraphs[0]
            p.font.bold = True
            p.font.size = Pt(13)
            p.alignment = PP_ALIGN.CENTER
            p.font.color.rgb = RGBColor(255, 255, 255)
            cell.fill.solid()
            cell.fill.fore_color.rgb = FIS_BLUE

        # Řádky s daty
        for r_idx, row_data in enumerate(rows, start=1):
            for c_idx, val in enumerate(row_data):
                cell = table.cell(r_idx, c_idx)
                cell.text = str(val)
                p = cell.text_frame.paragraphs[0]
                p.font.size = Pt(12)
                p.alignment = PP_ALIGN.CENTER if isinstance(val, (int, float)) else PP_ALIGN.LEFT
                cell.fill.solid()
                if r_idx % 2 == 0:
                    cell.fill.fore_color.rgb = RGBColor(241, 245, 249)
                else:
                    cell.fill.fore_color.rgb = RGBColor(255, 255, 255)

        self._set_notes(slide, notes)
        return slide

    def add_blank_slide(self, title: Optional[str] = None, notes: Optional[str] = None):
        """Vytvoří prázdný snímek (volitelně s nadpisem)."""
        slide = self.prs.slides.add_slide(self.layout_blank)
        if title:
            self._set_slide_title(slide, title)
        self._set_notes(slide, notes)
        return slide


    def save(self, output_path: Union[str, Path], export_pdf: bool = True) -> Path:
        """
        Uloží prezentaci do zadaného souboru .pptx a volitelně vyexportuje i .pdf.
        
        Args:
            output_path: Cesta k výstupnímu souboru .pptx.
            export_pdf: Pokud je True (výchozí), automaticky vytvoří i stejnojmenné .pdf.
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(out))
        if export_pdf:
            try:
                export_to_pdf(out)
            except Exception as e:
                print(f"Upozornění: Export do PDF selhal: {e}")
        return out


def export_to_pdf(pptx_path: Union[str, Path], pdf_path: Optional[Union[str, Path]] = None) -> Path:
    """
    Převede .pptx prezentaci na .pdf pomocí PowerPoint COM (na Windows)
    nebo LibreOffice (headless).
    """
    pptx_path = Path(pptx_path).resolve()
    if not pptx_path.exists():
        raise FileNotFoundError(f"PPTX soubor nebyl nalezen: {pptx_path}")

    if pdf_path is None:
        pdf_path = pptx_path.with_suffix(".pdf")
    else:
        pdf_path = Path(pdf_path).resolve()

    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Windows: Použít PowerPoint přes PowerShell COM skript
    ps1_script = Path(__file__).resolve().parent / "export_pdf.ps1"
    if sys.platform == "win32" and ps1_script.exists():
        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-File", str(ps1_script),
            "-InputPptx", str(pptx_path),
            "-OutputPdf", str(pdf_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and pdf_path.exists():
            return pdf_path

    # 2. Alternativní fallback: LibreOffice (soffice)
    try:
        res = subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf", str(pptx_path), "--outdir", str(pdf_path.parent)],
            capture_output=True, text=True
        )
        if pdf_path.exists():
            return pdf_path
    except FileNotFoundError:
        pass

    raise RuntimeError(
        f"Nepodařilo se vyexportovat PDF z {pptx_path}. "
        "Ujistěte se, že je nainstalován Microsoft PowerPoint."
    )

