"""Read the warning tables out of the manual's HTML."""
import re

from bs4 import BeautifulSoup

HEADER = ("warning message", "procedure")


def _cell_text(cell):
    return re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).strip()


def parse_warnings(html):
    """Return one record per warning: {"warning": ..., "procedure": ...}.

    The manual lays the warnings out as two-column tables that repeat their
    header on every page. Header rows and incomplete rows are skipped.
    """
    soup = BeautifulSoup(html, "html.parser")
    records, seen = [], set()
    for row in soup.find_all("tr"):
        cells = [_cell_text(cell) for cell in row.find_all(["td", "th"])]
        if len(cells) != 2 or not all(cells):
            continue
        warning, procedure = cells
        if (warning.lower(), procedure.lower()) == HEADER or warning in seen:
            continue
        seen.add(warning)
        records.append({"warning": warning, "procedure": procedure})
    return records


def page_text(html):
    """The manual as one block of text, the way a generic HTML loader returns it."""
    soup = BeautifulSoup(html, "html.parser")
    lines = []
    for row in soup.find_all("tr"):
        cells = [_cell_text(cell) for cell in row.find_all(["td", "th"])]
        lines.extend(cell for cell in cells if cell)
    return "\n\n".join(lines)


def split_fixed(text, chunk_size=1000, chunk_overlap=200):
    """Fixed-size chunks with overlap: the usual default for a first RAG prototype."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)
