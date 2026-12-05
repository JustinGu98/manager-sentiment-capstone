#!/bin/sh
# Body word count on the rendered PDF (numbers from macros included): builds manuscript/wordcount.pdf from
# main.tex (citations and references from main.aux: build main.pdf first) without title, abstract, tables, figures, the Generative AI statement, references and annex, then
# counts the words of its extracted text. Section headings are counted.
set -e
cd "$(dirname "$0")/../manuscript"
pdflatex -interaction=batchmode -jobname=wordcount "\def\wordcount{1}\input{main}" >/dev/null 2>&1 || true
pdflatex -interaction=batchmode -jobname=wordcount "\def\wordcount{1}\input{main}" >/dev/null 2>&1 || true
python3 - <<'PY'
import re, subprocess, sys
try:
    from pypdf import PdfReader
except ImportError:
    sys.exit("pypdf is needed: pip install pypdf")
text = "\n".join(p.extract_text() or "" for p in PdfReader("wordcount.pdf").pages)
text = re.sub(r"(?m)^\s*\d+\s*$", " ", text)          # page numbers
words = [w for w in re.split(r"\s+", text) if re.search(r"[A-Za-z0-9]", w)]
print(f"Body words on the rendered PDF: {len(words)}")
PY
