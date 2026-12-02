import glob
from pypdf import PdfReader

for path in sorted(glob.glob("data/docs/*.pdf")):
    r = PdfReader(path)
    text = (r.pages[0].extract_text() or "")[:300].replace("\n", " ")
    print(path, "|", len(r.pages), "pages")
    print("  ", text, "\n")