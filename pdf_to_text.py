import pymupdf

pdf_file_path = "data/test.pdf"

doc = pymupdf.open(pdf_file_path)

full_text = ""

for page in doc:
    full_text += page.get_text()

print(full_text[:3000])