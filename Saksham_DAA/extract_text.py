from pypdf import PdfReader

pdf_path = "data/book.pdf"
output_path = "data/book.txt"

reader = PdfReader(pdf_path)

print("Total pages:", len(reader.pages))

with open(output_path, "w", encoding="utf-8") as f:
    for i, page in enumerate(reader.pages):
        text = page.extract_text()

        if text:
            f.write(text)
            f.write("\n\n")

        print(f"Processed page {i + 1}/{len(reader.pages)}")

print("Done!")
print("Text saved to:", output_path)