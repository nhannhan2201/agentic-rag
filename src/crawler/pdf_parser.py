"""PDF Parser to extract text from digital PDFs or scanned PDFs using pdfplumber and Gemini Multimodal API."""
from __future__ import annotations

import os
from pathlib import Path
import pdfplumber
from configs import config

class PDFParser:
    def __init__(self):
        self.google_api_key = config.generation.google_api_key

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from a PDF file. Falls back to Gemini OCR if text is empty/scanned."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        extracted_text = ""
        # 1. Try to extract digital text using pdfplumber
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        extracted_text += text + "\n"
        except Exception as e:
            print(f"[pdf_parser] Error reading PDF with pdfplumber: {e}")

        # 2. If text is empty or too short, it's likely a scanned document. Try Gemini API if key is available.
        if len(extracted_text.strip()) < 100:
            print(f"[pdf_parser] Scanned PDF detected (text length < 100). Attempting Gemini OCR...")
            if self.google_api_key:
                extracted_text = self._ocr_with_gemini(path)
            else:
                print("[pdf_parser] GOOGLE_API_KEY not found in env. Cannot run Gemini OCR. returning raw plumber output.")

        return extracted_text

    def _ocr_with_gemini(self, pdf_path: Path) -> str:
        """Call Gemini 1.5 Flash to extract text and analyze a scanned PDF."""
        try:
            # We can use langchain-google-genai or google-generativeai directly
            import google.generativeai as genai
            
            genai.configure(api_key=self.google_api_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            
            # Read the raw file bytes
            pdf_bytes = pdf_path.read_bytes()
            
            # Send file to Gemini
            prompt = (
                "Bạn là chuyên gia số hóa tài liệu. Hãy đọc kỹ file PDF pháp luật Việt Nam đính kèm "
                "và trích xuất lại toàn bộ nội dung văn bản Tiếng Việt có trong đó một cách chính xác, "
                "giữ nguyên cấu trúc các Điều, Khoản, Điểm nếu có. Không giải thích thêm."
            )
            
            response = model.generate_content([
                prompt,
                {
                    "mime_type": "application/pdf",
                    "data": pdf_bytes
                }
            ])
            return response.text
        except ImportError:
            print("[pdf_parser] google-generativeai package not installed. Run: pip install google-generativeai")
            return ""
        except Exception as e:
            print(f"[pdf_parser] Gemini OCR failed: {e}")
            return ""


if __name__ == "__main__":
    # Test run (requires a sample PDF)
    parser = PDFParser()
    # test_pdf = "sample.pdf"
    # if os.path.exists(test_pdf):
    #     text = parser.extract_text_from_pdf(test_pdf)
    #     print(text[:1000])
