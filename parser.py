import requests
import PyPDF2
from io import BytesIO

def extract_text_from_pdf(url):
    try:
        response = requests.get(url)
        file = BytesIO(response.content)

        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""

        return text

    except Exception as e:
        print(f"[ERROR reading PDF] {e}")
        return ""
