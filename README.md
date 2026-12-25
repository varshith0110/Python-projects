# PDF OCR and AI Document Assistant

A Python project for extracting text from PDF documents and using AI tools to make document analysis easier.

## Features

- Reads PDFs and images by sending rendered pages to a vision-capable model.
- Indexes topics, sections and math problems by page.
- Summarizes documents and answers questions with page citations.
- Retries when the API rate limit is hit.

## Technologies

- Python
- Groq API
- PyMuPDF and Pillow
- Rich (terminal interface)
- pytest

## Getting Started

1. Clone this repository.
2. Install the packages: `pip install -r requirements.txt`
3. Set the `GROQ_API_KEY` environment variable.
4. Run the script.

## Usage

Run the project using Python:

```bash
python pdf_ocr.py
```

Enter the path to a PDF or image, then ask questions, for example `summarize` or `show page 2`.

## Tests

```bash
pytest
```

## Future Improvements

- Improve error handling for scanned and image-based PDFs.
- Add example outputs and screenshots.

## Author

Varshith Reddy Toppireddy
