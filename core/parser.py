import os
import re
import logging
from typing import Optional, Tuple, Dict, Any
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _extract_pdf(path: str) -> str:
    """Extract text from PDF files using PyMuPDF with layout preservation."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.error("PyMuPDF (fitz) is not installed. Please install it with: pip install pymupdf")
        return ""
    
    text_parts = []
    try:
        doc = fitz.open(path)
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            # Get text with layout information
            text = page.get_text("text")
            text_parts.append(text)
        doc.close()
    except Exception as e:
        logger.error(f"Error extracting text from PDF {path}: {str(e)}")
        return ""
    
    return "\n\n".join(text_parts)

def _extract_docx(path: str) -> str:
    """Extract text from DOCX files with formatting and table support."""
    try:
        from docx import Document
        from docx2txt import process
    except ImportError:
        logger.error("python-docx or docx2txt is not installed. Please install with: pip install python-docx docx2txt")
        return ""
    
    try:
        # First try docx2txt for better table and formatting support
        text = process(path)
        if text.strip():
            return text
            
        # Fallback to python-docx if docx2txt fails
        doc = Document(path)
        return "\n".join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())
    except Exception as e:
        logger.error(f"Error extracting text from DOCX {path}: {str(e)}")
        return ""

def _extract_txt(path: str) -> str:
    """Extract text from plain text files with multiple encoding attempts."""
    encodings = ['utf-8', 'utf-16', 'latin-1', 'iso-8859-1', 'cp1252']
    
    for encoding in encodings:
        try:
            with open(path, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
        except Exception as e:
            logger.warning(f"Error reading text file with {encoding}: {str(e)}")
            continue
    
    logger.error(f"Failed to extract text from {path} with any encoding")
    return ""

def _extract_doc(path: str) -> str:
    """Extract text from legacy .doc files using antiword or text extraction."""
    try:
        import textract
        return textract.process(path).decode('utf-8')
    except ImportError:
        logger.warning("textract not installed. Install with: pip install textract")
    except Exception as e:
        logger.error(f"Error extracting text from DOC {path}: {str(e)}")
    
    return ""

def _clean_extracted_text(text: str) -> str:
    """Clean and normalize extracted text."""
    if not text:
        return ""
    
    # Replace multiple whitespace with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Remove control characters except newlines and tabs
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    
    # Normalize line endings
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Remove excessive line breaks
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()

def extract_text_from_file(path: str, filename: Optional[str] = None) -> str:
    """
    Extract text from a file with automatic format detection.
    
    Args:
        path: Path to the file
        filename: Optional filename (used for extension detection if path is a stream)
        
    Returns:
        Extracted and cleaned text
    """
    if not os.path.exists(path):
        logger.error(f"File not found: {path}")
        return ""
    
    name = (filename or path).lower()
    
    try:
        if name.endswith(".pdf"):
            text = _extract_pdf(path)
        elif name.endswith(".docx"):
            text = _extract_docx(path)
        elif name.endswith(".doc"):
            text = _extract_doc(path)
        elif name.endswith(".txt"):
            text = _extract_txt(path)
        else:
            # Try text extraction as fallback
            logger.warning(f"Unsupported file type: {name}. Attempting text extraction...")
            text = _extract_txt(path)
        
        return _clean_extracted_text(text)
    except Exception as e:
        logger.error(f"Error processing file {path}: {str(e)}")
        return ""
