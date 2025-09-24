"""
PDF Reader Tool - Custom tool for extracting text from PDF files
Implemented using LangChain's Tool class as required
"""

import io
from typing import Optional, Type
from PyPDF2 import PdfReader
from langchain.tools import BaseTool
from langchain.callbacks.manager import CallbackManagerForToolRun
from pydantic import BaseModel, Field


class PDFReaderInput(BaseModel):
    """Input schema for PDF reader tool."""
    pdf_content: bytes = Field(description="PDF file content as bytes")
    max_pages: Optional[int] = Field(default=10, description="Maximum number of pages to extract (default: 10)")


class PDFReaderTool(BaseTool):
    """
    Custom PDF Reader Tool using LangChain's Tool class.
    Extracts text content from uploaded PDF files.
    """
    
    name: str = "pdf_reader"
    description: str = """
    Extract text content from PDF files. 
    Use this tool when you need to read and analyze PDF documents.
    Input should be the PDF file content as bytes.
    Returns the extracted text content from the PDF.
    """
    args_schema: Type[BaseModel] = PDFReaderInput
    
    def _run(
        self,
        pdf_content: bytes,
        max_pages: Optional[int] = 10,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Extract text from PDF content."""
        try:
            # Create a BytesIO object from the PDF content
            pdf_stream = io.BytesIO(pdf_content)
            
            # Create PDF reader
            pdf_reader = PdfReader(pdf_stream)
            
            # Extract text from pages
            extracted_text = []
            total_pages = len(pdf_reader.pages)
            pages_to_process = min(max_pages or 10, total_pages)
            
            for page_num in range(pages_to_process):
                page = pdf_reader.pages[page_num]
                text = page.extract_text()
                if text.strip():  # Only add non-empty pages
                    extracted_text.append(f"--- Page {page_num + 1} ---\n{text}\n")
            
            if not extracted_text:
                return "No readable text found in the PDF file."
            
            result = "\n".join(extracted_text)
            
            # Add metadata
            metadata = f"\n--- PDF Metadata ---\nTotal pages: {total_pages}\nPages processed: {pages_to_process}\nText length: {len(result)} characters\n"
            
            return metadata + "\n--- Extracted Content ---\n" + result
            
        except Exception as e:
            return f"Error reading PDF: {str(e)}"
    
    async def _arun(
        self,
        pdf_content: bytes,
        max_pages: Optional[int] = 10,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Async version of the PDF reader."""
        return self._run(pdf_content, max_pages, run_manager)
    
    def as_langchain_tool(self):
        """Return self as LangChain tool for agent integration."""
        return self


class PDFProcessor:
    """
    Helper class for processing PDF files in Streamlit context.
    Handles file upload and preparation for the PDF tool.
    """
    
    @staticmethod
    def extract_text_from_uploaded_file(uploaded_file) -> str:
        """
        Extract text from Streamlit uploaded file.
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            
        Returns:
            Extracted text content
        """
        try:
            # Get bytes from uploaded file
            pdf_bytes = uploaded_file.read()
            
            # Use PDFReaderTool to extract text
            pdf_tool = PDFReaderTool()
            result = pdf_tool._run(pdf_bytes)
            
            return result
            
        except Exception as e:
            return f"Error processing PDF: {str(e)}"
    
    @staticmethod
    def validate_pdf_file(uploaded_file) -> tuple[bool, str]:
        """
        Validate uploaded PDF file.
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            
        Returns:
            Tuple of (is_valid, message)
        """
        if uploaded_file is None:
            return False, "No file uploaded"
        
        if uploaded_file.type != "application/pdf":
            return False, f"Invalid file type: {uploaded_file.type}. Please upload a PDF file."
        
        # Check file size (limit to 10MB)
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        if file_size_mb > 10:
            return False, f"File too large: {file_size_mb:.1f}MB. Please upload files smaller than 10MB."
        
        return True, "Valid PDF file"
