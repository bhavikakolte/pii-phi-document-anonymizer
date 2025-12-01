from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
import pdfplumber
import spacy
import re
import docx
import os
import csv
import tempfile
import zipfile
import io
from typing import List, Optional
import json
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Load spaCy model
try:
    nlp = spacy.load('en_core_web_trf')
except OSError:
    from spacy.cli import download
    download('en_core_web_trf')
    nlp = spacy.load('en_core_web_trf')

# Initialize FastAPI app
app = FastAPI(title="PII Extractor and Remover API")

# Define redacted directory relative to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "redacted")

# Ensure the 'redacted' directory exists
try:
    os.makedirs(DATA_DIR, exist_ok=True)
    logger.info(f"Created/Verified directory: {DATA_DIR}")
except Exception as e:
    logger.error(f"Failed to create directory {DATA_DIR}: {e}")
    raise

# --- Helper Functions ---
def extract_text_from_pdf(file_content) -> str:
    try:
        with pdfplumber.open(io.BytesIO(file_content)) as pdf:
            text = "".join(page.extract_text() or "" for page in pdf.pages)
        return text
    except Exception as e:
        logger.error(f"Error extracting PDF: {e}")
        return ""

def extract_text_from_docx(file_content) -> str:
    try:
        doc = docx.Document(io.BytesIO(file_content))
        text = "\n".join([para.text for para in doc.paragraphs])
        return text
    except Exception as e:
        logger.error(f"Error extracting DOCX: {e}")
        return ""

def extract_text_from_txt(file_content) -> str:
    try:
        return file_content.decode("utf-8")
    except Exception as e:
        logger.error(f"Error extracting TXT: {e}")
        return ""

def extract_text_from_file_content(filename, file_content) -> str:
    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file_content)
    elif filename.endswith(".docx"):
        return extract_text_from_docx(file_content)
    elif filename.endswith(".txt"):
        return extract_text_from_txt(file_content)
    return ""

def extract_text(file: UploadFile) -> str:
    file_content = file.file.read()
    file.file.seek(0)
    return extract_text_from_file_content(file.filename, file_content)

def extract_pii(text: str, pii_types: List[str]) -> dict:
    if not text:
        return {}
    
    pii_patterns = {
        "Email": list(set(re.findall(r"[\w\.-]+@[\w\.-]+", text))),
        "Company Name": list(set(re.findall(r"\b[A-Z][a-zA-Z&.,\s]+(?:Inc\.|Corp\.|LLC|Ltd\.|Group|Co\.|Pvt\.|Ltd\.)\b", text))),
        "Person Name": list(set(ent.text for ent in nlp(text).ents if ent.label_ == "PERSON")),
        "Address": list(set(re.findall(r"\d{1,5}\s[\w\s]+(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Pl)\b.*?\d{5}", text))),
        "Phone Number": list(set(re.findall(r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text)))
    }
    
    if "All" in pii_types:
        return {k: v for k, v in pii_patterns.items() if v}
    return {pii_type: pii_patterns.get(pii_type, []) for pii_type in pii_types if pii_patterns.get(pii_type, [])}

def remove_pii_from_text(text: str, pii_data: dict, placeholders: dict = None) -> str:
    logger.debug(f"Received placeholders: {placeholders}")
    if placeholders is None or not placeholders:
        placeholders = {pii_type: "[REDACTED]" for pii_type in pii_data.keys()}
        logger.debug(f"Using default placeholders: {placeholders}")
    
    cleaned_text = text
    for pii_type, pii_list in pii_data.items():
        placeholder = placeholders.get(pii_type, "[REDACTED]")
        logger.debug(f"Applying placeholder '{placeholder}' for PII type '{pii_type}'")
        for pii in pii_list:
            cleaned_text = cleaned_text.replace(pii, placeholder)
    return cleaned_text

def save_pii_to_csv(pii_data: dict, output_path: str):
    try:
        with open(output_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["PII Type", "Value"])
            for pii_type, pii_list in pii_data.items():
                for pii in pii_list:
                    writer.writerow([pii_type, pii])
        logger.info(f"Saved CSV to {output_path}")
    except Exception as e:
        logger.error(f"Error saving CSV {output_path}: {e}")

def save_redacted_text(filename: str, cleaned_text: str) -> str:
    safe_filename = f"{os.path.splitext(filename)[0]}_redacted.txt"
    file_path = os.path.join(DATA_DIR, safe_filename)
    
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(cleaned_text)
        logger.info(f"Saved redacted text to {file_path}")
        return file_path
    except Exception as e:
        logger.error(f"Error saving redacted file {file_path}: {e}")
        return None

def process_single_file(filename, file_content, pii_types, placeholders: dict = None):
    text = extract_text_from_file_content(filename, file_content)
    if not text:
        return {"error": f"Failed to extract text from {filename}"}

    pii_data = extract_pii(text, pii_types)
    if not pii_data:
        return {"error": f"No PII found in {filename} or invalid PII type"}

    cleaned_text = remove_pii_from_text(text, pii_data, placeholders)
    
    saved_file_path = save_redacted_text(filename, cleaned_text)
    if not saved_file_path:
        return {"error": f"Failed to save redacted text for {filename}"}

    return {
        "filename": filename,
        "original_text_preview": text[:500],
        "extracted_pii": pii_data,
        "cleaned_text": cleaned_text,
        "redacted_file_path": saved_file_path
    }

# --- API Endpoints ---
@app.post("/process_file/")
async def process_file(
    file: UploadFile = File(...),
    pii_types: List[str] = Form(...),
    save_csv: Optional[bool] = Form(default=False),
    placeholders: Optional[str] = Form(default="{}")  # JSON string for placeholders
):
    logger.info(f"Processing file: {file.filename}")
    try:
        placeholders_dict = json.loads(placeholders)
        logger.debug(f"Parsed placeholders: {placeholders_dict}")
    except json.JSONDecodeError as e:
        logger.error(f"Invalid placeholders JSON: {e}")
        placeholders_dict = {}
    
    if file.filename.endswith(".zip"):
        return await process_zip_file(file, pii_types, save_csv, placeholders_dict)
    
    text = extract_text(file)
    if not text:
        return JSONResponse(content={"error": "Failed to extract text from file"}, status_code=400)

    pii_data = extract_pii(text, pii_types)
    if not pii_data:
        return JSONResponse(content={"error": "No PII found or invalid PII type"}, status_code=400)

    cleaned_text = remove_pii_from_text(text, pii_data, placeholders_dict)
    
    saved_file_path = save_redacted_text(file.filename, cleaned_text)
    if not saved_file_path:
        return JSONResponse(content={"error": f"Failed to save redacted text for {file.filename}"}, status_code=500)

    response = {
        "original_text_preview": text[:500],
        "extracted_pii": pii_data,
        "cleaned_text": cleaned_text,
        "redacted_file_path": saved_file_path
    }

    if save_csv:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_csv:
            save_pii_to_csv(pii_data, tmp_csv.name)
            return FileResponse(
                path=tmp_csv.name,
                filename=f"{file.filename}_extracted_pii.csv",
                media_type="text/csv",
                headers={"X-Text-Response": cleaned_text}
            )
    return JSONResponse(content=response)

@app.post("/process_zip/")
async def process_zip_file(
    file: UploadFile = File(...),
    pii_types: List[str] = Form(...),
    save_csv: Optional[bool] = Form(default=False),
    placeholders: Optional[str] = Form(default="{}")
):
    try:
        placeholders_dict = json.loads(placeholders)
        logger.debug(f"Parsed placeholders for ZIP: {placeholders_dict}")
    except json.JSONDecodeError as e:
        logger.error(f"Invalid placeholders JSON for ZIP: {e}")
        placeholders_dict = {}
    
    logger.info(f"Processing ZIP file: {file.filename}")
    
    if not file.filename.endswith(".zip"):
        return JSONResponse(content={"error": "File is not a ZIP archive"}, status_code=400)
    
    try:
        zip_content = await file.read()
        zip_buffer = io.BytesIO(zip_content)
        
        results = []
        all_pii_data = {}
        
        with zipfile.ZipFile(zip_buffer, 'r') as zip_ref:
            file_list = [f for f in zip_ref.namelist() if not f.endswith("/")]
            
            for zip_file in file_list:
                file_ext = os.path.splitext(zip_file)[1].lower()
                if file_ext not in ['.txt', '.pdf', '.docx']:
                    continue
                
                file_content = zip_ref.read(zip_file)
                result = process_single_file(os.path.basename(zip_file), file_content, pii_types, placeholders_dict)
                results.append(result)
                
                if 'extracted_pii' in result:
                    for pii_type, pii_values in result['extracted_pii'].items():
                        if pii_type not in all_pii_data:
                            all_pii_data[pii_type] = []
                        all_pii_data[pii_type].extend(pii_values)
        
        if not results:
            return JSONResponse(content={"error": "No supported files found in ZIP archive"}, status_code=400)
        
        if save_csv and all_pii_data:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_csv:
                save_pii_to_csv(all_pii_data, tmp_csv.name)
                return FileResponse(
                    path=tmp_csv.name,
                    filename=f"{file.filename}_extracted_pii.csv",
                    media_type="text/csv"
                )
        
        return JSONResponse(content={
            "processed_files": results,
            "total_files_processed": len(results)
        })
    
    except zipfile.BadZipFile:
        return JSONResponse(content={"error": "Invalid ZIP file"}, status_code=400)
    except Exception as e:
        logger.error(f"Error processing ZIP file: {e}")
        return JSONResponse(content={"error": f"Error processing ZIP file: {str(e)}"}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)