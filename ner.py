import os
import re
import logging
from typing import List, Dict, Optional
from datetime import datetime

import pdfplumber
import PyPDF2

# Presidio for PII detection
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

class IndianPIIExtractor:
    def __init__(self, log_level=logging.INFO):
        """
        Initialize PDF extractor with comprehensive Indian PII detection
        
        Args:
            log_level (int): Logging level (default: INFO)
        """
        # Configure logging
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize Presidio Analyzer and Anonymizer
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        
        # Comprehensive PII Categories with Indian-specific focus
        self.pii_data = {
            "Basic Identity Information": [
                "PERSON", "DATE_OF_BIRTH", "LOCATION", "EMAIL_ADDRESS", "PHONE_NUMBER"
            ],
            "Government-Issued Identifiers": [
                "AADHAAR", "PAN_CARD", "VOTER_ID", "PASSPORT", "DRIVING_LICENSE"
            ],
            "Financial Information": [
                "CREDIT_CARD", "BANK_ACCOUNT", "UPI_ID", "GST_NUMBER"
            ],
            "Employment & Education Details": [
                "EMPLOYEE_ID", "STUDENT_ID", "EDUCATION_RECORD"
            ],
            "Contact Information": [
                "MOBILE_NUMBER", "HOME_ADDRESS", "WORK_ADDRESS"
            ]
        }
        
        # Custom Indian-specific regex patterns
        self.custom_patterns = {
            # Aadhaar Number (12 digits)
            "AADHAAR": r'\b\d{4}\s?\d{4}\s?\d{4}\b',
            
            # Permanent Account Number (PAN Card)
            "PAN_CARD": r'\b[A-Z]{5}\d{4}[A-Z]{1}\b',
            
            # Indian Voter ID
            "VOTER_ID": r'\b[A-Z]{3}\d{7}\b',
            
            # Indian Passport Number
            "PASSPORT": r'\b[A-Z]\d{7}\b',
            
            # Indian Driving License (varies by state, simplified pattern)
            "DRIVING_LICENSE": r'\b[A-Z]{2}\d{2}\s?\d{11}\b',
            
            # Indian Mobile Number (10 digits, with optional country code)
            "MOBILE_NUMBER": r'\b(\+?91[-\s]?)?[6-9]\d{9}\b',
            
            # Indian Landline Number (with STD code)
            "LANDLINE_NUMBER": r'\b0\d{2,3}[-\s]?\d{7,8}\b',
            
            # Indian Email Domains
            "EMAIL_ADDRESS": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|in|org|net|edu)\b',
            
            # Indian GST Number
            "GST_NUMBER": r'\b\d{2}[A-Z]{5}\d{4}[A-Z]{1}\d[Z][A-Z\d]{1}\b',
            
            # UPI ID (simplified pattern)
            "UPI_ID": r'\b[a-zA-Z0-9.-]+@[a-zA-Z]{3,}\b',
            
            # Indian Pincode
            "PINCODE": r'\b\d{6}\b',
            
            # Bank Account Number (various formats)
            "BANK_ACCOUNT": r'\b\d{9,18}\b'
        }
        
        # Flattened list of PII entity types for detection
        self.pii_entities = [
            entity for category in self.pii_data.values() for entity in category
        ]
        
        # Anonymization mapping with Indian-specific replacements
        self.anonymization_map = {
            # Basic Identity
            "PERSON": "[INDIAN_NAME]",
            "DATE_OF_BIRTH": "[DOB]",
            "LOCATION": "[INDIAN_ADDRESS]",
            "EMAIL_ADDRESS": "[INDIAN_EMAIL]",
            "PHONE_NUMBER": "[INDIAN_PHONE]",
            
            # Government Identifiers
            "AADHAAR": "[AADHAAR_NUMBER]",
            "PAN_CARD": "[PAN_NUMBER]",
            "VOTER_ID": "[INDIAN_VOTER_ID]",
            "PASSPORT": "[INDIAN_PASSPORT]",
            "DRIVING_LICENSE": "[INDIAN_DRIVING_LICENSE]",
            
            # Financial Information
            "CREDIT_CARD": "[CREDIT_CARD]",
            "BANK_ACCOUNT": "[BANK_ACCOUNT]",
            "UPI_ID": "[UPI_ID]",
            "GST_NUMBER": "[GST_NUMBER]",
            
            # Contact Information
            "MOBILE_NUMBER": "[MOBILE_NUMBER]",
            "HOME_ADDRESS": "[HOME_ADDRESS]",
            "WORK_ADDRESS": "[WORK_ADDRESS]"
        }

    def detect_pii(self, text: str) -> List[Dict[str, str]]:
        """
        Detect Personally Identifiable Information (PII) in text using 
        both Presidio and custom regex patterns
        
        Args:
            text (str): Input text to analyze
        
        Returns:
            List of detected PII with details
        """
        try:
            # Detect using Presidio
            presidio_results = self.analyzer.analyze(
                text=text, 
                entities=self.pii_entities, 
                language='en'
            )
            
            # Combine with custom regex detections
            pii_findings = []
            
            # Presidio results
            for result in presidio_results:
                pii_findings.append({
                    "entity_type": result.entity_type,
                    "start": result.start,
                    "end": result.end,
                    "score": result.score,
                    "text": text[result.start:result.end]
                })
            
            # Custom regex pattern detection
            for entity_type, pattern in self.custom_patterns.items():
                for match in re.finditer(pattern, text):
                    # Check if this match overlaps with existing Presidio findings
                    if not any(
                        (match.start() < finding['end'] and match.end() > finding['start']) 
                        for finding in pii_findings
                    ):
                        pii_findings.append({
                            "entity_type": entity_type,
                            "start": match.start(),
                            "end": match.end(),
                            "score": 0.8,  # High confidence for regex matches
                            "text": match.group()
                        })
            
            self.logger.info(f"Detected {len(pii_findings)} PII entities")
            return pii_findings
        
        except Exception as e:
            self.logger.error(f"PII detection error: {e}")
            return []

    def anonymize_pii(self, text: str) -> str:
        """
        Anonymize detected PII in the text with comprehensive anonymization
        
        Args:
            text (str): Input text to anonymize
        
        Returns:
            str: Text with PII anonymized
        """
        try:
            # Detect PII first
            pii_results = self.detect_pii(text)
            
            # If no PII found, return original text
            if not pii_results:
                return text
            
            # Sort PII results by start index in descending order 
            # to avoid shifting indices during replacement
            sorted_results = sorted(pii_results, key=lambda x: x['start'], reverse=True)
            
            # Replace each PII entity
            for result in sorted_results:
                entity_type = result['entity_type']
                replacement = self.anonymization_map.get(entity_type, "[PII]")
                
                # Replace the detected PII with its anonymized version
                text = text[:result['start']] + replacement + text[result['end']:]
            
            return text
        
        except Exception as e:
            self.logger.error(f"PII anonymization error: {e}")
            return text

    def extract_pdf_with_pii_analysis(self, pdf_path: str, output_dir: Optional[str] = None):
        """
        Comprehensive PDF extraction with PII analysis
        
        Args:
            pdf_path (str): Path to the PDF file
            output_dir (str, optional): Directory to save output files
        """
        # Determine output directory
        if output_dir is None:
            output_dir = os.path.dirname(pdf_path)
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate output filenames
        base_filename = os.path.splitext(os.path.basename(pdf_path))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Extract text
        extracted_text = self.extract_text_from_pdf(pdf_path)
        
        # Detect PII
        pii_findings = self.detect_pii(extracted_text)
        
        # Anonymize text
        anonymized_text = self.anonymize_pii(extracted_text)
        
        # Prepare output files
        raw_text_path = os.path.join(output_dir, f"{base_filename}_raw_text_{timestamp}.txt")
        pii_findings_path = os.path.join(output_dir, f"{base_filename}_pii_findings_{timestamp}.txt")
        anonymized_text_path = os.path.join(output_dir, f"{base_filename}_anonymized_{timestamp}.txt")
        
        # Write raw text
        with open(raw_text_path, 'w', encoding='utf-8') as f:
            f.write(extracted_text)
        
        # Write PII findings
        with open(pii_findings_path, 'w', encoding='utf-8') as f:
            f.write("PII FINDINGS\n")
            f.write("=" * 20 + "\n")
            for finding in pii_findings:
                f.write(f"Type: {finding['entity_type']}\n")
                f.write(f"Text: {finding['text']}\n")
                f.write(f"Confidence Score: {finding['score']}\n")
                f.write("-" * 20 + "\n")
        
        # Write anonymized text
        with open(anonymized_text_path, 'w', encoding='utf-8') as f:
            f.write(anonymized_text)
        
        # Log results
        self.logger.info(f"Raw text saved to: {raw_text_path}")
        self.logger.info(f"PII findings saved to: {pii_findings_path}")
        self.logger.info(f"Anonymized text saved to: {anonymized_text_path}")
        
        return {
            "raw_text_path": raw_text_path,
            "pii_findings_path": pii_findings_path,
            "anonymized_text_path": anonymized_text_path
        }

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from PDF using pdfplumber
        
        Args:
            pdf_path (str): Path to the PDF file
        
        Returns:
            str: Extracted text from the PDF
        """
        try:
            with pdfplumber.open(pdf_path) as pdf:
                full_text = ""
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    full_text += page_text + "\n"
                
                self.logger.info(f"Extracted {len(full_text)} characters")
                return full_text.strip()
        
        except Exception as e:
            self.logger.error(f"PDF text extraction error: {e}")
            return ""

def main():
    # Example usage
    pdf_path = 'E:/pii anonymization/Document from ~Heet ✌️.pdf'  # Replace with your PDF path
    
    # Initialize extractor
    extractor = IndianPIIExtractor(log_level=logging.DEBUG)
    
    # Extract PDF with PII analysis
    output_files = extractor.extract_pdf_with_pii_analysis(pdf_path)
    
    # Print output file paths
    print("Output Files:")
    for key, path in output_files.items():
        print(f"{key}: {path}")

if __name__ == "__main__":
    main()