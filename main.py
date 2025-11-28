import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
import os
import google.generativeai as genai
import tempfile
import json
import time
from typing import List, Optional

# --- CONFIGURATION ---
# 🔒 SECURE SETUP: This gets the key from Render's Environment Variables
# DO NOT PASTE YOUR REAL KEY HERE before uploading to GitHub!
api_key = os.environ.get("GOOGLE_API_KEY")

if not api_key:
    # This print helps debug if the key is missing in logs
    print("⚠️ WARNING: GOOGLE_API_KEY not found in environment variables!")

genai.configure(api_key=api_key)

app = FastAPI()

# --- DATA MODELS (Matching HackRx Requirements) ---


class BillItem(BaseModel):
    item_name: str
    item_amount: float
    item_rate: float
    item_quantity: float


class PageLineItems(BaseModel):
    page_no: str
    page_type: str
    bill_items: List[BillItem]


class ExtractionData(BaseModel):
    pagewise_line_items: List[PageLineItems]
    total_item_count: int


class TokenUsage(BaseModel):
    total_tokens: int
    input_tokens: int
    output_tokens: int


class APIResponse(BaseModel):
    is_success: bool
    token_usage: TokenUsage
    data: Optional[ExtractionData] = None


class UserRequest(BaseModel):
    document: str

# --- HELPER FUNCTIONS ---


def download_file(url: str) -> str:
    """Downloads file from URL to a temporary path on disk"""
    try:
        print(f"Downloading: {url}")
        response = requests.get(url)
        response.raise_for_status()

        # Determine extension (default to .png if unknown)
        filename = url.split("?")[0]
        ext = os.path.splitext(filename)[1]
        if not ext:
            ext = ".png"

        # Write to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(response.content)
            return tmp.name
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Failed to download file: {str(e)}")

# --- CORE API ENDPOINT ---


@app.post("/extract-bill-data", response_model=APIResponse)
async def extract_bill(request: UserRequest):
    temp_file_path = None
    uploaded_file = None

    try:
        # 1. Download file locally
        temp_file_path = download_file(request.document)

        # 2. Upload to Gemini File API (Handles PDFs and Images)
        print("Uploading to Gemini...")
        uploaded_file = genai.upload_file(
            path=temp_file_path, display_name="Invoice")

        # Wait for file processing (critical for PDFs)
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(1)
            uploaded_file = genai.get_file(uploaded_file.name)

        if uploaded_file.state.name == "FAILED":
            raise ValueError("Gemini failed to process the file.")

        # 3. Prepare Model (Using Gemini 2.0 Flash)
        model = genai.GenerativeModel("gemini-2.0-flash")

        # 4. The Prompt
        prompt = """
        Analyze this medical/pharmacy bill document and extract data into JSON.
        
        CRITICAL RULES:
        1. Identify the 'Page Type' (Pharmacy, Bill Detail, or Final Bill).
        2. Extract line items strictly. 
           - WARNING: Some bills have a 'Category Total' row. DO NOT extract these totals as items. Only extract the individual medicines/services.
        3. If a column is missing (like 'Discount'), assume 0.
        4. Return ONLY raw JSON. No Markdown formatting.
        
        Required JSON Structure:
        {
            "pagewise_line_items": [
                {
                    "page_no": "1", 
                    "page_type": "string",
                    "bill_items": [
                        {
                            "item_name": "string",
                            "item_amount": 0.0,
                            "item_rate": 0.0,
                            "item_quantity": 0.0
                        }
                    ]
                }
            ],
            "total_item_count": 0
        }
        """

        # 5. Generate
        print("Generating content...")
        response = model.generate_content([uploaded_file, prompt])

        # 6. Parse JSON safely
        cleaned_text = response.text.replace(
            "```json", "").replace("```", "").strip()
        data_json = json.loads(cleaned_text)

        # 7. Get Token Usage
        usage = response.usage_metadata

        return APIResponse(
            is_success=True,
            token_usage=TokenUsage(
                total_tokens=usage.total_token_count,
                input_tokens=usage.prompt_token_count,
                output_tokens=usage.candidates_token_count
            ),
            data=data_json
        )

    except Exception as e:
        print(f"Error: {e}")
        return APIResponse(
            is_success=False,
            token_usage=TokenUsage(
                total_tokens=0, input_tokens=0, output_tokens=0),
            data=None
        )
    finally:
        # Cleanup: Delete local temp file
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        # Cleanup: Delete file from Gemini Cloud to save space
        if uploaded_file:
            try:
                genai.delete_file(uploaded_file.name)
            except:
                pass

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
