import io
import logging
import os
import asyncio
from contextlib import asynccontextmanager
from typing import List, Optional

import httpx
import pdfplumber
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from markdownify import markdownify

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pdf2md-api")

CONCURRENT_LIMIT = int(os.getenv("CONCURRENT_LIMIT", "10"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", "50")) * 1024 * 1024
semaphore = asyncio.Semaphore(CONCURRENT_LIMIT)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("pdf2md-api starting")
    yield
    logger.info("pdf2md-api shutting down")


app = FastAPI(
    title="PDF to Markdown Converter",
    version="1.0.0",
    lifespan=lifespan,
)


class ErrorResponse(BaseModel):
    error: dict


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.status_code, "message": exc.detail}},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": {"code": 500, "message": "Internal server error"}},
    )


def extract_text_from_pdf(file_bytes: bytes) -> List[dict]:
    pages = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            tables = page.extract_tables()
            pages.append({"page": i + 1, "text": text, "tables": tables})
    return pages


def convert_to_markdown(pages: List[dict]) -> str:
    md_parts = []
    for p in pages:
        md_parts.append(f"\n\n## Page {p['page']}\n\n")
        if p["text"]:
            md_parts.append(markdownify(p["text"], heading_style="ATX"))
        for table in (p["tables"] or []):
            if table:
                md_parts.append(render_table(table))
    return "\n".join(md_parts).strip()


def render_table(table: List[List[Optional[str]]]) -> str:
    if not table:
        return ""
    sanitized = [[cell or "" for cell in row] for row in table]
    col_count = max(len(row) for row in sanitized)
    for row in sanitized:
        while len(row) < col_count:
            row.append("")

    lines = []
    lines.append("| " + " | ".join(sanitized[0]) + " |")
    lines.append("| " + " | ".join(["---"] * col_count) + " |")
    for row in sanitized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


async def fetch_pdf(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        resp = await client.get(url, follow_redirects=True)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "pdf" not in content_type and not url.lower().endswith(".pdf"):
            logger.warning(f"URL content-type may not be PDF: {content_type}")
        if len(resp.content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail="File too large (max 50MB)")
        return resp.content


@app.get("/health")
@app.get("/ping")
async def health():
    return {"status": "ok", "service": "pdf2md-api", "version": "1.0.0"}


@app.get("/convert")
async def convert_get(url: str = Query(..., description="URL of the PDF to convert")):
    return await _convert_from_url(url)


@app.post("/convert")
async def convert_post(file: Optional[UploadFile] = File(None), url: Optional[str] = None):
    if file:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="File must be a PDF")
        content = await file.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail="File too large (max 50MB)")
        return await _convert_from_bytes(content)
    elif url:
        return await _convert_from_url(url)
    else:
        raise HTTPException(status_code=400, detail="Provide a file or url parameter")


async def _convert_from_bytes(content: bytes) -> dict:
    async with semaphore:
        try:
            pages = await asyncio.wait_for(
                asyncio.to_thread(extract_text_from_pdf, content),
                timeout=REQUEST_TIMEOUT,
            )
            markdown_text = await asyncio.to_thread(convert_to_markdown, pages)
            return {"markdown": markdown_text, "pages": len(pages)}
        except asyncio.TimeoutError:
            raise HTTPException(status_code=408, detail="Processing timed out")
        except Exception as e:
            logger.error(f"PDF extraction failed: {e}", exc_info=True)
            raise HTTPException(status_code=422, detail=f"Failed to extract PDF: {str(e)}")


async def _convert_from_url(url: str) -> dict:
    try:
        content = await fetch_pdf(url)
    except httpx.TimeoutException:
        raise HTTPException(status_code=408, detail="Request to PDF URL timed out")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch PDF: HTTP {e.response.status_code}")
    except Exception as e:
        logger.error(f"URL fetch failed: {e}", exc_info=True)
        raise HTTPException(status_code=502, detail=f"Failed to fetch PDF: {str(e)}")
    return await _convert_from_bytes(content)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
