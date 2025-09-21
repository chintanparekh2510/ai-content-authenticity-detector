"""
FastAPI REST API Server for AI Content Authenticity Detector.
Provides programmatic access to content analysis capabilities.
"""

import os
import asyncio
import tempfile
import mimetypes
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import logging
import time
import base64
from io import BytesIO

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import uvicorn

# Add src to path
import sys
sys.path.append('src')

from src.authenticity_detector import AuthenticityDetector, DetectionResult
from src.utils.config import Config
from src.utils.logger import setup_logger

# Setup logging
logger = setup_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Content Authenticity Detector API",
    description="Advanced API for detecting AI-generated content across text, images, and audio",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)

# Global detector instance
detector = None

# Request/Response models
class TextAnalysisRequest(BaseModel):
    content: str = Field(..., description="Text content to analyze", min_length=10)
    detailed: bool = Field(True, description="Include detailed analysis")
    use_ensemble: bool = Field(True, description="Use ensemble detection")

class ImageAnalysisRequest(BaseModel):
    image_data: str = Field(..., description="Base64 encoded image data")
    format: str = Field("jpg", description="Image format (jpg, png, etc.)")
    detailed: bool = Field(True, description="Include detailed analysis")
    use_ensemble: bool = Field(True, description="Use ensemble detection")

class AudioAnalysisRequest(BaseModel):
    audio_data: str = Field(..., description="Base64 encoded audio data")
    format: str = Field("wav", description="Audio format (wav, mp3, etc.)")
    detailed: bool = Field(True, description="Include detailed analysis")
    use_ensemble: bool = Field(True, description="Use ensemble detection")

class BatchAnalysisItem(BaseModel):
    content: str = Field(..., description="Content to analyze (text or base64 data)")
    content_type: str = Field(..., description="Type of content (text, image, audio)")
    format: Optional[str] = Field(None, description="Format for binary data")
    detailed: bool = Field(True, description="Include detailed analysis")

class BatchAnalysisRequest(BaseModel):
    items: List[BatchAnalysisItem] = Field(..., description="List of items to analyze")
    max_concurrent: int = Field(5, description="Maximum concurrent analyses", ge=1, le=10)

class AnalysisResponse(BaseModel):
    success: bool
    authenticity_score: float = Field(..., description="Authenticity score (0-1, higher = more authentic)")
    confidence: float = Field(..., description="Confidence level (0-1)")
    risk_level: str = Field(..., description="Risk assessment (LOW, MEDIUM, HIGH, CRITICAL)")
    is_authentic: bool = Field(..., description="Whether content is likely authentic")
    analysis_time: float = Field(..., description="Processing time in seconds")
    content_type: str = Field(..., description="Type of analyzed content")
    model_results: Dict[str, Any] = Field(..., description="Individual model results")
    detailed_analysis: Optional[Dict[str, Any]] = Field(None, description="Detailed analysis breakdown")
    metadata: Dict[str, Any] = Field(..., description="Analysis metadata")

class BatchAnalysisResponse(BaseModel):
    success: bool
    total_items: int
    results: List[AnalysisResponse]
    summary: Dict[str, Any]
    processing_time: float


@app.on_event("startup")
async def startup_event():
    """Initialize the detector on startup."""
    global detector
    try:
        detector = AuthenticityDetector()
        logger.info("AI Content Authenticity Detector API started successfully")
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("AI Content Authenticity Detector API shutting down")


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API token (optional security)."""
    # For demo purposes, we'll skip token verification
    # In production, implement proper token validation
    return True


def detection_result_to_response(result: DetectionResult) -> AnalysisResponse:
    """Convert DetectionResult to API response."""
    return AnalysisResponse(
        success=True,
        authenticity_score=result.authenticity_score,
        confidence=result.confidence,
        risk_level=result.risk_level,
        is_authentic=result.is_authentic,
        analysis_time=result.analysis_time,
        content_type=result.content_type,
        model_results=result.model_results,
        detailed_analysis=result.detailed_analysis,
        metadata=result.metadata
    )


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "AI Content Authenticity Detector API",
        "version": "1.0.0",
        "description": "Advanced API for detecting AI-generated content",
        "endpoints": {
            "text": "/api/v1/analyze/text",
            "image": "/api/v1/analyze/image",
            "audio": "/api/v1/analyze/audio",
            "batch": "/api/v1/analyze/batch",
            "upload": "/api/v1/analyze/upload",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "detector_ready": detector is not None
    }


@app.post("/api/v1/analyze/text", response_model=AnalysisResponse)
async def analyze_text(
    request: TextAnalysisRequest,
    background_tasks: BackgroundTasks,
    authorized: bool = Depends(verify_token)
):
    """Analyze text content for AI generation."""
    try:
        result = await detector.analyze_content(
            content=request.content,
            content_type="text",
            detailed=request.detailed,
            use_ensemble=request.use_ensemble
        )
        
        return detection_result_to_response(result)
        
    except Exception as e:
        logger.error(f"Error analyzing text: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/api/v1/analyze/image", response_model=AnalysisResponse)
async def analyze_image(
    request: ImageAnalysisRequest,
    background_tasks: BackgroundTasks,
    authorized: bool = Depends(verify_token)
):
    """Analyze image content for AI generation."""
    try:
        # Decode base64 image data
        try:
            image_bytes = base64.b64decode(request.image_data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {str(e)}")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{request.format}") as tmp_file:
            tmp_file.write(image_bytes)
            tmp_file_path = tmp_file.name
        
        try:
            result = await detector.analyze_content(
                content=tmp_file_path,
                content_type="image",
                detailed=request.detailed,
                use_ensemble=request.use_ensemble
            )
            
            return detection_result_to_response(result)
            
        finally:
            # Clean up temporary file
            os.unlink(tmp_file_path)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing image: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/api/v1/analyze/audio", response_model=AnalysisResponse)
async def analyze_audio(
    request: AudioAnalysisRequest,
    background_tasks: BackgroundTasks,
    authorized: bool = Depends(verify_token)
):
    """Analyze audio content for AI generation."""
    try:
        # Decode base64 audio data
        try:
            audio_bytes = base64.b64decode(request.audio_data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio data: {str(e)}")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{request.format}") as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_file_path = tmp_file.name
        
        try:
            result = await detector.analyze_content(
                content=tmp_file_path,
                content_type="audio",
                detailed=request.detailed,
                use_ensemble=request.use_ensemble
            )
            
            return detection_result_to_response(result)
            
        finally:
            # Clean up temporary file
            os.unlink(tmp_file_path)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing audio: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/api/v1/analyze/upload", response_model=AnalysisResponse)
async def analyze_upload(
    file: UploadFile = File(...),
    detailed: bool = Form(True),
    use_ensemble: bool = Form(True),
    authorized: bool = Depends(verify_token)
):
    """Analyze uploaded file content."""
    try:
        # Determine content type from file
        content_type = determine_content_type(file.filename, file.content_type)
        
        if content_type == "unknown":
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        try:
            if content_type == "text":
                # For text files, read content directly
                text_content = content.decode('utf-8')
                result = await detector.analyze_content(
                    content=text_content,
                    content_type="text",
                    detailed=detailed,
                    use_ensemble=use_ensemble
                )
            else:
                # For binary files, use file path
                result = await detector.analyze_content(
                    content=tmp_file_path,
                    content_type=content_type,
                    detailed=detailed,
                    use_ensemble=use_ensemble
                )
            
            return detection_result_to_response(result)
            
        finally:
            # Clean up temporary file
            os.unlink(tmp_file_path)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing upload: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/api/v1/analyze/batch", response_model=BatchAnalysisResponse)
async def analyze_batch(
    request: BatchAnalysisRequest,
    background_tasks: BackgroundTasks,
    authorized: bool = Depends(verify_token)
):
    """Analyze multiple content items in batch."""
    try:
        start_time = time.time()
        
        # Prepare batch items
        batch_items = []
        temp_files = []
        
        for item in request.items:
            if item.content_type == "text":
                batch_items.append({
                    "content": item.content,
                    "type": "text",
                    "detailed": item.detailed,
                    "use_ensemble": True
                })
            else:
                # Decode base64 data and create temp file
                try:
                    data_bytes = base64.b64decode(item.content)
                except Exception as e:
                    raise HTTPException(status_code=400, detail=f"Invalid base64 data: {str(e)}")
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{item.format or 'bin'}") as tmp_file:
                    tmp_file.write(data_bytes)
                    temp_files.append(tmp_file.name)
                    
                    batch_items.append({
                        "content": tmp_file.name,
                        "type": item.content_type,
                        "detailed": item.detailed,
                        "use_ensemble": True
                    })
        
        try:
            # Run batch analysis
            results = await detector.batch_analyze(batch_items, request.max_concurrent)
            
            # Convert results
            response_results = [detection_result_to_response(result) for result in results]
            
            # Calculate summary
            authentic_count = sum(1 for r in results if r.is_authentic)
            total_time = time.time() - start_time
            
            summary = {
                "total_analyzed": len(results),
                "authentic_count": authentic_count,
                "suspicious_count": len(results) - authentic_count,
                "average_score": sum(r.authenticity_score for r in results) / len(results) if results else 0,
                "average_confidence": sum(r.confidence for r in results) / len(results) if results else 0
            }
            
            return BatchAnalysisResponse(
                success=True,
                total_items=len(results),
                results=response_results,
                summary=summary,
                processing_time=total_time
            )
            
        finally:
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except:
                    pass
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in batch analysis: {e}")
        raise HTTPException(status_code=500, detail=f"Batch analysis failed: {str(e)}")


@app.get("/api/v1/stats")
async def get_stats(authorized: bool = Depends(verify_token)):
    """Get detector statistics."""
    try:
        stats = detector.get_statistics()
        return {
            "success": True,
            "statistics": stats
        }
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get statistics: {str(e)}")


@app.post("/api/v1/export")
async def export_results(
    results_data: List[Dict[str, Any]],
    format: str = "json",
    authorized: bool = Depends(verify_token)
):
    """Export analysis results in specified format."""
    try:
        # Convert dict results back to DetectionResult objects
        detection_results = []
        for data in results_data:
            result = DetectionResult(
                content_type=data.get("content_type", "unknown"),
                authenticity_score=data.get("authenticity_score", 0.5),
                confidence=data.get("confidence", 0.0),
                analysis_time=data.get("analysis_time", 0.0),
                detailed_analysis=data.get("detailed_analysis", {}),
                model_results=data.get("model_results", {}),
                metadata=data.get("metadata", {})
            )
            detection_results.append(result)
        
        # Export results
        exported_data = detector.export_results(detection_results, format)
        
        # Return appropriate response
        if format.lower() == "json":
            return JSONResponse(content={"success": True, "data": exported_data})
        elif format.lower() == "csv":
            return JSONResponse(content={"success": True, "data": exported_data})
        else:
            raise HTTPException(status_code=400, detail="Unsupported export format")
        
    except Exception as e:
        logger.error(f"Error exporting results: {e}")
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")


def determine_content_type(filename: str, content_type: str) -> str:
    """Determine content type from filename and MIME type."""
    if not filename:
        return "unknown"
    
    ext = filename.lower().split('.')[-1]
    
    # Text files
    if ext in ['txt', 'md', 'doc', 'docx'] or content_type.startswith('text/'):
        return "text"
    
    # Image files
    elif ext in ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'gif'] or content_type.startswith('image/'):
        return "image"
    
    # Audio files
    elif ext in ['wav', 'mp3', 'flac', 'm4a', 'ogg'] or content_type.startswith('audio/'):
        return "audio"
    
    # Video files (treated as video for now)
    elif ext in ['mp4', 'avi', 'mov', 'mkv'] or content_type.startswith('video/'):
        return "video"
    
    else:
        return "unknown"


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "status_code": 500
        }
    )


if __name__ == "__main__":
    # Configuration
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    workers = int(os.getenv("API_WORKERS", "1"))
    
    # Run server
    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        workers=workers,
        reload=False,
        log_level="info"
    )
