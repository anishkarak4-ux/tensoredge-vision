"""
Pydantic v2 Schemas for TensorEdge-Vision API.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
    model_loaded: bool = Field(..., examples=[True])
    engine: str = Field(..., examples=["TensorFlow / TFLite"])
    version: str = Field(..., examples=["1.0.0"])


class DefectBoundingBox(BaseModel):
    xmin: int = Field(..., description="Top-left X coordinate")
    ymin: int = Field(..., description="Top-left Y coordinate")
    xmax: int = Field(..., description="Bottom-right X coordinate")
    ymax: int = Field(..., description="Bottom-right Y coordinate")
    area: int = Field(..., description="Defect contour area in pixels")
    confidence: float = Field(..., description="Peak anomaly intensity inside region")


class InferenceResponse(BaseModel):
    is_anomalous: bool = Field(..., description="True if anomaly_score >= threshold")
    anomaly_score: float = Field(..., description="Predicted frame anomaly score [0.0, 1.0]")
    threshold: float = Field(..., description="Operating decision threshold")
    inference_time_ms: float = Field(..., description="Execution latency in milliseconds")
    defect_bounding_boxes: List[DefectBoundingBox] = Field(default_factory=list)
    heatmap_base64: Optional[str] = Field(None, description="Base64 encoded PNG anomaly heatmap")


class BatchInferenceResponse(BaseModel):
    results: List[InferenceResponse]
    batch_size: int
    total_time_ms: float
    effective_throughput_fps: float


class ModelMetadataResponse(BaseModel):
    model_name: str
    input_shape: List[int]
    total_parameters: int
    quantization: str
    operating_threshold: float
