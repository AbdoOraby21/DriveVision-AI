
import base64
import json
import shutil
import tempfile
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from model_manager import model_manager, DEVICE, MODEL_INFO
from inference import predict_image, process_video


app = FastAPI(
    title="DriveVision AI API",
    description="CamVid Semantic Segmentation API",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Model-Id",
        "X-Frames-Processed",
        "X-Source-Fps",
        "X-Average-Inference-Ms",
        "X-Processing-Fps",
        "X-Processing-Seconds",
        "X-Video-Width",
        "X-Video-Height",
        "X-Class-Stats"
    ]
)


def image_to_base64(array):
    image = Image.fromarray(
        array.astype(np.uint8)
    )

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


@app.get("/")
def root():
    return {
        "message": "Welcome to DriveVision AI API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "cuda_available": DEVICE.type == "cuda"
    }


@app.get("/api/models")
def get_models():
    return {
        "active_model": model_manager.active_model,
        "models": model_manager.get_models_info()
    }


# ==================== IMAGE SEGMENTATION ====================

@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    model_id: str = Form("exp03")
):
    if model_id not in MODEL_INFO:
        raise HTTPException(
            status_code=400,
            detail="Invalid model_id. Use exp01, exp02 or exp03."
        )

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(contents) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image size must not exceed 15 MB."
            )

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

        result = await run_in_threadpool(
            predict_image,
            image,
            model_id
        )

        return {
            "success": True,
            "model_id": result["model_id"],
            "model_name": MODEL_INFO[model_id]["name"],
            "inference_ms": result["inference_ms"],
            "image_size": {
                "width": 320,
                "height": 240
            },
            "images": {
                "original": image_to_base64(
                    result["original"]
                ),
                "mask": image_to_base64(
                    result["color_mask"]
                ),
                "overlay": image_to_base64(
                    result["overlay"]
                )
            },
            "class_stats": result["class_stats"]
        }

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        await file.close()


# ==================== VIDEO SEGMENTATION ====================

@app.post("/api/predict-video")
async def predict_video(
    file: UploadFile = File(...),
    model_id: str = Form("exp03")
):
    if model_id not in MODEL_INFO:
        raise HTTPException(
            status_code=400,
            detail="Invalid model_id. Use exp01, exp02 or exp03."
        )

    if (
        file.content_type
        and not file.content_type.startswith("video/")
        and file.content_type != "application/octet-stream"
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid video file."
        )

    temp_dir = None

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty."
            )

        if len(contents) > 100 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Video size must not exceed 100 MB."
            )

        temp_dir = tempfile.mkdtemp(
            prefix="drivevision_"
        )

        output_path = Path(temp_dir) / "segmented_video.mp4"

        metadata = await run_in_threadpool(
            process_video,
            contents,
            model_id,
            output_path
        )

        # Encode class statistics for the response headers.
        stats_json = json.dumps(
            metadata["class_stats"],
            ensure_ascii=False
        )

        encoded_stats = base64.urlsafe_b64encode(
            stats_json.encode("utf-8")
        ).decode("ascii")

        headers = {
            "X-Model-Id": metadata["model_id"],
            "X-Frames-Processed": str(
                metadata["frames_processed"]
            ),
            "X-Source-Fps": str(
                metadata["source_fps"]
            ),
            "X-Average-Inference-Ms": str(
                metadata["average_inference_ms"]
            ),
            "X-Processing-Fps": str(
                metadata["processing_fps"]
            ),
            "X-Processing-Seconds": str(
                metadata["processing_seconds"]
            ),
            "X-Video-Width": str(
                metadata["video_width"]
            ),
            "X-Video-Height": str(
                metadata["video_height"]
            ),
            "X-Class-Stats": encoded_stats
        }

        return FileResponse(
            path=str(output_path),
            media_type="video/mp4",
            filename="drivevision_segmented.mp4",
            headers=headers,
            background=BackgroundTask(
                shutil.rmtree,
                temp_dir,
                ignore_errors=True
            )
        )

    except HTTPException:
        if temp_dir:
            shutil.rmtree(
                temp_dir,
                ignore_errors=True
            )
        raise

    except ValueError as error:
        if temp_dir:
            shutil.rmtree(
                temp_dir,
                ignore_errors=True
            )

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        if temp_dir:
            shutil.rmtree(
                temp_dir,
                ignore_errors=True
            )

        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed: {str(error)}"
        )

    finally:
        await file.close()
