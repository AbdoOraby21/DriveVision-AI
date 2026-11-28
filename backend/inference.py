
import base64
import csv
import json
import time
import tempfile
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import imageio_ffmpeg

from PIL import Image

from model_manager import model_manager, DEVICE, MODEL_INFO


ROOT_DIR = Path(__file__).resolve().parent.parent
IMAGE_SIZE = (320, 240)

IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)

MAX_VIDEO_FRAMES = 1800
MAX_VIDEO_DURATION = 120


def load_class_metadata():
    """Load the 31 CamVid classes. Void is excluded."""

    csv_path = (
        ROOT_DIR / "dataset" / "raw" / "camvid" / "class_dict.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Class dictionary not found: {csv_path}"
        )

    names = []
    colors = []

    with open(
        csv_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            class_name = row["name"].strip()

            if class_name.lower() == "void":
                continue

            names.append(class_name)

            colors.append([
                int(row["r"].strip()),
                int(row["g"].strip()),
                int(row["b"].strip())
            ])

    if len(names) != 31:
        raise ValueError(
            f"Expected 31 classes, found {len(names)}"
        )

    return names, np.array(colors, dtype=np.uint8)


CLASS_NAMES, CLASS_COLORS = load_class_metadata()


def preprocess_image(image, model_id):
    """Prepare an image using the selected model's preprocessing."""

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    if MODEL_INFO[model_id]["normalized"]:
        image_array = (
            image_array - IMAGENET_MEAN
        ) / IMAGENET_STD

    tensor = torch.from_numpy(image_array)

    tensor = tensor.permute(
        2, 0, 1
    ).unsqueeze(0)

    return tensor.to(DEVICE)


def colorize_mask(mask):
    """Convert class IDs into an RGB segmentation image."""

    color_mask = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8
    )

    valid = (
        (mask >= 0) &
        (mask < len(CLASS_COLORS))
    )

    color_mask[valid] = CLASS_COLORS[
        mask[valid]
    ]

    return color_mask


def create_overlay(original, color_mask, alpha=0.45):
    """Blend the segmentation mask with the original image."""

    original_array = np.asarray(
        original.convert("RGB"),
        dtype=np.float32
    )

    overlay = (
        original_array * (1 - alpha)
        + color_mask.astype(np.float32) * alpha
    )

    return np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)


def predict_image(image, model_id="exp03"):
    """Run semantic segmentation on one image."""

    if model_id not in MODEL_INFO:
        raise ValueError(
            f"Unknown model: {model_id}"
        )

    original = image.convert("RGB").resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    model = model_manager.get_model(model_id)

    input_tensor = preprocess_image(
        original,
        model_id
    )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():
        output = model(input_tensor)

        prediction = torch.argmax(
            output,
            dim=1
        ).squeeze(0)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    inference_ms = (
        time.perf_counter() - start_time
    ) * 1000

    mask = prediction.cpu().numpy().astype(
        np.uint8
    )

    color_mask = colorize_mask(mask)

    overlay = create_overlay(
        original,
        color_mask
    )

    total_pixels = mask.size

    class_stats = []

    for class_id, class_name in enumerate(CLASS_NAMES):

        pixel_count = int(
            np.sum(mask == class_id)
        )

        if pixel_count > 0:
            percentage = (
                pixel_count / total_pixels
            ) * 100

            class_stats.append({
                "class_id": class_id,
                "class_name": class_name,
                "pixel_count": pixel_count,
                "percentage": round(percentage, 2)
            })

    class_stats.sort(
        key=lambda item: item["percentage"],
        reverse=True
    )

    return {
        "model_id": model_id,
        "inference_ms": round(inference_ms, 2),
        "original": np.asarray(original),
        "mask": mask,
        "color_mask": color_mask,
        "overlay": overlay,
        "class_stats": class_stats
    }



def process_video(video_bytes, model_id, output_path):
    """
    Process video using semantic segmentation with:
    - Farneback optical flow
    - Confidence-based temporal smoothing
    - H.264 browser-compatible output
    """

    if model_id not in MODEL_INFO:
        raise ValueError(f"Unknown model: {model_id}")

    input_path = None
    raw_output_path = None

    capture = None
    writer = None

    output_path = Path(output_path)

    # Temporal smoothing settings
    CONFIDENCE_THRESHOLD = 0.78
    SCENE_CHANGE_THRESHOLD = 35.0

    previous_gray = None
    previous_mask = None

    try:
        # ==========================================
        # 1. Save uploaded video
        # ==========================================

        with tempfile.NamedTemporaryFile(
            suffix=".mp4",
            delete=False
        ) as temp_file:
            temp_file.write(video_bytes)
            input_path = temp_file.name

        raw_output_path = str(
            output_path.with_name(
                output_path.stem + "_raw.mp4"
            )
        )

        # ==========================================
        # 2. Open video
        # ==========================================

        capture = cv2.VideoCapture(input_path)

        if not capture.isOpened():
            raise ValueError(
                "Could not open the uploaded video."
            )

        source_fps = capture.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if width <= 0 or height <= 0:
            raise ValueError("Invalid video dimensions.")

        if not source_fps or source_fps <= 0:
            source_fps = 25.0

        duration = (
            total_frames / source_fps
            if total_frames > 0 else 0
        )

        if duration > MAX_VIDEO_DURATION:
            raise ValueError(
                f"Video duration must not exceed "
                f"{MAX_VIDEO_DURATION} seconds."
            )

        if total_frames > MAX_VIDEO_FRAMES:
            raise ValueError(
                f"Video must not exceed "
                f"{MAX_VIDEO_FRAMES} frames."
            )

        # ==========================================
        # 3. Initialize writer and model
        # ==========================================

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            raw_output_path,
            fourcc,
            source_fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError(
                "Could not initialize the output video writer."
            )

        model = model_manager.get_model(model_id)

        model.eval()

        frame_count = 0
        total_inference_ms = 0.0

        aggregate_pixels = np.zeros(
            len(CLASS_NAMES),
            dtype=np.int64
        )

        processing_start = time.perf_counter()

        # ==========================================
        # 4. Process frames
        # ==========================================

        while True:

            success, frame = capture.read()

            if not success:
                break

            # BGR -> RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Resize exactly like the training pipeline.
            resized_rgb = cv2.resize(
                rgb_frame,
                IMAGE_SIZE,
                interpolation=cv2.INTER_LINEAR
            )

            pil_image = Image.fromarray(resized_rgb)

            # Prepare model input.
            input_tensor = preprocess_image(
                pil_image,
                model_id
            )

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            inference_start = time.perf_counter()

            with torch.inference_mode():

                output = model(input_tensor)

                probabilities = torch.softmax(
                    output,
                    dim=1
                )

                confidence, prediction = torch.max(
                    probabilities,
                    dim=1
                )

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            inference_ms = (
                time.perf_counter() - inference_start
            ) * 1000

            current_mask = (
                prediction.squeeze(0)
                .cpu()
                .numpy()
                .astype(np.uint8)
            )

            confidence_map = (
                confidence.squeeze(0)
                .cpu()
                .numpy()
            )

            # ======================================
            # 5. Optical Flow + Temporal Smoothing
            # ======================================

            current_gray = cv2.cvtColor(
                resized_rgb,
                cv2.COLOR_RGB2GRAY
            )

            if (
                previous_gray is not None
                and previous_mask is not None
            ):

                # Detect sudden scene changes.
                frame_difference = np.mean(
                    cv2.absdiff(
                        current_gray,
                        previous_gray
                    )
                )

                if frame_difference < SCENE_CHANGE_THRESHOLD:

                    # Calculate backward optical flow:
                    # Current frame -> Previous frame.
                    flow = cv2.calcOpticalFlowFarneback(
                        current_gray,
                        previous_gray,
                        None,
                        0.5,
                        3,
                        15,
                        3,
                        5,
                        1.2,
                        0
                    )

                    h, w = current_gray.shape

                    grid_x, grid_y = np.meshgrid(
                        np.arange(w, dtype=np.float32),
                        np.arange(h, dtype=np.float32)
                    )

                    map_x = (
                        grid_x + flow[:, :, 0]
                    )

                    map_y = (
                        grid_y + flow[:, :, 1]
                    )

                    # Warp previous mask into current frame.
                    warped_previous_mask = cv2.remap(
                        previous_mask,
                        map_x,
                        map_y,
                        interpolation=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=255
                    )

                    # Keep previous prediction only when:
                    # 1. Current prediction disagrees.
                    # 2. Current confidence is low.
                    # 3. Warped previous prediction is valid.

                    disagreement = (
                        current_mask != warped_previous_mask
                    )

                    low_confidence = (
                        confidence_map < CONFIDENCE_THRESHOLD
                    )

                    valid_previous = (
                        warped_previous_mask < len(CLASS_NAMES)
                    )

                    use_previous = (
                        disagreement
                        & low_confidence
                        & valid_previous
                    )

                    current_mask[use_previous] = (
                        warped_previous_mask[use_previous]
                    )

            # Save the smoothed result for next frame.
            previous_gray = current_gray.copy()
            previous_mask = current_mask.copy()

            # ======================================
            # 6. Create segmentation overlay
            # ======================================

            color_mask = colorize_mask(current_mask)

            overlay = create_overlay(
                pil_image,
                color_mask,
                alpha=0.45
            )

            # Resize to original video dimensions.
            overlay = cv2.resize(
                overlay,
                (width, height),
                interpolation=cv2.INTER_LINEAR
            )

            output_frame = cv2.cvtColor(
                overlay,
                cv2.COLOR_RGB2BGR
            )

            writer.write(output_frame)

            total_inference_ms += inference_ms

            # Aggregate smoothed predictions.
            for class_id in range(len(CLASS_NAMES)):

                aggregate_pixels[class_id] += (
                    np.count_nonzero(
                        current_mask == class_id
                    )
                )

            frame_count += 1

            if frame_count >= MAX_VIDEO_FRAMES:
                break

        processing_seconds = (
            time.perf_counter() - processing_start
        )

        if frame_count == 0:
            raise ValueError(
                "No readable frames found in the uploaded video."
            )

        # ==========================================
        # 7. Release OpenCV resources
        # ==========================================

        capture.release()
        capture = None

        writer.release()
        writer = None

        # ==========================================
        # 8. Convert MP4V to H.264
        # ==========================================

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        ffmpeg_command = [
            ffmpeg_exe,
            "-y",

            "-i", raw_output_path,
            "-i", input_path,

            "-map", "0:v:0",
            "-map", "1:a:0?",

            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",

            "-c:a", "aac",
            "-b:a", "128k",

            "-movflags", "+faststart",
            "-shortest",

            str(output_path)
        ]

        conversion = subprocess.run(
            ffmpeg_command,
            capture_output=True,
            text=True,
            timeout=180
        )

        if conversion.returncode != 0:
            raise RuntimeError(
                "FFmpeg conversion failed: "
                + conversion.stderr[-2000:]
            )

        if (
            not output_path.exists()
            or output_path.stat().st_size == 0
        ):
            raise RuntimeError(
                "FFmpeg did not produce a valid output video."
            )

        # ==========================================
        # 9. Calculate class statistics
        # ==========================================

        total_pixels = int(aggregate_pixels.sum())

        class_stats = []

        for class_id, class_name in enumerate(CLASS_NAMES):

            pixel_count = int(
                aggregate_pixels[class_id]
            )

            if pixel_count > 0:

                class_stats.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "pixel_count": pixel_count,
                    "percentage": round(
                        pixel_count / total_pixels * 100,
                        2
                    )
                })

        class_stats.sort(
            key=lambda item: item["percentage"],
            reverse=True
        )

        # ==========================================
        # 10. Performance metrics
        # ==========================================

        average_inference_ms = (
            total_inference_ms / frame_count
        )

        processing_fps = (
            frame_count / processing_seconds
            if processing_seconds > 0 else 0
        )

        # ==========================================
        # 11. Return metadata
        # ==========================================

        return {
            "model_id": model_id,
            "frames_processed": frame_count,
            "source_fps": round(source_fps, 2),
            "average_inference_ms": round(
                average_inference_ms,
                2
            ),
            "processing_fps": round(
                processing_fps,
                2
            ),
            "processing_seconds": round(
                processing_seconds,
                2
            ),
            "video_width": width,
            "video_height": height,
            "class_stats": class_stats
        }

    finally:

        if capture is not None:
            capture.release()

        if writer is not None:
            writer.release()

        for temp_path in [
            input_path,
            raw_output_path
        ]:

            if (
                temp_path
                and Path(temp_path).exists()
            ):
                Path(temp_path).unlink(
                    missing_ok=True
                )
