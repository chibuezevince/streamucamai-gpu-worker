import argparse
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np

from face_swap import FaceSwapPipeline


def summarize(values):
    if not values:
        return None

    ordered = sorted(values)

    return {
        "median_ms": round(statistics.median(ordered), 1),
        "p95_ms": round(ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))], 1),
        "mean_ms": round(statistics.fmean(ordered), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure per-frame face swap time on the device the pipeline actually uses")
    parser.add_argument("--face", required=True, help="Image containing the source face")
    parser.add_argument("--frame", required=True, help="Frame image used as the webcam input")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--jpeg-quality", type=int, default=80, help="0-100, like the browser")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--models-dir", default="./models")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    if args.device == "cpu":
        os.environ["STREAMUCAMAI_DEVICE"] = "cpu"

    started = time.monotonic()

    try:
        pipeline = FaceSwapPipeline(models_dir=args.models_dir)
        execution_report = pipeline.initialize()
    except Exception as error:
        sys.exit(f"pipeline failed to initialize on {args.device}: {type(error).__name__}: {error}")

    init_ms = round((time.monotonic() - started) * 1000)

    print(json.dumps({"init_ms": init_ms, "execution": execution_report}, indent=2))

    with open(args.face, "rb") as handle:
        pipeline.set_face(handle.read())

    frame = cv2.imread(args.frame, cv2.IMREAD_COLOR)
    if frame is None:
        sys.exit(f"could not read frame image {args.frame}")

    frame = cv2.resize(frame, (args.width, args.height))
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])

    if not ok:
        sys.exit("could not encode benchmark frame")

    frame_bytes = encoded.tobytes()

    for _ in range(args.warmup):
        pipeline.process_frame_timed(frame_bytes)

    samples = []

    for _ in range(args.frames):
        _, timings = pipeline.process_frame_timed(frame_bytes)
        samples.append(timings)

    stage_keys = [key for key in samples[0] if key != "faces"]
    swapped_frames = sum(1 for sample in samples if sample.get("faces", 0) > 0)

    report = {
        "device": execution_report["requested_device"],
        "swapper_providers": execution_report["swapper"],
        "analyzer_providers": execution_report["analyzer"],
        "resolution": f"{args.width}x{args.height}",
        "jpeg_quality": args.jpeg_quality,
        "input_bytes": len(frame_bytes),
        "frames": len(samples),
        "frames_with_face_swapped": swapped_frames,
        "fps_from_median_total": round(1000 / statistics.median(s["total_ms"] for s in samples), 2),
        "stages": {key: summarize([s[key] for s in samples]) for key in stage_keys},
    }

    print(json.dumps(report, indent=2))

    if swapped_frames == 0:
        sys.exit("WARNING: no face was detected in the benchmark frame, swap time was not measured")


if __name__ == "__main__":
    main()
