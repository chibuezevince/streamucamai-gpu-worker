import asyncio
import base64
import json
import logging
import os

import requests
import runpod

from face_swap import FaceSwapPipeline, GpuUnavailableError, requested_device
from stream_handler import StreamHandler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gpu-worker")

STREAM_PORT = 8765
SERVICE_LOG_LEVEL = os.environ.get("STREAMUCAMAI_LOG_LEVEL", "INFO").upper()
logging.getLogger("stream-handler").setLevel(SERVICE_LOG_LEVEL)
logging.getLogger("face-swap").setLevel(SERVICE_LOG_LEVEL)


def download_image(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.content


def resolve_image(payload, url_key, b64_key):
    encoded = payload.get(b64_key)
    if encoded:
        return base64.b64decode(encoded)

    url = payload.get(url_key)
    if not url:
        return None

    return download_image(url)


def connection_url():
    """Public address Runpod exposes for the streamed TCP port."""
    host = os.environ.get("RUNPOD_PUBLIC_IP", "127.0.0.1")
    port = os.environ.get("RUNPOD_TCP_PORT_8765", str(STREAM_PORT))
    return f"ws://{host}:{port}"


def env_seconds(name, default):
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default


async def serve_until_cancelled(pipeline):
    stream = StreamHandler(
        pipeline,
        host="0.0.0.0",
        port=STREAM_PORT,
        startup_grace=env_seconds("STREAMUCAMAI_STARTUP_GRACE_S", 120),
        idle_timeout=env_seconds("STREAMUCAMAI_IDLE_TIMEOUT_S", 60),
        frame_idle_timeout=env_seconds("STREAMUCAMAI_FRAME_IDLE_TIMEOUT_S", 90),
    )
    await stream.start()
    logger.info(
        f"Stream server listening on 0.0.0.0:{STREAM_PORT} "
        f"(startup_grace={stream.startup_grace}s idle_timeout={stream.idle_timeout}s "
        f"frame_idle_timeout={stream.frame_idle_timeout}s)"
    )

    try:
        while stream.running:
            await asyncio.sleep(1)
    finally:
        try:
            await stream.stop()
        except asyncio.CancelledError:
            pass
        pipeline.release()
        logger.info("Stream server stopped and resources released")


async def handler(event):
    payload = event.get("input", {})
    action = payload.get("action")

    if action != "boot":
        return {"status": "error", "message": f"Unknown action: {action}"}

    face_url = payload.get("face_model_url")
    background_url = payload.get("background_url")
    session_id = payload.get("session_id")

    if not face_url and not payload.get("face_model_b64"):
        return {"status": "error", "message": "face_model_url is required"}

    try:
        pipeline = FaceSwapPipeline(models_dir="./models")
        try:
            execution_report = await asyncio.to_thread(pipeline.initialize)
        except GpuUnavailableError as e:
            logger.error(f"Refusing to serve without the requested {requested_device().upper()} device: {e}")
            return {"status": "error", "message": f"GPU unavailable: {e}"}

        logger.info(f"Pipeline ready: {json.dumps(execution_report)}")

        face_bytes = await asyncio.to_thread(resolve_image, payload, "face_model_url", "face_model_b64")

        if not face_bytes:
            return {"status": "error", "message": "face model could not be loaded"}

        pipeline.set_face(face_bytes)
        logger.info("Face model loaded")

        if background_url or payload.get("background_b64"):
            background_bytes = await asyncio.to_thread(resolve_image, payload, "background_url", "background_b64")

            if background_bytes:
                pipeline.set_background(background_bytes)
                logger.info("Background loaded")

        worker_url = connection_url()

        # The handler stays open while serving, so the job stays IN_PROGRESS and
        # the worker stays alive for the whole session. The URL travels as a
        # progress update because output only exists once the handler returns.
        runpod.serverless.progress_update(
            event,
            json.dumps({"status": "ready", "worker_url": worker_url, "session_id": session_id}),
        )
        logger.info(f"Announced stream endpoint {worker_url}")

        await serve_until_cancelled(pipeline)

        return {"status": "stopped", "session_id": session_id}
    except Exception as e:
        logger.error(f"Boot failed: {e}")
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
