import json
import asyncio
import logging
import struct
import time
import requests
import websockets
from face_swap import FaceSwapPipeline

logger = logging.getLogger("stream-handler")

FRAME_ID_BYTES = 4
TIMING_LOG_FIRST_FRAMES = 30
STATS_LOG_INTERVAL_S = 5.0


def pack_timed_frame(frame_id, image, timings):
    header = json.dumps(timings, separators=(",", ":")).encode("utf-8")

    return pack_frame(frame_id, struct.pack(">I", len(header)) + header + image)


class StageStats:
    def __init__(self):
        self.samples = []

    def add(self, timings, queue_wait_ms):
        self.samples.append((timings, queue_wait_ms))

    def summary(self):
        if not self.samples:
            return {"frames": 0}

        def stats(values):
            ordered = sorted(values)
            return {
                "median_ms": round(ordered[len(ordered) // 2], 1),
                "p95_ms": round(ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))], 1),
            }

        keys = ("decode_ms", "detect_ms", "swap_ms", "encode_ms", "total_ms")
        report = {key: stats([sample[key] for sample, _ in self.samples]) for key in keys}
        report["queue_ms"] = stats([queue for _, queue in self.samples])
        report["frames"] = len(self.samples)
        self.samples = []
        return report


def unpack_frame(data):
    if len(data) < FRAME_ID_BYTES:
        return None, data

    frame_id = struct.unpack(">I", data[:FRAME_ID_BYTES])[0]

    return frame_id, data[FRAME_ID_BYTES:]


def pack_frame(frame_id, payload=b""):
    return struct.pack(">I", frame_id) + payload


class LatestFrameMailbox:
    def __init__(self, websocket):
        self._websocket = websocket
        self._item = None
        self._event = asyncio.Event()

    async def put_latest(self, item):
        replaced_id = self._item[0] if self._item is not None else None
        self._item = item
        self._event.set()

        if replaced_id is not None:
            try:
                await self._websocket.send(pack_frame(replaced_id))
            except Exception:
                logger.warning("Could not acknowledge a dropped frame")

    async def get(self):
        while True:
            await self._event.wait()

            if self._item is not None:
                item = self._item
                self._item = None
                self._event.clear()
                return item

            self._event.clear()


def idle_shutdown_reason(now, started_at, saw_client, last_client_left_at, last_frame_at, has_connections, startup_grace, idle_timeout, frame_idle_timeout):
    """Decide why this worker should stop serving, or None to keep going.

    Kept as a pure function so the billing protection can be tested directly
    instead of by waiting on wall-clock sleeps.
    """
    if has_connections:
        if last_frame_at is not None and now - last_frame_at > frame_idle_timeout:
            return "connected client stopped sending frames"
        return None

    if not saw_client:
        if started_at is not None and now - started_at > startup_grace:
            return "no client connected within the grace period"
        return None

    if last_client_left_at is not None and now - last_client_left_at > idle_timeout:
        return "all clients disconnected"

    return None


class StreamHandler:
    def __init__(self, pipeline: FaceSwapPipeline, host="0.0.0.0", port=8765, startup_grace=120, idle_timeout=60, frame_idle_timeout=90):
        self.pipeline = pipeline
        self.host = host
        self.port = port
        self.startup_grace = startup_grace
        self.idle_timeout = idle_timeout
        self.frame_idle_timeout = frame_idle_timeout
        self.server = None
        self.active_connections = set()
        self.running = False
        self.started_at = None
        self.last_client_left_at = None
        self.last_frame_at = None
        self.saw_client = False
        self._watcher = None

    async def start(self):
        self.running = True
        self.started_at = time.monotonic()
        self.server = await websockets.serve(
            self._handle_connection,
            self.host,
            self.port,
            max_size=10 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=10,
        )
        self._watcher = asyncio.create_task(self._watch_idle())
        logger.info(f"WebSocket server started on {self.host}:{self.port}")

    async def _watch_idle(self):
        while self.running:
            await asyncio.sleep(5)

            reason = idle_shutdown_reason(
                time.monotonic(),
                self.started_at,
                self.saw_client,
                self.last_client_left_at,
                self.last_frame_at,
                bool(self.active_connections),
                self.startup_grace,
                self.idle_timeout,
                self.frame_idle_timeout,
            )

            if reason:
                logger.info(f"{reason}; shutting down to stop billing")
                self.running = False

    async def stop(self):
        self.running = False

        if self._watcher:
            self._watcher.cancel()
            self._watcher = None

        for connection in list(self.active_connections):
            await connection.close()
        self.active_connections.clear()
        if self.server:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        logger.info("WebSocket server stopped")

    async def _handle_connection(self, websocket):
        self.active_connections.add(websocket)
        self.saw_client = True
        self.last_frame_at = time.monotonic()
        logger.info(f"Client connected. Active connections: {len(self.active_connections)}")

        mailbox = LatestFrameMailbox(websocket)
        processor = asyncio.create_task(self._process_frames(websocket, mailbox))

        try:
            async for message in websocket:
                if not self.running:
                    break

                if isinstance(message, bytes):
                    frame_id, payload = unpack_frame(message)

                    if frame_id is None:
                        continue

                    self.last_frame_at = time.monotonic()
                    await mailbox.put_latest((frame_id, payload, time.monotonic()))
                elif isinstance(message, str):
                    await self._handle_command(websocket, message)
        except websockets.exceptions.ConnectionClosed:
            logger.info("Client disconnected")
        except Exception as e:
            logger.error(f"Connection error: {e}")
        finally:
            processor.cancel()

            try:
                await processor
            except (asyncio.CancelledError, Exception):
                pass

            self.active_connections.discard(websocket)

            if not self.active_connections:
                self.last_client_left_at = time.monotonic()

            logger.info(f"Connection cleaned up. Active connections: {len(self.active_connections)}")

    async def _process_frames(self, websocket, mailbox):
        processed = 0
        stage_stats = StageStats()
        stats_started_at = time.monotonic()

        while True:
            frame_id, payload, enqueued_at = await mailbox.get()
            queue_wait_ms = round((time.monotonic() - enqueued_at) * 1000)

            try:
                image, timings = await asyncio.to_thread(self.pipeline.process_frame_timed, payload)
                await websocket.send(pack_timed_frame(frame_id, image, timings))
                processed += 1
                stage_stats.add(timings, queue_wait_ms)

                if processed <= TIMING_LOG_FIRST_FRAMES or logger.isEnabledFor(logging.DEBUG):
                    logger.info(
                        "frame=%s queue=%sms decode=%sms detect=%sms swap=%sms encode=%sms total=%sms faces=%s",
                        frame_id, queue_wait_ms, timings["decode_ms"], timings["detect_ms"],
                        timings["swap_ms"], timings["encode_ms"], timings["total_ms"], timings.get("faces"),
                    )

                if time.monotonic() - stats_started_at >= STATS_LOG_INTERVAL_S:
                    elapsed = time.monotonic() - stats_started_at
                    summary = stage_stats.summary()
                    summary["fps"] = round(summary["frames"] / elapsed, 1)
                    logger.info("stream stats %s", json.dumps(summary))
                    stats_started_at = time.monotonic()
            except Exception as e:
                logger.error(f"Frame processing error: {e}")

                try:
                    await websocket.send(pack_frame(frame_id, payload))
                except Exception:
                    logger.error("Could not return the original frame to the client")

    async def _handle_command(self, websocket, message):
        try:
            data = json.loads(message)
            action = data.get("action")

            if action == "swap_face":
                await self._handle_swap_face(websocket, data)
            elif action == "swap_background":
                await self._handle_swap_background(websocket, data)
            else:
                logger.warning(f"Unknown command: {action}")
        except json.JSONDecodeError:
            logger.warning("Received invalid JSON command")
        except Exception as e:
            logger.error(f"Command handling error: {e}")

    async def _handle_swap_face(self, websocket, data):
        face_url = data.get("url")
        if not face_url:
            logger.warning("swap_face command missing url")
            return

        try:
            response = requests.get(face_url, timeout=15)
            response.raise_for_status()
            self.pipeline.set_face(response.content)
            await websocket.send(json.dumps({"status": "face_swapped"}))
            logger.info("Face swapped successfully")
        except Exception as e:
            logger.error(f"Face swap failed: {e}")
            await websocket.send(json.dumps({"status": "error", "message": str(e)}))

    async def _handle_swap_background(self, websocket, data):
        background_url = data.get("url")
        if not background_url:
            logger.warning("swap_background command missing url")
            return

        try:
            response = requests.get(background_url, timeout=15)
            response.raise_for_status()
            self.pipeline.set_background(response.content)
            await websocket.send(json.dumps({"status": "background_swapped"}))
            logger.info("Background swapped successfully")
        except Exception as e:
            logger.error(f"Background swap failed: {e}")
            await websocket.send(json.dumps({"status": "error", "message": str(e)}))

    def get_connection_count(self):
        return len(self.active_connections)
