import json
import asyncio
import logging
import time
import requests
import websockets
from face_swap import FaceSwapPipeline

logger = logging.getLogger("stream-handler")


class StreamHandler:
    def __init__(self, pipeline: FaceSwapPipeline, host="0.0.0.0", port=8765, startup_grace=120, idle_timeout=60):
        self.pipeline = pipeline
        self.host = host
        self.port = port
        self.startup_grace = startup_grace
        self.idle_timeout = idle_timeout
        self.server = None
        self.active_connections = set()
        self.running = False
        self.started_at = None
        self.last_client_left_at = None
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

            if self.active_connections:
                continue

            if not self.saw_client:
                if time.monotonic() - self.started_at > self.startup_grace:
                    logger.info("No client connected within the grace period; shutting down")
                    self.running = False
                continue

            if self.last_client_left_at and time.monotonic() - self.last_client_left_at > self.idle_timeout:
                logger.info("All clients disconnected; shutting down")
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
        logger.info(f"Client connected. Active connections: {len(self.active_connections)}")

        try:
            async for message in websocket:
                if not self.running:
                    break

                if isinstance(message, bytes):
                    await self._handle_frame(websocket, message)
                elif isinstance(message, str):
                    await self._handle_command(websocket, message)
        except websockets.exceptions.ConnectionClosed:
            logger.info("Client disconnected")
        except Exception as e:
            logger.error(f"Connection error: {e}")
        finally:
            self.active_connections.discard(websocket)

            if not self.active_connections:
                self.last_client_left_at = time.monotonic()

            logger.info(f"Connection cleaned up. Active connections: {len(self.active_connections)}")

    async def _handle_frame(self, websocket, frame_bytes):
        try:
            swapped_frame = await asyncio.to_thread(self.pipeline.process_frame, frame_bytes)
            await websocket.send(swapped_frame)
        except Exception as e:
            logger.error(f"Frame processing error: {e}")

            try:
                await websocket.send(frame_bytes)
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
