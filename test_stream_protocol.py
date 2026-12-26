import json
import asyncio
import struct
import sys
import types

fake_face_swap = types.ModuleType("face_swap")


class FaceSwapPipeline:
    pass


fake_face_swap.FaceSwapPipeline = FaceSwapPipeline
sys.modules["face_swap"] = fake_face_swap

# Stubbed so the protocol and billing-protection tests run on any plain Python,
# not only inside the worker image.
fake_requests = types.ModuleType("requests")
sys.modules["requests"] = fake_requests

fake_websockets = types.ModuleType("websockets")
fake_websockets_exceptions = types.ModuleType("websockets.exceptions")


class ConnectionClosed(Exception):
    pass


fake_websockets_exceptions.ConnectionClosed = ConnectionClosed
fake_websockets.exceptions = fake_websockets_exceptions
fake_websockets.serve = None
sys.modules["websockets"] = fake_websockets
sys.modules["websockets.exceptions"] = fake_websockets_exceptions

sys.path.insert(0, ".")

import stream_handler
from stream_handler import LatestFrameMailbox, StageStats, idle_shutdown_reason, pack_frame, pack_timed_frame, unpack_frame


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(data)


def test_pack_unpack_roundtrip():
    frame_id = 4294967295
    payload = b"\xff\xd8jpeg-bytes-here"

    packed = pack_frame(frame_id, payload)
    assert packed[:4] == struct.pack(">I", frame_id)

    unpacked_id, unpacked_payload = unpack_frame(packed)
    assert unpacked_id == frame_id, f"expected {frame_id}, got {unpacked_id}"
    assert unpacked_payload == payload


def test_unpack_rejects_short_frames():
    frame_id, payload = unpack_frame(b"\x00\x01")
    assert frame_id is None
    assert payload == b"\x00\x01"


async def test_mailbox_keeps_only_the_newest_frame():
    socket = FakeSocket()
    mailbox = LatestFrameMailbox(socket)

    await mailbox.put_latest((1, b"first", 0.0))
    await mailbox.put_latest((2, b"second", 0.0))

    assert len(socket.sent) == 1, "the replaced frame must be acknowledged"
    replaced_id, empty_payload = unpack_frame(socket.sent[0])
    assert replaced_id == 1, f"expected dropped ack for frame 1, got {replaced_id}"
    assert empty_payload == b"", "a dropped frame carries no image"

    frame_id, payload, _ = await mailbox.get()
    assert frame_id == 2
    assert payload == b"second"


async def test_mailbox_never_accumulates():
    socket = FakeSocket()
    mailbox = LatestFrameMailbox(socket)

    for index in range(50):
        await mailbox.put_latest((index, b"x", 0.0))

    assert mailbox._item is not None, "exactly one frame must be pending"
    assert mailbox._item[0] == 49, "the newest frame must win"
    assert len(socket.sent) == 49, "every replaced frame must be acknowledged"

    frame_id, _, _ = await mailbox.get()
    assert frame_id == 49
    assert mailbox._item is None, "mailbox must be empty after get"


async def test_mailbox_delivers_every_frame_when_consumed_promptly():
    socket = FakeSocket()
    mailbox = LatestFrameMailbox(socket)

    received = []

    async def consumer():
        while True:
            frame_id, payload, _ = await mailbox.get()
            received.append(frame_id)

    consumer_task = asyncio.create_task(consumer())

    for index in range(10):
        await mailbox.put_latest((index, b"x", 0.0))
        await asyncio.sleep(0)

    await asyncio.sleep(0.01)
    consumer_task.cancel()

    assert received == list(range(10)), f"expected every frame, got {received}"
    assert len(socket.sent) == 0, "nothing should have been dropped"


def test_timed_frame_roundtrip():
    timings = {"decode_ms": 1.2, "detect_ms": 8.4, "swap_ms": 14.1, "encode_ms": 2.0, "total_ms": 25.7, "faces": 1}
    image = b"\xff\xd8\xff\xe0jpeg-image"

    packed = pack_timed_frame(77, image, timings)
    frame_id, payload = unpack_frame(packed)

    assert frame_id == 77
    header_length = struct.unpack(">I", payload[:4])[0]
    decoded = json.loads(payload[4:4 + header_length].decode("utf-8"))
    body = payload[4 + header_length:]

    assert decoded == timings
    assert body == image


def test_stage_stats_summarize_percentiles():
    stats = StageStats()

    for index in range(1, 21):
        stats.add(
            {"decode_ms": 1.0, "detect_ms": float(index), "swap_ms": 10.0, "encode_ms": 2.0, "total_ms": float(index + 13)},
            float(index * 2),
        )

    summary = stats.summary()

    assert summary["frames"] == 20
    assert summary["detect_ms"]["median_ms"] == 11.0
    assert summary["detect_ms"]["p95_ms"] == 19.0
    assert summary["queue_ms"]["median_ms"] == 22.0
    assert stats.samples == [], "summary resets the window"


def test_worker_shuts_down_when_a_connected_client_stops_sending_frames():
    # This is the billing leak: the app kept the socket open but stopped
    # sending, so the worker stayed alive and kept charging.
    reason = idle_shutdown_reason(
        now=1000.0, started_at=100.0, saw_client=True, last_client_left_at=None,
        last_frame_at=800.0, has_connections=True,
        startup_grace=120, idle_timeout=60, frame_idle_timeout=90,
    )

    assert reason == "connected client stopped sending frames"


def test_worker_keeps_serving_while_frames_are_flowing():
    reason = idle_shutdown_reason(
        now=1000.0, started_at=100.0, saw_client=True, last_client_left_at=None,
        last_frame_at=995.0, has_connections=True,
        startup_grace=120, idle_timeout=60, frame_idle_timeout=90,
    )

    assert reason is None


def test_worker_shuts_down_after_the_last_client_leaves():
    reason = idle_shutdown_reason(
        now=1000.0, started_at=100.0, saw_client=True, last_client_left_at=900.0,
        last_frame_at=890.0, has_connections=False,
        startup_grace=120, idle_timeout=60, frame_idle_timeout=90,
    )

    assert reason == "all clients disconnected"


def test_worker_shuts_down_when_nobody_ever_connects():
    reason = idle_shutdown_reason(
        now=1000.0, started_at=100.0, saw_client=False, last_client_left_at=None,
        last_frame_at=None, has_connections=False,
        startup_grace=120, idle_timeout=60, frame_idle_timeout=90,
    )

    assert reason == "no client connected within the grace period"


async def main():
    test_pack_unpack_roundtrip()
    test_unpack_rejects_short_frames()
    test_timed_frame_roundtrip()
    test_stage_stats_summarize_percentiles()
    test_worker_shuts_down_when_a_connected_client_stops_sending_frames()
    test_worker_keeps_serving_while_frames_are_flowing()
    test_worker_shuts_down_after_the_last_client_leaves()
    test_worker_shuts_down_when_nobody_ever_connects()
    await test_mailbox_keeps_only_the_newest_frame()
    await test_mailbox_never_accumulates()
    await test_mailbox_delivers_every_frame_when_consumed_promptly()

    print("11/11 protocol tests passed")


asyncio.run(main())
