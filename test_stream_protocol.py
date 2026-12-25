import asyncio
import struct
import sys
import types

fake_face_swap = types.ModuleType("face_swap")


class FaceSwapPipeline:
    pass


fake_face_swap.FaceSwapPipeline = FaceSwapPipeline
sys.modules["face_swap"] = fake_face_swap

sys.path.insert(0, ".")

import stream_handler
from stream_handler import LatestFrameMailbox, pack_frame, unpack_frame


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


async def main():
    test_pack_unpack_roundtrip()
    test_unpack_rejects_short_frames()
    await test_mailbox_keeps_only_the_newest_frame()
    await test_mailbox_never_accumulates()
    await test_mailbox_delivers_every_frame_when_consumed_promptly()

    print("5/5 protocol tests passed")


asyncio.run(main())
