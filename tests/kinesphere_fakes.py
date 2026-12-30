"""What the Kinesphere link's tests stand in for the real things with: a camera config whose PySpin "python" is a
launcher for tests/fake_camera_worker.py (or for the real worker over tests/fake_pyspin), and a small session app:
one port on 127.0.0.1, picked by the system, that takes the device link's WebSocket and the uploads' HTTP PUT."""
import asyncio
import base64
import hashlib
import json
import shlex
import stat
import struct
import sys
import uuid
from pathlib import Path

TESTS = Path(__file__).resolve().parent
RECEIVER = TESTS.parent / 'pc_receiver'
SERIALS = ['25130001', '25130002', '25130003', '25130004']
SIZE = [64, 48]


def camera_config(root, fake=None, real_worker=False, pyspin=None, **extra):
    """A camera config in `root` as CameraConfig.load takes it; its "python" runs the stand-ins. Returns its path
    and the file the stand-ins read their behaviour from."""
    root = Path(root)
    fake_path = root / 'fake.json'
    fake_path.write_text(json.dumps(fake or {}))
    launcher = root / 'fake_pyspin_python'
    if real_worker:  # the repo's own worker and probe, importing tests/fake_pyspin/PySpin.py
        pyspin_path = root / 'fake_pyspin.json'
        (root / 'truth').mkdir(exist_ok=True)
        pyspin_path.write_text(json.dumps(dict(dict(size=SIZE, truthDir=str(root / 'truth')), **(pyspin or {}))))
        script = (f'#!/bin/sh\nFAKE_PYSPIN_CONFIG={shlex.quote(str(pyspin_path))} '
                  f'PYTHONPATH={shlex.quote(str(TESTS / "fake_pyspin"))}${{PYTHONPATH:+:$PYTHONPATH}} '
                  f'exec {shlex.quote(sys.executable)} "$@"\n')
    else:
        script = (f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(TESTS / "fake_camera_worker.py"))} '
                  f'"$@" --fake-config {shlex.quote(str(fake_path))}\n')
    launcher.write_text(script)
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    dependency = root / 'dependency'
    dependency.touch()
    calibration = root / 'calibration.toml'
    calibration.write_text(''.join(
        f'[cam_{i}]\nname = "cam{i + 1:02d}"\nsize = [{SIZE[0]}, {SIZE[1]}]\n' for i in range(4)))
    data = dict(python=str(launcher), wilorPython=str(dependency), aniposePython=str(dependency),
                detectorScript=str(dependency), calibration=str(calibration),
                cameras=[dict(name=f'cam{i + 1:02d}', serial=serial) for i, serial in enumerate(SERIALS)],
                fps=50, clockIntervalSeconds=0.5, maxPairSkewMs=30)
    data.update(extra)
    path = root / 'multicamera.local.json'
    path.write_text(json.dumps(data, indent=2))
    return path, fake_path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


class Device:
    """One device link connection, from the session app's side."""

    def __init__(self, app, reader, writer):
        self.app, self.reader, self.writer = app, reader, writer
        self.messages = []
        self.closed = asyncio.Event()
        self._arrived = asyncio.Condition()

    async def send(self, message):
        data = json.dumps(message).encode()
        head = bytes([0x81]) + (bytes([len(data)]) if len(data) < 126 else
                                bytes([126]) + struct.pack('>H', len(data)) if len(data) < 65536 else
                                bytes([127]) + struct.pack('>Q', len(data)))
        self.writer.write(head + data)
        await self.writer.drain()

    async def wait(self, match, timeout=10):
        """The first message, among those here and those still to come, that `match` takes."""
        async def look():
            seen = 0
            async with self._arrived:
                while True:
                    for message in self.messages[seen:]:
                        if match(message):
                            return message
                    seen = len(self.messages)
                    await self._arrived.wait()
        return await asyncio.wait_for(look(), timeout)

    async def next_status(self, match=lambda status: True, timeout=10):
        """A status that arrives from now on (not an old one)."""
        start = len(self.messages)

        async def look():
            seen = start
            async with self._arrived:
                while True:
                    for message in self.messages[seen:]:
                        if message.get('type') == 'status' and match(message):
                            return message
                    seen = len(self.messages)
                    await self._arrived.wait()
        return await asyncio.wait_for(look(), timeout)

    async def command(self, kind, timeout=15, **data):
        """As the session app's DeviceLink.command: a command with an id, and its ack."""
        cid = uuid.uuid4().hex[:12]
        await self.send(dict(type=kind, id=cid, **data))
        return await self.wait(lambda m: m.get('type') == 'ack' and m.get('id') == cid, timeout)

    async def drop(self):
        """The connection goes, without a goodbye."""
        self.writer.close()
        await self.closed.wait()

    async def _read(self):
        try:
            while True:
                first, second = await self.reader.readexactly(2)
                length = second & 0x7F
                if length == 126:
                    length, = struct.unpack('>H', await self.reader.readexactly(2))
                elif length == 127:
                    length, = struct.unpack('>Q', await self.reader.readexactly(8))
                mask = await self.reader.readexactly(4) if second & 0x80 else b'\0\0\0\0'
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(await self.reader.readexactly(length)))
                opcode = first & 0x0F
                if opcode == 0x8:
                    return
                if opcode == 0x9:  # ping -> pong
                    self.writer.write(bytes([0x8A, len(payload)]) + payload)
                    await self.writer.drain()
                elif opcode == 0x1:
                    async with self._arrived:
                        self.messages.append(json.loads(payload))
                        self._arrived.notify_all()
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            self.closed.set()
            self.writer.close()


class FakeSessionApp:
    """ws://127.0.0.1:<port>/ws/device for the link, and PUT <anything> for its uploads, on one port."""

    def __init__(self):
        self.connections = []
        self.uploads = {}  # path -> {bytes, sha256 (the header), content}
        self._connected = asyncio.Condition()
        self.server = None

    async def start(self):
        self.server = await asyncio.start_server(self._client, '127.0.0.1', 0)
        self.port = self.server.sockets[0].getsockname()[1]
        self.url = f'ws://127.0.0.1:{self.port}/ws/device'
        return self

    async def stop(self):
        for device in self.connections:
            device.writer.close()
        self.server.close()
        await self.server.wait_closed()

    async def device(self, number=1, timeout=10):
        """The link's connection number `number` (1: its first), once it has said hello."""
        async def look():
            async with self._connected:
                while len(self.connections) < number:
                    await self._connected.wait()
            return self.connections[number - 1]
        device = await asyncio.wait_for(look(), timeout)
        await device.wait(lambda m: m.get('type') == 'hello', timeout)
        return device

    async def _client(self, reader, writer):
        try:
            request = (await reader.readuntil(b'\r\n\r\n')).decode('latin-1').split('\r\n')
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()
            return
        method, path, _ = request[0].split(' ', 2)
        headers = {k.strip().lower(): v.strip() for k, v in (line.split(':', 1) for line in request[1:] if ':' in line)}
        if method == 'GET' and headers.get('upgrade', '').lower() == 'websocket':
            accept = base64.b64encode(hashlib.sha1(
                (headers['sec-websocket-key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()).decode()
            writer.write(('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
                          f'Sec-WebSocket-Accept: {accept}\r\n\r\n').encode())
            await writer.drain()
            device = Device(self, reader, writer)
            async with self._connected:
                self.connections.append(device)
                self._connected.notify_all()
            await device._read()
            return
        status, answer = 405, dict(detail='only PUT')
        if method == 'PUT':
            content = await reader.readexactly(int(headers.get('content-length', 0)))
            digest = hashlib.sha256(content).hexdigest()
            if headers.get('x-sha256') and headers['x-sha256'].lower() != digest:
                status, answer = 422, dict(detail='the file arrived damaged (sha256)')
            else:  # as the session app's PUT /api/sessions/<study>/<tag>/device-files/<recording>/<file>
                self.uploads[path] = dict(bytes=len(content), sha256=headers.get('x-sha256'), content=content)
                status, answer = 200, dict(bytes=len(content), sha256=digest)
        body = json.dumps(answer).encode()
        writer.write((f'HTTP/1.1 {status} {"OK" if status == 200 else "Refused"}\r\nContent-Type: application/json\r\n'
                      f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n').encode() + body)
        try:
            await writer.drain()
        finally:
            writer.close()


async def until(condition, timeout=10, every=0.02):
    """Waits for something the link does on its own."""
    end = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > end:
            raise AssertionError('timed out waiting for the link')
        await asyncio.sleep(every)


def free_port():
    """A TCP port nothing listens on now (for the link's look at the iPhone receiver's port)."""
    import socket
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]
