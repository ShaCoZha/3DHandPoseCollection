"""The hand booth's page: a live view of the four cameras and what the booth is doing, served by the Kinesphere link
itself on 127.0.0.1 (kinesphere.pagePort, 8770), for a browser on another PC through a forwarded port (VS Code
Remote-SSH forwards it; or `ssh -L 8770:127.0.0.1:8770 <this PC>`), then http://localhost:8770.

It shows and never commands: nothing here starts or stops a recording (the session app does). Its one switch
pauses the live view, which closes the cameras.

    GET  /                      the page (booth_page.html)
    GET  /api/status            everything the page tells, JSON; asking for it opens no camera
    GET  /api/frame/<camera>.jpg?have=<seq>&wait=<s>
                                the camera's newest small picture (X-Frame-Seq, X-Frame-Age-Ms, X-Frame-Source:
                                idle or a recording's id), or 204 when there is none newer than `have` within
                                `wait` seconds (1 by default, at most 5). Asking says "somebody is watching":
                                while that is so and nothing records, the live view has the cameras (booth_live.py)
    POST /api/live              {"paused": true | false}, as application/json; answers the status

Only the standard library. The server answers requests whose Host is this PC's own name for itself (localhost,
127.0.0.1, [::1]), which is what a forwarded port gives; anything else is refused, so a page of another site open
in the same browser cannot read the pictures by pointing a name at 127.0.0.1.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from booth_live import FRESH_S

logger = logging.getLogger('kinesphere_link')

LOCAL_NAMES = ('localhost', '127.0.0.1', '[::1]')
IDLE_CONNECTION_S = 120.0
MAX_BODY = 4096
REASONS = {200: 'OK', 204: 'No Content', 400: 'Bad Request', 403: 'Forbidden', 404: 'Not Found',
           405: 'Method Not Allowed', 413: 'Payload Too Large', 415: 'Unsupported Media Type'}


def status(booth, link=None):
    """What the page tells: the link, the booth, each camera, the live view, the last start and recording."""
    recording = booth.current
    live = booth.live
    data = booth.config.data
    seen = booth.seen or {}
    looked = seen.get('at')
    tap_of, tap = live.tap_state
    mode = live.mode()[0]
    cameras = []
    for index, spec in enumerate(data['cameras']):
        name, serial = spec['name'], spec['serial']
        frame = live.frames.get(name)
        age = None if frame is None else max(0.0, time.time() - frame.at)
        showing = frame is not None and age < FRESH_S and (
            (mode == 'live' and frame.source == 'idle') or (recording is not None and frame.source == recording.id))
        row = dict(name=name, index=index, serial=serial, live=None, recording=None,
                   found=(True if serial in (seen.get('found') or []) else
                          False if serial in (seen.get('missing') or []) else None),
                   picture=dict(seq=None if frame is None else str(frame.seq), source=None if frame is None else frame.source,
                                age_s=None if age is None else round(age, 1), live=showing))
        if recording is not None:
            worker = tap.get(name) or {} if tap_of == recording.id else {}
            row['found'] = recording.rates.get(name, 0) > 0 or None
            row['recording'] = dict(frames=recording.frames.get(name, 0), rate_hz=recording.rates.get(name, 0.0),
                                    dropped=recording.gaps.get(name, 0), incomplete=worker.get('incompleteDuringCapture'),
                                    exposure_us=worker.get('lastFrameExposureTimeUs'), size=worker.get('size'),
                                    pixel_format=worker.get('pixelFormat'))
        elif live.holding() and name in live.state:
            idle = live.state[name]
            row['live'] = dict(state=idle.get('state'), error=idle.get('error'), size=idle.get('size'),
                               calibration_size=idle.get('calibrationSize'), size_is_calibrations=idle.get('sizeIsCalibrations'),
                               pixel_format=idle.get('pixelFormat'), exposure_us=idle.get('exposureTimeUs'),
                               exposure_auto=idle.get('exposureAuto'), gain_db=idle.get('gainDb'),
                               frame_rate=idle.get('frameRate'), sharpness=idle.get('sharpness'), frames=idle.get('frames'))
        cameras.append(row)
    calibration = Path(data['calibration'])
    state = booth.status()
    return dict(
        time_ms=int(time.time() * 1000),
        link=dict(url=getattr(link, 'url', None), connected=getattr(link, 'connected_at', None) is not None,
                  since_s=None if getattr(link, 'connected_at', None) is None else round(time.time() - link.connected_at, 1)),
        booth=dict(status=state['status'], recording_id=state['recording_id'], tag=state['tag'], study=state['study'],
                   elapsed_s=state.get('elapsed_s'), recording_path=None if recording is None else str(recording.path),
                   not_ready=state['not_ready'], last_error=booth.last_error, in_use=live.taken,
                   dataset=str(booth.dataset), free_gb=round(booth.free_gib(), 1),
                   min_free_gb=float(booth.settings['minFreeGiB']), calibration=str(calibration),
                   calibration_found=calibration.is_file(), fps=data['fps'], exposure_us=data.get('exposureTimeUs')),
        probe=dict(expected=len(booth.cameras), found=state['cameras'] if recording is not None or booth.seen else None,
                   missing=seen.get('missing') or [], error=seen.get('error'), by=seen.get('by'),
                   age_s=None if looked is None else round(time.monotonic() - looked, 1)),
        cameras=cameras, live=live.summary(), last_start=booth.last_start, last_recording=booth.last_recording)


class BoothPage:
    def __init__(self, booth, link=None):
        self.booth, self.link = booth, link
        self.server = None
        self.port = None
        self._writers = set()
        self._html = Path(__file__).with_name('booth_page.html').read_bytes()

    async def start(self, port, host='127.0.0.1'):
        self.server = await asyncio.start_server(self._client, host, port)
        self.port = self.server.sockets[0].getsockname()[1]
        self.booth.live.enable()
        return self

    async def stop(self):
        if self.server is not None:
            self.server.close()
        for writer in list(self._writers):  # a browser waiting for its next picture
            writer.close()
        if self.server is not None:
            await self.server.wait_closed()

    # --- one connection, request after request ------------------------------------------------------------------

    async def _client(self, reader, writer):
        self._writers.add(writer)
        try:
            while True:
                head = (await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'), IDLE_CONNECTION_S)).decode('latin-1')
                lines = head.split('\r\n')
                parts = lines[0].split(' ')
                if len(parts) != 3:
                    return
                method, target, version = parts
                headers = {k.strip().lower(): v.strip() for k, v in (line.split(':', 1) for line in lines[1:] if ':' in line)}
                try:
                    length = int(headers.get('content-length') or 0)
                except ValueError:
                    length = -1
                if not 0 <= length <= MAX_BODY:
                    await self._send(writer, 413 if length > 0 else 400, 'text/plain', b'too much\n', False)
                    return
                body = await reader.readexactly(length) if length else b''
                try:
                    code, kind, payload, extra = await self._answer(method, target, headers, body)
                except Exception:  # a page that cannot be drawn is never the link's problem
                    logger.exception('Booth page: %s %s', method, target)
                    code, kind, payload, extra = 500, 'text/plain', b'the booth page failed; see the link\'s log\n', {}
                keep = version == 'HTTP/1.1' and headers.get('connection', '').lower() != 'close'
                await self._send(writer, code, kind, payload, keep, extra)
                if not keep:
                    return
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, ConnectionError, OSError):
            pass
        finally:
            self._writers.discard(writer)
            writer.close()

    async def _send(self, writer, code, kind, payload, keep, extra=None):
        head = [f'HTTP/1.1 {code} {REASONS.get(code, "Error")}', f'Content-Length: {len(payload)}',
                'Cache-Control: no-store', 'X-Content-Type-Options: nosniff',
                f'Connection: {"keep-alive" if keep else "close"}']
        if payload:
            head.append(f'Content-Type: {kind}')
        head += [f'{key}: {value}' for key, value in (extra or {}).items()]
        writer.write(('\r\n'.join(head) + '\r\n\r\n').encode('latin-1') + payload)
        await writer.drain()

    # --- what it answers ----------------------------------------------------------------------------------------

    def _json(self, code=200):
        return code, 'application/json', json.dumps(status(self.booth, self.link)).encode(), {}

    async def _answer(self, method, target, headers, body):
        host = headers.get('host', '')
        name = host[:host.index(']') + 1] if host.startswith('[') and ']' in host else host.rsplit(':', 1)[0]
        if name.lower() not in LOCAL_NAMES:
            return 403, 'text/plain', (f'Open this page as http://localhost:{self.port} (on another PC: through a '
                                       f'forwarded port).\n').encode(), {}
        url = urlsplit(target)
        query = parse_qs(url.query)
        if url.path == '/api/live':
            if method != 'POST':
                return 405, 'text/plain', b'POST\n', {'Allow': 'POST'}
            if not headers.get('content-type', '').lower().startswith('application/json'):
                return 415, 'text/plain', b'application/json\n', {}
            try:
                paused = json.loads(body)['paused']
            except (ValueError, KeyError, TypeError):
                paused = None
            if not isinstance(paused, bool):
                return 400, 'text/plain', b'{"paused": true | false}\n', {}
            self.booth.live.pause(paused)
            logger.info('Booth page: live view %s', 'paused' if paused else 'resumed')
            return self._json()
        if method != 'GET':
            return 405, 'text/plain', b'GET\n', {'Allow': 'GET'}
        if url.path in ('/', '/index.html'):
            return 200, 'text/html; charset=utf-8', self._html, {}
        if url.path == '/api/status':
            return self._json()
        if url.path.startswith('/api/frame/') and url.path.endswith('.jpg'):
            camera = url.path[len('/api/frame/'):-len('.jpg')]
            if camera not in self.booth.cameras:
                return 404, 'text/plain', b'no such camera\n', {}
            try:
                have = int(query['have'][0]) if query.get('have') and query['have'][0] else None
                wait = min(5.0, max(0.0, float(query['wait'][0]))) if query.get('wait') else 1.0
            except ValueError:
                return 400, 'text/plain', b'have: a number; wait: seconds\n', {}
            live = self.booth.live
            live.viewer()
            frame = await live.newer(camera, have, wait)
            live.viewer()
            if frame is None:
                return 204, '', b'', {'X-Live-Mode': live.mode()[0]}
            return 200, 'image/jpeg', frame.jpeg, {
                'X-Frame-Seq': str(frame.seq), 'X-Frame-Source': frame.source,
                'X-Frame-Age-Ms': str(max(0, round((time.time() - frame.at) * 1000))), 'X-Live-Mode': live.mode()[0]}
        return 404, 'text/plain', b'not here\n', {}
