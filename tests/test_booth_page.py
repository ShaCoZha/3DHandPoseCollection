"""The hand booth's page and its live view, without cameras: the repo's own camera_preview.py and
multicamera_worker.py run over tests/fake_pyspin, whose cameras are one program's at a time (holdDir), so a start
that did not first take the cameras back from the live view would fail here as it would with real ones.

The page is served on a port of 127.0.0.1 the system picks. Nothing connects to the session app.
"""
import asyncio
import importlib.util
import json
import logging
import os
import re
import signal
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import booth_live
import kinesphere_link
from booth_page import BoothPage
from kinesphere_fakes import RECEIVER, SERIALS, FakeSessionApp, camera_config, free_port, read_jsonl, until
from kinesphere_link import HandBooth, KinesphereLink, port_listening
from multicamera_capture import CameraConfig

logging.getLogger('kinesphere_link').setLevel(logging.CRITICAL)  # the failures below are meant
HAVE_WEBSOCKETS = importlib.util.find_spec('websockets') is not None
HAVE_CAMERA_STACK = all(importlib.util.find_spec(m) is not None for m in ('cv2', 'numpy', 'toml'))
QUICK = dict(startLeadMs=2000, wallClockIntervalSeconds=1, probeIntervalSeconds=0, receiverPort=0, minFreeGiB=0,
             pagePort=0, liveViewFps=10, liveViewWidth=32)
CAMERAS = ['cam01', 'cam02', 'cam03', 'cam04']
FPS = 25


async def http(port, method, path, body=None, host=None, kind='application/json'):
    """One request to the page, as a browser behind a forwarded port sends it: (status, headers, body)."""
    reader, writer = await asyncio.open_connection('127.0.0.1', port)
    try:
        data = b'' if body is None else json.dumps(body).encode()
        head = [f'{method} {path} HTTP/1.1', f'Host: {host or f"localhost:{port}"}', 'Connection: close']
        if body is not None:
            head += [f'Content-Type: {kind}', f'Content-Length: {len(data)}']
        writer.write(('\r\n'.join(head) + '\r\n\r\n').encode() + data)
        await writer.drain()
        answer = await asyncio.wait_for(reader.read(), 15)
    finally:
        writer.close()
    top, _, content = answer.partition(b'\r\n\r\n')
    lines = top.decode('latin-1').split('\r\n')
    headers = {k.strip().lower(): v.strip() for k, v in (line.split(':', 1) for line in lines[1:])}
    return int(lines[0].split(' ')[1]), headers, content


def picture(data):
    import cv2
    import numpy
    return cv2.imdecode(numpy.frombuffer(data, numpy.uint8), cv2.IMREAD_COLOR)


class PageCase(unittest.IsolatedAsyncioTestCase):
    """A hand booth with stand-in cameras, its page, and a browser that watches it or does not."""

    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.hold = self.root / 'hold'
        self.hold.mkdir()
        self.watcher = self.loop = self.page = self.booth = None
        self.shown = {}

    async def asyncTearDown(self):
        await self.look_away()
        if self.loop is not None:
            self.loop.cancel()
            await asyncio.gather(self.loop, return_exceptions=True)
        if self.page is not None:
            await self.page.stop()
        if self.booth is not None:
            await self.booth.close()
        self.temp.cleanup()

    async def make(self, settings=None, pyspin=None, real=True, **config):
        place = self.root / 'rig0'
        place.mkdir()
        self.pyspin = dict(size=[64, 48], truthDir=str(place / 'truth'), holdDir=str(self.hold), **(pyspin or {}))
        path, self.fake_path = camera_config(place, real_worker=real, pyspin=self.pyspin, exposureTimeUs=2000.0,
                                             fps=FPS, **config)
        self.pyspin_path = place / 'fake_pyspin.json'
        self.booth = HandBooth(CameraConfig.load(path), self.root / 'dataset', dict(QUICK, **(settings or {})),
                               workers=lambda own: [])
        self.link = KinesphereLink('ws://127.0.0.1:9/ws/device', self.booth)  # never run: nothing is connected to
        self.page = await BoothPage(self.booth, self.link).start(0)
        self.loop = asyncio.ensure_future(self.booth.live.run())
        return self.booth

    async def get(self, path, **more):
        return await http(self.page.port, 'GET', path, **more)

    async def status(self):
        code, _, body = await self.get('/api/status')
        self.assertEqual(code, 200)
        return json.loads(body)

    async def ask(self, kind, **data):
        return await self.link.handle(dict(type=kind, id=f'{kind}-1', **data))

    def watch(self):
        """A browser tab with the page in front: asks for each camera's next picture, again and again."""
        async def watching():
            seqs = {}
            while True:
                for name in CAMERAS:
                    code, headers, body = await self.get(f'/api/frame/{name}.jpg?have={seqs.get(name, "")}&wait=0.1')
                    if code == 200:
                        seqs[name] = headers['x-frame-seq']
                        self.shown[name] = dict(headers=headers, jpeg=body, seq=int(headers['x-frame-seq']))
        self.watcher = asyncio.ensure_future(watching())

    async def look_away(self):
        if self.watcher is not None:
            self.watcher.cancel()
            await asyncio.gather(self.watcher, return_exceptions=True)
            self.watcher = None

    async def live(self, timeout=15):
        """Waits until the page shows all four cameras live."""
        async def all_live():
            while True:
                state = await self.status()
                if state['live']['mode'] == 'live' and all(c['picture']['live'] and c['picture']['source'] == 'idle'
                                                           for c in state['cameras']):
                    return state
                await asyncio.sleep(0.1)
        return await asyncio.wait_for(all_live(), timeout)

    def holders(self):
        """Which process has each camera now, as the stand-in SDK keeps it: {serial: pid}."""
        return {p.name: int(p.read_text()) for p in self.hold.iterdir() if p.name in SERIALS and p.read_text()}

    def events(self, *kinds):
        log = self.hold / 'log.jsonl'
        return [row for row in (read_jsonl(log) if log.exists() else []) if not kinds or row['event'] in kinds]


class PageTests(PageCase):
    async def test_the_page_and_its_status_are_served_and_nobody_watching_opens_no_camera(self):
        booth = await self.make(real=False)
        code, headers, body = await self.get('/')
        self.assertEqual((code, headers['content-type']), (200, 'text/html; charset=utf-8'))
        page = body.decode()
        self.assertIn('Hand booth cameras', page)
        self.assertEqual(sorted(set(re.findall(r'fetch\(["`]([a-z/]+)', page))), ['api/frame/', 'api/live', 'api/status'])
        self.assertNotIn('http://', page.replace('http://localhost', ''))  # nothing fetched from anywhere else
        state = await self.status()
        self.assertEqual((state['booth']['status'], state['booth']['recording_id'], state['booth']['last_error']), ('Idle', None, None))
        self.assertEqual((state['link']['connected'], state['link']['url']), (False, 'ws://127.0.0.1:9/ws/device'))
        self.assertEqual([(c['name'], c['index'], c['serial'], c['found']) for c in state['cameras']],
                         [(name, i, SERIALS[i], None) for i, name in enumerate(CAMERAS)])
        self.assertEqual((state['probe']['found'], state['probe']['expected']), (None, 4))
        self.assertEqual((state['live']['mode'], state['live']['watching'], state['live']['holding']), ('closed', False, False))
        self.assertEqual((state['booth']['fps'], state['booth']['exposure_us'], state['booth']['calibration_found']), (FPS, 2000.0, True))
        self.assertGreater(state['booth']['free_gb'], 0)
        await asyncio.sleep(1.0)  # status was asked for; no picture was: the cameras stay closed
        self.assertFalse(booth.live.holding())
        self.assertEqual(self.events(), [])
        self.assertTrue((await self.ask('check'))['ok'])
        state = await self.status()
        self.assertEqual((state['probe']['found'], [c['found'] for c in state['cameras']]), (4, [True] * 4))
        # It shows; it does not command. And it answers only as this PC's own page
        for method, path, expected in (('POST', '/api/start', 405), ('POST', '/api/stop', 405), ('GET', '/api/start', 404),
                                       ('POST', '/', 405), ('GET', '/api/frame/cam09.jpg', 404), ('GET', '/api/live', 405),
                                       ('DELETE', '/api/status', 405)):
            self.assertEqual((await http(self.page.port, method, path, body={} if method == 'POST' else None))[0], expected, path)
        self.assertEqual((await self.get('/api/status', host='booth.example.org'))[0], 403)
        self.assertEqual((await self.get('/api/frame/cam01.jpg?wait=0', host='203.0.113.5:8770'))[0], 403)
        self.assertEqual((await self.get('/api/status', host=f'127.0.0.1:{self.page.port}'))[0], 200)
        self.assertEqual((await http(self.page.port, 'POST', '/api/live', body=dict(paused=True), kind='text/plain'))[0], 415)
        self.assertEqual((await http(self.page.port, 'POST', '/api/live', body=dict(paused='yes')))[0], 400)
        self.assertFalse(booth.live.paused)

    async def test_a_live_view_that_cannot_start_is_said_on_the_page_and_a_recording_starts_all_the_same(self):
        # The stand-in PySpin environment of the link's other tests has no camera_preview.py: the live view fails
        booth = await self.make(real=False)
        self.watch()
        await until(lambda: booth.live.error is not None, 10)
        state = await self.status()
        self.assertEqual(state['live']['mode'], 'error')
        self.assertIn('Trying again in', state['live']['note'])
        self.assertFalse(booth.live.holding())
        self.assertTrue((await self.ask('check'))['ok'])
        started = await self.ask('start', tag='P007-S1', study='hand-pose')
        self.assertTrue(started['ok'], started)
        await until(lambda: booth.current is not None and all(booth.current.frames.get(c, 0) > 0 for c in CAMERAS), 12)
        state = await self.status()
        self.assertEqual((state['booth']['status'], state['booth']['recording_id']), ('Recording', 'P007-S1-handcams'))
        self.assertEqual(state['live']['mode'], 'recording_paused')  # that stand-in worker makes no pictures
        self.assertTrue(all(c['recording']['frames'] > 0 and c['recording']['dropped'] == 0 for c in state['cameras']))
        self.assertEqual((await self.ask('stop'))['recording_id'], 'P007-S1-handcams')
        state = await self.status()
        self.assertEqual((state['last_recording']['id'], state['last_recording']['status']), ('P007-S1-handcams', 'stopped'))

    def test_the_live_view_sets_the_camera_as_the_worker_does(self):
        from camera_preview import IMAGE_NODES
        found = {name: re.findall(r"set_node\('(\w+)'", (RECEIVER / f'{name}.py').read_text())
                 for name in ('multicamera_worker', 'camera_preview')}
        self.assertEqual(found['camera_preview'], list(IMAGE_NODES))
        self.assertEqual([key for key in found['multicamera_worker'] if not key.startswith('Chunk')], list(IMAGE_NODES))

    def test_a_listening_port_is_seen_without_touching_it(self):
        with socket.socket() as receiver:
            receiver.bind(('127.0.0.1', 0))
            port = receiver.getsockname()[1]
            self.assertFalse(port_listening(port))
            receiver.listen()
            self.assertTrue(port_listening(port))


@unittest.skipUnless(HAVE_CAMERA_STACK, 'camera_preview.py and the real camera worker need OpenCV, NumPy and toml')
class LiveViewTests(PageCase):
    async def test_the_four_cameras_are_shown_live_and_closed_again_when_nobody_watches(self):
        booth = await self.make()
        booth._probe = None  # while the live view has the cameras, no second program looks at them
        with patch('booth_live.VIEWER_LINGER_S', 1.0):
            self.watch()
            state = await self.live()
            preview = booth.live.process.pid
            self.assertEqual(self.holders(), {serial: preview for serial in SERIALS})
            self.assertEqual(sorted(e['serial'] for e in self.events('init')), SERIALS)
            for i, camera in enumerate(state['cameras']):
                self.assertEqual((camera['name'], camera['serial'], camera['found']), (CAMERAS[i], SERIALS[i], True))
                live = camera['live']
                self.assertEqual((live['state'], live['size'], live['size_is_calibrations'], live['pixel_format']),
                                 ('live', [64, 48], True, 'BayerRG8'))
                self.assertEqual((live['exposure_us'], live['exposure_auto'], live['frame_rate']), (2000.0, 'Off', float(FPS)))
                self.assertGreater(live['sharpness'], 0)
                self.assertLess(camera['picture']['age_s'], 2)
            self.assertEqual((state['probe']['found'], state['probe']['by']), (4, 'live view'))
            self.assertIn('Live', state['live']['note'])
            # JPEGs, downscaled, one camera not another's, and moving
            first = {name: dict(self.shown[name]) for name in CAMERAS}
            for name in CAMERAS:
                self.assertEqual(first[name]['headers']['content-type'], 'image/jpeg')
                self.assertEqual(first[name]['headers']['x-frame-source'], 'idle')
                self.assertEqual(first[name]['jpeg'][:3], b'\xff\xd8\xff')
                self.assertEqual(picture(first[name]['jpeg']).shape, (24, 32, 3))
            marks = [int(picture(first[name]['jpeg'])[:, :6, 2].astype(int).sum(axis=1).argmax()) // 6 for name in CAMERAS]
            self.assertEqual(sorted(marks), [0, 1, 2, 3])  # each camera's own block
            await until(lambda: all(self.shown[name]['seq'] > first[name]['seq'] + 2 and
                                    self.shown[name]['jpeg'] != first[name]['jpeg'] for name in CAMERAS), 5)
            # A check is answered by what the live view sees
            checked = await self.ask('check')
            self.assertEqual((checked['ok'], checked['cameras']), (True, 4), checked)
            # Nobody watches any more: the cameras are closed, as it found them
            await self.look_away()
            await until(lambda: not booth.live.holding(), 6)
            self.assertEqual(self.holders(), {})
            closed = self.events('deinit')
            self.assertEqual(sorted(e['serial'] for e in closed), SERIALS)
            self.assertTrue(all(e['pid'] == preview and e['changed'] == [] and e['acquiring'] is False for e in closed), closed)
            self.assertEqual(self.events('refused'), [])
            self.assertFalse(Path('/proc', str(preview)).exists())
            state = await self.status()
            self.assertEqual((state['live']['mode'], state['live']['holding']), ('closed', False))
            self.assertTrue(all(c['picture']['live'] is False and c['picture']['source'] == 'idle' for c in state['cameras']))
            self.assertEqual((await self.get('/api/status'))[0], 200)
            await asyncio.sleep(1.0)  # asking for the status opens nothing
            self.assertEqual(len(self.events('init')), 4)

    async def test_a_start_takes_the_cameras_from_the_live_view_and_the_recording_has_every_frame(self):
        booth = await self.make()
        self.watch()
        await self.live()
        preview = booth.live.process.pid
        asked = time.monotonic()
        started = await self.ask('start', tag='P007-S1', study='hand-pose')
        self.assertTrue(started['ok'], started)
        self.assertNotIn('starting', started)
        self.assertLess(time.monotonic() - asked, 8.0)
        folder = Path(started['path'])
        worker = booth.current.recorder.process.pid
        # The live view let go first, by itself, and only then did the worker open the cameras
        self.assertEqual((booth.last_start['live_view_release'], booth.last_start['second_try']), ('asked', False))
        self.assertLess(booth.last_start['live_view_release_ms'], 3000)
        self.assertFalse(booth.live.holding())
        events = self.events()
        self.assertEqual([e['event'] for e in events], ['init'] * 4 + ['deinit'] * 4 + ['init'] * 4)
        self.assertEqual({e['pid'] for e in events[:8]}, {preview})
        self.assertEqual({e['pid'] for e in events[8:]}, {worker})
        self.assertTrue(all(e['changed'] == [] for e in events[4:8]))
        self.assertEqual(self.holders(), {serial: worker for serial in SERIALS})
        # While it records, the page shows frames the recording has saved, and counts
        await until(lambda: all(booth.current.frames.get(c, 0) > 0 for c in CAMERAS), 12)
        await until(lambda: all(self.shown[c]['headers']['x-frame-source'] == 'P007-S1-handcams' for c in CAMERAS), 6)
        state = await self.status()
        self.assertEqual((state['booth']['status'], state['live']['mode'], state['live']['holding']), ('Recording', 'recording', False))
        self.assertIn('frames the recording has just saved', state['live']['note'])
        for camera in state['cameras']:
            self.assertEqual((camera['picture']['live'], camera['picture']['source']), (True, 'P007-S1-handcams'))
            self.assertGreater(camera['recording']['frames'], 0)
            self.assertEqual((camera['recording']['dropped'], camera['recording']['incomplete']), (0, 0))
        for name in CAMERAS:
            self.assertEqual(picture(self.shown[name]['jpeg']).shape, (24, 32, 3))
        seqs = {name: self.shown[name]['seq'] for name in CAMERAS}
        await asyncio.sleep(3.0)
        self.assertTrue(all(self.shown[name]['seq'] > seqs[name] for name in CAMERAS))  # about two a second
        state = await self.status()
        self.assertTrue(all(c['recording']['rate_hz'] > 0.8 * FPS for c in state['cameras']), state['cameras'])
        self.assertEqual(len(self.events('init')), 8)  # nothing else opened a camera meanwhile
        stopped = await self.ask('stop')
        self.assertEqual(stopped['recording_id'], 'P007-S1-handcams')
        # Every frame the cameras made from the start to the stop is in the recording
        manifest = json.loads((folder / 'capture.json').read_text())
        self.assertEqual((manifest['status'], manifest['error']), ('stopped', None), manifest)
        final = json.loads((folder / 'multicamera' / 'status.json').read_text())
        self.assertIsNone(final['error'])
        period = 1000 / FPS
        for name in CAMERAS:
            rows = read_jsonl(folder / 'multicamera' / f'{name}_frames.jsonl')
            ids = [row['cameraFrameId'] for row in rows]
            self.assertEqual(ids, list(range(ids[0], ids[0] + len(ids))), name)
            self.assertEqual((final['cameras'][name]['frames'], final['cameras'][name]['frameIdGaps'],
                              final['cameras'][name]['incompleteDuringCapture']), (len(rows), 0, 0))
            self.assertLess(rows[0]['deviceMonotonicMs'] - manifest['startPcMonotonicMs'], period + 1)
            steps = [b['deviceMonotonicMs'] - a['deviceMonotonicMs'] for a, b in zip(rows, rows[1:])]
            self.assertLess(max(steps), 1.5 * period, name)
            self.assertGreater(len(rows), 3.0 * FPS)
        self.assertEqual(len(list(folder.glob('multicamera/rgb/*/segment_0000.mp4'))), 4)
        config = json.loads((folder / 'multicamera' / 'config.json').read_text())
        self.assertEqual((config['livePreview']['everyMs'], config['livePreview']['width']), (500, 32))
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ['capture.json', 'clock_sync.jsonl', 'multicamera', 'pc_clock.jsonl', 'timestamp.json'])
        self.assertEqual(sorted(p.suffix for p in (folder / 'multicamera').iterdir() if p.is_file()),
                         sorted(['.json'] * 3 + ['.toml', '.log'] + ['.jsonl'] * 8))  # no picture among its files
        # The live view comes back by itself, with the cameras as they were
        state = await self.live()
        again = booth.live.process.pid
        self.assertNotIn(again, (preview, worker))
        self.assertEqual(self.holders(), {serial: again for serial in SERIALS})
        self.assertTrue(all(e['changed'] == [] for e in self.events('deinit')))
        self.assertEqual(self.events('refused'), [])
        self.assertEqual((state['last_recording']['id'], state['last_recording']['status']), ('P007-S1-handcams', 'stopped'))
        self.assertTrue(all(c['frameIdGaps'] == 0 for c in state['last_recording']['cameras'].values()))
        await until(lambda: not list(booth.live.root.glob('recording-*')), 5)

    async def test_with_live_while_recording_off_the_last_pictures_stay_greyed(self):
        booth = await self.make(settings=dict(liveWhileRecording=False))
        self.watch()
        await self.live()
        started = await self.ask('start', tag='P007-S1', study='hand-pose')
        self.assertTrue(started['ok'], started)
        await until(lambda: all(booth.current.frames.get(c, 0) > 0 for c in CAMERAS), 12)
        await asyncio.sleep(1.0)
        state = await self.status()
        self.assertEqual((state['booth']['status'], state['live']['mode']), ('Recording', 'recording_paused'))
        self.assertIn('live view paused', state['live']['note'])
        self.assertTrue(all(c['picture']['live'] is False and c['picture']['source'] == 'idle' for c in state['cameras']))
        self.assertTrue(all(c['recording']['frames'] > 0 for c in state['cameras']))
        self.assertNotIn('livePreview', json.loads((Path(started['path']) / 'multicamera' / 'config.json').read_text()))
        self.assertFalse(list(booth.live.root.glob('recording-*')))
        code, headers, body = await self.get('/api/frame/cam01.jpg?wait=0')  # the picture from before the start
        self.assertEqual((code, headers['x-frame-source']), (200, 'idle'))
        await self.ask('stop')
        await self.live()

    async def test_a_start_wins_over_a_live_view_that_does_not_let_go(self):
        # camera_preview.py hangs in EndAcquisition; a killed program's cameras stay its own for a second
        booth = await self.make(pyspin=dict(endAcquisitionSeconds=60, heldAfterKillSeconds=1.5))
        self.watch()
        await self.live()
        self.pyspin_path.write_text(json.dumps(dict(self.pyspin, endAcquisitionSeconds=0)))  # the worker does not hang
        with patch('booth_live.RELEASE_S', 0.5), patch('booth_live.KILL_SETTLE_S', 1.8):
            started = await self.ask('start', tag='P007-S1', study='hand-pose')
        self.assertTrue(started['ok'], started)
        self.assertEqual((booth.last_start['live_view_release'], booth.last_start['second_try']), ('killed', False))
        await until(lambda: booth.current is not None and all(booth.current.frames.get(c, 0) > 0 for c in CAMERAS), 12)
        self.assertEqual(self.events('refused'), [])
        self.pyspin_path.write_text(json.dumps(self.pyspin))  # the next live view hangs again
        self.assertEqual((await self.ask('stop'))['recording_id'], 'P007-S1-handcams')
        # The same, and the cameras are not free yet when the worker first tries: it tries once more
        await self.live()
        self.pyspin_path.write_text(json.dumps(dict(self.pyspin, endAcquisitionSeconds=0)))
        with patch('booth_live.RELEASE_S', 0.5), patch('booth_live.KILL_SETTLE_S', 0.0), \
                patch('kinesphere_link.LIVE_RETRY_PAUSE_S', 2.0):  # longer than a killed program keeps them
            started = await self.ask('start', tag='P007-S1', study='hand-pose')
            self.assertTrue(started['ok'], started)
            await until(lambda: booth.current is not None and all(booth.current.frames.get(c, 0) > 0 for c in CAMERAS), 15)
        self.assertEqual((booth.last_start['live_view_release'], booth.last_start['second_try']), ('killed', True))
        self.assertEqual(started['recording_id'], 'P007-S1-handcams-2')
        self.assertGreater(len(self.events('refused')), 0)
        folder = Path(started['path'])
        first = json.loads((folder / 'multicamera_first_try' / 'status.json').read_text())  # kept, with its reason
        self.assertIn('controlled by another program', first['error'])
        self.assertEqual((await self.status())['booth']['status'], 'Recording')
        await asyncio.sleep(0.5)
        self.assertEqual((await self.ask('stop'))['recording_id'], 'P007-S1-handcams-2')
        manifest = json.loads((folder / 'capture.json').read_text())
        self.assertEqual((manifest['status'], manifest['error']), ('stopped', None), manifest)
        self.assertTrue(all(n > 0 for n in manifest['cameraFrames'].values()))

    async def test_the_live_view_gives_way_to_another_program_and_to_the_pause_switch(self):
        booth = await self.make()
        self.watch()
        await self.live()
        # The iPhone receiver comes up on its port: only one of the two may have the cameras
        with socket.socket() as receiver:
            receiver.bind(('127.0.0.1', 0))
            receiver.listen()
            booth.settings['receiverPort'] = receiver.getsockname()[1]
            await until(lambda: not booth.live.holding(), 6)
            self.assertEqual(self.holders(), {})
            state = await self.status()
            self.assertEqual(state['live']['mode'], 'blocked')
            self.assertIn('iPhone receiver is running on port', state['live']['note'])
            self.assertIn('iPhone receiver', state['booth']['in_use'])
            await asyncio.sleep(1.0)
            self.assertFalse(booth.live.holding())
        booth.settings['receiverPort'] = 0
        await self.live()
        # A calibration take or an iPhone capture's worker
        booth._workers = lambda own: [4242]
        await until(lambda: not booth.live.holding(), 6)
        self.assertIn('pid 4242', (await self.status())['live']['note'])
        booth._workers = lambda own: []
        await self.live()
        # The page's switch
        code, _, body = await http(self.page.port, 'POST', '/api/live', body=dict(paused=True))
        self.assertEqual((code, json.loads(body)['live']['paused']), (200, True))
        await until(lambda: not booth.live.holding(), 6)
        self.assertEqual(self.holders(), {})
        state = await self.status()
        self.assertEqual((state['live']['mode'], state['live']['note']), ('paused', 'Live view paused: the cameras are closed.'))
        await asyncio.sleep(1.0)
        self.assertFalse(booth.live.holding())  # though the tab still asks
        started = await self.ask('start', tag='P007-S1', study='hand-pose')  # paused or not, a recording records
        self.assertTrue(started['ok'], started)
        await until(lambda: all(booth.current.frames.get(c, 0) > 0 for c in CAMERAS), 12)
        await self.ask('stop')
        await asyncio.sleep(1.0)
        self.assertFalse(booth.live.holding())  # still paused
        code, _, body = await http(self.page.port, 'POST', '/api/live', body=dict(paused=False))
        self.assertEqual((code, json.loads(body)['live']['paused']), (200, False))
        await self.live()
        self.assertEqual(self.events('refused'), [])

    async def test_a_camera_missing_or_held_by_another_program_is_said_and_fails_no_check(self):
        booth = await self.make(pyspin=dict(missing=[SERIALS[3]]))
        self.watch()
        await until(lambda: booth.live.ready, 10)
        await until(lambda: booth.live.seen() is not None, 5)
        state = await self.status()
        self.assertEqual(state['live']['mode'], 'live')
        self.assertIn('not found: cam04', state['live']['note'])
        self.assertEqual([c['found'] for c in state['cameras']], [True, True, True, False])
        self.assertEqual((state['probe']['found'], state['probe']['missing']), (3, [SERIALS[3]]))
        self.assertEqual(state['booth']['not_ready'], [dict(sensor='cam04', name=f'cam04 ({SERIALS[3]})', why='not found')])
        checked = await self.ask('check')  # as the ordinary look would say it
        self.assertFalse(checked['ok'])
        self.assertIn(f'cam04 ({SERIALS[3]})', checked['reason'])
        self.assertEqual(sorted(self.holders()), SERIALS[:3])
        # Plugged in again, but another program has cam02 open: the live view lets go of all of them and says so
        await http(self.page.port, 'POST', '/api/live', body=dict(paused=True))
        await until(lambda: not booth.live.holding(), 6)
        self.pyspin_path.write_text(json.dumps(self.pyspin | dict(missing=[])))
        (self.hold / SERIALS[1]).write_text(str(os.getpid()))
        with patch('booth_live.RETRY_S', 1.0):
            await http(self.page.port, 'POST', '/api/live', body=dict(paused=False))
            await until(lambda: booth.live.error is not None, 10)
            self.assertIn('cam02', booth.live.error)
            self.assertIn('controlled by another program', booth.live.error)
            self.assertFalse(booth.live.holding())
            self.assertEqual(self.holders(), {SERIALS[1]: os.getpid()})
            state = await self.status()
            self.assertEqual(state['live']['mode'], 'error')
            self.assertIn('cam02', state['live']['error'])
            checked = await self.ask('check')  # the ordinary look: all four are there. The live view fails no check
            self.assertEqual((checked['ok'], checked['cameras']), (True, 4), checked)
            (self.hold / SERIALS[1]).unlink()  # that program is closed: the live view comes by itself
            await self.live()


@unittest.skipUnless(HAVE_CAMERA_STACK and HAVE_WEBSOCKETS, 'the link as launched needs websockets, OpenCV, NumPy and toml')
class BoothScriptTests(unittest.IsolatedAsyncioTestCase):
    """scripts/booth.sh with a stand-in camera config and session app: its own pid file and log, in a temporary folder."""

    async def run_script(self, *arguments):
        process = await asyncio.create_subprocess_exec(
            'bash', str(RECEIVER.parent / 'scripts' / 'booth.sh'), *arguments, env=self.env,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(process.communicate(), 90)
        return process.returncode, out.decode()

    async def test_start_status_stop_from_a_shell_and_the_link_outlives_it(self):
        app = await FakeSessionApp().start()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'hold').mkdir()
            settings = dict(QUICK, url=app.url, datasetDir='recordings')
            settings.pop('pagePort')
            path, _ = camera_config(root, real_worker=True, pyspin=dict(holdDir=str(root / 'hold')), exposureTimeUs=2000.0,
                                    fps=FPS, kinesphere=settings)
            port = free_port()
            self.env = dict(os.environ, BOOTH_CONFIG=str(path), BOOTH_DIR=str(root / 'run'), BOOTH_PYTHON=sys.executable)
            pid = None
            try:
                code, out = await self.run_script('start', '--page-port', str(port), '--log-level', 'INFO')
                self.assertEqual(code, 0, out)
                pid = int((root / 'run' / 'booth.pid').read_text())
                self.assertIn(f'Hand booth link started (pid {pid})', out)
                self.assertIn(f'Camera page: http://localhost:{port}', out)
                self.assertIn(f'Forward port {port}', out)
                self.assertEqual(os.getsid(pid), pid)  # its own session: this shell ending does not reach it
                self.assertNotEqual(os.getsid(pid), os.getsid(0))
                self.assertIn('kinesphere_link.py', Path('/proc', str(pid), 'cmdline').read_text())
                self.assertEqual((await http(port, 'GET', '/'))[0], 200)
                code, out = await self.run_script('start', '--page-port', str(port))
                self.assertEqual(code, 1, out)
                self.assertIn(f'already running (pid {pid})', out)
                device = await app.device(timeout=20)
                code, out = await self.run_script('status')
                self.assertEqual(code, 0, out)
                self.assertIn(f'is running (pid {pid}', out)
                self.assertIn('Recording: no', out)
                self.assertIn('State: Idle. Session app: connected.', out)
                self.assertIn('nobody is watching', out)
                code, out = await self.run_script('log', '5')
                self.assertEqual(code, 0, out)
                self.assertIn('Kinesphere link connected', (root / 'run' / 'booth.log').read_text())
                # A recording runs: stop refuses, unless told to; then the link ends it cleanly first
                started = await device.command('start', tag='T001-S1', study='hand-pose')
                self.assertTrue(started['ok'], started)
                await device.next_status(lambda s: s['status'] == 'Recording' and s['cameras'] == 4, timeout=15)
                code, out = await self.run_script('status')
                self.assertIn('Recording: yes', out)
                code, out = await self.run_script('stop')
                self.assertEqual(code, 1, out)
                self.assertIn('A recording is running', out)
                self.assertTrue(Path('/proc', str(pid)).exists())
                code, out = await self.run_script('stop', '--force')
                self.assertEqual(code, 0, out)
                self.assertIn('Stopped.', out)
                self.assertFalse(Path('/proc', str(pid)).exists())
                self.assertFalse((root / 'run' / 'booth.pid').exists())
                manifest = json.loads((Path(started['path']) / 'capture.json').read_text())
                self.assertEqual((manifest['status'], manifest['stopReason'], manifest['error']), ('stopped', 'link_shutdown', None))
                code, out = await self.run_script('status')
                self.assertEqual(code, 3, out)
                code, out = await self.run_script('stop')
                self.assertEqual(code, 0, out)
                self.assertIn('not running', out)
            finally:
                if pid is not None and Path('/proc', str(pid)).exists():
                    os.kill(pid, signal.SIGTERM)  # the link this test started, by its pid
                    for _ in range(200):
                        if not Path('/proc', str(pid)).exists():
                            break
                        await asyncio.sleep(0.1)
                await app.stop()


if __name__ == '__main__':
    unittest.main()
