"""The hand booth's link to the Kinesphere session app, without cameras, PySpin, an iPhone or the real session app.

The capture path is the real one (CameraRecorder and its pipe protocol); the PySpin environment behind it is a
stand-in: tests/fake_camera_worker.py, or the repo's own worker over tests/fake_pyspin. The session app is
kinesphere_fakes.FakeSessionApp, on a port of 127.0.0.1 the system picks.
"""
import asyncio
import bisect
import hashlib
import importlib.util
import json
import logging
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from align_multicamera import align_session
from kinesphere_fakes import (RECEIVER, SERIALS, FakeSessionApp, camera_config, free_port, read_jsonl, until)
from kinesphere_link import FAILED, PART, HandBooth, KinesphereLink, other_workers, port_taken, small_files
from multicamera_capture import CameraConfig, CameraRecorder

logging.getLogger('kinesphere_link').setLevel(logging.CRITICAL)  # the failures below are meant
HAVE_WEBSOCKETS = importlib.util.find_spec('websockets') is not None
HAVE_CAMERA_STACK = all(importlib.util.find_spec(m) is not None for m in ('cv2', 'numpy', 'toml'))
QUICK = dict(startLeadMs=2000, wallClockIntervalSeconds=1, probeIntervalSeconds=0, receiverPort=0, minFreeGiB=0,
             pagePort=0)  # no page: these tests are about the link; tests/test_booth_page.py has the page


def other_workers_of(booth):
    """Stand-in workers this test process started that are still running."""
    return [pid for pid in other_workers() if str(booth.config.path.parent) in Path('/proc', str(pid), 'cmdline').read_text()]


def interpolate(points, x):
    """Piecewise-linear y at x over sorted (x, y) points; the nearest y outside them."""
    index = bisect.bisect_right(points, (x, float('inf')))
    if index == 0:
        return points[0][1]
    if index == len(points):
        return points[-1][1]
    (x0, y0), (x1, y1) = points[index - 1], points[index]
    return y0 + (x - x0) / (x1 - x0) * (y1 - y0)


def wall_ms_by_the_documented_formula(folder, name):
    """Each frame's time on the PC wall clock, from the raw files alone, as docs/KINESPHERE_LINK.md gives it."""
    camera = Path(folder) / 'multicamera'
    latches = sorted((r['cameraTimestampNs'] / 1e6, r['cameraMinusPcMs']) for r in read_jsonl(camera / f'{name}_clock.jsonl'))
    pairs = sorted((r['pcMonotonicNs'] / 1e6, r['wallMinusMonotonicMs']) for r in read_jsonl(Path(folder) / 'pc_clock.jsonl'))
    out = []
    for row in read_jsonl(camera / f'{name}_frames.jsonl'):
        pc_monotonic = row['cameraTimestampNs'] / 1e6 - interpolate(latches, row['cameraTimestampNs'] / 1e6)
        out.append(pc_monotonic + interpolate(pairs, pc_monotonic))
    return out


class BoothCase(unittest.IsolatedAsyncioTestCase):
    """A hand booth with stand-in cameras, and the link's commands as the session app sends them."""

    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.booths = []

    async def asyncTearDown(self):
        for booth in self.booths:
            await booth.close()
        self.temp.cleanup()

    def make(self, fake=None, settings=None, workers=lambda own: [], **config):
        place = self.root / f'rig{len(self.booths)}'
        place.mkdir()
        path, self.fake_path = camera_config(place, fake, **config)
        booth = HandBooth(CameraConfig.load(path), self.root / 'dataset', dict(QUICK, **(settings or {})), workers=workers)
        self.booths.append(booth)
        self.booth, self.link = booth, KinesphereLink('ws://127.0.0.1:9/ws/device', booth)
        return booth

    async def ask(self, kind, **data):
        return await self.link.handle(dict(type=kind, id=f'{kind}-1', **data))

    async def record(self, seconds=0.5, tag='P007-S1', study='hand-pose'):
        started = await self.ask('start', tag=tag, study=study)
        self.assertTrue(started['ok'], started)
        await until(lambda: self.booth.current is not None and all(self.booth.current.frames.get(c, 0) > 0 for c in self.booth.cameras), 12)
        await asyncio.sleep(seconds)
        return started


class CommandTests(BoothCase):
    async def test_ping_answers_with_this_pcs_wall_clock(self):
        self.make()
        before = time.time_ns()
        pong = await self.link.handle(dict(type='ping', seq=7, t0=123))
        self.assertEqual((pong['type'], pong['seq'], pong['t0']), ('pong', 7, 123))
        self.assertTrue(before <= pong['t1'] <= pong['t2'] <= time.time_ns())

    async def test_unknown_type_and_stop_when_idle(self):
        self.make()
        for kind in ('vibrate', 'find', 'preview', 'reboot'):
            self.assertEqual(await self.ask(kind), dict(type='ack', of=kind, id=f'{kind}-1', ok=False, reason='unknown type'))
        self.assertEqual(await self.ask('stop'), dict(type='ack', of='stop', id='stop-1', ok=True, reason=None, recording_id=None))

    async def test_tag_keeps_the_session_and_refuses_what_is_not_one(self):
        self.make()
        self.assertEqual((await self.ask('tag'))['reason'], 'no tag')
        self.assertIn("not a session's tag", (await self.ask('tag', tag='Jane-S1'))['reason'])
        self.assertIn('not a study', (await self.ask('tag', tag='P007-S1', study='Hand Pose'))['reason'])
        self.assertIn('not a session', (await self.ask('tag', tag='../P007-S1'))['reason'])
        tagged = await self.ask('tag', tag='P007-S1-r2', study='hand-pose')
        self.assertTrue(tagged['ok'])
        self.assertEqual((tagged['tag'], tagged['study']), ('P007-S1-r2', 'hand-pose'))
        status = self.link.status()
        self.assertEqual((status['type'], status['role'], status['tag'], status['study'], status['recording_id'], status['status']),
                         ('status', 'handcams', 'P007-S1-r2', 'hand-pose', None, 'Idle'))

    async def test_check_says_what_is_in_the_way(self):
        booth = self.make()
        checked = await self.ask('check')
        self.assertTrue(checked['ok'], checked)
        self.assertEqual((checked['cameras'], checked['expected'], checked['status']), (4, 4, 'Idle'))
        self.assertEqual(checked['calibration_sha256'], hashlib.sha256(Path(booth.config.data['calibration']).read_bytes()).hexdigest())
        self.assertEqual(self.link.status()['cameras'], 4)
        # A camera that is not there: named, with its serial
        self.fake_path.write_text(json.dumps(dict(missing=[SERIALS[2]])))
        checked = await self.ask('check')
        self.assertFalse(checked['ok'])
        self.assertIn(f'cam03 ({SERIALS[2]})', checked['reason'])
        self.assertEqual((checked['cameras'], checked['missing']), (3, [SERIALS[2]]))
        self.assertEqual(self.link.status()['not_ready'], [dict(sensor='cam03', name=f'cam03 ({SERIALS[2]})', why='not found')])
        self.fake_path.write_text('{}')
        # The iPhone receiver's port taken: only one of the two may hold the cameras
        with socket.socket() as receiver:
            receiver.bind(('127.0.0.1', 0))
            receiver.listen()
            booth.settings['receiverPort'] = receiver.getsockname()[1]
            self.assertTrue(port_taken(booth.settings['receiverPort']))
            checked = await self.ask('check')
            self.assertIn('iPhone receiver is running on port', checked['reason'])
            self.assertIn('iPhone receiver', (await self.ask('start', tag='P007-S1'))['reason'])
        booth.settings['receiverPort'] = free_port()
        self.assertTrue((await self.ask('check'))['ok'])
        # Another capture on this PC holds the cameras
        booth._workers = lambda own: [4242]
        self.assertIn('another capture is running on this PC', (await self.ask('check'))['reason'])
        self.assertIn('pid 4242', (await self.ask('start', tag='P007-S1'))['reason'])
        booth._workers = lambda own: []
        # No calibration, no disk space
        calibration = Path(booth.config.data['calibration'])
        calibration.rename(calibration.with_suffix('.away'))
        self.assertIn('no calibration', (await self.ask('check'))['reason'])
        calibration.with_suffix('.away').rename(calibration)
        booth.settings['minFreeGiB'] = 10 ** 9
        self.assertIn('GiB free', (await self.ask('check'))['reason'])
        self.assertFalse((self.root / 'dataset').exists())  # nothing was started by any of this

    async def test_a_recording_is_on_the_pc_wall_clock_and_the_offline_alignment_takes_it(self):
        booth = self.make()
        self.assertTrue((await self.ask('tag', tag='P007-S1', study='hand-pose'))['ok'])
        started = await self.record(seconds=2.2)
        self.assertEqual(started['recording_id'], 'P007-S1-handcams')
        folder = Path(started['path'])
        self.assertEqual(folder, (self.root / 'dataset' / 'hand-pose' / 'P007-S1-handcams').resolve())
        self.assertEqual(json.loads((folder / 'capture.json').read_text())['status'], 'recording')
        with self.assertRaisesRegex(ValueError, 'Finish capture before alignment'):
            align_session(folder)
        stopped = await self.ask('stop')
        self.assertEqual((stopped['ok'], stopped['recording_id']), (True, 'P007-S1-handcams'))
        self.assertIsNone(booth.current)

        manifest = json.loads((folder / 'capture.json').read_text())
        self.assertEqual((manifest['status'], manifest['error'], manifest['stopReason']), ('stopped', None, 'session_app_stop'))
        self.assertEqual((manifest['clockReference'], manifest['phoneEpochOffsetMs'], manifest['poseSource']), ('pc_wall', 0.0, 'multicamera'))
        self.assertEqual(manifest['kinesphere'], dict(tag='P007-S1', study='hand-pose', recording_id='P007-S1-handcams', role='handcams', rig='handbooth'))
        self.assertEqual(manifest['handPoseProcessing'], 'off')  # no GPU processing unless switched on
        self.assertTrue(all(n > 0 for n in manifest['cameraFrames'].values()), manifest['cameraFrames'])
        config = json.loads((folder / 'multicamera' / 'config.json').read_text())
        self.assertEqual((config['autoProcess'], config['clockReference'], config['maxCaptureSeconds']), (False, 'pc_wall', 14400.0))
        self.assertEqual(json.loads((folder / 'multicamera' / 'metadata.json').read_text())['clockReference'], 'pc_wall')
        stamps = json.loads((folder / 'timestamp.json').read_text())
        self.assertAlmostEqual(stamps['startedAtUnixMs'], manifest['startUnixTimeMs'])
        self.assertGreater(stamps['stoppedAtUnixMs'], stamps['startedAtUnixMs'] + 1500)
        self.assertLess(abs(stamps['stoppedAtUnixMs'] - time.time() * 1000), 5000)

        # The clock pairs: at start, while recording, at stop; raw, and as the pipeline's "pc" rows
        pairs = read_jsonl(folder / 'pc_clock.jsonl')
        self.assertEqual(pairs[0]['at'], 'start')
        self.assertEqual([p['at'] for p in pairs[-2:]], ['stop_request', 'stop'])
        self.assertGreaterEqual(sum(p['at'] == 'periodic' for p in pairs), 2)
        for pair in pairs:
            self.assertAlmostEqual(pair['wallMinusMonotonicMs'], (pair['pcWallNs'] - pair['pcMonotonicNs']) / 1e6, places=3)
        synced = read_jsonl(folder / 'clock_sync.jsonl')
        self.assertEqual(len(synced), len(pairs))
        self.assertTrue(all(r['device'] == 'pc' and r['phoneEpochOffsetMs'] == 0 for r in synced))
        self.assertAlmostEqual(synced[0]['phoneMonotonicMs'], pairs[0]['pcWallNs'] / 1e6, places=3)

        # The unchanged offline alignment puts every frame on this PC's wall clock
        report = align_session(folder)
        self.assertGreater(report['pairedFrames'], 20)
        for name in booth.cameras:
            aligned = read_jsonl(folder / 'multicamera' / f'{name}_frames_aligned.jsonl')
            formula = wall_ms_by_the_documented_formula(folder, name)
            self.assertEqual(len(aligned), manifest['cameraFrames'][name])
            for row, by_formula in zip(aligned, formula):
                self.assertLess(abs(row['unixTimeMs'] - row['truthWallNs'] / 1e6), 2.0)  # when it was really exposed
                self.assertLess(abs(row['initialAlignedUnixTimeMs'] - row['truthWallNs'] / 1e6), 2.0)  # the worker's own
                self.assertLess(abs(row['unixTimeMs'] - by_formula), 0.01)
                self.assertEqual(row['phoneMonotonicMs'], row['initialAlignedUnixTimeMs'])  # no epoch: the wall clock itself
            self.assertGreaterEqual(aligned[0]['unixTimeMs'], manifest['startUnixTimeMs'] - 2)

    async def test_a_later_start_of_the_tag_gets_the_next_id_and_another_session_waits(self):
        booth = self.make()
        first = await self.record(seconds=0.2)
        again = await self.ask('start', tag='P007-S1', study='hand-pose')  # sent again: the recording it has
        self.assertEqual((again['ok'], again['recording_id'], again['already']), (True, 'P007-S1-handcams', True))
        other = await self.ask('start', tag='P008-S1', study='hand-pose')
        self.assertEqual((other['ok'], other['reason']), (False, 'recording P007-S1-handcams: stop it first'))
        self.assertIn('stop it first', (await self.ask('tag', tag='P008-S1', study='hand-pose'))['reason'])
        self.assertEqual(self.link.status()['recording_id'], 'P007-S1-handcams')
        self.assertEqual((await self.ask('stop'))['recording_id'], 'P007-S1-handcams')
        second = await self.record(seconds=0.2)
        self.assertEqual(second['recording_id'], 'P007-S1-handcams-2')
        self.assertEqual(Path(second['path']).name, 'P007-S1-handcams-2')
        self.assertEqual(Path(second['path']).parent, Path(first['path']).parent)
        await self.ask('stop')
        other_study = await self.record(seconds=0.2, study='arm-pose-har')  # P007 of another study: its own
        self.assertEqual(other_study['recording_id'], 'P007-S1-handcams')
        self.assertEqual(Path(other_study['path']).parent.name, 'arm-pose-har')
        await self.ask('stop')
        self.assertIsNone(booth.current)

    async def test_a_start_that_cannot_open_the_cameras_is_refused_and_leaves_the_id_free(self):
        booth = self.make(fake=dict(missing=[SERIALS[1]]))
        refused = await self.ask('start', tag='P007-S1', study='hand-pose')
        self.assertFalse(refused['ok'])
        self.assertIn(f'Camera {SERIALS[1]} not found', refused['reason'])
        self.assertIsNone(booth.current)
        status = self.link.status()
        self.assertIsNone(status['recording_id'])
        self.assertTrue(status['status'].startswith('Failed: ') and SERIALS[1] in status['status'], status)
        self.assertFalse((self.root / 'dataset' / 'hand-pose' / 'P007-S1-handcams').exists())
        aside = list((self.root / 'dataset' / FAILED).iterdir())
        self.assertEqual(len(aside), 1)
        self.assertEqual(json.loads((aside[0] / 'capture.json').read_text())['status'], 'failed')
        self.fake_path.write_text('{}')  # plugged back in
        started = await self.record(seconds=0.1)
        self.assertEqual(started['recording_id'], 'P007-S1-handcams')
        self.assertEqual(self.link.status()['status'], 'Recording')
        await self.ask('stop')

    async def test_cameras_slow_to_come_up_are_answered_as_starting_and_a_stop_then_takes_it_back(self):
        booth = self.make(fake=dict(readyAfterSeconds=1.0))
        with patch('kinesphere_link.START_ACK_S', 0.2):
            started = await self.ask('start', tag='P007-S1', study='hand-pose')
        self.assertEqual((started['ok'], started['recording_id'], started['starting']), (True, 'P007-S1-handcams', True))
        status = self.link.status()  # it holds the recording, but nothing flows yet
        self.assertEqual((status['recording_id'], status['status'], status['cameras']), ('P007-S1-handcams', 'Starting cameras', 0))
        self.assertEqual(set(status['rates_hz'].values()), {0.0})
        await until(lambda: self.link.status()['status'] == 'Recording', 12)
        self.assertNotIn('starting', await self.ask('start', tag='P007-S1', study='hand-pose'))
        self.assertEqual((await self.ask('stop'))['recording_id'], 'P007-S1-handcams')
        # Stopped while they are still coming up: nothing was recorded, the id is free again
        with patch('kinesphere_link.START_ACK_S', 0.2):
            started = await self.ask('start', tag='P007-S1', study='hand-pose')
        self.assertEqual((started['recording_id'], started['starting']), ('P007-S1-handcams-2', True))
        stopped = await self.ask('stop')
        self.assertEqual(stopped['recording_id'], 'P007-S1-handcams-2')
        self.assertIsNone(booth.current)
        self.assertFalse(Path(started['path']).exists())
        self.assertFalse(other_workers_of(booth))
        self.assertIn('Stopped before the cameras had started', self.link.status()['status'])

    async def test_a_camera_failing_while_recording_ends_it_and_says_why(self):
        booth = self.make(fake=dict(failAfterFrames=10))
        started = await self.ask('start', tag='P007-S1', study='hand-pose')
        self.assertTrue(started['ok'])
        await until(lambda: booth.current is None, 12)
        status = self.link.status()
        self.assertIsNone(status['recording_id'])
        self.assertIn('frame exposure 9000.0 us != requested 2000.0 us', status['status'])
        manifest = json.loads((Path(started['path']) / 'capture.json').read_text())  # kept where it is: it has frames
        self.assertEqual(manifest['status'], 'failed')
        self.assertIn('cam01: frame exposure', manifest['error'])
        self.assertEqual(manifest['cameraFrames']['cam01'], 10)
        self.assertEqual((await self.ask('stop'))['recording_id'], None)

    async def test_list_names_what_send_would_upload_and_never_a_video(self):
        booth = self.make()
        started = await self.record(seconds=0.3)
        asked = dict(id=started['recording_id'], path=started['path'])
        gone = dict(id='P009-S1-handcams', path=str(self.root / 'dataset' / 'hand-pose' / 'P009-S1-handcams'))
        listed = (await self.ask('list', recordings=[asked, gone]))['recordings']
        self.assertEqual(listed[1], dict(id='P009-S1-handcams', path=gone['path'], found=False))
        self.assertEqual((listed[0]['found'], listed[0]['recording'], listed[0]['files'], listed[0]['bytes']), (True, True, [], 0))
        await self.ask('stop')
        listed = (await self.ask('list', recordings=[asked]))['recordings'][0]
        self.assertEqual((listed['id'], listed['path'], listed['found'], listed['recording'], listed['status']),
                         (asked['id'], asked['path'], True, False, 'stopped'))
        self.assertEqual(listed['videos'], 4)
        self.assertEqual(listed['video_bytes'], sum(p.stat().st_size for p in Path(asked['path']).glob('multicamera/rgb/*/*.mp4')))
        names = [f['path'] for f in listed['files']]
        self.assertEqual(names, ['capture.json', 'timestamp.json', 'clock_sync.jsonl', 'pc_clock.jsonl',
                                 'multicamera/config.json', 'multicamera/metadata.json', 'multicamera/status.json',
                                 'multicamera/calibration.toml',
                                 *[f'multicamera/cam0{i}_frames.jsonl' for i in range(1, 5)],
                                 *[f'multicamera/cam0{i}_clock.jsonl' for i in range(1, 5)]])
        self.assertEqual(listed['bytes'], sum(f['bytes'] for f in listed['files']))
        for name in names:
            parts = name.split('/')
            self.assertLessEqual(len(parts), 2)
            self.assertTrue(all(PART.fullmatch(part) for part in parts))
        # Derived files do not ride along, except the small alignment report
        align_session(asked['path'])
        self.assertEqual(sorted(set(small_files(asked['path'])) - set(names)), ['multicamera/alignment_report.json'])
        # Only a folder inside the dataset folder, named as the id
        for bad in (dict(id=asked['id'], path=str(self.root)), dict(id='P007-S1-handcams-2', path=asked['path']),
                    dict(id=asked['id'], path='../../' + asked['id']), dict(id='x', path=asked['path']), dict(id=asked['id'])):
            self.assertFalse((await self.ask('list', recordings=[bad]))['recordings'][0]['found'], bad)
        self.assertTrue((await self.ask('list', recordings=[dict(id=asked['id'], path='hand-pose/' + asked['id'])]))['recordings'][0]['found'])
        self.assertIsNone(booth.current)

    async def test_delete_takes_only_this_links_recordings_of_that_session(self):
        booth = self.make()
        first = await self.record(seconds=0.1)
        await self.ask('stop')
        second = await self.record(seconds=0.1)
        one, two = (dict(id=r['recording_id'], path=r['path']) for r in (first, second))
        session = dict(tag='P007-S1', study='hand-pose', from_ms=0, to_ms=int(time.time() * 1000) + 60000)
        # Not a folder that only looks like one, not one outside the dataset folder, not another session's or study's
        outside = self.root / 'elsewhere' / 'P007-S1-handcams'
        outside.mkdir(parents=True)
        (outside / 'capture.json').write_text((Path(one['path']) / 'capture.json').read_text())
        by_hand = self.root / 'dataset' / 'hand-pose' / 'P007-S1-handcams-9'
        by_hand.mkdir()
        (by_hand / 'capture.json').write_text(json.dumps(dict(status='stopped')))
        linked = self.root / 'dataset' / 'hand-pose' / 'P007-S1-handcams-8'
        linked.symlink_to(outside)
        for recordings, tag, study in (([dict(id='P007-S1-handcams', path=str(outside))], 'P007-S1', 'hand-pose'),
                                       ([dict(id='P007-S1-handcams-9', path=str(by_hand))], 'P007-S1', 'hand-pose'),
                                       ([dict(id='P007-S1-handcams-8', path=str(linked))], 'P007-S1', 'hand-pose'),
                                       ([one], 'P008-S1', 'hand-pose'), ([one], 'P007-S1', 'arm-pose-har'),
                                       ([dict(id=one['id'], path=str(self.root / 'dataset'))], 'P007-S1', 'hand-pose'),
                                       ([], 'P007-S1', 'hand-pose')):
            answer = await self.ask('delete', sessions=[dict(session, tag=tag, study=study, recordings=recordings)])
            self.assertEqual((answer['ok'], answer['deleted'], answer['busy']), (True, [], []), recordings)
        self.assertTrue(all(Path(p).is_dir() for p in (one['path'], two['path'], outside, by_hand)))
        self.assertIn("not a session's tag", (await self.ask('delete', sessions=[dict(session, tag='../x', recordings=[one])]))['reason'])
        # The session's own: the one still recording waits
        answer = await self.ask('delete', sessions=[dict(session, recordings=[one, two])])
        self.assertEqual((answer['deleted'], answer['busy']), ([one['id']], [two['id']]))
        self.assertEqual(answer['sessions'], [dict(tag='P007-S1', study='hand-pose', deleted=[one['id']], busy=[two['id']])])
        self.assertFalse(Path(one['path']).exists())
        self.assertTrue(Path(two['path']).is_dir())
        await self.ask('stop')
        answer = await self.ask('delete', sessions=[dict(session, recordings=[one, two])])
        self.assertEqual((answer['deleted'], answer['busy']), ([two['id']], []))
        self.assertEqual(sorted(p.name for p in (self.root / 'dataset' / 'hand-pose').iterdir()), ['P007-S1-handcams-8', 'P007-S1-handcams-9'])
        self.assertTrue((outside / 'capture.json').is_file())

    async def test_the_link_ending_stops_the_recording_cleanly_and_a_dead_links_leftover_is_marked(self):
        booth = self.make()
        started = await self.record(seconds=0.2)
        own = booth._own_pids()
        self.assertEqual(len(own), 1)
        self.assertIn(next(iter(own)), other_workers())  # how another link or receiver's capture is noticed
        self.assertEqual(other_workers(own), [pid for pid in other_workers() if pid not in own])
        await booth.close()
        manifest = json.loads((Path(started['path']) / 'capture.json').read_text())
        self.assertEqual((manifest['status'], manifest['stopReason']), ('stopped', 'link_shutdown'))
        self.assertEqual(json.loads((Path(started['path']) / 'multicamera' / 'status.json').read_text())['reason'], 'stopped')
        # A link that died while recording left "recording" behind: the next one marks it, so alignment takes it
        manifest['status'] = 'recording'
        (Path(started['path']) / 'capture.json').write_text(json.dumps(manifest))
        self.assertEqual(booth.recover(), [started['path']])
        self.assertEqual(json.loads((Path(started['path']) / 'capture.json').read_text())['status'], 'interrupted')
        self.assertGreater(align_session(started['path'])['pairedFrames'], 0)

    async def test_hand_pose_processing_runs_after_stop_only_when_switched_on(self):
        calls = []

        class Recorder(CameraRecorder):
            async def process_handpose(self):
                calls.append(self.config.data.get('autoProcess', True))
                return 'complete'

        self.make()
        self.booth._recorder = Recorder
        started = await self.record(seconds=0.1)
        await self.ask('stop')
        await asyncio.sleep(0.2)
        self.assertEqual(calls, [])  # the default: off
        self.booth.settings['autoProcess'] = True
        again = await self.record(seconds=0.1)
        await self.ask('stop')
        await until(lambda: json.loads((Path(again['path']) / 'capture.json').read_text())['handPoseProcessing'] == 'complete')
        self.assertEqual(calls, [True])
        self.assertEqual(json.loads((Path(started['path']) / 'capture.json').read_text())['handPoseProcessing'], 'off')


@unittest.skipUnless(HAVE_WEBSOCKETS, 'the link connects with the websockets package (the receiver environment has it)')
class LinkOverWebSocketTests(BoothCase):
    """The link against a session app: the messages as they travel, and the uploads as they arrive."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.app = await FakeSessionApp().start()
        self.make()
        self.link = KinesphereLink(self.app.url, self.booth, status_every_s=0.2)
        self.running = asyncio.ensure_future(self.link.run())
        self.device = await self.app.device()

    async def asyncTearDown(self):
        self.running.cancel()
        await asyncio.gather(self.running, return_exceptions=True)
        await self.app.stop()
        await super().asyncTearDown()

    async def test_hello_status_ping_check_tag_and_unknown_type(self):
        hello = self.device.messages[0]
        self.assertEqual((hello['type'], hello['role'], hello['kind'], hello['rig'], hello['recording_id']),
                         ('hello', 'handcams', 'cameras', 'handbooth', None))
        self.assertTrue(hello['name'] and hello['model'] and hello['os'] and hello['app_version'])
        status = await self.device.next_status()
        self.assertEqual((status['role'], status['recording_id'], status['status']), ('handcams', None, 'Idle'))
        self.assertLess(abs(status['wall_ms'] - time.time() * 1000), 2000)
        t0 = time.time_ns()
        await self.device.send(dict(type='ping', seq=41, t0=t0))
        pong = await self.device.wait(lambda m: m.get('type') == 'pong')
        t3 = time.time_ns()
        self.assertEqual((pong['seq'], pong['t0']), (41, t0))
        self.assertTrue(t0 <= pong['t1'] <= pong['t2'] <= t3)  # the same clock as the session app's: no offset
        checked = await self.device.command('check')
        self.assertEqual((checked['of'], checked['ok'], checked['cameras']), ('check', True, 4))
        self.assertEqual((await self.device.next_status())['cameras'], 4)
        tagged = await self.device.command('tag', tag='P007-S1', study='hand-pose')
        self.assertEqual((tagged['ok'], tagged['tag'], tagged['study']), (True, 'P007-S1', 'hand-pose'))
        self.assertEqual((await self.device.next_status())['tag'], 'P007-S1')
        unknown = await self.device.command('vibrate', ms=400)
        self.assertEqual((unknown['of'], unknown['ok'], unknown['reason']), ('vibrate', False, 'unknown type'))

    async def test_start_status_stop_list_and_send_with_sha256(self):
        await self.device.command('tag', tag='P007-S1', study='hand-pose')
        started = await self.device.command('start', tag='P007-S1', study='hand-pose')
        self.assertEqual((started['ok'], started['recording_id']), (True, 'P007-S1-handcams'))
        folder = Path(started['path'])
        self.assertTrue(folder.is_absolute() and folder.name == started['recording_id'])
        # From the ack on the status carries the recording; "Recording" and rates only once frames flow
        early = await self.device.next_status()
        self.assertEqual(early['recording_id'], 'P007-S1-handcams')
        self.assertEqual(set(early['rates_hz']), {'cam01', 'cam02', 'cam03', 'cam04'})
        status = await self.device.next_status(lambda s: s['status'] == 'Recording' and s['cameras'] == 4
                                               and all(rate > 5 for rate in s['rates_hz'].values()))
        self.assertEqual(status['recording_id'], 'P007-S1-handcams')
        later = await self.device.next_status(lambda s: all(s['frames'][c] > status['frames'][c] for c in s['frames']))
        self.assertGreater(later['elapsed_s'], 0)
        # While it records: a start is refused for another session, files are not offered, send is refused
        refused = await self.device.command('start', tag='P008-S1', study='hand-pose')
        self.assertEqual((refused['ok'], refused['reason']), (False, 'recording P007-S1-handcams: stop it first'))
        asked = dict(id=started['recording_id'], path=started['path'])
        listed = (await self.device.command('list', recordings=[asked]))['recordings'][0]
        self.assertEqual((listed['found'], listed['recording'], listed['files']), (True, True, []))
        path = '/api/sessions/hand-pose/P007-S1/device-files'
        busy = await self.device.command('send', recordings=[asked], path=path, **{'as': 'P007-S1-handcams'})
        self.assertEqual((busy['ok'], busy['reason'], busy['sent']), (False, 'P007-S1-handcams is still recording', 0))
        self.assertEqual(self.app.uploads, {})

        stopped = await self.device.command('stop')
        self.assertEqual((stopped['ok'], stopped['recording_id']), (True, 'P007-S1-handcams'))
        idle = await self.device.next_status(lambda s: s['recording_id'] is None)
        self.assertEqual(idle['status'], 'Idle')
        listed = (await self.device.command('list', recordings=[asked]))['recordings'][0]
        self.assertEqual((listed['recording'], listed['videos']), (False, 4))
        sent = await self.device.command('send', recordings=[asked], path=path, **{'as': 'P007-S1-handcams'})
        self.assertEqual((sent['ok'], sent['sent'], sent['bytes']), (True, len(listed['files']), listed['bytes']))
        self.assertEqual(sorted(self.app.uploads), sorted(f'{path}/P007-S1-handcams/{f["path"]}' for f in listed['files']))
        for f in listed['files']:
            arrived = self.app.uploads[f'{path}/P007-S1-handcams/{f["path"]}']
            local = (folder / f['path']).read_bytes()
            self.assertEqual(arrived['content'], local)
            self.assertEqual(arrived['sha256'], hashlib.sha256(local).hexdigest())
            self.assertEqual(arrived['bytes'], f['bytes'])
        self.assertFalse(any(name.endswith('.mp4') for name in self.app.uploads))
        self.assertIn(f'{path}/P007-S1-handcams/multicamera/cam01_frames.jsonl', self.app.uploads)
        # One recording a send, each to the folder the session app names
        two = await self.device.command('send', recordings=[asked, asked], path=path, **{'as': 'P007-S1-handcams'})
        self.assertFalse(two['ok'])
        self.assertFalse((await self.device.command('send', recordings=[asked], path=path, **{'as': '../x'}))['ok'])

    async def test_a_dropped_link_never_touches_the_recording_and_it_reconnects(self):
        started = await self.device.command('start', tag='P007-S1', study='hand-pose')
        self.assertTrue(started['ok'])
        status = await self.device.next_status(lambda s: s['status'] == 'Recording')
        before = dict(self.booth.current.frames)
        worker = self.booth.current.recorder.process.pid
        down_from = time.monotonic() * 1000
        await self.device.drop()
        await asyncio.sleep(0.5)  # nobody is connected: it goes on recording
        self.assertEqual(self.booth.current.recorder.process.pid, worker)
        self.assertIsNone(self.booth.current.recorder.process.returncode)
        again = await self.app.device(2, timeout=15)  # by itself
        up_again = time.monotonic() * 1000
        self.assertEqual(again.messages[0]['recording_id'], 'P007-S1-handcams')
        status = await again.next_status(lambda s: s['status'] == 'Recording' and s['cameras'] == 4)
        self.assertTrue(all(status['frames'][c] > before[c] for c in before), (before, status))
        repeated = await again.command('start', tag='P007-S1', study='hand-pose')  # the session app, resuming
        self.assertEqual((repeated['ok'], repeated['recording_id'], repeated['already']), (True, 'P007-S1-handcams', True))
        stopped = await again.command('stop')
        self.assertEqual(stopped['recording_id'], 'P007-S1-handcams')
        folder = Path(started['path'])
        self.assertEqual(json.loads((folder / 'capture.json').read_text())['status'], 'stopped')
        frames = read_jsonl(folder / 'multicamera' / 'cam01_frames.jsonl')
        gaps = [b['deviceMonotonicMs'] - a['deviceMonotonicMs'] for a, b in zip(frames, frames[1:])]
        self.assertLess(max(gaps), 200)  # no hole where the link was down
        while_down = [f for f in frames if down_from < f['deviceMonotonicMs'] < up_again]
        self.assertGreater(up_again - down_from, 500)
        self.assertGreater(len(while_down), (up_again - down_from) / 1000 * 50 * 0.6)  # 50 frames a second, all along

    async def test_the_session_app_not_being_up_is_waited_out(self):
        self.running.cancel()
        await asyncio.gather(self.running, return_exceptions=True)
        port = free_port()
        link = KinesphereLink(f'ws://127.0.0.1:{port}/ws/device', self.booth, status_every_s=0.2)
        self.running = asyncio.ensure_future(link.run())
        await asyncio.sleep(0.3)
        self.assertFalse(self.running.done())  # refused connections are retried, not fatal
        started = await link.handle(dict(type='start', id='s', tag='P007-S1'))  # and the booth works without a link
        self.assertTrue(started['ok'])
        await link.handle(dict(type='stop', id='t'))


@unittest.skipUnless(HAVE_WEBSOCKETS, 'the link connects with the websockets package (the receiver environment has it)')
class LinkProcessTests(unittest.IsolatedAsyncioTestCase):
    """The link as it is launched (kinesphere_link.py's main), against the stand-in session app."""

    async def test_a_closed_terminal_is_ignored_and_ending_the_link_stops_the_recording_cleanly(self):
        app = await FakeSessionApp().start()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, _ = camera_config(root, kinesphere=dict(QUICK, url=app.url, datasetDir='recordings'))
            process = await asyncio.create_subprocess_exec(
                sys.executable, str(RECEIVER / 'kinesphere_link.py'), '--camera-config', str(path), '--log-level', 'ERROR',
                env=dict(os.environ, PYTHONPATH=str(RECEIVER)), stdin=asyncio.subprocess.DEVNULL)
            try:
                device = await app.device(timeout=20)
                started = await device.command('start', tag='T001-S1', study='hand-pose')
                self.assertTrue(started['ok'], started)
                self.assertEqual(Path(started['path']), (root / 'recordings' / 'hand-pose' / 'T001-S1-handcams').resolve())
                status = await device.next_status(lambda s: s['status'] == 'Recording' and s['cameras'] == 4, timeout=15)
                process.send_signal(signal.SIGHUP)
                later = await device.next_status(lambda s: all(s['frames'][c] > status['frames'][c] + 20 for c in s['frames']), timeout=15)
                self.assertEqual(later['recording_id'], 'T001-S1-handcams')
                self.assertIsNone(process.returncode)
                process.send_signal(signal.SIGTERM)
                self.assertEqual(await asyncio.wait_for(process.wait(), 30), 0)
                manifest = json.loads((Path(started['path']) / 'capture.json').read_text())
                self.assertEqual((manifest['status'], manifest['stopReason'], manifest['error']), ('stopped', 'link_shutdown', None))
                self.assertEqual(read_jsonl(Path(started['path']) / 'pc_clock.jsonl')[-1]['at'], 'stop')
                self.assertEqual(json.loads((Path(started['path']) / 'multicamera' / 'status.json').read_text())['reason'], 'stopped')
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
                await app.stop()


@unittest.skipUnless(HAVE_CAMERA_STACK, 'the real camera worker needs OpenCV, NumPy and toml')
class RealWorkerTests(BoothCase):
    """The repo's own multicamera_worker.py and camera_probe.py, over a stand-in PySpin module."""

    async def test_a_linked_recording_through_the_real_worker_with_a_drifting_camera_clock(self):
        # cam02's clock gains 20 ms a second: more than the 100 ms reset limit within a few seconds, as a
        # free-running camera would be after an hour. A linked recording compares each latch with the one before.
        pyspin = dict(offsetsMs={SERIALS[0]: 7000, SERIALS[1]: -4000, SERIALS[2]: 90000, SERIALS[3]: 12},
                      driftPpm={SERIALS[1]: 20000})
        booth = self.make(real_worker=True, pyspin=pyspin, exposureTimeUs=2000.0, fps=25)
        checked = await self.ask('check')  # the real probe
        self.assertEqual((checked['ok'], checked['cameras']), (True, 4), checked)
        started = await self.record(seconds=6.5)
        folder = Path(started['path'])
        self.assertEqual(self.link.status()['status'], 'Recording')
        stopped = await self.ask('stop')
        self.assertEqual(stopped['recording_id'], 'P007-S1-handcams')
        manifest = json.loads((folder / 'capture.json').read_text())
        self.assertEqual((manifest['status'], manifest['error']), ('stopped', None), manifest)
        status = json.loads((folder / 'multicamera' / 'status.json').read_text())
        self.assertEqual((status['reason'], status['error']), ('stopped', None))
        self.assertTrue(all(c['frames'] > 100 and c['configuredExposureTimeUs'] == 2000.0 for c in status['cameras'].values()))
        metadata = json.loads((folder / 'multicamera' / 'metadata.json').read_text())
        self.assertEqual(metadata['clockReference'], 'pc_wall')
        self.assertIn('PC wall clock', metadata['clockMethod'])
        self.assertEqual(len(list(folder.glob('multicamera/rgb/*/segment_0000.mp4'))), 4)
        latches = read_jsonl(folder / 'multicamera' / 'cam02_clock.jsonl')
        self.assertGreater(abs(latches[-1]['cameraMinusPcMs'] - latches[0]['cameraMinusPcMs']), 100)  # it did drift that far
        report = align_session(folder)
        self.assertGreater(report['pairedFrames'], 100)
        for spec in booth.config.data['cameras']:
            truth = {r['cameraFrameId']: r['wallNs'] / 1e6 for r in read_jsonl(self.root / 'rig0' / 'truth' / f'{spec["serial"]}.jsonl')}
            aligned = read_jsonl(folder / 'multicamera' / f'{spec["name"]}_frames_aligned.jsonl')
            worst = max(abs(row['unixTimeMs'] - truth[row['cameraFrameId']]) for row in aligned)
            self.assertLess(worst, 3.0, spec)  # each frame on the PC wall clock, drift and all
            formula = wall_ms_by_the_documented_formula(folder, spec['name'])
            self.assertLess(max(abs(row['unixTimeMs'] - f) for row, f in zip(aligned, formula)), 0.01)

    async def test_the_real_probe_names_a_missing_camera(self):
        self.make(real_worker=True, pyspin=dict(missing=[SERIALS[3]]))
        checked = await self.ask('check')
        self.assertFalse(checked['ok'])
        self.assertIn(f'cam04 ({SERIALS[3]})', checked['reason'])
        refused = await self.ask('start', tag='P007-S1')
        self.assertIn(f'Camera {SERIALS[3]} not found', refused['reason'])

    async def test_an_iphone_capture_keeps_its_15_minute_limit_and_its_first_latch_reference(self):
        # The same worker without the link's settings: unchanged
        failures = []

        async def on_error(error):
            failures.append(error)

        place = self.root / 'plain'
        place.mkdir()
        path, _ = camera_config(place, real_worker=True, pyspin=dict(driftPpm={SERIALS[1]: 150000}))
        session = place / 'session'
        session.mkdir()
        recorder = CameraRecorder(CameraConfig.load(path), session, on_error)
        try:
            await recorder.open()
            now = time.monotonic_ns() / 1e6
            with self.assertRaisesRegex(RuntimeError, 'Invalid capture window'):
                await recorder.arm(now + 3000, now + 3000 + 900001, dict(offsetMs=0.0, rttMs=0.0), 0.0)
            metadata = json.loads((session / 'multicamera' / 'metadata.json').read_text())
            self.assertEqual(metadata['clockMethod'], 'camera latch -> PC monotonic -> iPhone frozen epoch')
            await until(lambda: failures, 10)
            self.assertIn('cam02: Camera clock discontinuity >100 ms', failures[0])
        finally:
            await recorder.stop()


class LauncherAndViewerTests(unittest.TestCase):
    def test_the_launcher_starts_the_link_with_the_receiver_python(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = camera_config(directory)
            result = subprocess.run([sys.executable, str(RECEIVER.parent / 'scripts' / 'run.py'), '--config', str(path),
                                     '--dry-run', 'kinesphere', '--url', 'ws://127.0.0.1:1/ws/device'],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(shlex.split(result.stdout)[1:], ['-u', str(RECEIVER / 'kinesphere_link.py'), '--camera-config',
                                                              str(path.resolve()), '--url', 'ws://127.0.0.1:1/ws/device'])

    def test_the_link_refuses_settings_it_does_not_know(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = camera_config(directory, kinesphere=dict(autoProces=True))
            result = subprocess.run([sys.executable, str(RECEIVER / 'kinesphere_link.py'), '--camera-config', str(path)],
                                    capture_output=True, text=True, env=dict(PYTHONPATH=str(RECEIVER), PATH='/usr/bin:/bin'))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Unknown kinesphere setting(s): autoProces', result.stderr)

    @unittest.skipUnless(HAVE_CAMERA_STACK, 'the viewer builder needs OpenCV, NumPy and toml')
    def test_the_viewer_takes_a_linked_recording_without_watch_data(self):
        from visualize_multicamera import watch_imu
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            self.assertEqual(watch_imu(session, dict(source='kinesphere_link', phoneEpochOffsetMs=0.0)), [])
            with self.assertRaises(FileNotFoundError):  # an iPhone capture without its Watch file is still an error
                watch_imu(session, dict(phoneEpochOffsetMs=0.0))
            (session / 'imudata_aligned.jsonl').write_text(json.dumps(dict(unixTimeMs=1.0)) + '\n')
            self.assertEqual(watch_imu(session, dict(source='kinesphere_link')), [dict(unixTimeMs=1.0)])


if __name__ == '__main__':
    unittest.main()
