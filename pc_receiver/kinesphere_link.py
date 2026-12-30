"""The hand booth's link to the Kinesphere session app, so its device pages can check, start and stop the four
cameras with the phones, the watches and the multi-camera room. No iPhone and no port 8765 are involved.

    python scripts/run.py kinesphere [--url ws://127.0.0.1:8100/ws/device]

It connects to the session app as role "handcams" and reconnects by itself. The recording belongs to this process,
not to the connection: a dropped link never touches a recording. It speaks the JSON messages of the session app's
device link (kinesphere-session, devices/link.py), as the multi-camera room's link does
(MultiCameraTracking, multi_camera/backend/kinesphere_link.py):

    booth -> app  hello    on connect: {type, role: "handcams", kind: "cameras", rig: "handbooth", name, model, os,
                           app_version, recording_id}
    booth -> app  status   every 1 s: {type, role, recording_id, cameras, status, tag, study, wall_ms, frames,
                           rates_hz, elapsed_s, not_ready}. recording_id: from the start's ack until the recording's
                           files are final (null otherwise). cameras: how many are writing frames (recording), or
                           were found when last looked for (idle). frames / rates_hz: per camera, frames written so
                           far and per second now, so "recording" is only believed once frames flow
    app -> booth  ping     {type, seq, t0}  ->  pong {type, seq, t0, t1, t2}; t1, t2 from time.time_ns() (this PC's
                           wall clock, which is the session app's clock and the reference of a linked recording)
    app -> booth  check    {type, id}  ->  ack {cameras, expected, calibration, calibration_sha256, free_gb, status}:
                           the four configured cameras are found, a calibration is configured, nothing else holds
                           the cameras (no other capture running, the iPhone receiver's port free), disk space;
                           ok: false with a plain reason otherwise
    app -> booth  tag      {type, id, tag, study}  ->  ack {tag, study}: the session to record next
    app -> booth  start    {type, id, tag, study}  ->  ack {recording_id, path}: the four-camera capture starts
                           (the same worker, checks and files as an iPhone capture). recording_id is <tag>-handcams
                           (-2, -3 for a later start of the same tag), path the recording's folder (absolute; its
                           name is the id). A start of the session it is already recording is answered with that
                           recording (already: true); of another session, refused until stop
    app -> booth  stop     {type, id}  ->  ack {recording_id}: stopped cleanly (null: nothing was recording)
    app -> booth  list     {type, id, recordings: [{id, path}]}  ->  ack {recordings: [{id, path, found, recording,
                           videos, video_bytes, files: [{path, bytes}], bytes, status, frames}]}: files are the small
                           files `send` would upload now (none while it records: they are still growing)
    app -> booth  send     {type, id, recordings: [{id, path}], path, as}  ->  ack {sent, bytes, files}: uploads one
                           recording's small files by HTTP PUT to <app>/<path>/<as>/<file> with their sha256
                           (X-Sha256), never the videos (FILES below). Refused only while it records
    app -> booth  delete   {type, id, sessions: [{tag, study, from_ms, to_ms, recordings: [{id, path}]}]}  ->  ack
                           {deleted, busy, sessions: [{tag, study, deleted, busy}]}: a session deleted in the session
                           app takes its recordings here, every file. Only a recording listed by id and path, whose
                           folder is inside this link's dataset folder, is named as the id, and was made by this
                           link for that tag (its capture.json says so); one still recording is busy
    booth -> app  ack      {type, of, id, ok, reason, ...}; any other type: ok false, reason "unknown type"

The timeline. An iPhone capture maps camera -> PC monotonic -> phone. Here there is no phone, so this PC's wall
clock (time.time_ns()) plays it: the worker is armed with phoneMinusPcMs = wall - monotonic and
phoneEpochOffsetMs = 0, and the link records wall/monotonic pairs at start, every few seconds and at stop, raw in
pc_clock.jsonl and as the `device: "pc"` rows align_multicamera.py reads in clock_sync.jsonl. So for every frame

    pcMonotonicMs = cameraTimestampNs / 1e6 - cameraMinusPcMs        (interpolated over camNN_clock.jsonl)
    pcWallMs      = pcMonotonicMs + wallMinusMonotonicMs             (interpolated over pc_clock.jsonl)

which is exactly what align_multicamera.align_session computes as unixTimeMs. See docs/KINESPHERE_LINK.md.

The page. The link has no screen, and whoever runs a session may sit at another PC, over SSH. So the link serves
a page on 127.0.0.1 (kinesphere.pagePort, 8770; --page-port; 0: none) for a forwarded port: a live view of the four
cameras and what the booth is doing (booth_page.py, booth_live.py). The page starts and stops nothing. While
somebody has it open and nothing records, a second program has the cameras (camera_preview.py); a start takes them
back first, always. scripts/booth.sh starts and stops the link from an SSH shell.

Settings: an optional "kinesphere" object in the camera config (configs/multicamera.local.json), see SETTINGS.
Only `websockets` is needed besides the standard library.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import signal
import socket
import time
import urllib.request
from pathlib import Path

from booth_live import LiveView
from multicamera_capture import CameraConfig, CameraRecorder

logger = logging.getLogger('kinesphere_link')

ROLE = 'handcams'
RIG = 'handbooth'
VERSION = '0.2.0'
DEFAULT_URL = 'ws://127.0.0.1:8100/ws/device'
TAG = re.compile(r'[PXT]\d{3}-S\d+(?:-r\d+)?')
STUDY = re.compile(r'[a-z0-9][a-z0-9-]{0,39}')
RECORDING = re.compile(r'(?P<tag>[PXT]\d{3}-S\d+(?:-r\d+)?)-handcams(?:-(?P<n>[1-9]\d*))?')
PART = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
"""A part of an uploaded file's name, as the session app accepts it."""
FAILED = '_failed'
"""<dataset>/_failed/: starts that never saved a frame (a camera missing, ...), with their logs; their id is free again."""
UNFINISHED = ('preparing', 'synchronizing', 'armed', 'recording')
CLOCK_REFERENCE = 'pc_wall'
CLOCK_NOTE = ('No iPhone. The reference clock is this PC wall clock, time.time_ns(), in ms since 1970 (the Kinesphere '
              'session app clock). Fields named phone* hold that clock: phoneEpochOffsetMs is 0, so phoneMonotonicMs '
              'equals unixTimeMs. pc_clock.jsonl has the raw PC monotonic/wall pairs.')

SETTINGS = dict(
    url=None,                     # the session app's device link; --url and KINESPHERE_URL come first
    datasetDir=None,              # where linked recordings go (relative to the config file); default data/dataset_kinesphere
    autoProcess=False,            # run the GPU hand pose processing after each stop (process_multicamera.py)
    maxRecordingSeconds=14400,    # the worker's own end, if stop never comes
    wallClockIntervalSeconds=10,  # how often a PC monotonic/wall pair is recorded while recording
    probeIntervalSeconds=30,      # how often the cameras are looked for while idle (0: only on check)
    receiverPort=8765,            # the iPhone receiver's port: check and start refuse while it is taken (0: not looked at)
    minFreeGiB=5,                 # check and start refuse below this much free disk space
    startLeadMs=3000,             # from arming the worker to the first saved frame (the worker needs more than 1500)
    pagePort=8770,                # the booth's page (live view, status) on 127.0.0.1; --page-port comes first (0: no page)
    liveViewFps=4,                # pictures a second on the page while idle
    liveViewWidth=480,            # their width in pixels
    liveWhileRecording=True,      # pictures from the recording itself, about 2 a second (False: none while it records)
)
START_ACK_S = 8.0
"""How long a start waits for the cameras before it answers "starting" (the session app waits 10 s for the ack)."""
STOP_ACK_S = 8.0
PROBE_WAIT_S = 3.5
"""How long a check waits for a fresh look at the cameras (the session app waits 5 s for the ack)."""
PROBE_TIMEOUT_S = 20.0
LIVE_RETRY_WINDOW_S = 15.0
"""A start this soon after the live view let go of the cameras gets a second try at opening them."""
LIVE_RETRY_PAUSE_S = 3.5
"""The pause before that second try (a camera's heartbeat timeout, after which it is free whatever happened)."""


def clock_ms():
    return time.monotonic_ns() / 1e6


def wall_pair(samples=5):
    """This PC's wall clock against its monotonic clock (the worker's clock, CLOCK_MONOTONIC): the tightest of a
    few brackets, as the worker latches a camera's clock."""
    best = None
    for _ in range(samples):
        before = time.monotonic_ns()
        wall = time.time_ns()
        after = time.monotonic_ns()
        if best is None or after - before < best[2] - best[0]:
            best = (before, wall, after)
    before, wall, after = best
    monotonic = (before + after) // 2
    return dict(pcMonotonicNs=monotonic, pcWallNs=wall, bracketNs=after - before,
                pcMonotonicMs=monotonic / 1e6, pcWallMs=wall / 1e6,
                wallMinusMonotonicMs=(wall - monotonic) / 1e6, uncertaintyMs=(after - before) / 2e6)


def clock_sync_row(pair):
    """A pair as align_multicamera.py reads the PC's clock against the phone's, the PC wall clock being the phone."""
    return dict(device='pc', deviceMinusPhoneMs=-pair['wallMinusMonotonicMs'], phoneMonotonicMs=pair['pcWallMs'],
                phoneEpochOffsetMs=0.0, uncertaintyMs=pair['uncertaintyMs'], simulated=True,
                clockReference=CLOCK_REFERENCE)


def other_workers(own=()):
    """Camera workers running on this PC that are not this link's (an iPhone capture, a calibration take): pids."""
    found = []
    try:
        entries = os.listdir('/proc')
    except OSError:
        return found
    for entry in entries:
        if not entry.isdigit() or int(entry) in own or int(entry) == os.getpid():
            continue
        try:
            argv = Path('/proc', entry, 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        if argv and b'python' in os.path.basename(argv[0]) and any(
                os.path.basename(a) == b'multicamera_worker.py' for a in argv[1:]):
            found.append(int(entry))
    return sorted(found)


def port_taken(port):
    """Whether something listens on a TCP port of this PC (nothing is connected to, nothing is disturbed)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(('0.0.0.0', int(port)))
        except OSError:
            return True
    return False


def port_listening(port):
    """Whether something listens on a TCP port of this PC, read from /proc/net (nothing is bound, nothing is
    connected to). None where that cannot be read."""
    found = False
    for table in ('/proc/net/tcp', '/proc/net/tcp6'):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        found = True
        for row in rows:
            fields = row.split()
            if len(fields) > 3 and fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == int(port):
                return True
    return False if found else None


def write_json(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def put(url, path):
    """One file to the session app (PUT, its sha256 to check): None once it is there, else why not."""
    try:
        with open(path, 'rb') as handle:
            request = urllib.request.Request(url, data=handle, method='PUT', headers={
                'X-Sha256': sha256(path), 'Content-Length': str(os.path.getsize(path)),
                'Content-Type': 'application/octet-stream'})
            with urllib.request.urlopen(request, timeout=300) as response:
                return None if 200 <= response.status < 300 else f'{response.status} {response.read(200)!r}'
    except Exception as exc:  # answered, never fatal
        return f'{type(exc).__name__}: {exc}'


def small_files(folder):
    """FILES: what `send` uploads of a recording, by the name the session app receives ({name: path}). The frame
    times and clocks, what was recorded with which settings and calibration; never the videos, never derived
    pose results."""
    folder = Path(folder)
    camera = folder / 'multicamera'
    names = ['capture.json', 'timestamp.json', 'clock_sync.jsonl', 'pc_clock.jsonl']
    names += [f'multicamera/{n}' for n in ('config.json', 'metadata.json', 'status.json', 'calibration.toml',
                                           'alignment_report.json')]
    for pattern in ('*_frames.jsonl', '*_clock.jsonl'):
        names += sorted(f'multicamera/{p.name}' for p in camera.glob(pattern))
    return {name: folder / name for name in names
            if (folder / name).is_file() and all(PART.fullmatch(part) for part in name.split('/'))}


class Recording:
    """The recording this link runs now: from a start until its files are final."""

    def __init__(self, rid, path, tag, study, recorder):
        self.id, self.path, self.tag, self.study, self.recorder = rid, Path(path), tag, study, recorder
        self.state = 'starting'  # starting -> recording -> stopping
        self.manifest = {}
        self.committed = False
        self.closed = False
        self.error = None
        self.start_task = self.monitor_task = None
        self.start_pc_ms = None
        self.start_wall_ms = None
        self.last_pair = None
        self.max_step_ms = 0.0
        self.pairs = 0
        self.frames = {}
        self.rates = {}
        self.gaps = {}
        self.config = None    # the worker's camera config (CameraConfig)
        self.live_dir = None  # where the worker puts small pictures for the page (booth_live.py); None: none
        self.asked = None
        self._offsets = {}
        self._ids = {}
        self._counted = None

    def count_frames(self, cameras):
        """Frames written so far by each camera (the lines of its camNN_frames.jsonl, read on from last time), how
        many a second since the last look, and how many the camera made in between that are not there (gaps in
        its frame IDs, as the worker's final frameIdGaps counts them)."""
        now = time.monotonic()
        for name in cameras:
            before = self.frames.get(name, 0)
            try:
                with (self.path / 'multicamera' / f'{name}_frames.jsonl').open('rb') as handle:
                    handle.seek(self._offsets.get(name, 0))
                    data = handle.read()
            except OSError:
                data = b''
            data = data[:data.rfind(b'\n') + 1]  # whole lines only: the rest is read next time
            self._offsets[name] = self._offsets.get(name, 0) + len(data)
            self.frames[name] = before + data.count(b'\n')
            if data:
                try:
                    lines = data.splitlines()
                    first = self._ids.setdefault(name, int(json.loads(lines[0])['cameraFrameId']))
                    self.gaps[name] = max(0, int(json.loads(lines[-1])['cameraFrameId']) - first + 1 - self.frames[name])
                except (ValueError, KeyError, TypeError):
                    pass
            if self._counted is not None and now > self._counted:
                self.rates[name] = round((self.frames[name] - before) / (now - self._counted), 1)
            else:
                self.rates.setdefault(name, 0.0)
        self._counted = now


class HandBooth:
    """The four cameras as the link drives them: one recording at a time, through the capture path of an iPhone
    capture (CameraRecorder -> multicamera_worker.py), with this PC's wall clock in the phone's place."""

    def __init__(self, config, dataset, settings=None, recorder=CameraRecorder, workers=other_workers,
                 port_taken=port_taken):
        self.config = config
        self.dataset = Path(dataset).resolve()
        self.settings = dict(SETTINGS, **{k: v for k, v in (settings or {}).items() if k in SETTINGS})
        self._recorder, self._workers, self._port_taken = recorder, workers, port_taken
        self.cameras = [spec['name'] for spec in config.data['cameras']]
        self.current = None
        self.session = None  # {tag, study}: what the session app last sent
        self.last_error = None
        self.seen = None  # the last look for the cameras: {found, missing, error, at}
        self.last_start = None      # how the last start went: {recording_id, live_view_release_ms, ...}, for the page
        self.last_recording = None  # how the last recording ended: {id, status, error, frames, cameras}, for the page
        self.live = LiveView(self)  # the page's live view; it never has the cameras unless the page is on
        self._probing = None
        self._lock = asyncio.Lock()
        self._processing = asyncio.Lock()
        self._tasks = set()
        if float(self.settings['startLeadMs']) < 2000:
            raise ValueError('kinesphere.startLeadMs must be at least 2000 (the worker needs 1500 ms after arming)')

    # --- what it is doing ---------------------------------------------------------------------------------------

    def recording_id(self):
        return self.current.id if self.current else None

    def is_recording(self, rid):
        return self.current is not None and self.current.id == rid

    def camera_count(self):
        recording = self.current
        if recording is not None:
            return sum(1 for name in self.cameras if recording.rates.get(name, 0) > 0)
        return len((self.seen or {}).get('found') or [])

    def status_text(self):
        recording = self.current
        if recording is None:
            return f'Failed: {self.last_error}'[:240] if self.last_error else 'Idle'
        if recording.state == 'stopping':
            return 'Stopping'
        if recording.state == 'recording' and any(recording.frames.values()):
            return 'Recording'
        return 'Starting cameras'

    def not_ready(self):
        """What would keep a start from recording, as far as is known without touching the cameras."""
        if self.current is not None:
            return []
        rows = []
        by_serial = {spec['serial']: spec['name'] for spec in self.config.data['cameras']}
        for serial in (self.seen or {}).get('missing') or []:
            name = by_serial.get(serial, serial)
            rows.append(dict(sensor=name, name=f'{name} ({serial})', why='not found'))
        if (self.seen or {}).get('error'):
            rows.append(dict(sensor='cameras', name='Cameras', why=self.seen['error']))
        return rows

    def status(self):
        recording = self.current
        out = dict(recording_id=self.recording_id(), cameras=self.camera_count(), status=self.status_text(),
                   tag=(self.session or {}).get('tag'), study=(self.session or {}).get('study'),
                   wall_ms=int(time.time() * 1000), not_ready=self.not_ready())
        if recording is not None:
            out.update(frames={name: recording.frames.get(name, 0) for name in self.cameras},
                       rates_hz={name: recording.rates.get(name, 0.0) for name in self.cameras},
                       elapsed_s=(round(max(0.0, (clock_ms() - recording.start_pc_ms) / 1000), 1)
                                  if recording.start_pc_ms is not None else None))
        return out

    # --- is it free ---------------------------------------------------------------------------------------------

    def _own_pids(self):
        process = getattr(self.current.recorder, 'process', None) if self.current else None
        return {process.pid} if process is not None else set()

    def in_use(self, passive=False):
        """Why the cameras are another program's now, as far as it shows without touching them; None if they are
        not. passive: the port is looked up in /proc/net instead of being bound for an instant (the live view
        asks every second)."""
        others = self._workers(self._own_pids())
        if others:
            return (f'the cameras are in use: another capture is running on this PC (camera worker, pid '
                    f'{", ".join(map(str, others))}). Stop it first')
        port = int(self.settings['receiverPort'] or 0)
        taken = port_listening(port) if port and passive else None
        if port and (self._port_taken(port) if taken is None else taken):
            return (f'the iPhone receiver is running on port {port} (scripts/run.py collect): stop it first, '
                    'only one of the two may hold the cameras')
        return None

    def busy(self):
        """Why a capture cannot start now, as far as it shows without touching the cameras; None if it can."""
        why = self.in_use()
        if why:
            return why
        calibration = Path(self.config.data['calibration'])
        if not calibration.is_file():
            return f'no calibration: {calibration} is missing'
        free = self.free_gib()
        if free < float(self.settings['minFreeGiB']):
            return f'only {free:.1f} GiB free under {self.dataset}: at least {self.settings["minFreeGiB"]} needed'
        return None

    def free_gib(self):
        place = self.dataset
        while not place.exists() and place != place.parent:
            place = place.parent
        return shutil.disk_usage(place).free / 1024 ** 3

    async def probe(self):
        """Looks for the configured cameras (camera_probe.py in the PySpin environment: no camera is initialized).
        One look at a time; never while a capture holds them. While the page's live view has them open, it is
        the live view that says which are there, and no second program looks."""
        end = time.monotonic() + PROBE_WAIT_S - 0.5
        while self.live.holding():
            seen = self.live.seen()
            if seen is not None:
                if self.current is None:
                    self.seen = seen
                return seen
            if time.monotonic() > end:
                return self.seen  # still opening them: what was known before (a check says "check again")
            await asyncio.sleep(0.05)
        if self._probing is None or self._probing.done():
            self._probing = asyncio.ensure_future(self._probe())
        return await asyncio.shield(self._probing)

    async def _probe(self):
        serials = [spec['serial'] for spec in self.config.data['cameras']]
        result = dict(found=[], missing=serials, error=None)
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                self.config.data['python'], '-u', str(Path(__file__).with_name('camera_probe.py')),
                '--serials', ','.join(serials), stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(process.communicate(), PROBE_TIMEOUT_S)
            lines = [line for line in out.decode(errors='replace').splitlines() if line.startswith('{')]
            if process.returncode or not lines:
                detail = (err.decode(errors='replace').strip().splitlines() or ['no answer'])[-1]
                result['error'] = f'could not look for the cameras: {detail}'[:200]
            else:
                answer = json.loads(lines[-1])
                result.update(found=list(answer.get('found') or []), missing=list(answer.get('missing') or []))
        except asyncio.TimeoutError:
            result['error'] = f'looking for the cameras took more than {PROBE_TIMEOUT_S:.0f} s'
        except (OSError, ValueError) as exc:
            result['error'] = f'could not look for the cameras: {exc}'[:200]
        finally:
            if process is not None and process.returncode is None:
                process.kill()
                await process.wait()
        result['at'] = time.monotonic()
        if self.current is None:  # a capture started meanwhile holds them: what it finds counts, not this
            self.seen = result
        return result

    async def probe_loop(self):
        """While idle, looks for the cameras now and then, so the status says how many there are."""
        while True:
            every = float(self.settings['probeIntervalSeconds'] or 0)
            if every > 0 and self.current is None and not self.live.holding() and not self._workers(self._own_pids()):
                try:
                    await self.probe()
                except Exception as exc:  # never fatal
                    logger.warning('Looking for the cameras failed: %s', exc)
            await asyncio.sleep(every if every > 0 else 5.0)

    async def check(self):
        """(why not, or None; what to tell)."""
        recording = self.current
        calibration = Path(self.config.data['calibration'])
        facts = dict(expected=len(self.cameras), calibration=str(calibration),
                     free_gb=round(self.free_gib(), 1), status=self.status_text())
        if calibration.is_file():
            facts['calibration_sha256'] = sha256(calibration)
        if recording is not None:  # this link's own recording holds them: nothing to look for
            return None, dict(facts, cameras=self.camera_count(), recording_id=recording.id)
        why = self.busy()
        if why:
            return why, dict(facts, cameras=self.camera_count())
        looking = asyncio.ensure_future(self.probe())
        done, _ = await asyncio.wait({looking}, timeout=PROBE_WAIT_S)
        seen = looking.result() if done else self.seen
        fresh = seen is not None and time.monotonic() - seen['at'] < max(60.0, 2 * float(self.settings['probeIntervalSeconds'] or 0))
        if not fresh:
            return 'still looking for the cameras: check again in a few seconds', dict(facts, cameras=0)
        facts['cameras'] = len(seen['found'])
        if seen['error']:
            return seen['error'], facts
        if seen['missing']:
            by_serial = {spec['serial']: spec['name'] for spec in self.config.data['cameras']}
            missing = ', '.join(f'{by_serial.get(s, s)} ({s})' for s in seen['missing'])
            return (f'{len(seen["found"])} of {len(self.cameras)} cameras found; not found: {missing}. Check their '
                    'power and network, and that SpinView is closed'), dict(facts, missing=seen['missing'])
        self.last_error = None
        return None, facts

    # --- the session --------------------------------------------------------------------------------------------

    def take_session(self, message):
        """The session a tag or start brings ({tag, study}); kept. Why not, or None."""
        tag = str(message.get('tag') or '')
        study = str(message.get('study') or '')
        if not tag:
            return None if self.session else 'no session: send its tag first'
        if not TAG.fullmatch(tag):
            return f"not a session's tag: {tag!r}"
        if study and not STUDY.fullmatch(study):
            return f'not a study: {study!r}'
        recording = self.current
        if recording is not None and (recording.tag, recording.study) != (tag, study or None):
            return f'recording {recording.id}: stop it first'
        self.session = dict(tag=tag, study=study or None)
        return None

    def _next(self, tag, study):
        """The next recording of a session: its id and folder. <tag>-handcams, then -2, -3."""
        parent = self.dataset / study if study else self.dataset
        number = 1
        while True:
            rid = f'{tag}-{ROLE}' + (f'-{number}' if number > 1 else '')
            if not (parent / rid).exists():
                return rid, parent / rid
            number += 1

    # --- start --------------------------------------------------------------------------------------------------

    async def start(self, message):
        """(the recording, why not, already recording it)."""
        asked = time.monotonic()
        async with self._lock:
            why = self.take_session(message)
            if why:
                return None, why, False
            recording = self.current
            if recording is not None:
                if recording.state == 'stopping':
                    return None, f'{recording.id} is still stopping: start again in a few seconds', False
                return recording, None, True
            why = self.busy()
            if why:
                return None, why, False
            session = dict(self.session)  # as it is now: a tag that arrives while the cameras are let go is the next one's
            try:
                # A start comes before the page's live view, always: from here no live view begins, and the one
                # that has the cameras lets go of them before the worker is started.
                released = await self.live.take_for_start()
                recording = self._prepare(session, asked, released)
            finally:
                self.live.start_done()
            if self._probing is not None and not self._probing.done():
                # A look for the cameras is under way: let it finish before the worker takes them
                await asyncio.wait({self._probing}, timeout=3.0)
            recording.start_task = asyncio.ensure_future(self._bring_up(recording))
            logger.info('Starting %s in %s', recording.id, recording.path)
        await asyncio.wait({recording.start_task}, timeout=max(0.1, START_ACK_S - (time.monotonic() - asked)))
        if recording.closed or recording.error:
            return None, recording.error or 'the cameras did not start', False
        return recording, None, False

    def _prepare(self, session, asked, released):
        """The recording a start makes, its folder and its worker (not started yet); it is `current` from here."""
        tag, study = session['tag'], session['study']
        rid, path = self._next(tag, study)
        path.mkdir(parents=True)
        data = dict(self.config.data, autoProcess=bool(self.settings['autoProcess']),
                    clockReference=CLOCK_REFERENCE, clockDiscontinuityReference='previous',
                    workerNewSession=True,
                    maxCaptureSeconds=float(self.settings['maxRecordingSeconds']),
                    kinesphere=dict(self.config.data.get('kinesphere') or {}, tag=tag, study=study, recording_id=rid))
        recording = Recording(rid, path, tag, study, None)
        tap = self.live.tap(rid)
        if tap:  # small pictures of the frames it saves, for the page
            data['livePreview'] = tap
            recording.live_dir = Path(tap['dir'])
        recording.asked = asked
        recording.config = CameraConfig(self.config.path, data)
        since = self.live.released_ago()
        recording.recorder = self._attempt(recording, again=since is not None and since < LIVE_RETRY_WINDOW_S)
        self.last_start = dict(recording_id=rid, at=time.time(),
                               live_view_release_ms=released['ms'] if released else None,
                               live_view_release=released['how'] if released else None, second_try=False)
        recording.manifest = dict(
            schemaVersion=2, sessionId=rid, source='kinesphere_link', linkVersion=VERSION, poseSource='multicamera',
            kinesphere=dict(tag=tag, study=study, recording_id=rid, role=ROLE, rig=RIG),
            clockReference=CLOCK_REFERENCE, clockNote=CLOCK_NOTE, phoneClockSimulated=True, phoneEpochOffsetMs=0.0,
            maxDurationSeconds=float(self.settings['maxRecordingSeconds']),
            poseTimestampMeaning='Camera hardware timestamps mapped to PC monotonic then to the PC wall clock; offline triangulation',
            coordinateSpace='Camera calibration world, metres',
            handPoseProcessing='pending' if self.settings['autoProcess'] else 'off',
            hardwareExposureSynchronized=False)
        self._manifest(recording, status='synchronizing')
        self.current, self.last_error = recording, None
        return recording

    def _attempt(self, recording, again=False):
        """A recorder for one try at bringing the worker up. again: if this one cannot open the cameras there will
        be a second try (_open), so its failure is not the start's yet."""
        attempt = dict(quiet=again)

        async def failed(error):
            if not attempt['quiet']:
                await self._worker_failed(recording, error)

        recorder = self._recorder(recording.config, recording.path, failed)
        recorder.attempt = attempt
        return recorder

    async def _open(self, recording):
        """Starts the worker and waits until its cameras deliver. If the page's live view had the cameras a moment
        ago and the worker cannot open them, once more after a pause: a start never fails because of the live
        view. The first try's log is kept beside the second's."""
        first = recording.recorder
        again = first.attempt['quiet']
        try:
            await first.open()
            first.attempt['quiet'] = False
            return
        except asyncio.TimeoutError:
            raise
        except Exception as exc:
            if not again:
                raise
            logger.warning('%s: the cameras did not open right after the live view let go of them (%s); trying '
                           'once more in %.1f s', recording.id, exc, LIVE_RETRY_PAUSE_S)
        try:
            await first.stop()
        except Exception:
            pass
        await asyncio.sleep(LIVE_RETRY_PAUSE_S)
        if (recording.path / 'multicamera').is_dir():
            (recording.path / 'multicamera').rename(recording.path / 'multicamera_first_try')
        recording.recorder = self._attempt(recording)
        if self.last_start and self.last_start['recording_id'] == recording.id:
            self.last_start['second_try'] = True
        await recording.recorder.open()

    async def _bring_up(self, recording):
        try:
            await self._open(recording)
            if self.last_start and self.last_start['recording_id'] == recording.id:
                ready = time.monotonic() - recording.asked
                self.last_start.update(cameras_ready_s=round(ready, 2),
                                       first_frame_s=round(ready + float(self.settings['startLeadMs']) / 1000, 2))
                logger.info('%s: cameras ready %.2f s after the start was asked%s; first saved frame %.2f s after it',
                            recording.id, ready, '' if self.last_start['live_view_release_ms'] is None else
                            f' ({self.last_start["live_view_release_ms"]} ms of that for the live view to let go)',
                            self.last_start['first_frame_s'])
            pair = wall_pair()
            self._note_pair(recording, pair, 'start')
            start = clock_ms() + float(self.settings['startLeadMs'])
            end = start + float(self.settings['maxRecordingSeconds']) * 1000
            offset = pair['wallMinusMonotonicMs']
            # The PC wall clock is the "phone": its offset from the PC's monotonic clock, and no epoch to add.
            await recording.recorder.arm(start, end, dict(offsetMs=offset, rttMs=2 * pair['uncertaintyMs']), 0.0)
            recording.start_pc_ms, recording.start_wall_ms = start, start + offset
            self._manifest(recording, status='armed', startPcMonotonicMs=start, startPhoneMonotonicMs=start + offset,
                           startUnixTimeMs=start + offset, pcMinusPhoneMs=-offset, latestEndUnixTimeMs=end + offset)
            await recording.recorder.commit()
            recording.committed = True
            recording.state = 'recording'
            self._manifest(recording, status='recording')
            recording.monitor_task = asyncio.ensure_future(self._monitor(recording))
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            await self._finish(recording, 'failed', error='The cameras were not ready in time; see multicamera/worker.log')
        except Exception as exc:
            await self._finish(recording, 'failed', error=str(exc) or type(exc).__name__)

    async def _worker_failed(self, recording, error):
        """The camera worker ended by itself (CameraRecorder's on_error). Before the commit, the start reports it."""
        recording.error = recording.error or str(error)
        if recording.committed:
            await self._finish(recording, 'interrupted', error=str(error))

    async def _monitor(self, recording):
        """While it records: counts the frames each second, records a clock pair every few seconds, and notices the
        worker reaching its own end."""
        every = max(1.0, float(self.settings['wallClockIntervalSeconds']))
        last_pair = time.monotonic()
        while not recording.closed:
            await asyncio.sleep(1.0)
            if recording.closed or recording.state != 'recording':
                return
            recording.count_frames(self.cameras)
            if time.monotonic() - last_pair >= every:
                last_pair = time.monotonic()
                self._note_pair(recording, wall_pair(), 'periodic')
            process = getattr(recording.recorder, 'process', None)
            if process is not None and process.returncode is not None:
                self._spawn(self._finish(recording, 'finished', reason='worker_ended'))
                return

    # --- stop ---------------------------------------------------------------------------------------------------

    async def stop(self, reason='session_app_stop'):
        """(the recording's id or None, still finalizing)."""
        if self.current is None and self._lock.locked():
            async with self._lock:  # a start is taking the cameras from the live view: it is that one to stop
                pass
        recording = self.current
        if recording is None:
            return None, False
        if not recording.closed:  # else it is ending already (the worker failed, or an earlier stop)
            self._spawn(self._finish(recording, 'stopped', reason=reason))
        await self._ended(recording, STOP_ACK_S)
        return recording.id, self.current is recording

    async def _ended(self, recording, seconds):
        end = time.monotonic() + seconds
        while self.current is recording and time.monotonic() < end:
            await asyncio.sleep(0.02)

    async def _finish(self, recording, status, error=None, reason=None):
        """Ends a recording, however it ends: the worker stopped and its last status kept, the clock pairs closed,
        the manifest and timestamp.json written."""
        if recording.closed:
            return
        recording.closed = True
        recording.state = 'stopping'
        try:
            await self._end(recording, status, error, reason)
        except Exception as exc:  # a full disk, a folder gone: said, and the booth is free again
            logger.exception('%s: ending it failed', recording.id)
            self.last_error = f'{recording.id}: {type(exc).__name__}: {exc}'
            try:
                await recording.recorder.stop()
            except Exception:
                pass
        finally:
            if self.current is recording:
                self.current = None

    async def _end(self, recording, status, error, reason):
        if status == 'stopped' and not recording.committed:
            status, error = 'failed', 'Stopped before the cameras had started'
        recording.error = error or recording.error
        current = asyncio.current_task()
        for task in (recording.start_task, recording.monitor_task):
            if task is not None and task is not current and not task.done():
                task.cancel()
        stop_pair = wall_pair()
        if recording.committed:
            self._note_pair(recording, stop_pair, 'stop_request')
        result = None
        try:
            result = await recording.recorder.stop()
            if result.get('error') and recording.committed:  # as an iPhone capture ends: the worker's word counts
                status, error = 'failed', result['error']
        except Exception as exc:
            status, error = 'failed', error or f'Camera finalization: {exc}'
        if recording.committed:
            self._note_pair(recording, wall_pair(), 'stop')
        recording.count_frames(self.cameras)
        frames = dict(recording.frames)
        for name, stats in ((result or {}).get('cameras') or {}).items():
            frames[name] = stats.get('frames', frames.get(name, 0))
        error = error or recording.error if status in ('failed', 'interrupted') else error
        updates = dict(status=status, error=error, stopReason=reason, cameraFrames=frames,
                       pcWallClockPairs=recording.pairs, pcWallClockMaxStepMs=recording.max_step_ms,
                       finishedServerUnixTimeMs=int(time.time() * 1000))
        if result is not None:
            updates['cameraStatus'] = result
        if recording.start_wall_ms is not None:
            stopped = max(recording.start_wall_ms, stop_pair['pcWallMs'])
            updates['endUnixTimeMs'] = stopped
            write_json(recording.path / 'timestamp.json', dict(
                sessionId=recording.id, startedAtUnixMs=recording.start_wall_ms, stoppedAtUnixMs=stopped,
                source='kinesphere_link', clockReference=CLOCK_REFERENCE, kinesphere=recording.manifest['kinesphere']))
        self._manifest(recording, **updates)
        kept = recording.path
        if status in ('failed', 'interrupted') and not any(frames.values()):
            kept = self._set_aside(recording)
        self.last_recording = dict(id=recording.id, tag=recording.tag, study=recording.study, status=status,
                                   error=error, frames=frames, path=str(kept), ended_ms=int(time.time() * 1000),
                                   cameras=(result or {}).get('cameras') or {})
        if error:
            self.last_error = error
            logger.error('%s %s: %s (%s)', recording.id, status, error, kept)
        else:
            logger.info('%s %s: %s frames in %s', recording.id, status, sum(frames.values()), kept)
        if (self.settings['autoProcess'] and recording.committed and status in ('stopped', 'finished')
                and kept == recording.path):
            self._spawn(self._process(recording))

    def _set_aside(self, recording):
        """A start that saved no frame: its folder (the worker's log, the reason) goes to <dataset>/_failed/, so
        the session's next start gets the id it would have had."""
        target = self.dataset / FAILED / f'{recording.id}_{time.strftime("%Y%m%d_%H%M%S")}'
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            number = 1
            while target.exists():
                number += 1
                target = target.with_name(f'{target.name.rsplit("__", 1)[0]}__{number}')
            recording.path.rename(target)
            return target
        except OSError as exc:
            logger.warning('Could not set %s aside: %s', recording.path, exc)
            return recording.path

    async def _process(self, recording):
        """The hand pose processing of an iPhone capture (CameraRecorder.process_handpose), one at a time; only
        with kinesphere.autoProcess."""
        self._manifest(recording, handPoseProcessing='queued')
        async with self._processing:
            self._manifest(recording, handPoseProcessing='processing')
            try:
                self._manifest(recording, handPoseProcessing=await recording.recorder.process_handpose())
            except Exception as exc:
                self._manifest(recording, handPoseProcessing='failed', handPoseError=str(exc))

    async def close(self):
        """The link process is ending: a recording still running is stopped cleanly first."""
        recording = self.current
        if recording is not None:
            await self.stop('link_shutdown')
            await self._ended(recording, 20)
        await self.live.close()

    # --- its files ----------------------------------------------------------------------------------------------

    def _spawn(self, coroutine):
        task = asyncio.ensure_future(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _manifest(self, recording, **updates):
        recording.manifest.update(updates)
        if recording.path.is_dir():
            write_json(recording.path / 'capture.json', recording.manifest)

    def _note_pair(self, recording, pair, at):
        """A PC monotonic/wall pair: raw in pc_clock.jsonl, and as the pipeline reads it in clock_sync.jsonl."""
        previous = recording.last_pair
        step = pair['wallMinusMonotonicMs'] - previous['wallMinusMonotonicMs'] if previous else 0.0
        recording.max_step_ms = max(recording.max_step_ms, abs(step))
        recording.last_pair = pair
        recording.pairs += 1
        if abs(step) > 5:
            logger.warning('%s: this PC wall clock moved %.1f ms against its monotonic clock since the last pair '
                           '(a time step?)', recording.id, step)
        try:
            with (recording.path / 'pc_clock.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(dict(pair, at=at, stepSincePreviousMs=step,
                                             method='time.time_ns bracketed by time.monotonic_ns')) + '\n')
            with (recording.path / 'clock_sync.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(dict(clock_sync_row(pair), at=at)) + '\n')
        except OSError as exc:
            logger.warning('%s: clock pair not written: %s', recording.id, exc)

    def recover(self):
        """Recordings a link that died left unfinished (their manifest still says recording): marked interrupted, so
        the offline alignment takes them. Only when no camera worker is running."""
        if self._workers(()):
            return []
        marked = []
        for manifest_path in list(self.dataset.glob('*/capture.json')) + list(self.dataset.glob('*/*/capture.json')):
            manifest = read_json(manifest_path)
            if (not manifest or manifest.get('source') != 'kinesphere_link' or manifest.get('status') not in UNFINISHED
                    or FAILED in manifest_path.parts):
                continue
            manifest.update(status='interrupted', error='The link ended while this was recording; inspect partial data',
                            finishedServerUnixTimeMs=int(time.time() * 1000))
            write_json(manifest_path, manifest)
            marked.append(str(manifest_path.parent))
        return marked

    def folder(self, asked):
        """The folder of a recording the session app names ({id, path} as start answered), or None: only a folder
        inside the dataset folder (not the folder itself, not through a link), named as the id, with a manifest."""
        rid, given = str(asked.get('id') or ''), str(asked.get('path') or '')
        if not RECORDING.fullmatch(rid) or not given:
            return None
        path = Path(given) if os.path.isabs(given) else self.dataset / given
        if path.is_symlink():
            return None
        real = Path(os.path.realpath(path))
        if real.name != rid or self.dataset not in real.parents or FAILED in real.relative_to(self.dataset).parts:
            return None
        if not real.is_dir() or not (real / 'capture.json').is_file():
            return None
        return real

    def describe(self, asked):
        """A recording for `list`."""
        rid = asked.get('id')
        folder = self.folder(asked)
        if folder is None:
            return dict(id=rid, path=asked.get('path'), found=False)
        recording = self.is_recording(rid)
        videos = sorted((folder / 'multicamera' / 'rgb').glob('*/segment_*.mp4'))
        files = {} if recording else small_files(folder)
        manifest = read_json(folder / 'capture.json') or {}
        sizes = [dict(path=name, bytes=path.stat().st_size) for name, path in files.items()]
        return dict(id=rid, path=str(folder), found=True, recording=recording, videos=len(videos),
                    video_bytes=sum(v.stat().st_size for v in videos), files=sizes,
                    bytes=sum(f['bytes'] for f in sizes), status=manifest.get('status'),
                    frames=manifest.get('cameraFrames'), processing=manifest.get('handPoseProcessing'))

    def delete(self, session):
        """A deleted session's recordings here: (deleted ids, busy ids). See the module's `delete`."""
        tag, study = str(session.get('tag') or ''), str(session.get('study') or '')
        deleted, busy = [], []
        for asked in session.get('recordings') or []:
            rid = str(asked.get('id') or '')
            match = RECORDING.fullmatch(rid)
            folder = self.folder(asked)
            if folder is None or match is None or match.group('tag') != tag:
                continue
            made = (read_json(folder / 'capture.json') or {})
            mine = made.get('kinesphere') or {}
            if made.get('source') != 'kinesphere_link' or mine.get('recording_id') != rid or mine.get('tag') != tag \
                    or (mine.get('study') or '') != study:
                continue
            if self.is_recording(rid):
                busy.append(rid)
                continue
            shutil.rmtree(folder)
            deleted.append(rid)
            logger.info('Deleted %s (%s): its session %s/%s was deleted in the session app', rid, folder, study, tag)
        return deleted, busy


class KinesphereLink:
    def __init__(self, url, booth, status_every_s=1.0):
        self.url = url
        self.booth = booth
        self.status_every_s = status_every_s
        self.connected_at = None  # time.time() since when it is connected to the session app; None: it is not
        self._ws = None
        self._answers = set()

    def hello(self):
        return dict(type='hello', role=ROLE, kind='cameras', rig=RIG, name='Hand booth cameras',
                    model='FLIR GigE x4 (3DHandPoseCollection)', os=f'{platform.system()} {platform.release()}'.strip(),
                    app_version=VERSION, recording_id=self.booth.recording_id())

    def status(self):
        return dict(type='status', role=ROLE, **self.booth.status())

    # --- commands -----------------------------------------------------------------------------------------------

    async def handle(self, message):
        """The answer to one message from the session app (None for none)."""
        kind = message.get('type')
        if kind == 'ping':
            t1 = time.time_ns()
            return dict(type='pong', seq=message.get('seq'), t0=message.get('t0'), t1=t1, t2=time.time_ns())
        if kind not in ('check', 'tag', 'start', 'stop', 'list', 'send', 'delete'):
            return self._ack(message, 'unknown type')
        try:
            return await getattr(self, '_' + kind)(message)
        except Exception as exc:  # a failed command is answered, never fatal
            logger.exception('Kinesphere %s failed', kind)
            return self._ack(message, f'{type(exc).__name__}: {exc}')

    def _ack(self, message, reason, **extra):
        return dict(type='ack', of=message.get('type'), id=message.get('id'), ok=reason is None, reason=reason, **extra)

    async def _check(self, message):
        why, facts = await self.booth.check()
        return self._ack(message, why, **facts)

    async def _tag(self, message):
        if not message.get('tag'):
            return self._ack(message, 'no tag')
        why = self.booth.take_session(message)
        return self._ack(message, why, **(self.booth.session if why is None else {}))

    async def _start(self, message):
        recording, why, already = await self.booth.start(message)
        if recording is None:
            return self._ack(message, why)
        extra = dict(already=True) if already else {}
        if recording.state == 'starting':
            extra['starting'] = True  # the cameras are still coming up: the status says when frames flow, or why not
        return self._ack(message, None, recording_id=recording.id, path=str(recording.path), **extra)

    async def _stop(self, message):
        rid, finalizing = await self.booth.stop()
        return self._ack(message, None, recording_id=rid, **(dict(stopping=True) if finalizing else {}))

    async def _list(self, message):
        return self._ack(message, None, recordings=[self.booth.describe(r) for r in message.get('recordings') or []])

    async def _send(self, message):
        base = re.sub(r'^ws', 'http', re.match(r'^(wss?://[^/]+)', self.url).group(1)) + str(message.get('path') or '')
        name = str(message.get('as') or '')
        if not PART.fullmatch(name):
            return self._ack(message, 'no folder to send it as', sent=0, bytes=0)
        asked = message.get('recordings') or []
        if len(asked) != 1:
            return self._ack(message, 'one recording a send: each goes to its own folder', sent=0, bytes=0)
        folder = self.booth.folder(asked[0])
        if folder is None:
            return self._ack(message, f'no recording {asked[0].get("id")} under {self.booth.dataset}', sent=0, bytes=0)
        if self.booth.is_recording(asked[0].get('id')):
            return self._ack(message, f'{asked[0].get("id")} is still recording', sent=0, bytes=0)
        sent, size = [], 0
        loop = asyncio.get_running_loop()
        for rel, path in small_files(folder).items():
            why = await loop.run_in_executor(None, put, f'{base}/{name}/{rel}', path)
            if why:
                return self._ack(message, f'{rel}: {why}', sent=len(sent), bytes=size, files=sent)
            sent.append(rel)
            size += path.stat().st_size
        logger.info('Sent %d files of %s to the session app', len(sent), asked[0].get('id'))
        return self._ack(message, None, sent=len(sent), bytes=size, files=sent)

    async def _delete(self, message):
        sessions = message.get('sessions') or []
        for session in sessions:
            if not TAG.fullmatch(str(session.get('tag') or '')):
                return self._ack(message, f"not a session's tag: {session.get('tag')!r}")
        deleted, busy, answers = [], [], []
        for session in sessions:
            gone, waiting = self.booth.delete(session)
            deleted += gone
            busy += waiting
            answers.append(dict(tag=session.get('tag'), study=session.get('study'), deleted=gone, busy=waiting))
        return self._ack(message, None, deleted=deleted, busy=busy, sessions=answers)

    # --- the connection -----------------------------------------------------------------------------------------

    async def run(self):
        """Connects, and reconnects after a drop, until cancelled. Nothing here touches a recording."""
        import websockets  # imported here so the module loads (and its commands can be tested) without it

        backoff = 1.0
        while True:
            try:
                async with websockets.connect(self.url) as ws:
                    self._ws = ws
                    self.connected_at = time.time()
                    backoff = 1.0
                    logger.info('Kinesphere link connected to %s', self.url)
                    await ws.send(json.dumps(self.hello()))
                    status_task = asyncio.ensure_future(self._status_loop(ws))
                    try:
                        async for text in ws:
                            message = json.loads(text)
                            if message.get('type') == 'ping':  # at once: the clock exchange must not wait for a command
                                await ws.send(json.dumps(await self.handle(message)))
                            else:
                                self._answer(ws, message)
                    finally:
                        self.connected_at = None
                        status_task.cancel()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # the session app may not be up yet
                logger.debug('Kinesphere link down (%s); retrying in %.0f s', exc, backoff)
            self.connected_at = None
            if self._ws is not None:
                logger.info('Kinesphere link to %s dropped; reconnecting', self.url)
            self._ws = None
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 10.0)

    def _answer(self, ws, message):
        """A command runs beside the connection (a start or a send takes seconds; pings and statuses go on)."""
        async def answer():
            reply = await self.handle(message)
            if reply is not None:
                try:
                    await ws.send(json.dumps(reply))
                except Exception as exc:  # the link dropped meanwhile: the command was still carried out
                    logger.info('Answer to %s not delivered (%s)', message.get('type'), exc)
        task = asyncio.ensure_future(answer())
        self._answers.add(task)
        task.add_done_callback(self._answers.discard)

    async def _status_loop(self, ws):
        while True:
            await asyncio.sleep(self.status_every_s)
            await ws.send(json.dumps(self.status()))


async def serve(url, config, dataset, page_port=None):
    booth = HandBooth(config, dataset, config.data.get('kinesphere'))
    booth.dataset.mkdir(parents=True, exist_ok=True)
    for folder in booth.recover():
        logger.warning('Marked as interrupted (left unfinished by an earlier link): %s', folder)
    link = KinesphereLink(url, booth)
    page = None
    port = int(booth.settings['pagePort'] or 0) if page_port is None else int(page_port)
    if port:
        from booth_page import BoothPage  # here, so the link loads without it where there is no page
        try:
            page = await BoothPage(booth, link).start(port)
            logger.info('Booth page: http://127.0.0.1:%d (this PC only; over SSH, forward port %d and open '
                        'http://localhost:%d)', page.port, page.port, page.port)
        except OSError as exc:  # the port is taken: the link works without its page
            page = None
            logger.error('Booth page: off, port %d could not be opened (%s). The link itself runs', port, exc)
    else:
        logger.info('Booth page: off (pagePort 0)')
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopping.set)
    # A closed terminal must not end a recording: run it under tmux or nohup all the same.
    loop.add_signal_handler(signal.SIGHUP, lambda: logger.warning('SIGHUP ignored: stop the link with Ctrl-C or SIGTERM'))
    logger.info('Hand booth link: role %s, session app %s, recordings in %s, hand pose processing after stop: %s',
                ROLE, url, booth.dataset, 'on' if booth.settings['autoProcess'] else 'off')
    tasks = [asyncio.ensure_future(link.run()), asyncio.ensure_future(booth.probe_loop())]
    if page is not None:
        tasks.append(asyncio.ensure_future(booth.live.run()))
    try:
        await stopping.wait()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if page is not None:
            await page.stop()
        if booth.current is not None:
            logger.warning('Stopping %s: the link is ending', booth.current.id)
        await booth.close()


def main():
    parser = argparse.ArgumentParser(description='Link the hand booth cameras to the Kinesphere session app (role handcams).')
    parser.add_argument('--camera-config', type=Path, required=True, help='Multicamera JSON configuration')
    parser.add_argument('--url', help=f'The session app device link (default: KINESPHERE_URL, the config, or {DEFAULT_URL})')
    parser.add_argument('--dataset-dir', type=Path, help='Where linked recordings go (default: the config, or data/dataset_kinesphere)')
    parser.add_argument('--page-port', type=int, help='The booth page (live view, status) on 127.0.0.1 '
                        f'(default: the config, or {SETTINGS["pagePort"]}; 0: no page)')
    parser.add_argument('--log-level', default='INFO')
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format='%(asctime)s %(levelname)s %(message)s')
    config = CameraConfig.load(args.camera_config)
    settings = config.data.get('kinesphere') or {}
    if not isinstance(settings, dict):
        raise SystemExit('"kinesphere" in the camera config must be an object')
    unknown = sorted(set(settings) - set(SETTINGS))
    if unknown:
        raise SystemExit(f'Unknown kinesphere setting(s): {", ".join(unknown)}; known: {", ".join(SETTINGS)}')
    url = args.url or os.environ.get('KINESPHERE_URL', '').strip() or settings.get('url') or DEFAULT_URL
    if not re.match(r'^wss?://[^/]+', url):
        raise SystemExit(f'Not a WebSocket URL: {url}')
    if args.dataset_dir:
        dataset = args.dataset_dir
    elif settings.get('datasetDir'):
        dataset = Path(settings['datasetDir']).expanduser()
        dataset = dataset if dataset.is_absolute() else config.path.parent / dataset
    else:
        dataset = Path(__file__).resolve().parents[1] / 'data' / 'dataset_kinesphere'
    if args.page_port is not None and not 0 <= args.page_port < 65536:
        raise SystemExit(f'Not a port: {args.page_port}')
    asyncio.run(serve(url, config, dataset, args.page_port))


if __name__ == '__main__':
    main()
