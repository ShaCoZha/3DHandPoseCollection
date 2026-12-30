"""The hand booth's live view, as the Kinesphere link keeps it for the booth's page (booth_page.py).

Who has the cameras:

    nobody on the page          nobody: the cameras are closed, as before there was a page. The link only looks for
                                them now and then (camera_probe.py, which opens none)
    somebody on the page, idle  camera_preview.py, a process of the PySpin environment this starts and stops. It
                                has the four cameras open with a recording's picture settings and writes small
                                JPEGs to a folder in memory (/dev/shm)
    a recording                 multicamera_worker.py, as ever. A start comes first, always: the link stops
                                camera_preview.py and waits until it has let go (HandBooth.start), and only then
                                starts the worker. While it records, the pictures on the page are small copies of
                                frames the worker has just saved (preview_tap.py), about two a second; with
                                kinesphere.liveWhileRecording false there are none and the page shows the last
                                ones from before the start, greyed
    another program             (an iPhone capture's receiver on port 8765, a calibration take's worker): nobody
                                here. Looked for every second; the live view lets go as soon as one shows

"Somebody on the page" means a browser asked for a picture in the last VIEWER_LINGER_S seconds. The page asks only
while its tab is visible and its live view is not paused, so a tab in the background holds no camera.

The pictures are a convenience. Nothing in here can fail a check, a start or a recording: every failure of the
live view ends the live view, is shown on the page, and is tried again later.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger('kinesphere_link')

TICK_S = 0.2
VIEWER_LINGER_S = 10.0
"""How long after the last picture was asked for the cameras stay open."""
RELEASE_S = 5.0
"""How long camera_preview.py gets to let go of the cameras when told to; then it is killed."""
KILL_SETTLE_S = 3.5
"""After a kill, before anything else opens the cameras: a camera gives up a controller that went silent only
after its heartbeat timeout (GigE: about 3 s by default)."""
RETRY_S = 15.0
"""After the live view failed (a camera held by another program, a cable): when it is tried again."""
TAP_FPS = 2.0
"""Pictures a second from a recording (the worker's capture threads make the small copies)."""
JPEG_QUALITY = 70
FRESH_S = 3.0
"""A picture older than this is not "live" any more."""


@dataclass
class Frame:
    jpeg: bytes
    seq: int       # the file's modification time, ns: newer is larger, also across a restart of the link
    at: float      # when it was written, s since 1970
    source: str    # 'idle' (camera_preview.py) or the recording's id (the worker)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


class LiveView:
    def __init__(self, booth):
        self.booth = booth
        self.enabled = False     # the page is on (enable): without it nothing here ever runs
        self.paused = False      # the page's switch: no live view until switched back
        self.blocked = False     # a start is taking the cameras
        self.root = None
        self.process = None      # camera_preview.py, while it has the cameras
        self.directory = None
        self.ready = False
        self.state = {}          # its cameras, as its state.json says
        self.tap_state = (None, {})  # (recording id, the worker's cameras as its tap's state.json says)
        self.frames = {}
        self.error = None
        self.retry_at = 0.0
        self.taken = None        # why the cameras are another program's now
        self.last_release = None
        self.released_at = None
        self._asked = None
        self._looked = 0.0
        self._stamps = {}
        self._launches = 0
        self._releasing = False
        self._lock = asyncio.Lock()
        self._arrived = asyncio.Condition()
        self._tasks = set()

    # --- the page's side ----------------------------------------------------------------------------------------

    def enable(self):
        """Makes the folder the pictures pass through, in memory if the PC has /dev/shm."""
        base = '/dev/shm' if os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK | os.X_OK) else None
        for left in Path(base or tempfile.gettempdir()).glob('handbooth-live-*'):
            try:  # a link that was killed left its folder: gone, if that link is
                pid = int(left.name.split('-')[2])
                if left.stat().st_uid == os.getuid() and not pid_alive(pid):
                    shutil.rmtree(left, ignore_errors=True)
            except (OSError, ValueError, IndexError):
                pass
        self.root = Path(tempfile.mkdtemp(prefix=f'handbooth-live-{os.getpid()}-', dir=base))
        self.enabled = True

    def viewer(self):
        """A browser asked for a picture: somebody is watching."""
        self._asked = time.monotonic()

    def watching(self):
        return self._asked is not None and time.monotonic() - self._asked < VIEWER_LINGER_S

    def pause(self, paused):
        self.paused = bool(paused)
        if not self.paused:
            self.retry_at = 0.0  # switched back on: try now

    def holding(self):
        """camera_preview.py is running: the live view has the cameras."""
        return self.process is not None

    def released_ago(self):
        """Seconds since the live view last let go of the cameras; None if it never had them."""
        return None if self.released_at is None else time.monotonic() - self.released_at

    async def newer(self, name, have, timeout=1.0):
        """The camera's newest picture if it is another than `have` (its seq), waiting up to `timeout` for one."""
        def other():
            frame = self.frames.get(name)
            return frame is not None and frame.seq != have
        if not other():
            try:
                async with self._arrived:
                    await asyncio.wait_for(self._arrived.wait_for(other), timeout)
            except asyncio.TimeoutError:
                return None
        return self.frames.get(name)

    def mode(self):
        """(what the pictures on the page are now, in a word; and in a sentence)."""
        recording = self.booth.current
        fps = min(TAP_FPS, float(self.booth.config.data['fps']))
        if recording is not None:
            fresh = [f for f in self.frames.values() if f.source == recording.id and time.time() - f.at < FRESH_S]
            if fresh:
                return 'recording', (f'Recording: these are frames the recording has just saved, about '
                                     f'{fps:g} a second.')
            if getattr(recording, 'live_dir', None) is None:
                return 'recording_paused', ('Recording: live view paused. The pictures are the last ones from '
                                            'before the start.')
            if recording.state == 'stopping':
                return 'recording_paused', 'The recording is stopping: live view paused.'
            if not any(recording.frames.values()):
                return 'starting', 'The recording is starting: live view paused until its first frames are saved.'
            return 'recording_paused', 'Recording: no picture from the recording right now. The recording itself is not affected.'
        if not self.enabled:
            return 'off', 'The live view is off.'
        if self.paused:
            return 'paused', 'Live view paused: the cameras are closed.'
        if self.blocked:
            return 'starting', 'A recording is starting: live view paused.'
        if self.taken:
            return 'blocked', f'No live view: {self.taken}.'
        if self.holding():
            states = [c.get('state') for c in self.state.values()]
            if self.ready and 'live' in states:
                missing = [name for name, c in self.state.items() if c.get('state') == 'missing']
                return 'live', ('Live.' if not missing else f'Live; not found: {", ".join(missing)}.')
            return 'opening', 'Opening the cameras.'
        if self.error:
            wait = max(0, round(self.retry_at - time.monotonic()))
            return 'error', f'No live view: {self.error}. Trying again in {wait} s.'
        if not self.watching():
            return 'closed', 'The cameras are closed: nobody is watching.'
        return 'opening', 'Opening the cameras.'

    def summary(self):
        mode, note = self.mode()
        return dict(mode=mode, note=note, paused=self.paused, watching=self.watching(), holding=self.holding(),
                    error=self.error, in_use=self.taken, last_release=self.last_release,
                    while_recording=bool(self.booth.settings['liveWhileRecording']),
                    fps=float(self.booth.settings['liveViewFps']), width=int(self.booth.settings['liveViewWidth']))

    # --- the booth's side ---------------------------------------------------------------------------------------

    def seen(self):
        """Which cameras are there, as a look for them would answer (HandBooth.probe), if the live view has them
        all open and showing or plainly not found. None when it cannot say: then the ordinary look decides."""
        if not self.holding() or not self.ready:
            return None
        specs = self.booth.config.data['cameras']
        states = {spec['serial']: (self.state.get(spec['name']) or {}).get('state') for spec in specs}
        if any(state not in ('live', 'missing') for state in states.values()):
            return None
        return dict(found=[s for s, state in states.items() if state == 'live'],
                    missing=[s for s, state in states.items() if state == 'missing'], error=None,
                    at=time.monotonic(), by='live view')

    def tap(self, rid):
        """The worker's `livePreview` for a recording about to start ({dir, everyMs, width, quality}), or None:
        no page, or kinesphere.liveWhileRecording is off."""
        if not self.enabled or not self.booth.settings['liveWhileRecording']:
            return None
        try:
            directory = self.root / f'recording-{rid}'
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True)
        except OSError as exc:
            logger.warning('No pictures from this recording on the page: %s', exc)
            return None
        fps = min(TAP_FPS, float(self.booth.config.data['fps']))
        return dict(dir=str(directory), everyMs=round(1000 / fps), width=int(self.booth.settings['liveViewWidth']),
                    quality=JPEG_QUALITY)

    async def take_for_start(self):
        """A recording is starting: no live view from this instant, and the cameras are let go before this
        returns. What the letting go took ({ms, how}), or None if the live view did not have them."""
        self.blocked = True
        return await self.release('a recording is starting')

    def start_done(self):
        """The start is through (HandBooth.current says the rest) or was refused."""
        self.blocked = False

    async def release(self, why):
        """Lets go of the cameras if the live view has them: {ms, how, why, at} once they are free, else None."""
        async with self._lock:
            process = self.process
            if process is None:
                return None
            began = time.monotonic()
            how = 'asked'
            self._releasing = True
            try:
                if process.returncode is None:
                    try:
                        process.stdin.write(b'{"type":"stop"}\n')
                        await process.stdin.drain()
                        process.stdin.close()
                    except (OSError, RuntimeError):
                        pass  # it is ending already
                    try:
                        await asyncio.wait_for(process.wait(), RELEASE_S)
                    except asyncio.TimeoutError:
                        how = 'killed'
                        logger.warning('Live view: camera_preview.py (pid %d) did not let go within %.0f s: killed; '
                                       'waiting %.1f s for the cameras to notice', process.pid, RELEASE_S, KILL_SETTLE_S)
                        process.kill()
                        await process.wait()
                        await asyncio.sleep(KILL_SETTLE_S)
            finally:
                if process.returncode is None:  # cancelled while waiting: never leave it with the cameras
                    process.kill()
                self._releasing = False
                self._gone(process)
            self.last_release = dict(ms=round((time.monotonic() - began) * 1000), how=how, why=why, at=time.time())
            logger.info('Live view: cameras let go in %d ms (%s): %s', self.last_release['ms'], how, why)
            return self.last_release

    def _gone(self, process):
        if self.process is process:
            self.process, self.ready, self.state = None, False, {}
            self.released_at = time.monotonic()
            if self.directory is not None:
                shutil.rmtree(self.directory, ignore_errors=True)
                self.directory = None

    async def close(self):
        """The link is ending."""
        self.enabled = False
        try:
            await self.release('the link is ending')
        finally:
            for task in list(self._tasks):
                task.cancel()
            if self.root is not None:
                shutil.rmtree(self.root, ignore_errors=True)

    # --- the loop -----------------------------------------------------------------------------------------------

    async def run(self):
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # never fatal, never the recording's problem
                logger.exception('Live view')
                await asyncio.sleep(1.0)
            await asyncio.sleep(TICK_S)

    def _why_not(self):
        if not self.enabled:
            return 'the page is off'
        if self.paused:
            return 'live view paused on the page'
        if self.blocked or self.booth.current is not None:
            return 'a recording has the cameras'
        if self.taken:
            return self.taken
        if not self.watching():
            return 'nobody is watching'
        return None

    async def tick(self):
        if self._collect():
            async with self._arrived:
                self._arrived.notify_all()
        now = time.monotonic()
        if now - self._looked >= 1.0:
            self._looked = now
            self._sweep()
            if self.enabled and not self.paused and self.booth.current is None and (self.holding() or self.watching()):
                # Has another program taken the cameras, or is about to (the iPhone receiver's port)? Looked up
                # beside the loop (it reads /proc), so the link's clock answers to the session app never wait.
                self.taken = await asyncio.get_running_loop().run_in_executor(None, self.booth.in_use, True)
            else:
                self.taken = None
        why = self._why_not()
        if self.holding():
            if why:
                await self.release(why)
            elif self.booth.current is None:
                seen = self.seen()
                if seen is not None:
                    self.booth.seen = seen
        elif why is None and now >= self.retry_at:
            probing = self.booth._probing
            if probing is None or probing.done():  # one look at the cameras at a time
                await self._launch()

    def _sweep(self):
        """Folders of recordings that are over."""
        if self.root is None:
            return
        current = getattr(self.booth.current, 'live_dir', None)
        for left in self.root.glob('recording-*'):
            if current is None or left != current:
                shutil.rmtree(left, ignore_errors=True)

    def _collect(self):
        """Takes in the pictures written since the last look. True if there is a new one."""
        recording = self.booth.current
        if recording is not None:
            directory, source = getattr(recording, 'live_dir', None), recording.id
        elif self.holding():
            directory, source = self.directory, 'idle'
        else:
            return False
        if directory is None:
            return False
        fresh = False
        for name in self.booth.cameras:
            path = directory / f'{name}.jpg'
            try:
                stamp = path.stat().st_mtime_ns
                if self._stamps.get(name) == (directory, stamp):
                    continue
                data = path.read_bytes()
            except OSError:
                continue
            self._stamps[name] = (directory, stamp)
            self.frames[name] = Frame(data, stamp, stamp / 1e9, source)
            fresh = True
        try:
            stamp = (directory / 'state.json').stat().st_mtime_ns
        except OSError:
            return fresh
        if self._stamps.get('state.json') != (directory, stamp):
            state = read_json(directory / 'state.json')
            if state is not None and isinstance(state.get('cameras'), dict):
                self._stamps['state.json'] = (directory, stamp)
                if source == 'idle':
                    self.state = state['cameras']
                else:
                    self.tap_state = (source, state['cameras'])
        return fresh

    async def _launch(self):
        async with self._lock:
            if self._why_not() or self.holding():
                return
            data = self.booth.config.data
            self._launches += 1
            directory = self.root / f'idle-{self._launches}'
            config = dict(cameras=data['cameras'], fps=data['fps'], calibration=data['calibration'],
                          previewFps=float(self.booth.settings['liveViewFps']),
                          width=int(self.booth.settings['liveViewWidth']), quality=JPEG_QUALITY)
            if 'exposureTimeUs' in data:
                config['exposureTimeUs'] = data['exposureTimeUs']
            try:
                directory.mkdir()
                (self.root / 'preview.json').write_text(json.dumps(config, indent=2))
                process = await asyncio.create_subprocess_exec(
                    data['python'], '-u', str(Path(__file__).with_name('camera_preview.py')),
                    '--config', str(self.root / 'preview.json'), '--output', str(directory),
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    start_new_session=True)  # as the worker: Ctrl-C reaches the link, which then stops it
            except OSError as exc:
                self._failed(f'could not start the live view: {exc}')
                return
            self.process, self.directory, self.ready, self.state, self.error = process, directory, False, {}, None
            logger.info('Live view: somebody is on the page; opening the cameras (camera_preview.py, pid %d)', process.pid)
            for work in (self._read(process), self._errors(process)):
                task = asyncio.ensure_future(work)
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    def _failed(self, why):
        self.error = str(why)[:300]
        self.retry_at = time.monotonic() + RETRY_S
        logger.warning('Live view: %s (trying again in %.0f s while somebody is on the page)', self.error, RETRY_S)

    async def _read(self, process):
        """What camera_preview.py says, and its end if it ends by itself (a camera it could not open, a crash)."""
        final = None
        try:
            while line := await process.stdout.readline():
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if message.get('type') == 'ready' and process is self.process:
                    self.ready = True
                    self._collect()
                    logger.info('Live view: cameras open (%d showing%s)', len(message.get('live') or []),
                                f', not found: {", ".join(message["missing"])}' if message.get('missing') else '')
                elif message.get('type') == 'finished':
                    final = message
        except (OSError, ValueError):
            pass
        code = await process.wait()
        if self._releasing or process is not self.process:
            return  # it was told to end
        self._gone(process)
        why = (final or {}).get('error') or f'camera_preview.py ended by itself (exit {code}); see the link\'s log'
        self._failed(why)

    async def _errors(self, process):
        """Its stderr goes to the link's log."""
        try:
            while line := await process.stderr.readline():
                text = line.decode(errors='replace').rstrip()
                if text:
                    logger.warning('camera_preview.py: %s', text[:500])
        except (OSError, ValueError):
            pass
