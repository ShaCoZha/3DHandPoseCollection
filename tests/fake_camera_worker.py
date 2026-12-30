"""A stand-in for the PySpin environment in the Kinesphere link's tests: no camera, no PySpin, no OpenCV.

The tests' camera config names a small launcher as its "python"; the launcher runs this file with the arguments
the real interpreter would get (`-u <script> ...`). For multicamera_worker.py it speaks the worker's stdin/stdout
protocol with the worker's own checks of the arm and commit deadlines and writes the worker's files (camera clock
latches, one frame row per frame, status.json; the videos are placeholders). For camera_probe.py it answers which
cameras are "found". What it does is set by the JSON file the launcher names (--fake-config), read at each launch:

    missing: [serials]      cameras that are not there (the probe says so; the worker fails before it is ready)
    fps: 50                 frames a second for each camera
    failAfterFrames: n      cam01 raises after n frames (a failure while recording)
    cameraOffsetsMs: [..]   each camera clock's offset from the PC's monotonic clock

Every frame row also carries truthWallNs: time.time_ns() when the frame was "exposed", for the tests to compare
the aligned times with.
"""
import argparse
import json
import math
import queue
import shutil
import sys
import threading
import time
from pathlib import Path


def now_ms():
    return time.monotonic_ns() / 1e6


def emit(row):
    print(json.dumps(row), flush=True)


def probe(arguments):
    parser = argparse.ArgumentParser()
    parser.add_argument('--serials', required=True)
    parser.add_argument('--fake-config', type=Path)
    args = parser.parse_args(arguments)
    fake = json.loads(args.fake_config.read_text()) if args.fake_config and args.fake_config.exists() else {}
    serials = [s for s in args.serials.split(',') if s]
    missing = [s for s in serials if s in (fake.get('missing') or [])]
    emit(dict(type='cameras', found=[s for s in serials if s not in missing], missing=missing))


class FakeWorker:
    def __init__(self, config, output, fake):
        self.config, self.output, self.fake = config, output, fake
        self.stop = threading.Event()
        self.armed = None
        self.committed = False
        self.errors = queue.Queue()
        self.summaries = {}
        self.reason = 'stopped'

    def run_camera(self, index, spec):
        name = spec['name']
        offset_ns = int(((self.fake.get('cameraOffsetsMs') or [5000, -3000, 12000, 250])[index]) * 1e6)
        stats = dict(camera=name, serial=spec['serial'], frames=0, incomplete=0, incompleteDuringCapture=0,
                     frameIdGaps=0, firstPcMonotonicMs=None, lastPcMonotonicMs=None)
        self.summaries[name] = stats
        fps = float(self.fake.get('fps', 50))
        try:
            with (self.output / f'{name}_clock.jsonl').open('x', buffering=1) as clocks, \
                    (self.output / f'{name}_frames.jsonl').open('x', buffering=1) as stamps:
                def measure():
                    before = now_ms()
                    raw = time.monotonic_ns() + offset_ns
                    after = now_ms()
                    best = dict(cameraTimestampNs=raw, pcMonotonicMs=(before + after) / 2,
                                cameraMinusPcMs=raw / 1e6 - (before + after) / 2, bracketMs=after - before)
                    clocks.write(json.dumps(dict(best, samples=[best], uncertaintyMs=best['bracketMs'] / 2,
                                                 method='device_timestamp_latch_host_bracket')) + '\n')
                    return best

                initial = measure()
                last_measure = now_ms()
                (self.output / 'rgb' / name).mkdir(parents=True)
                frame_id = 0
                while not self.stop.is_set():
                    if now_ms() - last_measure >= self.config['clockIntervalSeconds'] * 1000:
                        measure()
                        last_measure = now_ms()
                    time.sleep(1 / fps)
                    truth = time.time_ns()
                    raw = time.monotonic_ns() + offset_ns
                    frame_id += 1
                    pc = raw / 1e6 - initial['cameraMinusPcMs']
                    arm = self.armed
                    if not self.committed or arm is None or pc < arm['startPcMs']:
                        continue
                    if pc >= arm['endPcMs']:
                        break
                    relative = f'rgb/{name}/segment_0000.mp4'
                    with (self.output / relative).open('ab') as video:
                        video.write(b'not a video: a test placeholder\n')
                    phone = pc + arm['phoneMinusPcMs']
                    stamps.write(json.dumps(dict(
                        camera=name, serial=spec['serial'], sampleIndex=stats['frames'], cameraFrameId=frame_id,
                        cameraTimestampNs=raw, exposureTimeUs=2000.0, hostReceivedMonotonicMs=now_ms(),
                        deviceMonotonicMs=pc, phoneMonotonicMs=phone, unixTimeMs=phone + arm['phoneEpochOffsetMs'],
                        initialClockUncertaintyMs=initial['bracketMs'] / 2 + arm['phoneSyncUncertaintyMs'],
                        video=relative, videoFrameIndex=stats['frames'], truthWallNs=truth)) + '\n')
                    stats['frames'] += 1
                    if stats['firstPcMonotonicMs'] is None:
                        stats['firstPcMonotonicMs'] = pc
                    stats['lastPcMonotonicMs'] = pc
                    if index == 0 and stats['frames'] == self.fake.get('failAfterFrames'):
                        raise RuntimeError('frame exposure 9000.0 us != requested 2000.0 us')
                measure()
        except Exception as exc:
            self.errors.put(f'{name}: {exc}')
            self.stop.set()

    def run(self):
        calibration = Path(self.config['calibration'])
        shutil.copyfile(calibration, self.output / 'calibration.toml')
        (self.output / 'metadata.json').write_text(json.dumps(dict(
            schemaVersion=1, cameras=self.config['cameras'], calibrationSource=str(calibration),
            clockReference=self.config.get('clockReference', 'iphone')), indent=2))
        for spec in self.config['cameras']:
            if spec['serial'] in (self.fake.get('missing') or []):
                raise RuntimeError(f"Camera {spec['serial']} not found")
        commands = queue.Queue()

        def read_commands():
            try:
                for line in sys.stdin:
                    commands.put(json.loads(line))
            finally:
                commands.put(dict(type='eof'))

        threading.Thread(target=read_commands, daemon=True).start()
        threads = [threading.Thread(target=self.run_camera, args=(i, spec))
                   for i, spec in enumerate(self.config['cameras'])]
        for thread in threads:
            thread.start()
        try:
            time.sleep(float(self.fake.get('readyAfterSeconds', 0.05)))
            emit(dict(type='ready', cameras=self.config['cameras']))
            while not self.stop.is_set():
                try:
                    message = commands.get(timeout=.02)
                except queue.Empty:
                    message = {}
                kind = message.get('type')
                error = None
                if kind == 'arm':  # the real worker's checks, word for word
                    if self.armed is not None:
                        error = 'Already armed'
                    elif not all(isinstance(message.get(k), (int, float)) and math.isfinite(message[k])
                                 for k in ('startPcMs', 'endPcMs', 'phoneMinusPcMs', 'phoneEpochOffsetMs', 'phoneSyncUncertaintyMs')):
                        error = 'Invalid arm clocks'
                    elif (message['startPcMs'] < now_ms() + 1500 or not message['startPcMs'] < message['endPcMs']
                            <= message['startPcMs'] + float(self.config.get('maxCaptureSeconds', 900)) * 1000):
                        error = 'Invalid capture window'
                    else:
                        self.armed = message
                elif kind == 'commit':
                    if self.armed is None or now_ms() >= self.armed['startPcMs'] - 1500:
                        error = 'Commit missed start deadline'
                    else:
                        self.committed = True
                elif kind in ('stop', 'eof'):
                    self.reason = 'stopped' if kind == 'stop' else 'server_disconnected'
                    self.stop.set()
                if message.get('requestId'):
                    emit(dict(type='ack', requestId=message['requestId'], ok=error is None, error=error))
                if self.armed and now_ms() >= self.armed['endPcMs'] + 200:
                    self.reason = 'completed'
                    self.stop.set()
        finally:
            self.stop.set()
            for thread in threads:
                thread.join()

    def finish(self, error=None):
        errors = [error] if error else []
        if self.committed:
            errors += [f'{name}: no frames saved after commit' for name, s in self.summaries.items() if not s['frames']]
        while not self.errors.empty():
            errors.append(self.errors.get())
        result = dict(type='finished', reason=self.reason, cameras=self.summaries,
                      error='; '.join(errors) if errors else None)
        (self.output / 'status.json').write_text(json.dumps(result, indent=2))
        emit(result)


def worker(arguments):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fake-config', type=Path)
    args = parser.parse_args(arguments)
    settings = json.loads(args.fake_config.read_text()) if args.fake_config and args.fake_config.exists() else {}
    fake = FakeWorker(json.loads(args.config.read_text()), args.output, settings)
    error = None
    try:
        fake.run()
    except Exception as exc:
        print(f'fake worker: {exc}', file=sys.stderr)
        error = str(exc)
    fake.finish(error)


def main():
    # As the link launches the PySpin interpreter: [-u, <script>, ...]. --fake-config comes from the launcher.
    arguments = [a for a in sys.argv[1:] if a != '-u']
    script, rest = Path(arguments[0]).name, arguments[1:]
    if script == 'camera_probe.py':
        probe(rest)
    elif script == 'multicamera_worker.py':
        worker(rest)
    else:
        raise SystemExit(f'fake PySpin environment: no stand-in for {script}')


if __name__ == '__main__':
    main()
