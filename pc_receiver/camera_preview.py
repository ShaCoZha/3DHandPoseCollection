"""The hand booth's live view while nothing records. Run by booth_live.py (the Kinesphere link) in the PySpin
environment, only while somebody has the booth's page open; stdin JSON control, stdout JSON replies.

    python -u camera_preview.py --config <json> --output <folder>

It opens the configured cameras and sets what decides how a picture looks exactly as multicamera_worker.py does
for a recording (IMAGE_NODES below: trigger off, continuous acquisition, the configured frame rate, and the
configured exposure with the worker's range and readback checks), so the page shows what a recording would see.
The pixel format, the image size, gain and white balance are the camera's own, untouched, as in a recording, and
the colour conversion is the worker's (HQ linear to BGR8). Nothing is saved: a few times a second the newest frame
of each camera becomes a small JPEG in the output folder (preview_tap.py).

It never keeps the cameras from a recording. `{"type": "stop"}` on stdin, or stdin closing (the link ended, however
it ended), makes every camera thread end its acquisition, put back each setting it changed (in reverse order, as
the worker does) and DeInit its camera, before the camera list and the Spinnaker system are released. After that
the cameras are as they were found, which is the state the worker has always started from.

stdout, one JSON object a line:

    {"type": "ready", "live": [names], "missing": [serials]}    every camera that is there has delivered a frame
    {"type": "finished", "reason", "error", "cameras": {...}}   always the last line

<folder>/state.json has each camera's state as it goes (opening, live, missing, error, closed), its image size and
whether that is the calibration's, pixel format, exposure, gain, frame rate, and a sharpness figure for focusing
(the variance of the Laplacian over the middle of the full-size frame: higher is sharper; compare a camera with
itself while turning its lens, not with another camera).
"""
import argparse
import gc
import json
import math
import sys
import threading
import time
from pathlib import Path

IMAGE_NODES = ('TriggerMode', 'AcquisitionMode', 'AcquisitionFrameRateEnable', 'AcquisitionFrameRate',
               'ExposureAuto', 'ExposureMode', 'ExposureTime')
"""The camera settings this sets, in this order: those multicamera_worker.py sets, less its chunk data (frame
timestamps and IDs, which only a recording needs). tests/test_booth_page.py holds the two files to this."""
OPEN_TIMEOUT_S = 20.0


def emit(row):
    print(json.dumps(row, allow_nan=False), flush=True)


class Preview:
    def __init__(self, config, output):
        self.config, self.output = config, Path(output)
        self.stop = threading.Event()
        self.reason = 'stopped'
        self.cameras = {spec['name']: dict(serial=spec['serial'], state='opening', error=None, frames=0, incomplete=0)
                        for spec in config['cameras']}
        self.threads = []
        self.tap = None

    def note(self, name, **facts):
        self.cameras[name].update(facts)
        if self.tap is not None:
            self.tap.poke()

    def run_camera(self, camera, spec, expected_size):
        import PySpin
        import cv2
        name = spec['name']
        started = False
        restore = []
        try:
            if self.stop.is_set():
                return
            camera.Init()
            nodes = camera.GetNodeMap()

            def set_node(key, typ, value):
                node = typ(nodes.GetNode(key))
                if not PySpin.IsWritable(node):
                    raise RuntimeError(f'{name}: {key} not writable')
                if typ is PySpin.CEnumerationPtr:
                    old = node.GetIntValue()
                    node.SetIntValue(node.GetEntryByName(value).GetValue())
                    restore.append(lambda n=node, v=old: n.SetIntValue(v))
                else:
                    old = node.GetValue()
                    node.SetValue(value)
                    restore.append(lambda n=node, v=old: n.SetValue(v))

            # As multicamera_worker.py's run_camera, word for word where it decides the picture.
            set_node('TriggerMode', PySpin.CEnumerationPtr, 'Off')
            set_node('AcquisitionMode', PySpin.CEnumerationPtr, 'Continuous')
            set_node('AcquisitionFrameRateEnable', PySpin.CBooleanPtr, True)
            set_node('AcquisitionFrameRate', PySpin.CFloatPtr, float(self.config['fps']))
            facts = {}
            if 'exposureTimeUs' in self.config:
                requested = float(self.config['exposureTimeUs'])
                if not math.isfinite(requested) or requested <= 0:
                    raise ValueError(f'{name}: invalid exposureTimeUs')
                set_node('ExposureAuto', PySpin.CEnumerationPtr, 'Off')
                set_node('ExposureMode', PySpin.CEnumerationPtr, 'Timed')
                exposure_node = PySpin.CFloatPtr(nodes.GetNode('ExposureTime'))
                if not exposure_node.GetMin() <= requested <= exposure_node.GetMax():
                    raise ValueError(f'{name}: exposureTimeUs {requested} outside camera range '
                                     f'{exposure_node.GetMin()}..{exposure_node.GetMax()}')
                set_node('ExposureTime', PySpin.CFloatPtr, requested)
                actual = float(exposure_node.GetValue())
                if abs(actual - requested) > max(20., requested * .01):
                    raise RuntimeError(f'{name}: exposure readback {actual} us != requested {requested} us')
                facts.update(exposureTimeUs=actual, exposureAuto='Off')
            # Only the newest frame is wanted here (a recording takes every frame, oldest first). A setting of
            # this PC's side of the stream, not of the camera.
            newest_only = False
            try:
                handling = PySpin.CEnumerationPtr(camera.GetTLStreamNodeMap().GetNode('StreamBufferHandlingMode'))
                old_handling = handling.GetIntValue()
                handling.SetIntValue(handling.GetEntryByName('NewestOnly').GetValue())
                restore.append(lambda: handling.SetIntValue(old_handling))
                newest_only = True
            except Exception:
                pass  # then every frame is taken off the stream and most are let go unconverted
            size = [int(camera.Width.GetValue()), int(camera.Height.GetValue())]
            facts.update(size=size, calibrationSize=expected_size,
                         sizeIsCalibrations=None if expected_size is None else size == list(expected_size),
                         frameRate=float(camera.AcquisitionFrameRate.GetValue()),
                         pixelFormat=camera.PixelFormat.GetCurrentEntry().GetSymbolic())
            for key, node_key, kind in (('exposureTimeUs', 'ExposureTime', 'float'), ('gainDb', 'Gain', 'float'),
                                        ('exposureAuto', 'ExposureAuto', 'enum'), ('gainAuto', 'GainAuto', 'enum')):
                if key in facts:
                    continue
                try:  # told on the page; not every model has every one of them
                    if kind == 'float':
                        facts[key] = float(PySpin.CFloatPtr(nodes.GetNode(node_key)).GetValue())
                    else:
                        facts[key] = PySpin.CEnumerationPtr(nodes.GetNode(node_key)).GetCurrentEntry().GetSymbolic()
                except Exception:
                    pass
            self.note(name, **facts)
            if self.stop.is_set():
                return
            processor = PySpin.ImageProcessor()
            processor.SetColorProcessing(PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
            period = 1.0 / float(self.config.get('previewFps', 4))
            camera.BeginAcquisition()
            started = True
            shown = None
            while not self.stop.is_set():
                image = camera.GetNextImage(2000)
                now = time.monotonic()
                try:
                    if image.IsIncomplete():
                        self.cameras[name]['incomplete'] += 1
                        continue
                    if shown is not None and now - shown < period * 0.9:
                        continue  # only without NewestOnly: the stream is emptied, a frame is shown now and then
                    shown = now
                    converted = processor.Convert(image, PySpin.PixelFormat_BGR8)
                    frame = converted.GetNDArray()
                    self.tap.offer(name, frame)
                    height, width = frame.shape[:2]
                    middle = cv2.cvtColor(frame[height // 4:height - height // 4, width // 4:width - width // 4],
                                          cv2.COLOR_BGR2GRAY)
                    sharpness = float(cv2.Laplacian(middle, cv2.CV_64F).var()) if middle.size else float('nan')
                    stats = self.cameras[name]
                    stats.update(state='live', frames=stats['frames'] + 1, lastFrameAt=time.time(),
                                 sharpness=round(sharpness, 1) if math.isfinite(sharpness) else None)
                    del frame, converted, middle
                finally:
                    image.Release()
                if newest_only:
                    self.stop.wait(max(0.0, period - (time.monotonic() - now)))
            self.note(name, state='closed')
        except Exception as exc:
            text = str(exc)
            self.note(name, state='error', error=text if text.startswith(name) else f'{name}: {text}')
        finally:
            if started:
                try:
                    camera.EndAcquisition()
                except Exception as exc:
                    print(f'{name} EndAcquisition: {exc}', file=sys.stderr)
            for reset in reversed(restore):
                try:
                    reset()
                except Exception:
                    pass
            try:
                if camera.IsInitialized():
                    camera.DeInit()
            except Exception as exc:
                print(f'{name} DeInit: {exc}', file=sys.stderr)
            restore.clear()

    def calibration_sizes(self):
        """The image size each camera must have for a recording to start (the worker refuses any other)."""
        try:
            import toml
            calibration = toml.load(self.config['calibration'])
            return [list(calibration[f'cam_{i}']['size']) for i in range(len(self.config['cameras']))]
        except Exception:
            return [None] * len(self.config['cameras'])

    def run(self):
        import PySpin
        from preview_tap import FrameTap
        self.tap = FrameTap(self.output, every_ms=0, width=self.config.get('width', 480),
                            quality=self.config.get('quality', 70), state=lambda: self.cameras, smooth=True)
        sizes = self.calibration_sizes()

        def read_commands():
            try:
                for line in sys.stdin:
                    if json.loads(line).get('type') == 'stop':
                        break
            except ValueError:
                pass
            finally:  # a stop, or the link is gone: let go of the cameras
                self.stop.set()

        threading.Thread(target=read_commands, daemon=True).start()
        system = PySpin.System.GetInstance()
        cameras = system.GetCameras()
        owned = []
        camera = None
        try:
            for i, spec in enumerate(self.config['cameras']):
                if self.stop.is_set():  # told to let go before it began: no camera is opened
                    break
                camera = cameras.GetBySerial(spec['serial'])
                if not camera.IsValid():
                    self.note(spec['name'], state='missing', error=f"Camera {spec['serial']} not found")
                    continue
                owned.append(camera)
                thread = threading.Thread(target=self.run_camera, args=(camera, spec, sizes[i]))
                self.threads.append(thread)
                thread.start()
            if not owned and not self.stop.is_set():
                raise RuntimeError('None of the configured cameras was found')
            deadline = time.monotonic() + OPEN_TIMEOUT_S
            ready = False
            while not self.stop.wait(.05):
                states = [c['state'] for c in self.cameras.values()]
                if 'error' in states:  # the link shows why and tries again later: all four or none
                    self.reason = 'camera_error'
                    break
                if not ready and 'opening' not in states:
                    ready = True
                    emit(dict(type='ready', live=[n for n, c in self.cameras.items() if c['state'] == 'live'],
                              missing=[c['serial'] for c in self.cameras.values() if c['state'] == 'missing']))
                if not ready and time.monotonic() > deadline:
                    raise RuntimeError(f'No frame from every camera within {OPEN_TIMEOUT_S:.0f} s')
        finally:
            self.stop.set()
            for thread in self.threads:
                thread.join()
            # As the worker releases them: every camera reference gone before the list and the system are.
            owned.clear()
            camera = None
            gc.collect()
            cameras.Clear()
            gc.collect()
            system.ReleaseInstance()
            self.tap.close()

    def finish(self, error=None):
        errors = [error] if error else []
        errors += [c['error'] for c in self.cameras.values() if c['state'] == 'error' and c['error']]
        for stats in self.cameras.values():
            if stats['state'] in ('opening', 'live'):
                stats['state'] = 'closed'
        emit(dict(type='finished', reason=self.reason if not error else 'failed', cameras=self.cameras,
                  error='; '.join(errors) if errors else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    preview = Preview(json.loads(args.config.read_text()), args.output)
    error = None
    try:
        preview.run()
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        error = str(exc)
    preview.finish(error)


if __name__ == '__main__':
    main()
