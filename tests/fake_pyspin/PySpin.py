"""A stand-in for the PySpin module, for running the real multicamera_worker.py and camera_probe.py in tests.

Only what those two scripts use. Each fake camera has its own free-running clock (an offset and a drift from the
PC's monotonic clock), delivers small black frames at the frame rate the worker sets, and notes for every frame
when it was "exposed" on this PC's wall clock (<truthDir>/<serial>.jsonl), so a test can compare the times the
pipeline works out with the truth. Set by the JSON file named in FAKE_PYSPIN_CONFIG:

    {"size": [64, 48], "missing": [serials], "offsetsMs": {serial: ms}, "driftPpm": {serial: ppm}, "truthDir": path,
     "holdDir": path, "heldAfterKillSeconds": 0, "initSeconds": 0, "endAcquisitionSeconds": 0}

holdDir makes a camera one program's at a time, as a real one is: Init writes <holdDir>/<serial> (the holder's pid)
and DeInit removes it; Init by another process while it is there raises SpinnakerException. A holder that died
without DeInit (killed) still has the camera for heldAfterKillSeconds after its last frame (a real camera's
heartbeat timeout). <holdDir>/log.jsonl notes every Init, DeInit and refused Init, and what a DeInit left the
camera's settings at. initSeconds and endAcquisitionSeconds make those calls take that long.

The frames are not black: a gradient, a bar that moves with the frame number, and a block whose colour and place
depend on the camera, so a test can tell a live picture from a still one and one camera from another.
"""
import json
import os
import threading
import time

_CONFIG = json.loads(open(os.environ['FAKE_PYSPIN_CONFIG']).read()) if os.environ.get('FAKE_PYSPIN_CONFIG') else {}
_T0 = time.monotonic_ns()

SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR = 1
PixelFormat_BGR8 = 2


class SpinnakerException(Exception):
    pass


def _note(row):
    if _CONFIG.get('holdDir'):
        with _LOCK, open(os.path.join(_CONFIG['holdDir'], 'log.jsonl'), 'a') as handle:
            handle.write(json.dumps(dict(row, pid=os.getpid(), at=time.time())) + '\n')


class _Entry:
    def __init__(self, name, value):
        self._name, self._value = name, value

    def GetValue(self):
        return self._value

    def GetSymbolic(self):
        return self._name


class _Node:
    def __init__(self, camera, key, value=None, entries=()):
        self.camera, self.key, self.value, self.entries = camera, key, value, list(entries)

    # CEnumerationPtr
    def GetIntValue(self):
        return self.entries.index(self.value)

    def SetIntValue(self, index):
        self.value = self.entries[index]

    def GetEntryByName(self, name):
        if name not in self.entries:
            self.entries.append(name)
        return _Entry(name, self.entries.index(name))

    def GetCurrentEntry(self):
        return _Entry(self.value, self.entries.index(self.value))

    # CBooleanPtr, CFloatPtr, CIntegerPtr
    def GetValue(self):
        if self.key == 'TimestampLatchValue':
            return self.camera.latched
        return self.value

    def SetValue(self, value):
        self.value = value

    def GetMin(self):
        return 10.0

    def GetMax(self):
        return 30000.0

    # CCommandPtr
    def Execute(self):
        self.camera.latched = self.camera.clock_ns(time.monotonic_ns())


def CEnumerationPtr(node):
    return node


def CBooleanPtr(node):
    return node


def CFloatPtr(node):
    return node


def CIntegerPtr(node):
    return node


def CCommandPtr(node):
    return node


def IsWritable(node):
    return node is not None


def IsReadable(node):
    return node is not None


class _Chunk:
    def __init__(self, timestamp, frame_id, exposure):
        self._t, self._id, self._exposure = timestamp, frame_id, exposure

    def GetTimestamp(self):
        return self._t

    def GetFrameID(self):
        return self._id

    def GetExposureTime(self):
        return self._exposure


class _Image:
    def __init__(self, camera, chunk):
        self.camera, self.chunk = camera, chunk

    def IsIncomplete(self):
        return False

    def GetChunkData(self):
        return self.chunk

    def GetNDArray(self):
        import numpy
        width, height = self.camera.size
        frame = numpy.zeros((height, width, 3), numpy.uint8)
        frame[:, :, 1] = numpy.linspace(40, 160, width, dtype=numpy.uint8)[None, :]
        which = int(self.camera.serial[-1]) % 4
        frame[(height // 4) * which:(height // 4) * (which + 1), :width // 4, 2] = 250  # per camera
        at = self.chunk.GetFrameID() % max(1, width - 4)
        frame[:, at:at + 4, :] = 255  # moves with every frame
        return frame

    def Release(self):
        pass


class ImageProcessor:
    def SetColorProcessing(self, algorithm):
        pass

    def Convert(self, image, pixel_format):
        return image


class _Camera:
    def __init__(self, serial):
        self.serial = serial
        self.size = tuple(_CONFIG.get('size', [64, 48]))
        self.offset_ns = int(float((_CONFIG.get('offsetsMs') or {}).get(serial, 0)) * 1e6)
        self.drift = float((_CONFIG.get('driftPpm') or {}).get(serial, 0)) * 1e-6
        self.initialized = self.acquiring = False
        self.latched = 0
        self.frame_id = 0
        self.next_ns = None
        self.nodes = {
            'TriggerMode': _Node(self, 'TriggerMode', 'On', ['Off', 'On']),
            'AcquisitionMode': _Node(self, 'AcquisitionMode', 'SingleFrame', ['Continuous', 'SingleFrame']),
            'AcquisitionFrameRateEnable': _Node(self, 'AcquisitionFrameRateEnable', False),
            'AcquisitionFrameRate': _Node(self, 'AcquisitionFrameRate', 20.0),
            'ExposureAuto': _Node(self, 'ExposureAuto', 'Continuous', ['Off', 'Continuous']),
            'ExposureMode': _Node(self, 'ExposureMode', 'Timed', ['Timed']),
            'ExposureTime': _Node(self, 'ExposureTime', 8000.0),
            'ChunkModeActive': _Node(self, 'ChunkModeActive', False),
            'ChunkSelector': _Node(self, 'ChunkSelector', 'Timestamp', ['Timestamp', 'FrameID', 'ExposureTime']),
            'ChunkEnable': _Node(self, 'ChunkEnable', False),
            'TimestampLatch': _Node(self, 'TimestampLatch'),
            'TimestampLatchValue': _Node(self, 'TimestampLatchValue', 0),
        }
        self.stream = {'StreamBufferHandlingMode': _Node(self, 'StreamBufferHandlingMode', 'NewestOnly',
                                                         ['OldestFirst', 'NewestOnly'])}
        self.defaults = {key: node.value for key, node in self.nodes.items()}
        self.Width = _Node(self, 'Width', self.size[0])
        self.Height = _Node(self, 'Height', self.size[1])
        self.AcquisitionFrameRate = self.nodes['AcquisitionFrameRate']
        self.PixelFormat = _Node(self, 'PixelFormat', 'BayerRG8', ['BayerRG8'])
        self.GevIEEE1588 = _Node(self, 'GevIEEE1588', False)

    def clock_ns(self, monotonic_ns):
        """This camera's clock: off by a constant, and running fast or slow."""
        return _T0 + self.offset_ns + int((monotonic_ns - _T0) * (1 + self.drift))

    def IsValid(self):
        return self.serial not in (_CONFIG.get('missing') or [])

    def _hold(self):
        return os.path.join(_CONFIG['holdDir'], self.serial) if _CONFIG.get('holdDir') else None

    def Init(self):
        if _CONFIG.get('initSeconds'):
            time.sleep(float(_CONFIG['initSeconds']))
        hold = self._hold()
        while hold:
            try:
                with os.fdopen(os.open(hold, os.O_CREAT | os.O_EXCL | os.O_WRONLY), 'w') as handle:
                    handle.write(str(os.getpid()))
                break
            except FileExistsError:
                try:
                    holder, last = int(open(hold).read() or 0), os.stat(hold).st_mtime
                    os.kill(holder, 0)
                    alive = True
                except (OSError, ValueError):
                    alive = False
                if not alive and time.time() - last >= float(_CONFIG.get('heldAfterKillSeconds', 0)):
                    try:
                        os.unlink(hold)  # its holder is gone and the camera has noticed
                    except OSError:
                        pass
                    continue
                _note(dict(event='refused', serial=self.serial, holder=holder if alive else None))
                raise SpinnakerException(f'Spinnaker: Could not open camera {self.serial}: it is controlled by '
                                         f'another program. [-1005]')
        _note(dict(event='init', serial=self.serial))
        self.initialized = True

    def DeInit(self):
        self.initialized = False
        hold = self._hold()
        if hold:
            try:
                os.unlink(hold)
            except OSError:
                pass
        _note(dict(event='deinit', serial=self.serial, acquiring=self.acquiring,
                   nodes={key: node.value for key, node in self.nodes.items() if key in self.defaults},
                   changed=sorted(key for key, value in self.defaults.items() if self.nodes[key].value != value)))

    def IsInitialized(self):
        return self.initialized

    def GetNodeMap(self):
        return _Map(self.nodes)

    def GetTLStreamNodeMap(self):
        return _Map(self.stream)

    def BeginAcquisition(self):
        self.acquiring = True
        self.next_ns = time.monotonic_ns()

    def EndAcquisition(self):
        end = time.monotonic() + float(_CONFIG.get('endAcquisitionSeconds') or 0)
        while time.monotonic() < end:
            time.sleep(0.05)
            if self._hold():
                try:
                    os.utime(self._hold())  # hanging, and still its holder's
                except OSError:
                    pass
        self.acquiring = False

    def GetNextImage(self, timeout_ms):
        period = int(1e9 / float(self.nodes['AcquisitionFrameRate'].value))
        self.next_ns += period
        wait = (self.next_ns - time.monotonic_ns()) / 1e9
        if wait > 0:
            time.sleep(wait)
        wall = time.time_ns()
        monotonic = time.monotonic_ns()
        self.frame_id += 1
        stamp = self.clock_ns(monotonic)
        if self._hold() and self.frame_id % 5 == 0:
            try:
                os.utime(self._hold())  # still its holder's, as of now
            except OSError:
                pass
        if _CONFIG.get('truthDir'):
            with _LOCK, open(os.path.join(_CONFIG['truthDir'], f'{self.serial}.jsonl'), 'a') as handle:
                handle.write(json.dumps(dict(cameraFrameId=self.frame_id, cameraTimestampNs=stamp,
                                             wallNs=wall, monotonicNs=monotonic)) + '\n')
        return _Image(self, _Chunk(stamp, self.frame_id, float(self.nodes['ExposureTime'].value)))


class _Map:
    def __init__(self, nodes):
        self.nodes = nodes

    def GetNode(self, key):
        return self.nodes.get(key)


class _CameraList:
    def __init__(self):
        self.cameras = {}

    def GetBySerial(self, serial):
        return self.cameras.setdefault(serial, _Camera(serial))

    def Clear(self):
        self.cameras.clear()


class System:
    @staticmethod
    def GetInstance():
        return System()

    def GetCameras(self):
        return _CameraList()

    def ReleaseInstance(self):
        pass


_LOCK = threading.Lock()
