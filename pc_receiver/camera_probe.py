"""Which of the configured cameras Spinnaker can see now. Run by kinesphere_link.py in the PySpin environment.

Looks the cameras up by serial the way multicamera_worker.py does (GetBySerial, IsValid) and nothing more: no
camera is initialized, no setting is read or written, nothing is acquired. Prints one JSON line:

    {"type": "cameras", "found": ["25132928", ...], "missing": ["25132909"]}
"""
import argparse
import gc
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serials', required=True, help='Comma-separated camera serial numbers')
    serials = [s for s in parser.parse_args().serials.split(',') if s]
    import PySpin
    system = PySpin.System.GetInstance()
    cameras = system.GetCameras()
    found = []
    camera = None
    try:
        for serial in serials:
            camera = cameras.GetBySerial(serial)
            if camera.IsValid():
                found.append(serial)
    finally:
        # As the worker releases them: every camera reference must be gone before the list and the system are.
        camera = None
        gc.collect()
        cameras.Clear()
        gc.collect()
        system.ReleaseInstance()
    print(json.dumps(dict(type='cameras', found=found, missing=[s for s in serials if s not in found])), flush=True)


if __name__ == '__main__':
    main()
