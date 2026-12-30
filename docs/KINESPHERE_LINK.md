# Kinesphere link

`pc_receiver/kinesphere_link.py` makes the hand booth a device of the Kinesphere session app: the app's device pages check, start and stop the four cameras together with the phones, the watches and the multi-camera room. No iPhone and no port 8765 are involved, and nothing in the iPhone path (`server.py`, `synchronized_capture.py`) changes.

```bash
python scripts/run.py kinesphere                                   # ws://127.0.0.1:8100/ws/device
python scripts/run.py kinesphere --url ws://192.168.1.20:8100/ws/device --dataset-dir /data/handbooth
```

The link runs in the receiver Python (it needs `websockets`). It connects as role `handcams`, reconnects by itself (1 s, 2 s, ... up to 10 s between tries), and keeps running when the session app is down. The recording belongs to the link process, not to the connection: a dropped link never touches a recording. Ending the link process (Ctrl-C, SIGTERM) stops a running recording cleanly first; SIGHUP (a closed terminal) is ignored.

The link has no window. It serves a page instead, with a live view of the four cameras and the booth's state, for a browser on another PC: see [Over SSH: start, stop, and the camera page](#over-ssh-start-stop-and-the-camera-page).

Only one program may hold the cameras. The link refuses to check or start while another camera worker runs on the PC or while something listens on the iPhone receiver's port (8765, `scripts/run.py collect`).

## Settings

An optional `kinesphere` object in the camera config (`configs/multicamera.local.json`). Unknown keys are refused at launch.

| Key | Default | Meaning |
| --- | --- | --- |
| `url` | `ws://127.0.0.1:8100/ws/device` | The session app's device link. `--url`, then the `KINESPHERE_URL` environment variable, come first. |
| `datasetDir` | `data/dataset_kinesphere` | Where linked recordings go; relative to the config file. `--dataset-dir` comes first. |
| `autoProcess` | `false` | Run the GPU hand pose processing after each stop. Off by default: the watch IMU arrives through the session app, not here, and the GPU is left alone during a session. |
| `maxRecordingSeconds` | `14400` | The worker's own end if `stop` never comes. |
| `wallClockIntervalSeconds` | `10` | How often a PC monotonic/wall pair is recorded while recording. |
| `probeIntervalSeconds` | `30` | How often the cameras are looked for while idle, for the status (`0`: only on `check`). |
| `receiverPort` | `8765` | The iPhone receiver's port; `check` and `start` refuse while it is taken (`0`: not looked at). |
| `minFreeGiB` | `5` | `check` and `start` refuse below this much free disk space. |
| `startLeadMs` | `3000` | From arming the worker to the first saved frame (at least 2000). |
| `pagePort` | `8770` | The camera page, on `127.0.0.1` only. `--page-port` comes first. `0`: no page, no live view; the link is then as it was before there was a page. |
| `liveViewFps` | `4` | Pictures a second on the page while nothing records. |
| `liveViewWidth` | `480` | Their width in pixels (never enlarged). |
| `liveWhileRecording` | `true` | Pictures from the recording itself, about two a second. `false`: none while it records; the page shows the last ones from before the start, greyed. |

The top-level `autoProcess` of the camera config still governs iPhone captures only.

## Messages

JSON text frames, as the session app's device link defines them (`kinesphere-session`, `devices/link.py`) and as the multi-camera room's link speaks them. Every command carries an `id` and is answered by `{type: "ack", of, id, ok, reason, ...}`.

| Direction | Message | Answer |
| --- | --- | --- |
| booth → app | `hello {role: "handcams", kind: "cameras", rig: "handbooth", name, model, os, app_version, recording_id}` on every connect | |
| booth → app | `status {role, recording_id, cameras, status, tag, study, wall_ms, not_ready, frames, rates_hz, elapsed_s}` every second | |
| app → booth | `ping {seq, t0}` | `pong {seq, t0, t1, t2}`; `t1`, `t2` from `time.time_ns()`. Answered at once, also while a command runs. |
| app → booth | `check {id}` | `ack {cameras, expected, calibration, calibration_sha256, free_gb, status}`; with `ok: false`, `reason` says what is in the way and `missing` lists the serials not found. |
| app → booth | `tag {id, tag, study}` | `ack {tag, study}`: the session to record next. |
| app → booth | `start {id, tag, study}` | `ack {recording_id, path}`. |
| app → booth | `stop {id}` | `ack {recording_id}` (`null`: nothing was recording). |
| app → booth | `list {id, recordings: [{id, path}]}` | `ack {recordings: [{id, path, found, recording, videos, video_bytes, files: [{path, bytes}], bytes, status, frames, processing}]}`; a recording that is not there: `{id, path, found: false}`. |
| app → booth | `send {id, recordings: [{id, path}], path, as}` | `ack {sent, bytes, files}`: number of files uploaded, their total size, their names. |
| app → booth | `delete {id, sessions: [{tag, study, from_ms, to_ms, recordings: [{id, path}]}]}` | `ack {deleted, busy, sessions: [{tag, study, deleted, busy}]}`. |
| app → booth | anything else | `ack {ok: false, reason: "unknown type"}` |

Details:

- **Tags.** A tag is `P007-S1` or `P007-S1-r2` (`[PXT]ddd-Sn[-rn]`); a study is lowercase letters, digits and hyphens. Anything else is refused, so a tag can never name a path.
- **`status`.** `recording_id` is set from the start's ack until the recording's files are final, `null` otherwise. `status` is `Idle`, `Starting cameras`, `Recording`, `Stopping`, or `Failed: <why>` after a recording or a start failed (until the next start or successful check). `cameras` is the number of cameras writing frames while recording, or found at the last look while idle. `frames` and `rates_hz` (per camera, only while it holds a recording) are frames written so far and per second over the last second: the rates are 0 until frames really flow. `not_ready` lists what would keep a start from recording (`[{sensor, name, why}]`, e.g. a camera not found).
- **`check`** looks for the configured cameras by serial with `camera_probe.py` in the PySpin environment (`GetBySerial`, `IsValid`; no camera is initialized). It refuses, with a plain reason, when a camera is missing, the calibration file is missing, another camera worker is running, the iPhone receiver's port is taken, or the disk is nearly full. While the link itself records, `check` answers `ok` with the recording's id.
- **`start`** runs the capture path of an iPhone capture: `CameraRecorder` starts `multicamera_worker.py` in the PySpin environment, with its exposure checks, its camera clock latches and its files. The recording id is `<tag>-handcams`; a later start of the same tag gets `-2`, `-3`. `path` is the recording's folder, absolute; its name is the id. The ack waits up to 8 s for the cameras: if they fail in that time (a camera not found, wrong image size, exposure out of range) the ack is `ok: false` with the worker's reason; if they are still coming up it is `ok: true` with `starting: true`, and the status says when frames flow or why not. A start for the session already being recorded is answered with that recording and `already: true` (the session app resuming); a start or tag for another session is refused with `recording <id>: stop it first`.
- **`stop`** stops the worker over its pipe, waits for its final status, and writes the last clock pairs. The ack waits up to 8 s; if the worker is still finalizing it carries `stopping: true` and the status keeps the `recording_id` until the files are final.
- **`list`** resolves each `{id, path}` to a folder inside the dataset folder whose name is the id and that has a `capture.json`; anything else is `found: false`. `videos` and `video_bytes` count `multicamera/rgb/*/segment_*.mp4`. `files` are the small files `send` would upload now; empty while it records.
- **`send`** takes one recording a call and uploads its small files by HTTP PUT to `http://<the link's host and port><path>/<as>/<file>` with `X-Sha256` (hex) and `Content-Length`, one after another. It is refused only while that recording records. On a failed upload it answers `ok: false` with the file and the reason, and how many were sent.
- **`delete`** removes a recording folder only if it is listed by id and path, lies inside the link's dataset folder (never the folder itself, never through a symlink), is named as the id, and its `capture.json` says this link made it for that tag and study. One that is recording is reported in `busy`. Everything else is ignored.

### Files `send` uploads

By the name the session app receives, under `<as>/`:

```text
capture.json                      manifest: session, status, clock reference, start/end
timestamp.json                    startedAtUnixMs / stoppedAtUnixMs
clock_sync.jsonl                  PC clock pairs as the pipeline reads them (device: "pc")
pc_clock.jsonl                    PC monotonic <-> wall pairs, raw
multicamera/config.json           the camera config the recording used
multicamera/metadata.json         cameras, calibration hash and source, clock method
multicamera/status.json           the worker's final status: frames, gaps, errors
multicamera/calibration.toml      the calibration used
multicamera/alignment_report.json only if the recording has been aligned
multicamera/cam01_frames.jsonl ... cam04_frames.jsonl    one row per saved frame
multicamera/cam01_clock.jsonl  ... cam04_clock.jsonl     camera clock latches
```

Never uploaded: the videos (`multicamera/rgb/`), `worker.log`, aligned frame files, `frame_sets.jsonl`, pose results.

## Over SSH: start, stop, and the camera page

```bash
scripts/booth.sh start            # detached: keeps running when the SSH session ends
scripts/booth.sh status
scripts/booth.sh log              # the end of the log; log -f follows it
scripts/booth.sh stop             # refuses while a recording runs; stop --force ends the recording cleanly, then the link
```

- `start` prints the page's address. Forward that port to your own PC (VS Code Remote-SSH: Ports panel > Forward a Port > `8770`; plain ssh: `ssh -L 8770:127.0.0.1:8770 <this PC>`), then open `http://localhost:8770` in your browser.
- Options after `start` go to the link: `scripts/booth.sh start --page-port 8771`, `--url ws://<session app PC>:8100/ws/device`.
- The pid file and the log are `logs/booth.pid` and `logs/booth.log` (not in Git). `start` refuses if the link already runs; `stop` signals only the process `start` made, by that pid, and kills nothing.
- `python scripts/run.py kinesphere` in a terminal still works and serves the same page; `booth.sh` only adds the detaching (`setsid nohup`), the pid file and the log.

### The page

`http://localhost:8770`, served by the link itself on `127.0.0.1` (standard library only; `pc_receiver/booth_page.py`, `booth_page.html`).

- **Live view**: the four cameras, each labelled with its name, its place in the config (camera 1 of 4) and its serial. Click a picture to enlarge it. While idle each tile also tells the image size and pixel format, exposure, gain, and a sharpness figure for focusing (variance of the Laplacian over the middle of the full-size frame: turn the lens until that camera's own figure is highest).
- **State**: connected to the session app or not, and its URL; cameras found (which are missing, and when and how they were last looked for); idle, starting, recording or stopping; the recording's id, session, study, folder and elapsed time; per camera the frames saved, frames a second, frames dropped (gaps in the camera's frame IDs) and incomplete frames; free disk space against the minimum; the calibration file; the last error; how the last start went (how long the live view took to let go, when the cameras were ready); how the last recording ended.
- **No start, no stop.** The session app does that. The one switch pauses the live view, which closes the cameras until it is switched back.
- A picture that is not live is greyed and says since when and why.

Requests: `GET /` the page, `GET /api/status` everything it tells as JSON (asking for it opens no camera), `GET /api/frame/<camera>.jpg?have=<seq>&wait=<s>` the newest small picture (or `204` if there is none newer within `wait` seconds), `POST /api/live {"paused": true|false}`. The server answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]`, which is what a forwarded port gives.

### Who has the cameras

Only one program can have them open.

| When | Who | |
| --- | --- | --- |
| Nobody has the page open | nobody | As before there was a page. The link looks for the cameras every `probeIntervalSeconds` (`camera_probe.py` opens none). |
| The page is open in a visible tab, nothing records | `camera_preview.py` | A process of the PySpin environment the link starts. It lets go 10 s after the last picture was asked for (tab closed or in the background), when the live view is paused, and at once when another program shows (below). |
| A recording, from its start to its end | `multicamera_worker.py` | As ever. |
| The iPhone receiver listens on `receiverPort`, or another camera worker runs (a calibration take) | that program | Looked for every second while the live view is on; the live view lets go and says why. Pause the live view before a calibration take: the take's worker would otherwise meet the cameras still open for up to a second. |

**A start comes first, always.** On `start` the link, before it launches the worker: (1) forbids a new live view, (2) tells `camera_preview.py` to stop and waits until the process has ended; each camera thread ends its acquisition, puts back every setting it changed and `DeInit`s its camera, then the camera list and the Spinnaker system are released, (3) only then starts the worker. If the process has not ended after 5 s it is killed and the link waits 3.5 s (a GigE camera gives up a controller that went silent after its heartbeat timeout). If the worker still cannot open the cameras within 15 s of the live view letting go, the link tries once more after 3.5 s; the first try's folder is kept as `multicamera_first_try/` in the recording. Any failure of the live view ends the live view, is shown on the page and logged, and is tried again 15 s later; it never fails a `check` or a `start`.

The time the live view needs to let go is added to the start. The log and the page say it for every start: `cameras ready 2.31 s after the start was asked (412 ms of that for the live view to let go); first saved frame 5.31 s after it`. If that is too long for the session app, pause the live view on the page before pressing Start.

While the live view has the cameras, `check` is answered from what it sees (all open and delivering, or which are not found) and no second program looks at the cameras.

### What the live view sets on a camera

What `multicamera_worker.py` sets for a recording, in the same order, so the picture is the recording's: `TriggerMode` Off, `AcquisitionMode` Continuous, `AcquisitionFrameRateEnable` on, `AcquisitionFrameRate` = `fps`, and, if the config has `exposureTimeUs`, `ExposureAuto` Off, `ExposureMode` Timed, `ExposureTime` with the worker's range and readback checks. Not the chunk data (a recording's timestamps). Pixel format, image size, gain and white balance are never touched, as in a recording; the conversion is the worker's (HQ linear to BGR8). The host-side stream buffer mode is `NewestOnly` (a recording uses `OldestFirst`). On letting go every changed setting is put back in reverse order, so the worker finds the cameras as it always has. A test holds the two files to the same list of settings.

### Live view while recording

The worker's capture thread already has every saved frame in memory as a BGR array (it has just given it to the video writer). With `livePreview` in its config, which only the link sets, it also gives about two frames a second per camera to `preview_tap.py`: in the capture thread that is a clock read per frame and, twice a second, one nearest-neighbour downscale (0.06 ms measured for a 1440x1080 frame, 0.08 ms for 2448x2048, against 33 ms between frames); the JPEG encoding and the file writes (to a folder in `/dev/shm`) happen in a thread of their own, a busy one drops the older small picture, and nothing there can raise into the capture. The camera stream is not touched and no second program opens the cameras. Frames between the worker being ready and the recording's first saved frame are not shown (the worker does not convert them).

An iPhone capture and a calibration take never have `livePreview`, never load `preview_tap.py`, and run exactly as before. To have no pictures from a recording at all: `"kinesphere": {"liveWhileRecording": false}`; the page then shows the last pictures from before the start, greyed, with "Recording: live view paused".

## What a linked recording writes

```text
<datasetDir>/<study>/<tag>-handcams[-N]/        (<datasetDir>/<tag>-handcams[-N]/ without a study)
  capture.json            link, from start to stop
  clock_sync.jsonl        link
  pc_clock.jsonl          link
  timestamp.json          link, at stop
  multicamera/
    config.json           CameraRecorder (the camera config plus the link's keys, below)
    worker.log            worker's stderr
    metadata.json         worker
    calibration.toml      worker (copy of the configured calibration)
    cam0N_clock.jsonl     worker
    cam0N_frames.jsonl    worker
    rgb/cam0N/segment_0000.mp4 ...   worker, 60 s a segment
    status.json           worker, at its end
<datasetDir>/_failed/<id>_<date>_<time>/        a start that saved no frame: logs and reason; the id is free again
```

The layout below `multicamera/` is that of an iPhone capture. The link adds these keys to the recording's `multicamera/config.json`: `clockReference: "pc_wall"`, `clockDiscontinuityReference: "previous"`, `maxCaptureSeconds`, `workerNewSession: true`, `autoProcess` (the link's switch), `kinesphere: {tag, study, recording_id}`, and, when the page is on and `liveWhileRecording` is not off, `livePreview: {dir, everyMs, width, quality}` (the pictures for the page; `dir` is a folder in `/dev/shm` that is removed after the stop, nothing of it is in the recording).

`capture.json` has `source: "kinesphere_link"`, `kinesphere: {tag, study, recording_id, role, rig}`, `clockReference: "pc_wall"`, `clockNote`, `phoneClockSimulated: true`, `phoneEpochOffsetMs: 0`, `status` (`synchronizing`, `armed`, `recording`, then `stopped`, `finished` (the worker reached `maxRecordingSeconds`), `failed` or `interrupted`), `startUnixTimeMs`, `endUnixTimeMs`, `startPcMonotonicMs`, `pcMinusPhoneMs`, `stopReason`, `cameraFrames`, `cameraStatus` (the worker's final status), `pcWallClockPairs`, `pcWallClockMaxStepMs`, `handPoseProcessing`. A link that died while recording leaves `recording`; the next link launch marks such recordings `interrupted` so they can be aligned.

## The clock

An iPhone capture maps camera → PC monotonic → iPhone and puts everything on the iPhone's frozen epoch. A linked recording has no iPhone: **the reference is this PC's wall clock, `time.time_ns()`, in ms since 1970**, which is the session app's clock. `capture.json` (`clockReference`, `clockNote`), `multicamera/metadata.json` (`clockReference`, `clockMethod`), `timestamp.json` and every row of `clock_sync.jsonl` say so.

The pipeline is kept as it is by letting the PC wall clock play the phone:

- The worker is armed with `phoneMinusPcMs = wall − monotonic` (measured just before) and `phoneEpochOffsetMs = 0`. In `cam0N_frames.jsonl`, `phoneMonotonicMs` and `unixTimeMs` are therefore both the PC wall clock; they use the first camera latch and the first clock pair only (the worker's online estimate).
- The link records PC monotonic/wall pairs at start, every `wallClockIntervalSeconds`, at the stop request and after the worker has ended. Each pair is the tightest of five `monotonic_ns / time_ns / monotonic_ns` brackets. `pc_clock.jsonl` has them raw: `pcMonotonicNs`, `pcWallNs`, `bracketNs`, `wallMinusMonotonicMs`, `uncertaintyMs`, `at` (`start`, `periodic`, `stop_request`, `stop`), `stepSincePreviousMs`. `clock_sync.jsonl` has the same pairs as `device: "pc"` rows (`deviceMinusPhoneMs = monotonic − wall`, `phoneMonotonicMs = wall`, `phoneEpochOffsetMs = 0`, `simulated: true`).
- The worker's monotonic clock and the link's are the same clock (`time.monotonic_ns()`, Linux `CLOCK_MONOTONIC`).

Each frame's time on the PC wall clock, from the recorded files:

```text
pcMonotonicMs = cameraTimestampNs / 1e6 − cameraMinusPcMs      interpolated over cam0N_clock.jsonl by cameraTimestampNs / 1e6
pcWallMs      = pcMonotonicMs + wallMinusMonotonicMs            interpolated over pc_clock.jsonl by pcMonotonicNs / 1e6
```

Both interpolations are piecewise linear between measurements and take the nearest measurement outside them. This is exactly what `align_multicamera.align_session` computes: after `python scripts/run.py process <recording>` (or any call of `align_session`), `cam0N_frames_aligned.jsonl` has it as `unixTimeMs` and `frame_sets.jsonl` pairs the four views on it. The tests check the formula against the alignment and against the wall-clock time at which each test frame was produced.

Limits: the camera's image timestamp marks whatever instant the camera marks (not measured here); the latch uncertainty is half the host bracket; if the PC's wall clock is stepped during a recording (`pcWallClockMaxStepMs` in `capture.json`, and a warning in the link's log above 5 ms), the step is spread over one pair interval.

### Recordings longer than 15 minutes

The worker's limits for an iPhone capture are unchanged. Two config keys, set only by the link, lift them for a linked recording:

- `maxCaptureSeconds` (default 900): the longest window the worker accepts when armed.
- `clockDiscontinuityReference: "previous"`: the worker's camera-clock reset check (more than 100 ms between latches) compares each latch with the one before instead of with the first. A free-running camera clock drifting 25 ppm is 100 ms off after 67 minutes; compared with the first latch that would end the recording as a "discontinuity". A real reset still shows between two consecutive latches.

## Offline processing of a linked recording

```bash
python scripts/run.py process data/dataset_kinesphere/<study>/<tag>-handcams
python scripts/run.py weighted data/dataset_kinesphere/<study>/<tag>-handcams
python scripts/run.py viz data/dataset_kinesphere/<study>/<tag>-handcams --method weighted
```

- `align_multicamera.py`, `process_multicamera.py` (WiLoR, triangulation, constraints, weighted fit) need nothing more than what the link writes.
- The viewers read `timestamp.json`, which the link writes at stop. `visualize_multicamera.py` shows no Watch IMU for a linked recording (`capture.json` `source: "kinesphere_link"` and no `imudata.jsonl`); the IMU panel stays empty. The viewer's footer still says "iPhone timeline"; for a linked recording the time axis is the PC wall clock.
- `export` (RGB + IMU + EIT video) and `eit` need Watch IMU and EIT files in the recording folder and do not apply to a linked recording as recorded.
- `align_capture.py` (the Watch/Quest aligner) is not used: there is no `imudata.jsonl`.

## Tests

`tests/test_booth_page.py`: the page, the live view and `scripts/booth.sh`, with the repo's own `camera_preview.py` and `multicamera_worker.py` over the stand-in PySpin module. Its cameras are one program's at a time, as real ones are, so a start that did not first take them back from the live view fails there too. Checked: the page and its status; nobody watching opens no camera; four live JPEGs; the cameras closed again and left as found; a start during the live view, with every frame of the recording there and pictures from it on the page; the live view back after the stop; a live view that hangs or fails; the iPhone receiver or another worker taking over; the pause switch; `booth.sh start`, `status`, `stop`.

`tests/test_kinesphere_link.py`, with stand-ins only (`tests/fake_camera_worker.py`, `tests/fake_pyspin/PySpin.py`, `tests/kinesphere_fakes.py`): the real `CameraRecorder` drives either a stand-in worker or the repo's own worker over a stand-in PySpin module, and a small session app on a port of `127.0.0.1` picked by the system takes the WebSocket and the uploads. No camera is opened. The WebSocket tests need `websockets` and are skipped where it is missing (the analysis environment); run them with the receiver Python:

```bash
PYTHONPATH=pc_receiver python -m unittest discover -s tests -p "test_kinesphere_link.py"
PYTHONPATH=pc_receiver python -m unittest discover -s tests -p "test_booth_page.py"
```
