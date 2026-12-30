#!/usr/bin/env bash
# The hand booth's link to the Kinesphere session app (python scripts/run.py kinesphere), started and stopped from
# an SSH shell. The link keeps running when the shell or the SSH session ends.
#
#   scripts/booth.sh start [link options]   e.g. --page-port 8771, --url ws://<session app PC>:8100/ws/device
#   scripts/booth.sh stop [--force]         refuses while a recording runs, unless --force (which ends it cleanly first)
#   scripts/booth.sh status
#   scripts/booth.sh log [-f | lines]       the end of the log; -f follows it (Ctrl-C ends the following, not the link)
#
# Its pid file and log are in logs/ of this repository (not in Git): logs/booth.pid, logs/booth.log.
# Only the process this script started is ever stopped, by that pid.
#
# BOOTH_CONFIG  another camera config than configs/multicamera.local.json
# BOOTH_DIR     another folder than logs/ for the pid file and the log
# BOOTH_PYTHON  the Python that runs scripts/run.py (python3); the link itself runs in the receiver Python
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${BOOTH_DIR:-$ROOT/logs}"
PIDFILE="$DIR/booth.pid"
PAGEFILE="$DIR/booth.page"
LOG="$DIR/booth.log"
PYTHON="${BOOTH_PYTHON:-python3}"
CONFIG="$(realpath -m "${BOOTH_CONFIG:-$ROOT/configs/multicamera.local.json}")"
ME="scripts/booth.sh"

arguments() {  # a process's command line, one argument a line
    { tr '\0' '\n' < "/proc/$1/cmdline"; } 2>/dev/null  # a process may be gone by now
}

is_link() {  # is this pid the link? (a pid file can outlive its process, and the number be another's by then)
    [ -n "${1:-}" ] && [ -d "/proc/$1" ] && arguments "$1" | grep -q 'kinesphere_link\.py$'
}

is_becoming_link() {  # ... or the launcher that is about to become it (bash, then scripts/run.py)
    is_link "${1:-}" || { [ -n "${1:-}" ] && [ -d "/proc/$1" ] && arguments "$1" | grep -Fxq 'kinesphere' \
                          && arguments "$1" | grep -Fxq 'scripts/run.py'; }
}

running_pid() {  # the pid of the link this script started, if it runs
    local pid
    pid="$(cat "$PIDFILE" 2>/dev/null)" || return 1
    case "$pid" in ''|*[!0-9]*) return 1 ;; esac
    is_link "$pid" || return 1
    echo "$pid"
}

other_links() {  # links with this camera config that this script did not start
    local entry pid
    for entry in /proc/[0-9]*; do
        pid="${entry#/proc/}"
        [ "$pid" = "${1:-}" ] && continue
        if arguments "$pid" | grep -q 'kinesphere_link\.py$' && arguments "$pid" | grep -Fxq "$CONFIG"; then
            echo "$pid"
        fi
    done
}

recording_workers() {  # the link's camera worker, while it records
    local child
    for child in $(pgrep -P "$1" 2>/dev/null); do
        arguments "$child" | grep -q 'multicamera_worker\.py$' && echo "$child"
    done
}

page_address() {
    local port
    port="$(cat "$PAGEFILE" 2>/dev/null)"
    [ -n "$port" ] && echo "http://localhost:$port"
}

start() {
    local pid others before line port
    if pid="$(running_pid)"; then
        echo "The hand booth link is already running (pid $pid). Not started again."
        page_address | sed 's/^/Camera page: /'
        exit 1
    fi
    others="$(other_links "")"
    if [ -n "$others" ]; then
        echo "A link with this camera config is already running (pid $(echo $others)), not started by $ME."
        echo "Stop that one first (Ctrl-C in its terminal). Not started."
        exit 1
    fi
    mkdir -p "$DIR" || exit 1
    rm -f "$PIDFILE" "$PAGEFILE"
    if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 20000000 ]; then
        mv -f "$LOG" "$LOG.1"
    fi
    echo "=== $ME start, $(date '+%Y-%m-%d %H:%M:%S') ===" >> "$LOG"
    before="$(wc -l < "$LOG")"
    cd "$ROOT" || exit 1
    # Its own session, no terminal, no SIGHUP: the end of this shell or of the SSH session does not reach it.
    # The inner shell writes its pid and becomes the link (exec), so the pid file names the link itself.
    setsid nohup bash -c 'echo $$ > "$1"; shift; exec "$@"' booth "$PIDFILE" \
        "$PYTHON" scripts/run.py --config "$CONFIG" kinesphere "$@" >> "$LOG" 2>&1 < /dev/null &
    line=""
    for _ in $(seq 1 100); do
        sleep 0.2
        pid="$(cat "$PIDFILE" 2>/dev/null)"
        [ -n "$pid" ] || continue
        if ! is_becoming_link "$pid"; then
            echo "The link ended right away. The end of its log ($LOG):"
            tail -n +"$((before + 1))" "$LOG" | tail -n 15
            rm -f "$PIDFILE"
            exit 1
        fi
        line="$(tail -n +"$((before + 1))" "$LOG" | grep -m1 'Booth page:')"
        [ -n "$line" ] && break
    done
    if ! pid="$(running_pid)"; then
        echo "The link did not start. The end of its log ($LOG):"
        tail -n 15 "$LOG"
        exit 1
    fi
    echo "Hand booth link started (pid $pid). It keeps running when this SSH session ends."
    echo "Log: $LOG    ($ME log)"
    port="$(echo "$line" | sed -n 's|.*http://127\.0\.0\.1:\([0-9][0-9]*\).*|\1|p')"
    if [ -n "$port" ]; then
        echo "$port" > "$PAGEFILE"
        echo "Camera page: http://localhost:$port"
        echo "  Forward port $port to your own PC first: in VS Code, the Ports panel > Forward a Port > $port"
        echo "  (plain ssh: ssh -L $port:127.0.0.1:$port <this PC>). Then open http://localhost:$port in your browser."
    elif [ -n "$line" ]; then
        echo "Camera page: none. ${line#*Booth page: }"
    else
        echo "Camera page: the link has not said yet; see $ME log"
    fi
    echo "Stop it with: $ME stop"
}

stop() {
    local pid workers
    if ! pid="$(running_pid)"; then
        echo "The hand booth link is not running (nothing started by $ME)."
        rm -f "$PIDFILE" "$PAGEFILE"
        exit 0
    fi
    workers="$(recording_workers "$pid")"
    if [ -n "$workers" ] && [ "${1:-}" != "--force" ]; then
        echo "A recording is running (camera worker, pid $(echo $workers)). Not stopped."
        echo "Stop the recording in the session app first. To stop the link all the same (it ends the recording"
        echo "cleanly first): $ME stop --force"
        exit 1
    fi
    kill -TERM "$pid" || exit 1
    echo "Asked the link (pid $pid) to stop$([ -n "$workers" ] && echo '; it ends its recording first')."
    for _ in $(seq 1 240); do
        if ! is_link "$pid"; then
            rm -f "$PIDFILE" "$PAGEFILE"
            echo "Stopped."
            exit 0
        fi
        sleep 0.25
    done
    echo "It is still running after 60 s (pid $pid). See $ME log. Nothing was killed."
    exit 1
}

status() {
    local pid port
    if ! pid="$(running_pid)"; then
        echo "The hand booth link is not running."
        others="$(other_links "")"
        [ -n "$others" ] && echo "(A link with this camera config runs that $ME did not start: pid $(echo $others).)"
        exit 3
    fi
    echo "The hand booth link is running (pid $pid, since $(ps -o lstart= -p "$pid" | sed 's/^ *//'))."
    if [ -n "$(recording_workers "$pid")" ]; then echo "Recording: yes"; else echo "Recording: no"; fi
    port="$(cat "$PAGEFILE" 2>/dev/null)"
    if [ -n "$port" ]; then
        echo "Camera page: http://localhost:$port (forward port $port)"
        # What the page would tell, in a line. Asking for the status opens no camera.
        "$PYTHON" - "$port" <<'EOF' 2>/dev/null || echo "The page did not answer on port $port."
import json, sys, urllib.request
s = json.load(urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/api/status', timeout=3))
found = s['probe']['found']
print('State: %s. Session app: %s. Cameras: %s. Free: %.1f GiB. Live view: %s' % (
    s['booth']['status'], 'connected' if s['link']['connected'] else 'not connected',
    'not looked for yet' if found is None else '%d of %d' % (found, s['probe']['expected']),
    s['booth']['free_gb'], s['live']['note']))
EOF
    else
        echo "Camera page: none"
    fi
    echo "Log: $LOG"
}

log() {
    [ -f "$LOG" ] || { echo "No log yet: $LOG"; exit 1; }
    case "${1:-}" in
        -f) exec tail -n 40 -f "$LOG" ;;
        '') exec tail -n 40 "$LOG" ;;
        *[!0-9]*) echo "Usage: $ME log [-f | lines]"; exit 2 ;;
        *) exec tail -n "$1" "$LOG" ;;
    esac
}

command="${1:-}"
[ $# -gt 0 ] && shift
case "$command" in
    start) start "$@" ;;
    stop) stop "$@" ;;
    status) status ;;
    log) log "$@" ;;
    *) sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
