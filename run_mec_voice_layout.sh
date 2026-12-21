#!/usr/bin/env bash
set -euo pipefail
if [[ -z ${DISPLAY:-} ]]; then
    echo "MEC의 Xfce 데스크톱에서 실행하세요 (DISPLAY 필요)." >&2
    exit 1
fi
DEMO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec /usr/bin/python3 - "$DEMO_DIR" <<'PY'
import ctypes as C
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tkinter as tk

NFS = Path(sys.argv[1])
LOGS = NFS / 'logs' / 'mec_voice_layout'
URL = os.environ.get('MEC_BOXER_VOICE_URL', '').strip()
STT = NFS / 'mec_b5760_xvf3800_stt'
CAMERA = NFS / 'myir_dxm1_camera'
TITLES = {'browser': 'BOXER · Voice Studio',
          'stt': 'ReSpeaker XVF3800 | STT',
          'camera': 'DX-M1 | USB Camera'}
IDS = re.compile(r'0x[0-9a-fA-F]+')
MASK = (1 << 19) | (1 << 20)
X = C.CDLL('libX11.so.6')
Display = C.c_void_p
XID = C.c_ulong


class ClientMessage(C.Structure):
    _fields_ = [
        ('type', C.c_int), ('serial', C.c_ulong), ('send_event', C.c_int),
        ('display', Display), ('window', XID), ('message_type', XID),
        ('format', C.c_int), ('data', C.c_long * 5),
    ]


class Event(C.Union):
    _fields_ = [('message', ClientMessage), ('padding', C.c_long * 24)]


class SizeHints(C.Structure):
    _fields_ = [('flags', C.c_long)] + [(name, C.c_int) for name in (
        'x', 'y', 'width', 'height', 'min_width', 'min_height', 'max_width', 'max_height',
        'width_inc', 'height_inc', 'min_aspect_x', 'min_aspect_y',
        'max_aspect_x', 'max_aspect_y', 'base_width', 'base_height', 'win_gravity',
    )]


def xlib(name, result, *args):
    fn = getattr(X, name)
    fn.restype = result
    fn.argtypes = args
    return fn


open_display = xlib('XOpenDisplay', Display, C.c_char_p)
close_display = xlib('XCloseDisplay', C.c_int, Display)
default_root = xlib('XDefaultRootWindow', XID, Display)
intern_atom = xlib('XInternAtom', XID, Display, C.c_char_p, C.c_int)
send_event = xlib('XSendEvent', C.c_int, Display, XID, C.c_int, C.c_long, C.POINTER(Event))
sync = xlib('XSync', C.c_int, Display, C.c_int)
get_hints = xlib('XGetWMNormalHints', C.c_int, Display, XID, C.POINTER(SizeHints), C.POINTER(C.c_long))
set_hints = xlib('XSetWMNormalHints', None, Display, XID, C.POINTER(SizeHints))


def xprop(*args):
    return subprocess.check_output(['xprop', *args], text=True, stderr=subprocess.DEVNULL)


def window_candidates():
    result = {}
    for wid in reversed(IDS.findall(xprop('-root', '_NET_CLIENT_LIST_STACKING'))):
        try:
            title = xprop('-id', wid, '_NET_WM_NAME')
        except subprocess.CalledProcessError:
            continue
        for app, fragment in TITLES.items():
            if fragment in title and app not in result:
                result[app] = int(wid, 16)
    return result


def launch(label, command, cwd):
    with (LOGS / (label + '.log')).open('ab') as log:
        child = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    print(label, '시작 요청:', child.pid, flush=True)


def ensure_windows():
    existing = window_candidates()
    if 'browser' not in existing:
        if not URL.startswith(('http://', 'https://')):
            raise RuntimeError('MEC_BOXER_VOICE_URL에 BOXER Voice Studio의 HTTP(S) 주소를 설정하세요.')
        browser = shutil.which('chromium') or shutil.which('chromium-browser')
        if not browser:
            raise RuntimeError('Chromium을 찾을 수 없습니다.')
        launch('browser', [browser, '--new-window', URL], NFS)
    for label, folder in [('stt', STT), ('camera', CAMERA)]:
        if label not in existing:
            launch(label, ['/bin/bash', str(folder / 'run.sh')], folder)
    for _ in range(75):
        targets = window_candidates()
        if set(targets) == set(TITLES):
            return targets
        time.sleep(.3)
    missing = ', '.join(sorted(set(TITLES) - set(targets)))
    raise RuntimeError(f'창을 찾지 못했습니다: {missing}. BOXER 웹 서버와 {LOGS}를 확인하세요.')


def workspace():
    desktop = int(xprop('-root', '_NET_CURRENT_DESKTOP').split('=')[1])
    values = [int(x) for x in re.findall(r'-?\d+', xprop('-root', '_NET_WORKAREA').split('=')[1])]
    return desktop, values[4 * desktop:4 * desktop + 4]


def target_rectangles(area):
    x, y, width, height = area
    margin, gap = 6, 8
    usable_w = width - 2 * margin - gap
    usable_h = height - 2 * margin
    left = round(usable_w * .44)
    upper = round((usable_h - gap) * .47)
    return {
        'browser': (x + margin, y + margin, left, usable_h),
        'stt': (x + margin + left + gap, y + margin, usable_w - left, upper),
        'camera': (x + margin + left + gap, y + margin + upper + gap,
                   usable_w - left, usable_h - upper - gap),
    }


def extents(window):
    value = xprop('-id', hex(window), '_NET_FRAME_EXTENTS').partition('=')[2]
    return tuple(int(x) for x in re.findall(r'\d+', value)) or (0, 0, 0, 0)


def actual_rect(window):
    info = subprocess.check_output(['xwininfo', '-id', hex(window)], text=True)
    keys = ('Absolute upper-left X', 'Absolute upper-left Y', 'Width', 'Height')
    x, y, w, h = (int(re.search(key + r':\s*(-?\d+)', info)[1]) for key in keys)
    left, right, top, bottom = extents(window)
    return x - left, y - top, w + left + right, h + top + bottom


def place_windows(targets):
    desktop, area = workspace()
    wanted = target_rectangles(area)
    display = open_display(None)
    if not display:
        raise RuntimeError('X11 데스크톱에 연결할 수 없습니다.')
    try:
        root = default_root(display)

        def atom(name):
            return intern_atom(display, name.encode(), 0)

        def send(window, message, *data):
            event = Event()
            event.message = ClientMessage(33, 0, 1, display, window, atom(message), 32,
                                          (C.c_long * 5)(*data))
            if not send_event(display, root, 0, MASK, C.byref(event)):
                raise RuntimeError(f'X11 창 요청 실패: {message}')

        for window in targets.values():
            send(window, '_NET_WM_DESKTOP', desktop, 2)
            send(window, '_NET_WM_STATE', 0, atom('_NET_WM_STATE_FULLSCREEN'), 0, 2)
            send(window, '_NET_WM_STATE', 0, atom('_NET_WM_STATE_MAXIMIZED_VERT'),
                 atom('_NET_WM_STATE_MAXIMIZED_HORZ'), 2)
            send(window, '_NET_ACTIVE_WINDOW', 2, 0, 0)
        sync(display, 0)
        time.sleep(.25)
        for label, window in targets.items():
            x, y, width, height = wanted[label]
            left, right, top, bottom = extents(window)
            width -= left + right
            height -= top + bottom
            hints, flags = SizeHints(), C.c_long()
            if get_hints(display, window, C.byref(hints), C.byref(flags)) and hints.flags & 16:
                limits = min(width, hints.min_width), min(height, hints.min_height)
                if limits != (hints.min_width, hints.min_height):
                    hints.min_width, hints.min_height = limits
                    set_hints(display, window, C.byref(hints))
            send(window, '_NET_MOVERESIZE_WINDOW', 1 | 0xF00 | 0x2000, x, y, width, height)
        send(targets['browser'], '_NET_ACTIVE_WINDOW', 2, 0, 0)
        sync(display, 0)
        time.sleep(.4)
        for label, window in targets.items():
            actual = actual_rect(window)
            if any(abs(a - b) > 2 for a, b in zip(actual, wanted[label])):
                raise RuntimeError(f'{label}: 창 위치 {actual}, 예상 {wanted[label]}')
            print(f'{label}: {hex(window)} {actual}', flush=True)
    finally:
        close_display(display)


def start_camera():
    root = tk.Tk()
    root.withdraw()
    try:
        own = root.tk.call('tk', 'appname')
        for name in root.tk.call('winfo', 'interps'):
            if name == own:
                continue
            try:
                title = root.tk.call('send', name, 'wm', 'title', '.')
            except tk.TclError:
                continue
            if TITLES['camera'] not in title:
                continue

            def widgets(parent):
                children = root.tk.call('send', name, 'winfo', 'children', parent)
                for child in root.tk.splitlist(children):
                    yield child
                    yield from widgets(child)

            for widget in widgets('.'):
                kind = root.tk.call('send', name, 'winfo', 'class', widget)
                if kind != 'TButton' or root.tk.call('send', name, widget, 'cget', '-text') != '시작':
                    continue
                disabled = root.tk.call('send', name, widget, 'instate', 'disabled')
                if not root.tk.getboolean(disabled):
                    root.tk.call('send', name, widget, 'invoke')
                    print('카메라 시작 요청', flush=True)
                else:
                    print('실행 중인 카메라 유지', flush=True)
                return
        raise RuntimeError('카메라 시작 버튼을 찾지 못했습니다.')
    finally:
        root.destroy()


LOGS.mkdir(parents=True, exist_ok=True)
try:
    with (LOGS / 'layout.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        targets = ensure_windows()
        place_windows(targets)
        start_camera()
except (RuntimeError, OSError, subprocess.CalledProcessError, tk.TclError) as exc:
    print(f'MEC 통합 화면: {exc}', file=sys.stderr, flush=True)
    if shutil.which('notify-send'):
        subprocess.run(['notify-send', 'MEC 통합 화면', str(exc)], check=False)
    sys.exit(1)
PY
