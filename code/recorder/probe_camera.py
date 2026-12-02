"""카메라 점검 (1단계).

녹화 전에 카메라가 정해진 형식(1280x720, 30fps)으로 나오는지, 자동 기능이 꺼져서
노출이 고정됐는지, 카메라 지연이 얼마인지 확인한다.

    python probe_camera.py                        카메라 나열 + 실제 해상도/실측 fps + 설정값 (창 없음)
    python probe_camera.py settings --camera 1    드라이버 설정 창 + 미리보기. 설정 창을 닫으면 값을 다시 읽는다
    python probe_camera.py steady   --camera 1    고정 확인: 10초 동안 화면 전체 밝기 변동률
    python probe_camera.py cover    --camera 1    가렸다 떼기: 손을 뗀 뒤 밝기가 바로 돌아오는지
    python probe_camera.py latency  --camera 1    카메라 지연: 화면 속 ms 시계를 찍어 받은 시각과 비교

공통 옵션: --fourcc MJPG(형식 지정, list가 추천한 값), --width / --height / --fps
결과 파일은 probe_out/<모드>_<시각>/ 에 저장된다.

settings 모드를 q로 끝내면 그때의 수동 값(노출·게인·화이트밸런스·초점)이 camera_settings.json에
저장되고, 이후 어느 모드든 카메라를 열 때마다 이 값을 '수동'으로 다시 넣는다(자동은 켜지 않는다).
넣지 않고 열려면 --no-apply.
"""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # 없는 카메라 번호를 열 때 나오는 경고 숨김

import argparse
import atexit
import contextlib
import csv
import ctypes
import datetime
import json
import shutil
import sys
import threading
import time
import unicodedata
import uuid
from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "probe_out"
DEFAULT_CAMERA_SETTINGS = Path(__file__).resolve().parent / "camera_settings.json"


# ---------------------------------------------------------------------------
# 카메라 열기 / 형식 / 실측 fps
# ---------------------------------------------------------------------------

def open_camera(index, width=1280, height=720, fps=30, fourcc=None):
    """카메라를 DirectShow로 열고 형식을 요청한다. 실제 적용값은 stream_info()로 따로 읽는다.

    자동 노출/화이트밸런스/초점은 건드리지 않는다(드라이버 설정 창에서 끈 상태를 그대로 쓴다).
    DSHOW는 크기나 fps를 바꿀 때마다 다시 연결하면서 형식을 새로 고르므로 형식은 마지막에 요청한다.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    return cap


def fourcc_str(value):
    v = int(value)
    if v <= 0:
        return "?"
    text = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return text if text.isascii() and text.isprintable() else f"0x{v:08X}"


def stream_info(cap):
    return {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fourcc": fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
        "fps_reported": round(cap.get(cv2.CAP_PROP_FPS), 3),
    }


def interval_stats(times, fps_nominal=30):
    """받은 시각 목록 → 실측 fps, 간격 통계, 긴 간격 수, 누락 추정 수.

    긴 간격 = 정상 간격(1/fps_nominal)의 1.5배 초과. 그런데 도착 시각만 흔들린 경우(C920 MJPG에서
    확인)는 다음 간격이 그만큼 짧아져 두 간격 합이 2배 근처에 머문다. 프레임이 실제로 빠지면 합이
    3배가 되므로, 두 간격 합이 2.5배를 넘는 긴 간격만 누락으로 센다.
    """
    t = np.asarray(times, dtype=float)
    if len(t) < 3:
        return {"frames": len(t), "fps": float("nan"), "interval_ms_median": float("nan"),
                "interval_ms_max": float("nan"), "long_gaps": 0, "dropped_est": 0}
    dt = np.diff(t)
    nominal = 1.0 / fps_nominal
    long_gap = dt > 1.5 * nominal
    pair = np.append(dt[:-1] + dt[1:], np.inf)  # 마지막 간격은 다음이 없으니 길면 누락으로 친다
    return {
        "frames": len(t),
        "fps": (len(t) - 1) / (t[-1] - t[0]),
        "interval_ms_median": float(np.median(dt)) * 1000,
        "interval_ms_max": float(dt.max()) * 1000,
        "long_gaps": int(long_gap.sum()),
        "dropped_est": int((long_gap & (pair > 2.5 * nominal)).sum()),
    }


def measure_fps(cap, seconds=3.0, warmup=1.0, fps_nominal=30):
    """warmup초는 버리고 seconds초 동안 받은 시각으로 실측 fps를 잰다. 프레임이 안 오면 None."""
    t_end = time.perf_counter() + warmup
    while time.perf_counter() < t_end:
        ok, _ = cap.read()
        if not ok:
            return None
    times, shape = [], None
    t_end = time.perf_counter() + seconds
    while True:
        ok, frame = cap.read()
        t = time.perf_counter()
        if not ok:
            return None
        times.append(t)
        shape = frame.shape
        if t >= t_end:
            break
    return interval_stats(times, fps_nominal) | {"shape": shape}


def frame_brightness(frame):
    """화면 전체 평균 밝기(0~255): B, G, R 채널 평균을 BT.601 가중치로 합친 값."""
    b, g, r, _ = cv2.mean(frame)
    return 0.114 * b + 0.587 * g + 0.299 * r


# ---------------------------------------------------------------------------
# DirectShow 직접 읽기
#
# OpenCV(DSHOW)는 자동노출 상태를 아예 돌려주지 않고(항상 -1), 읽기 실패도 -1로 돌려줘서
# 진짜 값 -1과 구분이 안 된다. 그래서 같은 장치를 DirectShow COM 인터페이스로 직접 읽는다
# (값, 자동/수동, 범위, 전원 주파수). 장치 순서는 OpenCV DSHOW 번호와 같은 열거 순서다.
# ---------------------------------------------------------------------------

class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


def _guid(text):
    g = _GUID()
    ctypes.memmove(ctypes.byref(g), uuid.UUID(text).bytes_le, 16)
    return g


class _VARIANT(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_uint16), ("r1", ctypes.c_uint16), ("r2", ctypes.c_uint16),
                ("r3", ctypes.c_uint16), ("ptr", ctypes.c_void_p), ("ptr2", ctypes.c_void_p)]


class _KsValueProperty(ctypes.Structure):
    """KSPROPERTY_VIDEOPROCAMP_S / KSPROPERTY_CAMERACONTROL_S(같은 모양). C에서는 8바이트 정렬이라 40바이트다."""
    _fields_ = [("Set", _GUID), ("Id", ctypes.c_uint32), ("Flags", ctypes.c_uint32),
                ("Value", ctypes.c_int32), ("ValueFlags", ctypes.c_uint32),
                ("Capabilities", ctypes.c_uint32), ("_pad", ctypes.c_uint32)]


_CLSID_SystemDeviceEnum = _guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")
_IID_ICreateDevEnum = _guid("29840822-5B84-11D0-BD3B-00A0C911CE86")
_CLSID_VideoInputDeviceCategory = _guid("860BB310-5D01-11D0-BD3B-00A0C911CE86")
_IID_IPropertyBag = _guid("55272A00-42CB-11CE-8135-00AA004BB851")
_IID_IBaseFilter = _guid("56A86895-0AD4-11CE-B03A-0020AF0BA770")
_IID_IAMCameraControl = _guid("C6E13370-30AC-11D0-A18C-00A0C9118956")
_IID_IAMVideoProcAmp = _guid("C6E13360-30AC-11D0-A18C-00A0C9118956")
_IID_IKsControl = _guid("28F54685-06FD-11D2-B27A-00A0C9223196")
_PROPSETID_VIDCAP_VIDEOPROCAMP = _guid("C6E13360-30AC-11D0-A18C-00A0C9118956")
_PROPSETID_VIDCAP_CAMERACONTROL = _guid("C6E13370-30AC-11D0-A18C-00A0C9118956")

# IAMCameraControl / IAMVideoProcAmp 항목 번호 (strmif.h)
_CAMERA_CONTROL = {"pan": 0, "tilt": 1, "roll": 2, "zoom": 3, "exposure": 4, "iris": 5, "focus": 6}
_VIDEO_PROC_AMP = {"brightness": 0, "contrast": 1, "hue": 2, "saturation": 3, "sharpness": 4,
                   "gamma": 5, "color_enable": 6, "white_balance": 7, "backlight": 8, "gain": 9}
# 위 두 인터페이스에 없어서 IKsControl로 직접 읽고 쓰는 항목: 이름 -> (속성 묶음, 번호)
_KS_ITEMS = {
    "powerline": (_PROPSETID_VIDCAP_VIDEOPROCAMP, 13),  # KSPROPERTY_VIDEOPROCAMP_POWERLINE_FREQUENCY
    "low_light_compensation": (_PROPSETID_VIDCAP_CAMERACONTROL, 19),  # KSPROPERTY_CAMERACONTROL_AUTO_EXPOSURE_PRIORITY
}
POWERLINE_TEXT = {0: "끔", 1: "50Hz", 2: "60Hz", 3: "자동"}

_ole32 = ctypes.WinDLL("ole32")
_ole32.CoInitializeEx.restype = ctypes.c_long
_ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_ole32.CoCreateInstance.restype = ctypes.c_long
_ole32.CoCreateInstance.argtypes = [ctypes.POINTER(_GUID), ctypes.c_void_p, ctypes.c_uint32,
                                    ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
_oleaut32 = ctypes.WinDLL("oleaut32")
_oleaut32.VariantClear.argtypes = [ctypes.POINTER(_VARIANT)]
_LP = ctypes.POINTER(ctypes.c_long)
_PP = ctypes.POINTER(ctypes.c_void_p)


def _method(ptr, index, *argtypes):
    """COM 인터페이스 포인터의 vtable index번 메서드. 부르면 HRESULT(음수면 실패)를 돌려준다."""
    vtable = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    func = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtable[index])
    return lambda *args: func(ptr, *args)


def _release(ptr):
    if ptr is not None and ptr.value:
        _method(ptr, 2)()


def _query(ptr, iid):
    out = ctypes.c_void_p()
    hr = _method(ptr, 0, ctypes.POINTER(_GUID), _PP)(ctypes.byref(iid), ctypes.byref(out))
    return out if hr >= 0 and out.value else None


@contextlib.contextmanager
def _com_scope():
    hr = _ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED (OpenCV DSHOW와 같은 방식)
    try:
        yield
    finally:
        if hr >= 0:  # S_OK, S_FALSE 둘 다 짝을 맞춰 해제. 다른 방식으로 이미 초기화됐으면(음수) 그대로 둔다
            _ole32.CoUninitialize()


def _video_monikers():
    """비디오 입력 장치 moniker 목록(OpenCV DSHOW 번호 순서). 다 쓰면 _release 해야 한다."""
    devenum = ctypes.c_void_p()
    if _ole32.CoCreateInstance(ctypes.byref(_CLSID_SystemDeviceEnum), None, 1,  # CLSCTX_INPROC_SERVER
                               ctypes.byref(_IID_ICreateDevEnum), ctypes.byref(devenum)) < 0:
        return []
    enum = ctypes.c_void_p()
    hr = _method(devenum, 3, ctypes.POINTER(_GUID), _PP, ctypes.c_uint32)(
        ctypes.byref(_CLSID_VideoInputDeviceCategory), ctypes.byref(enum), 0)
    _release(devenum)
    monikers = []
    if hr == 0 and enum.value:  # 장치가 하나도 없으면 S_FALSE(1)
        next_ = _method(enum, 3, ctypes.c_uint32, _PP, ctypes.c_void_p)
        while True:
            mon = ctypes.c_void_p()
            if next_(1, ctypes.byref(mon), None) != 0 or not mon.value:
                break
            monikers.append(mon)
        _release(enum)
    return monikers


def _friendly_name(moniker):
    bag = ctypes.c_void_p()
    hr = _method(moniker, 9, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_GUID), _PP)(
        None, None, ctypes.byref(_IID_IPropertyBag), ctypes.byref(bag))
    if hr < 0 or not bag.value:
        return "?"
    var = _VARIANT()
    hr = _method(bag, 3, ctypes.c_wchar_p, ctypes.POINTER(_VARIANT), ctypes.c_void_p)(
        "FriendlyName", ctypes.byref(var), None)
    name = ctypes.wstring_at(var.ptr) if hr >= 0 and var.vt == 8 and var.ptr else "?"  # VT_BSTR
    _oleaut32.VariantClear(ctypes.byref(var))
    _release(bag)
    return name


def _read_ranged(iface, prop):
    """IAMCameraControl / IAMVideoProcAmp 항목 하나: 값, 자동 여부, 범위. 지원하지 않으면 None."""
    mn, mx, step, default, caps = (ctypes.c_long() for _ in range(5))
    hr = _method(iface, 3, ctypes.c_long, _LP, _LP, _LP, _LP, _LP)(
        prop, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(step), ctypes.byref(default), ctypes.byref(caps))
    if hr < 0:
        return None
    value, flags = ctypes.c_long(), ctypes.c_long()
    hr = _method(iface, 5, ctypes.c_long, _LP, _LP)(prop, ctypes.byref(value), ctypes.byref(flags))
    if hr < 0:
        return None
    return {"value": value.value, "auto": bool(flags.value & 1), "can_auto": bool(caps.value & 1),
            "min": mn.value, "max": mx.value, "step": step.value, "default": default.value}


def _ks_property(filt, name, value=None):
    """IKsControl로 _KS_ITEMS의 항목 하나를 읽거나(value=None) 수동 값으로 넣는다.
    읽기는 값(못 읽으면 None), 넣기는 성공 여부."""
    ks = _query(filt, _IID_IKsControl)
    if ks is None:
        return None
    propset, prop_id = _KS_ITEMS[name]
    kind = 1 if value is None else 2  # KSPROPERTY_TYPE_GET / SET
    prop = _KsValueProperty(Set=propset, Id=prop_id, Flags=kind)
    data = _KsValueProperty(Set=propset, Id=prop_id, Flags=kind, Value=0 if value is None else int(value),
                            ValueFlags=_FLAGS_MANUAL)
    size = ctypes.sizeof(_KsValueProperty)
    returned = ctypes.c_uint32()
    pks = ctypes.POINTER(_KsValueProperty)
    hr = _method(ks, 3, pks, ctypes.c_uint32, pks, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32))(
        ctypes.byref(prop), size, ctypes.byref(data), size, ctypes.byref(returned))
    _release(ks)
    if value is None:
        return data.Value if hr >= 0 else None
    return hr >= 0


def dshow_names():
    """DirectShow 비디오 장치 이름 목록. 순서 = OpenCV CAP_DSHOW 번호."""
    with _com_scope():
        monikers = _video_monikers()
        names = [_friendly_name(m) for m in monikers]
        for m in monikers:
            _release(m)
    return names


def _bind_filter(moniker):
    filt = ctypes.c_void_p()
    hr = _method(moniker, 8, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_GUID), _PP)(
        None, None, ctypes.byref(_IID_IBaseFilter), ctypes.byref(filt))
    return filt if hr >= 0 and filt.value else None


def dshow_read(index):
    """DSHOW index번 장치의 이름과 설정값을 직접 읽는다. 장치가 없으면 None."""
    with _com_scope():
        monikers = _video_monikers()
        try:
            if not 0 <= index < len(monikers):
                return None
            mon = monikers[index]
            info = {"name": _friendly_name(mon), "camera_control": {}, "video_proc_amp": {}, "ks": {},
                    "powerline": None}
            filt = _bind_filter(mon)
            if filt is None:
                return info
            for iid, table, key in ((_IID_IAMCameraControl, _CAMERA_CONTROL, "camera_control"),
                                    (_IID_IAMVideoProcAmp, _VIDEO_PROC_AMP, "video_proc_amp")):
                iface = _query(filt, iid)
                if iface is None:
                    continue
                for name, prop in table.items():
                    r = _read_ranged(iface, prop)
                    if r is not None:
                        info[key][name] = r
                _release(iface)
            for name in _KS_ITEMS:
                v = _ks_property(filt, name)
                if v is not None:
                    info["ks"][name] = v
            info["powerline"] = info["ks"].get("powerline")
            _release(filt)
            return info
        finally:
            for m in monikers:
                _release(m)


# 열 때마다 넣는 수동 값: (이름, 묶음, 항목 번호). 노출을 게인보다 먼저 넣는다
MANUAL_ITEMS = [
    ("exposure", "camera_control", _CAMERA_CONTROL["exposure"]),
    ("gain", "video_proc_amp", _VIDEO_PROC_AMP["gain"]),
    ("white_balance", "video_proc_amp", _VIDEO_PROC_AMP["white_balance"]),
    ("focus", "camera_control", _CAMERA_CONTROL["focus"]),
]
MANUAL_LABELS = {"exposure": "노출", "gain": "게인", "white_balance": "화이트밸런스", "focus": "초점",
                 "zoom": "줌", "pan": "좌우 이동", "tilt": "상하 이동", "roll": "회전", "iris": "조리개",
                 "brightness": "밝기", "contrast": "대비", "hue": "색조", "saturation": "채도", "sharpness": "선명도",
                 "gamma": "감마", "color_enable": "컬러", "backlight": "역광보정",
                 "powerline": "전원주파수", "low_light_compensation": "낮은 빛 보상"}
# 열 때 넣는 항목 전부와 순서: 자동이 있는 노출·화이트밸런스·초점을 먼저 수동으로 돌린다. 게인은 마지막에 따로
SETTABLE = [("exposure", "camera_control"), ("white_balance", "video_proc_amp"), ("focus", "camera_control"),
            ("zoom", "camera_control"), ("pan", "camera_control"), ("tilt", "camera_control"),
            ("roll", "camera_control"), ("iris", "camera_control"),
            ("brightness", "video_proc_amp"), ("contrast", "video_proc_amp"), ("hue", "video_proc_amp"),
            ("saturation", "video_proc_amp"), ("sharpness", "video_proc_amp"), ("gamma", "video_proc_amp"),
            ("color_enable", "video_proc_amp"), ("backlight", "video_proc_amp"),
            ("powerline", "ks"), ("low_light_compensation", "ks"), ("gain", "video_proc_amp")]
_GROUP_OF = dict(SETTABLE)
_FLAGS_MANUAL = 2  # CameraControl_Flags_Manual = VideoProcAmp_Flags_Manual. 자동(1)은 어디서도 쓰지 않는다


def settings_value(direct, key):
    """dshow_read 결과에서 항목 하나의 (값, 자동 여부). 없으면 None."""
    group = _GROUP_OF[key]
    if group == "ks":
        v = (direct.get("ks") or {}).get(key)
        return None if v is None else (v, False)
    r = (direct.get(group) or {}).get(key)
    return None if r is None else (r["value"], r["auto"])


def dshow_set_manual(index, values):
    """values의 항목을 SETTABLE 순서대로 '수동'으로 카메라에 넣는다. 항목별 결과(HRESULT 또는 성공 여부).

    낮은 빛 보상(어두우면 카메라가 스스로 초당 장수를 줄이는 기능)은 끄는 값(0)만 넣는다."""
    with _com_scope():
        monikers = _video_monikers()
        try:
            if not 0 <= index < len(monikers):
                return {}
            filt = _bind_filter(monikers[index])
            if filt is None:
                return {}
            ifaces = {"camera_control": _query(filt, _IID_IAMCameraControl),
                      "video_proc_amp": _query(filt, _IID_IAMVideoProcAmp)}
            results = {}
            for name, group in SETTABLE:
                if name not in values:
                    continue
                if group == "ks":
                    if name == "low_light_compensation" and int(values[name]) != 0:
                        continue
                    results[name] = _ks_property(filt, name, values[name])
                    continue
                prop = (_CAMERA_CONTROL if group == "camera_control" else _VIDEO_PROC_AMP)[name]
                iface = ifaces[group]
                results[name] = None if iface is None else _method(
                    iface, 4, ctypes.c_long, ctypes.c_long, ctypes.c_long)(prop, int(values[name]), _FLAGS_MANUAL)
            for iface in ifaces.values():
                _release(iface)
            _release(filt)
            return results
        finally:
            for m in monikers:
                _release(m)


# ---------------------------------------------------------------------------
# 설정값 읽기 / 출력
# ---------------------------------------------------------------------------

# (표시 이름, DirectShow 묶음, 항목, 자동 여부 줄인지, OpenCV 속성)
SETTING_ROWS = [
    ("노출", "camera_control", "exposure", False, "CAP_PROP_EXPOSURE"),
    ("자동노출", "camera_control", "exposure", True, "CAP_PROP_AUTO_EXPOSURE"),
    ("화이트밸런스", "video_proc_amp", "white_balance", False, "CAP_PROP_WB_TEMPERATURE"),
    ("자동WB", "video_proc_amp", "white_balance", True, "CAP_PROP_AUTO_WB"),
    ("초점", "camera_control", "focus", False, "CAP_PROP_FOCUS"),
    ("자동초점", "camera_control", "focus", True, "CAP_PROP_AUTOFOCUS"),
    ("게인", "video_proc_amp", "gain", False, "CAP_PROP_GAIN"),
    ("밝기", "video_proc_amp", "brightness", False, "CAP_PROP_BRIGHTNESS"),
    ("대비", "video_proc_amp", "contrast", False, "CAP_PROP_CONTRAST"),
    ("채도", "video_proc_amp", "saturation", False, "CAP_PROP_SATURATION"),
    ("선명도", "video_proc_amp", "sharpness", False, "CAP_PROP_SHARPNESS"),
    ("감마", "video_proc_amp", "gamma", False, "CAP_PROP_GAMMA"),
    ("역광보정", "video_proc_amp", "backlight", False, "CAP_PROP_BACKLIGHT"),
]
OPENCV_PROPS = sorted({row[4] for row in SETTING_ROWS} | {"CAP_PROP_HUE", "CAP_PROP_ZOOM", "CAP_PROP_CONVERT_RGB"})


def read_camera_settings(cap, index):
    """읽을 수 있는 카메라 설정값 전부(DirectShow 직접 + OpenCV get + 실제 형식)."""
    try:
        direct = dshow_read(index)
    except OSError as e:  # ctypes가 COM 호출 실패를 예외로 바꿔 준 경우
        direct = {"error": str(e)}
    opencv = {name: cap.get(getattr(cv2, name)) for name in OPENCV_PROPS}
    return {"directshow": direct, "opencv": opencv, "stream": stream_info(cap)}


def resolve_camera(arg, saved=None):
    """--camera 값을 DSHOW 번호로 바꾼다.

    숫자면 그 번호, 글자면 이름에 그 글자가 들어간 카메라, 비어 있으면 camera_settings.json에
    적힌 카메라. 노트북마다 번호가 달라도 이름으로 같은 카메라를 찾아간다.
    """
    if arg is not None and str(arg).strip().isdigit():
        return int(arg)
    try:
        names = dshow_names()
    except OSError:
        names = []
    want = str(arg).strip() if arg is not None else (saved or {}).get("camera_name")
    if not want:
        return 0
    hits = [i for i, n in enumerate(names) if want.lower() in n.lower()]
    if not hits:
        listed = ", ".join(f"{i}번 {n}" for i, n in enumerate(names)) or "없음"
        sys.exit(f"'{want}' 카메라를 찾지 못했습니다. USB 연결을 확인하세요. 지금 연결된 카메라: {listed}")
    if len(hits) > 1:
        print(f"[주의] '{want}' 이름의 카메라가 여러 대라 {hits[0]}번을 씁니다: " +
              ", ".join(f"{i}번 {names[i]}" for i in hits))
    print(f"카메라: {hits[0]}번 {names[hits[0]]}")
    return hits[0]


def load_camera_settings(path):
    """settings 모드가 저장한 수동 값. 파일이 없으면 None."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_camera_settings(path, settings):
    """지금 카메라에서 읽히는 설정을 전부 저장한다. 저장하지 못하면 그 이유를, 저장했으면 None을 돌려준다.

    게인은 카메라가 실제로 쓰고 있는 값(읽은 값)을 저장한다. 넣을 때 _set_gain_exact가 그 값이 되게 맞춘다."""
    d = settings.get("directshow") or {}
    on = [row[0] for row in SETTING_ROWS if row[3] and _row_texts(settings, row)[0] == "켜짐"]
    if (d.get("ks") or {}).get("low_light_compensation") == 1:
        on.append("낮은 빛 보상")
    if on:
        return f"자동이 켜진 항목({', '.join(on)})이 있어 저장하지 않았습니다. 끄고 다시 q로 끝내세요."
    manual = {}
    for name, _ in SETTABLE:
        v = settings_value(d, name)
        if v is not None:
            manual[name] = v[0]
    if not manual:
        return "이 카메라는 넣을 수 있는 수동 값이 없어 저장하지 않았습니다."
    data = {"camera_name": d.get("name"), "saved_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "manual": manual}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return None


def apply_camera_settings(cap, index, saved):
    """저장한 수동 값을 카메라에 넣고 다시 읽어 확인한다. 자동은 켜지 않는다.

    카메라를 다시 열면 드라이버가 값을 바꾸거나, 보고하는 값과 실제 값이 달라지는 일이 있어서
    (C920: 노출이 -6으로 보고되는데 실제로는 -5인 채 24fps) 열 때마다 넣는다.
    """
    name = (dshow_read(index) or {}).get("name")
    if name != saved.get("camera_name"):
        return {"skipped": f"저장한 수동 값은 '{saved.get('camera_name')}'용이라 '{name}'에는 넣지 않았습니다."}
    cap.read()  # 스트림이 돌기 시작한 뒤에 넣는다
    manual = saved["manual"]
    hrs = dshow_set_manual(index, {k: v for k, v in manual.items() if k != "gain"})
    gain_written = None
    if "gain" in manual:
        time.sleep(0.3)  # 자동노출을 막 끈 직후에는 카메라가 아직 바뀌는 중이라 기다린다
        hrs["gain"], gain_written = _set_gain_exact(index, int(manual["gain"]))
    for _ in range(10):
        after = dshow_read(index) or {}
        items = {}
        for key in manual:
            got = settings_value(after, key) if key in _GROUP_OF else None
            items[key] = {"want": manual[key], "got": None if got is None else got[0],
                          "auto": None if got is None else got[1], "hr": hrs.get(key)}
        ok = all(v["got"] == v["want"] and v["auto"] is False for v in items.values())
        if ok:
            break
        time.sleep(0.1)
    if "gain" in items:
        items["gain"]["written"] = gain_written
    return {"camera_name": name, "saved_at": saved.get("saved_at"), "items": items, "ok": ok}


def _set_gain_exact(index, want):
    """카메라가 실제로 쓰는 게인이 want가 되게 넣는다. (HRESULT, 실제로 써 넣은 값)

    C920은 게인 n을 넣으면 대부분 n-1로 맞추고(0, 16은 그대로), 직전 상태에 따라 결과가 달라질 수 있다.
    그래서 항상 0에서 출발해 want, want+1, want+2 순서로 넣어 보며 읽어 본 값이 want가 되는 것을 쓴다.
    """
    dshow_set_manual(index, {"gain": 0})
    time.sleep(0.3)
    hr, cand = None, want
    for cand in (want, want + 1, want + 2):
        hr = dshow_set_manual(index, {"gain": cand}).get("gain")
        time.sleep(0.4)
        got = ((dshow_read(index) or {}).get("video_proc_amp", {}).get("gain") or {}).get("value")
        if got == want:
            break
    return hr, cand


def open_configured(index, width=1280, height=720, fps=30, fourcc=None, saved=None):
    """open_camera + 저장한 수동 값 넣기. 녹화·실시간 코드도 이 함수로 연다. (cap, 넣은 결과)를 돌려준다."""
    cap = open_camera(index, width, height, fps, fourcc)
    if cap is None or saved is None:
        return cap, None
    try:
        applied = apply_camera_settings(cap, index, saved)
    except OSError as e:
        applied = {"skipped": f"수동 값을 넣지 못했습니다: {e}"}
    return cap, applied


def print_applied(applied):
    if applied is None:
        return
    if "skipped" in applied:
        print("  [주의] " + applied["skipped"])
        return
    # 핵심 네 가지는 값을 보여 주고, 나머지는 맞으면 개수만, 틀리면 항목을 보여 준다
    main_keys = [k for k, _, _ in MANUAL_ITEMS]
    parts, others_ok, bad = [], 0, []
    for key, v in applied["items"].items():
        label = MANUAL_LABELS.get(key, key)
        good = v["got"] == v["want"] and v["auto"] is False
        if good and key in main_keys:
            written = v.get("written")
            parts.append(f"{label} {v['want']}" + (f"({written}을 넣어 맞춤)" if written not in (None, v["want"]) else ""))
        elif good:
            others_ok += 1
        else:
            bad.append(f"{label} {v['want']} -> 읽어 보니 {v['got']}{'(자동)' if v['auto'] else ''}")
    if others_ok:
        parts.append(f"그 외 {others_ok}개 일치")
    head = "저장한 수동 값 넣음" if applied["ok"] else "[주의] 저장한 수동 값 일부가 안 먹음"
    print(f"  {head} ({applied['saved_at']} 저장분): " + ", ".join(parts + bad))


def _text_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text, width):
    text = str(text)
    return text + " " * max(0, width - _text_width(text))


def _num(v):
    return str(int(v)) if float(v).is_integer() else f"{v:.3f}"


def _row_texts(settings, row):
    """설정 한 줄 → (DirectShow 값, 범위, OpenCV 값) 글자."""
    label, group, key, is_auto, cv_name = row
    d = (settings.get("directshow") or {}).get(group, {}).get(key)
    v = settings["opencv"].get(cv_name, -1)
    if is_auto:
        ds = "읽기 불가" if d is None else ("켜짐" if d["auto"] else ("꺼짐" if d["can_auto"] else "꺼짐(자동 없음)"))
        rng = ""
        # OpenCV: 자동초점은 플래그 그대로(1=자동, 2=수동), 자동WB는 1/0, 자동노출은 DSHOW에서 항상 -1
        cv_text = "읽기 불가" if v == -1 else ("켜짐" if int(v) & 1 else "꺼짐")
    else:
        if d is None:
            ds, rng = "읽기 불가", ""
        else:
            ds = _num(d["value"])
            if key == "exposure" and -15 <= d["value"] <= 2:  # DirectShow 노출 = log2(초)
                ds += f" (약 {1000 * 2.0 ** d['value']:.1f} ms)"
            rng = f"{d['min']} ~ {d['max']} (기본 {d['default']})"
        cv_text = "읽기 불가" if v == -1 else _num(v)
    return ds, rng, cv_text


def print_settings(settings, before=None):
    direct = settings.get("directshow") or {}
    if "error" in direct:
        print(f"  (DirectShow 직접 읽기 실패: {direct['error']})")
    print("  " + _pad("항목", 14) + _pad("값(DirectShow)", 22) + _pad("범위", 26) + "OpenCV")
    for row in SETTING_ROWS:
        ds, rng, cv_text = _row_texts(settings, row)
        changed = before is not None and _row_texts(before, row) != (ds, rng, cv_text)
        print("  " + _pad(row[0], 14) + _pad(ds, 22) + _pad(rng, 26) + cv_text + ("   <- 바뀜" if changed else ""))
    pl = direct.get("powerline")
    pl_text = "읽기 불가" if pl is None else POWERLINE_TEXT.get(pl, str(pl))
    changed = before is not None and (before.get("directshow") or {}).get("powerline") != pl
    print("  " + _pad("전원주파수", 14) + pl_text + ("   <- 바뀜" if changed else ""))
    llc = (direct.get("ks") or {}).get("low_light_compensation")
    llc_text = "읽기 불가" if llc is None else ("켜짐" if llc else "꺼짐")
    changed = before is not None and ((before.get("directshow") or {}).get("ks") or {}).get("low_light_compensation") != llc
    print("  " + _pad("낮은 빛 보상", 14) + llc_text + ("   <- 바뀜" if changed else ""))
    print("  (OpenCV '읽기 불가' = -1을 받은 경우. DSHOW는 실패도 -1로 돌려줘서 실제 값 -1과 구분이 안 된다)")

    warnings = []
    for row in SETTING_ROWS:
        if row[3] and _row_texts(settings, row)[0] == "켜짐":
            warnings.append(f"{row[0]} 켜짐 -> settings 모드의 드라이버 창에서 끄세요.")
    if pl is not None and pl != 2:
        warnings.append(f"전원 주파수가 {pl_text}입니다 -> 60Hz로 맞추세요.")
    if llc == 1:
        warnings.append("낮은 빛 보상 켜짐 -> 어두우면 카메라가 초당 장수를 줄입니다. 드라이버 창에서 끄세요.")
    exp = (direct.get("camera_control") or {}).get("exposure")
    fps = (settings.get("stream") or {}).get("fps_reported") or 30
    fps = fps if fps > 0 else 30
    if exp and not exp["auto"] and -15 <= exp["value"] <= 2 and 2.0 ** exp["value"] > 0.9 / fps:
        warnings.append(f"노출 {exp['value']}(약 {1000 * 2.0 ** exp['value']:.0f}ms)은 한 장 시간({1000 / fps:.0f}ms)에 "
                        "너무 가까워 초당 장수가 떨어집니다(C920은 -5에서 24장). -6 이하로 하세요.")
    if not direct.get("camera_control") and not direct.get("video_proc_amp"):
        warnings.append("이 카메라는 설정값을 하나도 내주지 않습니다(노트북 내장 카메라에서 흔함). "
                        "고정 여부는 steady / cover 테스트로만 확인할 수 있습니다.")
    for w in warnings:
        print("  [주의] " + w)


# ---------------------------------------------------------------------------
# 화면 표시 / 저장 도우미
# ---------------------------------------------------------------------------

def draw_lines(img, lines, scale=0.7, y0=30, color=(255, 255, 255)):
    y = y0
    for line in lines:
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        y += int(36 * scale / 0.7)


def show(win, frame, lines, scale=0.75, text_scale=0.7, color=(255, 255, 255)):
    """미리보기. 화면 표시용 사본만 줄여서 글자를 얹는다(받은 프레임 자체는 그대로)."""
    view = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    draw_lines(view, lines, scale=text_scale, color=color)
    cv2.imshow(win, view)


def make_out_dir(mode):
    path = OUT_DIR / f"{mode}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def save_png(path, img):
    # cv2.imwrite는 한글 경로에 저장하지 못하므로 인코딩해서 직접 쓴다
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(path))
    return ok


def _open_or_exit(args):
    cap, applied = open_configured(args.camera, args.width, args.height, args.fps, args.fourcc, args.saved)
    if cap is None:
        sys.exit(f"카메라 {args.camera}번을 열지 못했습니다. 옵션 없이 실행해서 번호를 확인하세요.")
    info = stream_info(cap)
    print(f"카메라 {args.camera}번: {info['width']}x{info['height']}, 형식 {info['fourcc']}, 요청 {args.fps}fps")
    print_applied(applied)
    return cap, applied


# ---------------------------------------------------------------------------
# 모드: list
# ---------------------------------------------------------------------------

def mode_list(args):
    try:
        names = dshow_names()
    except OSError:
        names = []
    found = []
    for idx in range(args.max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            found.append(idx)
        cap.release()

    print("[연결된 카메라]")
    if not found:
        print("  열리는 카메라가 없습니다. USB 연결과 다른 프로그램(줌, 카메라 앱)이 쓰고 있지 않은지 확인하세요.")
        return
    for idx in found:
        print(f"  {idx}번: {names[idx] if idx < len(names) else '(이름 모름)'}")

    targets = [args.camera] if args.camera is not None else found
    report = []
    for idx in targets:
        name = names[idx] if idx < len(names) else "?"
        print(f"\n[카메라 {idx}번: {name}]  {args.width}x{args.height} / {args.fps}fps 요청, 실측 {args.measure_seconds:.0f}초")
        formats = [args.fourcc] if args.fourcc else [None, "MJPG"]
        results = []
        for fcc in formats:
            label = "기본 형식" if fcc is None else f"{fcc} 요청"
            cap, _ = open_configured(idx, args.width, args.height, args.fps, fcc, args.saved)
            if cap is None:
                print(f"  {_pad(label, 10)} 열기 실패")
                continue
            info = stream_info(cap)
            m = measure_fps(cap, args.measure_seconds, fps_nominal=args.fps)
            cap.release()
            if m is None:
                print(f"  {_pad(label, 10)} 프레임을 받지 못함(다른 프로그램이 쓰는 중일 수 있음)")
                continue
            h, w = m["shape"][:2]
            print(f"  {_pad(label, 10)} 실제 {w}x{h}  형식 {info['fourcc']}  보고 {info['fps_reported']}fps  "
                  f"실측 {m['fps']:.2f}fps  (간격 중앙값 {m['interval_ms_median']:.1f}ms, "
                  f"최대 {m['interval_ms_max']:.1f}ms, 긴 간격 {m['long_gaps']}회, 누락 추정 {m['dropped_est']}회)"
                  + (f"  <- {fcc} 미지원" if fcc and info["fourcc"] != fcc else ""))
            results.append({"request": fcc, "stream": info, "measured": {k: v for k, v in m.items() if k != "shape"},
                            "frame_shape": list(m["shape"])})

        good = [r for r in results
                if tuple(r["frame_shape"][:2]) == (args.height, args.width) and r["measured"]["fps"] >= 0.95 * args.fps]
        best = None
        if good:
            # 둘 다 되면 압축 없는 형식(YUY2 등)을 고른다
            best = sorted(good, key=lambda r: r["stream"]["fourcc"] == "MJPG")[0]
            print(f"  -> 추천: --fourcc {best['stream']['fourcc']}  (이후 모든 모드와 녹화에서 같은 값을 쓸 것)")
        elif results:
            print(f"  [주의] {args.width}x{args.height} / {args.fps}fps를 맞추지 못했습니다. 노출 시간이 길면 "
                  "(자동노출이 켜져 있거나 수동 노출이 너무 길면) 초당 장수가 떨어지니 노출을 확인하세요.")

        settings = applied = None
        fcc = best["stream"]["fourcc"] if best else args.fourcc
        cap, applied = open_configured(idx, args.width, args.height, args.fps, fcc, args.saved)
        if cap is not None:
            settings = read_camera_settings(cap, idx)
            cap.release()
            print("\n  [설정값]")
            print_applied(applied)
            print_settings(settings)
        report.append({"index": idx, "name": name, "formats": results,
                       "recommended_fourcc": best["stream"]["fourcc"] if best else None,
                       "applied": applied, "settings": settings})

    out = make_out_dir("list")
    with open(out / "list.json", "w", encoding="utf-8") as f:
        json.dump({"request": {"width": args.width, "height": args.height, "fps": args.fps}, "cameras": report},
                  f, ensure_ascii=False, indent=2)
    print(f"\n저장: {out / 'list.json'}")
    print("다음: settings 모드로 자동 기능 끄기 -> steady -> cover -> latency")


# ---------------------------------------------------------------------------
# 모드: settings
# ---------------------------------------------------------------------------

def mode_settings(args):
    cap, applied = _open_or_exit(args)
    first = read_camera_settings(cap, args.camera)
    print("\n[설정 창 열기 전]")
    print_settings(first)
    print("\n드라이버 설정 창에서: 노출 / 화이트밸런스 / 초점의 '자동'을 끄고, 전원 주파수를 60Hz로 맞추세요.")
    print("설정 창을 닫으면 값을 다시 읽어 보여 줍니다.  미리보기 창 키: s 설정 창 다시 열기, v 지금 값 읽기, q 끝내기")

    win = "probe: settings"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    last = first
    seen_open, last_poll = False, 0.0
    # 설정 창은 별도 스레드에서 뜨고, 드라이버에 설정 페이지가 없으면 곧바로 닫힌다(열린 창 개수가 0으로 돌아옴)
    t_request = time.perf_counter() if cap.set(cv2.CAP_PROP_SETTINGS, 1) else None
    if t_request is None:
        print("드라이버 설정 창을 열지 못했습니다.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("카메라에서 프레임을 받지 못했습니다.")
            break
        now = time.perf_counter()
        if now - last_poll > 0.5:  # 설정 창이 닫혔는지 확인(열린 창 개수)
            last_poll = now
            if cap.get(cv2.CAP_PROP_SETTINGS) > 0:
                seen_open = True
                t_request = None
            elif seen_open:
                seen_open = False
                current = read_camera_settings(cap, args.camera)
                print("\n[설정 창을 닫은 뒤]")
                print_settings(current, before=last)
                last = current
            elif t_request is not None and now - t_request > 1.5:
                print("설정 창이 뜨지 않았습니다. 이 카메라 드라이버는 설정 창을 제공하지 않습니다.")
                t_request = None
        show(win, frame, ["Driver settings: turn OFF auto exposure / auto WB / autofocus,",
                          "set power line frequency to 60 Hz.",
                          "s: reopen settings   v: read values   q: quit",
                          f"brightness Y = {frame_brightness(frame):6.2f}"])
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and not seen_open:
            t_request = time.perf_counter() if cap.set(cv2.CAP_PROP_SETTINGS, 1) else None
        elif key == ord("v"):
            current = read_camera_settings(cap, args.camera)
            print("\n[지금 값]")
            print_settings(current, before=last)
            last = current
        elif key in (ord("q"), 27):
            break

    final = read_camera_settings(cap, args.camera)
    cap.release()
    cv2.destroyAllWindows()
    print("\n[최종 설정값]  (처음과 비교)")
    print_settings(final, before=first)
    out = make_out_dir("settings")
    with open(out / "settings.json", "w", encoding="utf-8") as f:
        json.dump({"camera": args.camera, "applied_at_open": applied, "before": first, "after": final},
                  f, ensure_ascii=False, indent=2)
    print(f"기록: {out / 'settings.json'}")
    problem = save_camera_settings(args.camera_settings, final)
    if problem:
        print("[주의] " + problem)
    else:
        print(f"수동 값 저장: {args.camera_settings}  -> 이제 어느 모드든 카메라를 열 때마다 이 값을 넣습니다.")


# ---------------------------------------------------------------------------
# 모드: steady (고정 확인)
# ---------------------------------------------------------------------------

def steady_stats(times, values, fps_nominal=30):
    t = np.asarray(times) - times[0]
    y = np.asarray(values)
    mean = float(y.mean())
    std = float(y.std(ddof=1))
    slope, intercept = np.polyfit(t, y, 1)
    resid = y - (slope * t + intercept)
    return {
        "seconds": float(t[-1]),
        "mean": mean,
        "std": std,
        "cv_percent": 100 * std / mean,
        "range_percent": 100 * float(y.max() - y.min()) / mean,
        "drift_percent": 100 * float(slope) * float(t[-1]) / mean,
        "cv_detrended_percent": 100 * float(resid.std(ddof=1)) / mean,
    } | interval_stats(times, fps_nominal)


def _start_grabber(args, measure=False):
    """받기 전용 스레드로 카메라를 연다. 미리보기 창이 잠깐 멈춰도 프레임을 놓치지 않는다."""
    grab = _Grabber(args, measure)
    grab.start()
    grab.ready.wait(15)
    if grab.error:
        sys.exit(grab.error)
    info = grab.info
    print(f"카메라 {args.camera}번: {info['width']}x{info['height']}, 형식 {info['fourcc']}, 요청 {args.fps}fps")
    print_applied(grab.applied)
    return grab


def mode_steady(args):
    grab = _start_grabber(args)
    applied = grab.applied
    print(f"고정 확인: 장면을 그대로 두고 {args.seconds:.0f}초 동안 화면 전체 평균 밝기를 기록합니다. "
          "카메라 앞을 지나가거나 조명을 바꾸지 마세요.")
    win = "probe: steady"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    t_start = time.perf_counter() + 1.0  # 처음 1초는 버림
    t_stop = t_start + args.seconds
    aborted = False
    last_shown = None
    while True:
        now = time.perf_counter()
        if now >= t_start:
            grab.measure = True
        if now >= t_stop:
            break
        with grab.lock:
            latest = grab.latest
            ys = [s[1] for s in grab.samples]
        if latest is not None and latest[1] != last_shown:
            last_shown = latest[1]
            lines = ["STEADY TEST - keep the scene still",
                     f"{max(0.0, now - t_start):4.1f} / {args.seconds:.0f} s   Y = {frame_brightness(latest[0]):6.2f}"]
            if len(ys) > 2:
                lines.append(f"CV so far {100 * np.std(ys, ddof=1) / np.mean(ys):.3f} %")
            show(win, latest[0], lines)
        if (cv2.waitKey(10) & 0xFF) in (ord("q"), 27):
            print("중단했습니다.")
            aborted = True
            break
        if grab.error:
            print(grab.error)
            aborted = True
            break
    grab.measure = False
    grab.stop = True
    grab.join(3)
    cv2.destroyAllWindows()
    samples = [s for s in grab.samples if t_start <= s[0] <= t_stop]
    times, values = [s[0] for s in samples], [s[1] for s in samples]
    if len(values) < 10:
        print("기록이 너무 짧아 계산하지 않았습니다.")
        return

    s = steady_stats(times, values, args.fps)
    print(f"\n[고정 확인 결과]{' (중단됨)' if aborted else ''}  {s['seconds']:.1f}초, {s['frames']}프레임, "
          f"실측 {s['fps']:.2f}fps (간격 최대 {s['interval_ms_max']:.1f}ms, 긴 간격 {s['long_gaps']}회, "
          f"누락 추정 {s['dropped_est']}회)")
    print(f"  평균 밝기               {s['mean']:.2f}  (0~255)")
    print(f"  변동률 (표준편차/평균)  {s['cv_percent']:.3f} %")
    print(f"  최대-최소               {s['range_percent']:.3f} %")
    print(f"  흐름 (직선 기울기)      {s['drift_percent']:+.3f} % / {s['seconds']:.0f}초")
    print(f"  흐름 뺀 변동률          {s['cv_detrended_percent']:.3f} %")
    out = make_out_dir("steady")
    write_csv(out / "steady.csv", ["t_perf_s", "brightness"], [(f"{a:.6f}", f"{b:.4f}") for a, b in zip(times, values)])
    with open(out / "steady.json", "w", encoding="utf-8") as f:
        json.dump({"camera": args.camera, "applied_at_open": applied, "result": s}, f, ensure_ascii=False, indent=2)
    print(f"저장: {out}")


# ---------------------------------------------------------------------------
# 모드: cover (가렸다 떼기)
# ---------------------------------------------------------------------------

COVER_PHASES = [  # (끝나는 시각 초, 화면 안내, 콘솔 안내)
    (3.0, "KEEP STILL  (measuring baseline)", "그대로 두세요(기준 밝기 측정)"),
    (6.0, "COVER THE LENS WITH YOUR HAND", "지금 손바닥으로 렌즈를 완전히 가리세요"),
    (14.0, "REMOVE YOUR HAND NOW  (then keep still)", "손을 떼고 카메라 시야 밖으로 비켜 주세요"),
]


def cover_analysis(times, values):
    t = np.asarray(times) - times[0]
    y = np.asarray(values)
    base_sel = (t >= 0.5) & (t < 2.8)
    if base_sel.sum() < 10:
        return {"error": "기준 구간 프레임이 부족합니다."}
    base = float(np.median(y[base_sel]))
    base_noise = float(y[base_sel].std())
    dark = np.nonzero((t > 2.0) & (y < 0.5 * base))[0]
    if len(dark) == 0:
        return {"error": "가림을 감지하지 못했습니다(밝기가 기준의 50% 아래로 내려가지 않음). 렌즈를 완전히 덮어 주세요."}
    i_cover = int(dark[0])
    up = np.nonzero((np.arange(len(y)) > i_cover) & (y >= 0.9 * base))[0]
    if len(up) == 0:
        return {"error": "손을 뗀 뒤 밝기가 기준의 90%까지 돌아오지 않았습니다. 손이 시야에 남았거나 장면이 바뀌었을 수 있습니다.",
                "baseline": base}
    i_up = int(up[0])

    # 가린 동안: 카메라가 어두움을 보정(자동 노출/게인)하면 밝기가 점점 올라간다.
    # 손이 움직이는 앞뒤 0.3초는 뺀다
    mid = (t > t[i_cover] + 0.3) & (t < t[i_up] - 0.3) & (y < 0.5 * base)
    seg = y[mid] if mid.sum() >= 4 else y[i_cover:i_up]
    q = max(1, len(seg) // 4)
    cover_first, cover_last = float(seg[:q].mean()), float(seg[-q:].mean())

    # 뗀 뒤: 기준 ± 허용폭 안으로 들어와 끝까지 머무는 시각
    tol = max(0.01 * base, 4 * base_noise)
    after = y[i_up:]
    t_after = t[i_up:] - t[i_up]
    outside = np.nonzero(np.abs(after - base) > tol)[0]
    if len(outside) == 0:
        settle = 0.0
    elif outside[-1] + 1 < len(after):
        settle = float(t_after[outside[-1] + 1])
    else:
        settle = None  # 끝까지 허용폭 밖
    tail = after[t_after > t_after[-1] - 1.0]
    return {
        "baseline": base,
        "baseline_noise": base_noise,
        "tolerance": tol,
        "t_cover_s": float(t[i_cover]),
        "t_uncover_s": float(t[i_up]),
        "covered_first": cover_first,
        "covered_last": cover_last,
        "peak_percent": 100 * (float(after.max()) - base) / base,
        "dip_percent": 100 * (float(after.min()) - base) / base,
        "settle_s": settle,
        "final_percent": 100 * (float(tail.mean()) - base) / base,
        "timeline": [(round(float(m), 1), 100 * (float(y[i_up + int(np.argmin(np.abs(t_after - m)))]) - base) / base)
                     for m in np.arange(0.0, min(3.0, float(t_after[-1])) + 1e-9, 0.2)],
    }


QUADRANT_NAMES = ["왼쪽 위", "오른쪽 위", "왼쪽 아래", "오른쪽 아래"]


def quadrant_brightness(frame):
    """화면 4등분(왼쪽 위, 오른쪽 위, 왼쪽 아래, 오른쪽 아래) 평균 밝기."""
    h2, w2 = frame.shape[0] // 2, frame.shape[1] // 2
    return [frame_brightness(frame[:h2, :w2]), frame_brightness(frame[:h2, w2:]),
            frame_brightness(frame[h2:, :w2]), frame_brightness(frame[h2:, w2:])]


class _CameraPoller(threading.Thread):
    """0.3초마다 카메라가 보고하는 노출·게인·WB·초점을 읽는다. 자동 기능이 살아 있으면 이 값이 바뀐다."""

    def __init__(self, index, interval=0.3):
        super().__init__(daemon=True)
        self.index = index
        self.interval = interval
        self.rows = []  # (시각, {항목: (값, 자동 여부)})
        self.stop = False

    def run(self):
        while not self.stop:
            t = time.perf_counter()
            try:
                d = dshow_read(self.index) or {}
            except OSError:
                d = {}
            vals = {k: (d[g][k]["value"], d[g][k]["auto"]) for k, g, _ in MANUAL_ITEMS if k in d.get(g, {})}
            if vals:
                self.rows.append((t, vals))
            time.sleep(self.interval)


def camera_value_report(rows):
    """폴링한 값마다 나온 (값, 자동) 종류. 하나뿐이면 그대로였다는 뜻."""
    seen = {}
    for _, vals in rows:
        for k, v in vals.items():
            seen.setdefault(k, [])
            if v not in seen[k]:
                seen[k].append(v)
    return seen


def mode_cover(args):
    grab = _start_grabber(args, measure=True)
    applied = grab.applied
    poller = _CameraPoller(args.camera)
    poller.start()
    print("가렸다 떼기: 화면 안내를 따라 하세요. 3초 기준 -> 3초 가리기 -> 손 떼고 8초 그대로.")
    win = "probe: cover"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    t0 = time.perf_counter()
    phase_shown = -1
    aborted = False
    last_shown = None
    while True:
        el = time.perf_counter() - t0
        if el >= COVER_PHASES[-1][0]:
            break
        phase = next(i for i, p in enumerate(COVER_PHASES) if el < p[0])
        if phase != phase_shown:
            print(f"  [{el:4.1f}s] {COVER_PHASES[phase][2]}")
            phase_shown = phase
        with grab.lock:
            latest = grab.latest
        if latest is not None and latest[1] != last_shown:
            last_shown = latest[1]
            remain = COVER_PHASES[phase][0] - el
            show(win, latest[0], [COVER_PHASES[phase][1], f"{remain:4.1f} s   Y = {frame_brightness(latest[0]):6.2f}"],
                 text_scale=1.0, color=(0, 255, 255) if phase == 1 else (255, 255, 255))
        if (cv2.waitKey(10) & 0xFF) in (ord("q"), 27):
            print("중단했습니다.")
            aborted = True
            break
        if grab.error:
            print(grab.error)
            aborted = True
            break
    grab.stop = True
    poller.stop = True
    grab.join(3)
    poller.join(3)
    cv2.destroyAllWindows()
    samples = [s for s in grab.samples if s[0] >= t0]
    if aborted or len(samples) < 30:
        return
    polls = [row for row in poller.rows if row[0] >= t0]
    out = make_out_dir("cover")
    write_csv(out / "cover.csv", ["t_perf_s", "brightness"] + [f"q{i}_{n}" for i, n in enumerate(QUADRANT_NAMES)],
              [(f"{s[0]:.6f}", f"{s[1]:.4f}", *(f"{q:.4f}" for q in s[2])) for s in samples])
    write_csv(out / "camera_poll.csv", ["t_perf_s"] + [k for k, _, _ in MANUAL_ITEMS],
              [(f"{t:.6f}", *(f"{vals[k][0]}{'(auto)' if vals[k][1] else ''}" if k in vals else "" for k, _, _ in MANUAL_ITEMS))
               for t, vals in polls])
    r, seen = cover_report(samples, polls)
    with open(out / "cover.json", "w", encoding="utf-8") as f:
        json.dump({"camera": args.camera, "applied_at_open": applied, "camera_values_seen": seen, "result": r},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"저장: {out}")


def cover_report(samples, polls):
    """가렸다 떼기 분석과 출력. samples = [(시각, 전체 밝기, 4등분 밝기)], polls = 카메라 값 폴링 기록."""
    times = [s[0] for s in samples]
    values = [s[1] for s in samples]
    quads = np.array([s[2] for s in samples])
    r = cover_analysis(times, values)
    seen = camera_value_report(polls)
    print("\n[가렸다 떼기 결과]")
    n_polls = len(polls)
    changed = [k for k, v in seen.items() if len(v) > 1 or any(a for _, a in v)]
    parts = [f"{MANUAL_LABELS[k]} " + (" -> ".join(f"{val}{'(자동)' if a else ''}" for val, a in v) if len(v) > 1
                                     else f"{v[0][0]}{'(자동)' if v[0][1] else ''} 그대로") for k, v in seen.items()]
    print(f"  카메라가 보고한 값 ({n_polls}번 읽음): " + ", ".join(parts))
    if "error" in r:
        print("  " + r["error"])
    else:
        base = r["baseline"]
        print(f"  기준 밝기 {base:.2f}, 가림 {r['t_cover_s']:.1f}초, 뗌 {r['t_uncover_s']:.1f}초")
        print(f"  가린 동안 밝기: 처음 {r['covered_first']:.1f} -> 끝 {r['covered_last']:.1f}"
              "   (올라가면 카메라가 어두움을 보정하는 중)")
        settle = "끝까지 안 돌아옴" if r["settle_s"] is None else f"{r['settle_s']:.2f}초"
        print(f"  뗀 뒤 최고 {r['peak_percent']:+.1f}%, 최저 {r['dip_percent']:+.1f}%, "
              f"기준 ±{100 * r['tolerance'] / base:.1f}% 안으로 돌아온 시간 {settle}, 마지막 1초 {r['final_percent']:+.2f}%")
        print("  뗀 뒤 밝기 (기준 대비):")
        cells = [f"+{m:.1f}s {p:+6.1f}%" for m, p in r["timeline"]]
        for k in range(0, len(cells), 6):
            print("    " + "   ".join(cells[k:k + 6]))
        # 뗀 뒤 2초 안에서 가장 크게 변한 순간의 4등분 변화: 카메라 쪽 원인이면 네 칸이 같이 변한다
        t = np.asarray(times) - times[0]
        y = np.asarray(values)
        qbase = np.median(quads[(t >= 0.5) & (t < 2.8)], axis=0)
        win2 = np.nonzero((t >= r["t_uncover_s"]) & (t <= r["t_uncover_s"] + 2.0))[0]
        j = win2[np.argmax(np.abs(y[win2] - base))]
        qdev = 100 * (quads[j] / qbase - 1)
        r["quadrant_dev_at_peak"] = {"t_after_uncover_s": float(t[j] - r["t_uncover_s"]),
                                     "percent": dict(zip(QUADRANT_NAMES, qdev.round(2).tolist()))}
        print(f"  뗀 뒤 가장 크게 변한 순간(+{t[j] - r['t_uncover_s']:.1f}s)의 4등분 변화: " +
              ", ".join(f"{n} {d:+.1f}%" for n, d in zip(QUADRANT_NAMES, qdev)))
        rise = r["covered_last"] - r["covered_first"]
        clean = r["settle_s"] is not None and r["settle_s"] <= 0.5 and r["peak_percent"] < 3
        if changed:
            verdict = f"카메라가 {', '.join(MANUAL_LABELS[k] for k in changed)} 값을 스스로 바꿨습니다 -> 자동 기능이 살아 있습니다."
        elif rise >= 0.05 * base:
            verdict = "가린 동안 밝아졌습니다 -> 자동 보정이 의심됩니다."
        else:
            verdict = "카메라 값이 그대로이고 가린 동안 밝아지지 않았습니다 -> 자동 보정은 꺼져 있습니다."
        print("  판정: " + verdict)
        if not changed and not clean:
            spread = float(np.abs(qdev).max() - np.abs(qdev).min())
            where = QUADRANT_NAMES[int(np.argmax(np.abs(qdev)))]
            if spread > 0.5 * float(np.abs(qdev).max()):
                print(f"  뗀 뒤 변화는 '{where}' 쪽에서 가장 컸습니다(네 칸이 고르지 않음) -> 화면 속 사람·물체 영향으로 보입니다.")
            else:
                print("  뗀 뒤 변화가 네 칸에서 고르게 나타났습니다 -> 방 조명이 바뀌었거나 카메라 쪽 원인일 수 있습니다.")
        print("  (판정 순서: 카메라가 보고한 값이 바뀌었나 -> 가린 동안 밝아졌나. 뗀 뒤 숫자는 주변 사람 영향을 받아 참고용)")
    return r, seen


# ---------------------------------------------------------------------------
# 모드: latency (카메라 지연)
# ---------------------------------------------------------------------------

class _Grabber(threading.Thread):
    """카메라만 받는 스레드. 받은 순간의 시각을 찍는다(화면 그리기와 따로 돌아간다).

    measure가 True인 동안은 프레임마다 (시각, 화면 전체 밝기, 4등분 밝기)를 samples에 쌓는다.
    """

    def __init__(self, args, measure=False):
        super().__init__(daemon=True)
        self.args = args
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.latest = None
        self.record = None
        self.measure = measure
        self.samples = []
        self.error = None
        self.applied = None
        self.info = None
        self.stop = False

    def run(self):
        a = self.args
        cap, self.applied = open_configured(a.camera, a.width, a.height, a.fps, a.fourcc, a.saved)
        if cap is None:
            self.error = f"카메라 {a.camera}번을 열지 못했습니다."
            self.ready.set()
            return
        self.info = stream_info(cap)
        self.ready.set()
        try:
            while not self.stop:
                ok, frame = cap.read()
                t = time.perf_counter()
                if not ok:
                    self.error = "카메라에서 프레임을 받지 못했습니다."
                    break
                sample = (t, frame_brightness(frame), quadrant_brightness(frame)) if self.measure else None
                with self.lock:
                    self.latest = (frame, t)
                    if self.record is not None:
                        self.record.append((frame, t))
                    if sample is not None:
                        self.samples.append(sample)
        finally:
            cap.release()


def mode_latency(args):
    print("카메라 지연 측정: 'clock' 창의 숫자가 웹캠에 크게 찍히도록 웹캠을 노트북 화면 쪽으로 돌려 주세요.")
    print("맞췄으면 아무 창이나 누른 상태에서 스페이스 -> 사진을 찍어 저장합니다. q 취소.")
    grab = _Grabber(args)
    grab.start()
    grab.ready.wait(15)
    if grab.error:
        sys.exit(grab.error)
    print_applied(grab.applied)

    t0 = time.perf_counter()  # 시계와 받은 시각이 같은 기준을 쓴다
    clock = np.zeros((260, 1000, 3), np.uint8)
    cv2.namedWindow("probe: clock", cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow("probe: clock", 20, 20)
    cv2.namedWindow("probe: camera", cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow("probe: camera", 20, 330)
    need = args.shots * 3  # 3장 간격으로 골라 저장
    last_shown = None
    cancelled = False
    while True:
        now = time.perf_counter()
        clock[:] = 0
        cv2.putText(clock, f"{int((now - t0) * 1000):7d}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 5.0,
                    (255, 255, 255), 12, cv2.LINE_AA)
        cv2.putText(clock, "ms", (880, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.imshow("probe: clock", clock)

        with grab.lock:
            latest = grab.latest
            n = None if grab.record is None else len(grab.record)
        if latest is not None and latest[1] != last_shown:
            last_shown = latest[1]
            status = "SPACE: capture   q: cancel" if n is None else f"capturing {n}/{need}"
            show("probe: camera", latest[0], [status], scale=0.5, text_scale=0.6)
        if n is not None and n >= need:
            break
        if grab.error:
            print(grab.error)
            break
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            cancelled = True
            break
        auto = args.auto_start is not None and now - t0 >= args.auto_start
        if n is None and (key == ord(" ") or auto):
            with grab.lock:
                grab.record = []

    with grab.lock:
        frames = grab.record or []
        grab.record = None
    grab.stop = True
    grab.join(3)
    cv2.destroyAllWindows()
    if cancelled or not frames:
        print("저장하지 않았습니다.")
        return

    out = make_out_dir("latency")
    rows = []
    for k, (frame, t) in enumerate(frames[::3][:args.shots], 1):
        recv_ms = (t - t0) * 1000
        band = np.zeros((70, frame.shape[1], 3), np.uint8)  # 받은 프레임은 가리지 않고 아래에 띠를 붙인다
        cv2.putText(band, f"RECV {recv_ms:9.1f} ms   (shot {k})", (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (255, 255, 255), 3, cv2.LINE_AA)
        name = f"shot_{k:02d}.png"
        save_png(out / name, np.vstack([frame, band]))
        rows.append((name, f"{recv_ms:.1f}", ""))
    write_csv(out / "latency.csv", ["file", "recv_ms", "clock_ms_in_photo"], rows)
    print(f"\n저장: {out}  ({len(rows)}장)")
    print("읽는 법: 사진마다 (아래 띠의 RECV 값) - (사진 속 시계 숫자) = 지연.")
    print("  - 마지막 자리는 번져 보이니 10ms 자리까지만 읽으세요. 읽은 숫자는 latency.csv의 clock_ms_in_photo 칸에 적으면 됩니다.")
    print("  - 이 값에는 '화면 표시 지연'(모니터가 숫자를 실제로 띄우기까지, 보통 17~33ms)이 섞여 있어서 카메라 지연보다 조금 크게 나옵니다.")


# ---------------------------------------------------------------------------
# 모드: ready (다른 노트북이나 카메라를 다시 꽂은 뒤 한 번에 확인)
# ---------------------------------------------------------------------------

def mode_ready(args):
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"  [{'통과' if ok else '실패'}] {name}" + (f" - {detail}" if detail else ""))

    print(f"[준비 확인]  파이썬 {sys.version.split()[0]}, OpenCV {cv2.__version__}, numpy {np.__version__}")
    try:
        cv2.namedWindow("probe: ready")
        cv2.destroyWindow("probe: ready")
        gui = True
    except cv2.error:
        gui = False
    check("OpenCV 화면 창", gui, "" if gui else "화면 없는 OpenCV(headless)가 깔려 있음 -> README 설치 순서대로 다시 설치")
    try:
        from PIL import ImageFont
        ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 20)
        check("한글 표시(pillow, 맑은 고딕)", True)
    except Exception as e:  # pillow가 없거나 글꼴이 없음
        check("한글 표시(pillow, 맑은 고딕)", False, str(e))

    settings_file = load_camera_settings(args.camera_settings)
    check("카메라 설정 파일", settings_file is not None,
          Path(args.camera_settings).name if settings_file else "없음 -> settings 모드로 맞추고 q로 끝내 저장")
    try:
        index = resolve_camera(args.camera, settings_file)
        check("카메라 찾기", True, f"{index}번")
    except SystemExit as e:
        check("카메라 찾기", False, str(e))
        index = None

    if index is not None:
        cap, applied = open_configured(index, args.width, args.height, args.fps, args.fourcc, args.saved)
        if cap is None:
            check("카메라 열기", False, "다른 프로그램(줌, 카메라 앱 등)이 쓰고 있지 않은지 확인")
        else:
            print_applied(applied)
            if applied is None or "skipped" in applied:
                check("설정값 넣기", False, (applied or {}).get("skipped", "설정 파일이 없어 넣지 않음"))
            else:
                items = applied["items"]
                check("설정값 넣기", applied["ok"], f"{len(items)}가지")
                autos = [MANUAL_LABELS.get(k, k) for k, v in items.items() if v["auto"]]
                if items.get("low_light_compensation", {}).get("got") not in (None, 0):
                    autos.append("낮은 빛 보상")
                check("자동 기능 꺼짐", not autos, ", ".join(autos) + " 켜짐" if autos else "")
            info = stream_info(cap)
            m = measure_fps(cap, 3.0, fps_nominal=args.fps)
            cap.release()
            check("해상도·형식", (info["width"], info["height"]) == (args.width, args.height) and info["fourcc"] == args.fourcc,
                  f"{info['width']}x{info['height']} {info['fourcc']}")
            if m is None:
                check("초당 장수", False, "프레임을 받지 못함")
            else:
                check("초당 장수", m["fps"] >= 0.95 * args.fps, f"실측 {m['fps']:.2f}, 누락 추정 {m['dropped_est']}회")

    root = Path(args.data_root)
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / "_write_test.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        free_gb = shutil.disk_usage(root).free / 1e9
        check("저장 폴더", str(root).isascii() and free_gb >= 50,
              f"{root}, 남은 공간 {free_gb:.0f}GB" + ("" if free_gb >= 50 else " (50GB 미만: 녹화 약 1.5시간 분량 미만)")
              + ("" if str(root).isascii() else " (한글 경로라 영상 저장 불가)"))
    except OSError as e:
        check("저장 폴더", False, f"{root}에 쓸 수 없음: {e}")

    if all(results):
        print("\n준비 완료: 이 노트북과 카메라로 녹화해도 됩니다.")
    else:
        print(f"\n준비 안 됨: [실패] {results.count(False)}개를 해결한 뒤 다시 ready를 돌리세요.")
    sys.exit(0 if all(results) else 1)


# ---------------------------------------------------------------------------

def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="카메라 점검 (1단계)")
    p.add_argument("mode", nargs="?", default="list",
                   choices=["list", "ready", "settings", "steady", "cover", "latency"])
    p.add_argument("--camera", default=None,
                   help="카메라 번호나 이름 일부(예: 1, C920). 생략하면 camera_settings.json의 카메라(list는 전부)")
    p.add_argument("--fourcc", default=None, help="형식 지정(list 외 모드는 기본 MJPG). list가 추천한 값")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=10.0, help="steady 측정 시간(초)")
    p.add_argument("--measure-seconds", type=float, default=3.0, help="list에서 실측 fps를 재는 시간(초)")
    p.add_argument("--max-index", type=int, default=5, help="list에서 찾아볼 최대 카메라 번호")
    p.add_argument("--shots", type=int, default=15, help="latency 저장 장수")
    p.add_argument("--auto-start", type=float, default=None, help="latency: 스페이스 대신 N초 뒤 자동으로 찍기")
    p.add_argument("--camera-settings", default=str(DEFAULT_CAMERA_SETTINGS),
                   help="열 때마다 넣을 수동 값 파일 (settings 모드를 q로 끝내면 저장됨)")
    p.add_argument("--no-apply", action="store_true", help="저장한 수동 값을 넣지 않고 연다")
    p.add_argument("--data-root", default=r"C:\shadow_data", help="ready: 녹화 저장 위치 확인(recorder.py와 같게)")
    args = p.parse_args()
    if args.fourcc is None and args.mode != "list":
        args.fourcc = "MJPG"  # C920은 MJPG가 아니면 720p에서 초당 10장
    if args.fourcc:
        args.fourcc = args.fourcc.upper()
        if len(args.fourcc) != 4:
            p.error("--fourcc는 네 글자입니다(예: MJPG)")
    settings_file = load_camera_settings(args.camera_settings)
    args.saved = None if args.no_apply else settings_file
    if args.saved is None and not args.no_apply and args.mode != "ready":
        print(f"저장한 수동 값 없음({Path(args.camera_settings).name}). settings 모드를 q로 끝내면 저장됩니다.")
    if args.mode not in ("list", "ready") or (args.mode == "list" and args.camera is not None):
        args.camera = resolve_camera(args.camera, settings_file)

    # 윈도우 기본 타이머 간격(약 15.6ms) 때문에 waitKey(1)이 길어지지 않게 1ms로 올린다
    ctypes.windll.winmm.timeBeginPeriod(1)
    atexit.register(ctypes.windll.winmm.timeEndPeriod, 1)

    {"list": mode_list, "ready": mode_ready, "settings": mode_settings, "steady": mode_steady,
     "cover": mode_cover, "latency": mode_latency}[args.mode](args)


if __name__ == "__main__":
    main()
