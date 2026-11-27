"""
core/screenview.py — what is on the screen, as data, on every operating system.

THE PROBLEM THIS EXISTS FOR
    A screen agent that only has a screenshot has to guess where things are.
    It guesses in pixels, it guesses from an image that was downscaled before
    the model ever saw it, and when it guesses wrong it clicks something the
    user did not ask for. There is no undo for a click.

    But the operating system already knows. Every desktop platform maintains an
    accessibility tree — the same one a screen reader uses — and it holds
    exactly what an agent needs: what each control IS, what it is CALLED, where
    its rectangle is, and whether it is enabled. It is exact, it is local, it
    costs no API request, and it is the answer to the question the vision model
    was being asked to guess at.

    This module is that tree, reduced to one shape, on Windows, macOS and Linux.

WHY IT BEATS OCR, WHICH IS THE OBVIOUS ALTERNATIVE
    OCR reads pixels into text, so it can tell you the word "Delete" is at a
    position. It cannot tell you that word is a BUTTON rather than a heading,
    and it cannot see a control that has no text at all. Most toolbars are
    icons. A trash icon has no readable pixels and a perfectly good
    accessibility name of "Delete".

    So the tree is asked first, everywhere. OCR is the fallback for surfaces
    that expose nothing — games, canvas apps, remote desktops, video — and it
    is honest about being one: a view built from OCR says so, and the caller
    escalates to vision instead of trusting a list with no roles in it.

THE ONE INTERFACE
    look() -> View.  A View carries the foreground app, the screen bounds, a
    list of Elements, and a digest. An Element is (role, name, value, rect,
    enabled, focused, scrollable). That is all any caller needs and it is
    identical on all three platforms, so nothing above this file contains an
    `if windows:`.

RECTANGLES ARE ALWAYS LOGICAL, AND THAT IS THE WHOLE DPI STORY
    Two coordinate spaces exist on a modern desktop and mixing them is the
    single most common way a screen agent misses. The screen is captured in
    PHYSICAL pixels — a 150% Windows display and a macOS Retina panel both hand
    back an image larger than the desktop you click on — while the mouse is
    driven in the LOGICAL space the OS reports.

    Every backend in this file converts to LOGICAL before it returns. The
    factor is measured, never assumed, and it is measured once per look rather
    than once per element. A caller can take Element.center and click it. There
    is no second conversion to forget, because there is no second conversion.

NOT ONE WORD OF ANY HUMAN LANGUAGE IS HARDCODED HERE
    This is an open project used in dozens of languages, and a keyword list is
    a promise you can only keep in one of them. So:

      * ROLES are a small fixed ENGLISH vocabulary that WE define, and each
        backend maps its own platform's role identifiers onto it. Those
        identifiers are API constants — "Button", "AXButton", "push button" —
        and are the same whatever language the user's desktop is displaying in.
      * NAMES are whatever the screen says, carried verbatim, in their own
        script. They are never parsed, matched against a word list, or
        translated.
      * MATCHING is done on Unicode-folded text through appidentity.fold(), so
        "Gonder" finds "Gönder" and "ANDERN" finds "Ändern" by one rule that
        was never told about Turkish or German.

    The JSON handed to a model is therefore English in its KEYS and its ROLES,
    and the user's own language in every value that came off their screen. That
    is the combination that is both cheap to reason about and true.

NEVER RAISES
    A perception layer that throws takes the agent down at the exact moment it
    was trying to see. Every backend is wrapped, every attribute is read with a
    default, and a total failure returns a View with degraded=True and a
    `reason` written in plain English for the model to relay. An empty view is
    a fact the caller can act on. An exception is not.

WHAT THIS FILE DOES NOT DO
    It does not click, type or scroll — that is the actuator's job, and keeping
    perception free of side effects is what makes it safe to call in a loop and
    trivial to test. It does not talk to any model. It does not know what a
    goal is.
"""
from __future__ import annotations

import cv2
import hashlib
import io
import json
import os
import platform
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from core.appidentity import fold
from core.lazyimport import installed

_OS = {"Windows": "windows", "Darwin": "mac"}.get(platform.system(), "linux")

# ---------------------------------------------------------------------------
# Camera Logic
# ---------------------------------------------------------------------------
def open_camera(index: int = 0):
    """Robust camera initialization with DShow fallback."""
    try:
        if _OS == "windows":
            # DirectShow backend for better reliability on Windows
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(index)
        
        if not cap.isOpened():
            cap = cv2.VideoCapture(index) # Generic fallback
            
        # Warmup: Read empty frames to settle buffers and fix black/empty issues
        for _ in range(5):
            cap.read()
            
        return cap
    except Exception:
        return None

def get_camera_frame(cap: cv2.VideoCapture) -> Optional[bytes]:
    """Capture a frame with error handling."""
    if cap is None or not cap.isOpened():
        return None
    try:
        ret, frame = cap.read()
        if not ret or frame is None:
            return None
        _, img_encoded = cv2.imencode('.jpg', frame)
        return img_encoded.tobytes()
    except cv2.error:
        return None

# ---------------------------------------------------------------------------
# Accessibility and Screen Capture
# ---------------------------------------------------------------------------
_HAS_PYWINAUTO = _OS == "windows" and installed("pywinauto")
_HAS_PYOBJC = _OS == "mac" and installed("ApplicationServices")
_HAS_ATSPI = _OS == "linux" and installed("pyatspi")
_HAS_MSS = installed("mss")
_HAS_PIL = installed("PIL")
_HAS_PYAUTOGUI = installed("pyautogui")

_HAS_RAPIDOCR = installed("rapidocr_onnxruntime")
_HAS_PADDLEOCR = installed("paddleocr")
_HAS_OCR = _HAS_RAPIDOCR or _HAS_PADDLEOCR

def _mss():
    import mss
    factory = getattr(mss, "MSS", None) or mss.mss
    return factory()

ROLE_WINDOW = "window"
ROLE_DIALOG = "dialog"
ROLE_BUTTON = "button"
ROLE_LINK = "link"
ROLE_EDIT = "edit"
ROLE_TEXT = "text"
ROLE_CHECKBOX = "checkbox"
ROLE_RADIO = "radio"
ROLE_COMBOBOX = "combobox"
ROLE_LIST = "list"
ROLE_LISTITEM = "listitem"
ROLE_MENU = "menu"
ROLE_MENUITEM = "menuitem"
ROLE_TAB = "tab"
ROLE_SLIDER = "slider"
ROLE_IMAGE = "image"
ROLE_TABLE = "table"
ROLE_ROW = "row"
ROLE_CELL = "cell"
ROLE_TREE = "tree"
ROLE_TREEITEM = "treeitem"
ROLE_TOOLBAR = "toolbar"
ROLE_GROUP = "group"
ROLE_SCROLLBAR = "scrollbar"
ROLE_PROGRESS = "progressbar"
ROLE_OTHER = "other"

INTERACTABLE = frozenset({
    ROLE_BUTTON, ROLE_LINK, ROLE_EDIT, ROLE_CHECKBOX, ROLE_RADIO,
    ROLE_COMBOBOX, ROLE_LISTITEM, ROLE_MENUITEM, ROLE_TAB, ROLE_SLIDER,
    ROLE_TREEITEM, ROLE_CELL,
})

READABLE = frozenset({ROLE_TEXT, ROLE_LIST, ROLE_TABLE, ROLE_ROW,
                      ROLE_WINDOW, ROLE_DIALOG, ROLE_IMAGE})

_UIA_ROLES = {
    "button": ROLE_BUTTON, "splitbutton": ROLE_BUTTON,
    "hyperlink": ROLE_LINK,
    "edit": ROLE_EDIT,
    "document": ROLE_TEXT,
    "text": ROLE_TEXT, "statusbar": ROLE_TEXT,
    "checkbox": ROLE_CHECKBOX,
    "radiobutton": ROLE_RADIO,
    "combobox": ROLE_COMBOBOX,
    "list": ROLE_LIST, "listitem": ROLE_LISTITEM, "dataitem": ROLE_LISTITEM,
    "menu": ROLE_MENU, "menubar": ROLE_MENU,
    "menuitem": ROLE_MENUITEM,
    "tab": ROLE_LIST, "tabitem": ROLE_TAB,
    "slider": ROLE_SLIDER, "spinner": ROLE_SLIDER,
    "image": ROLE_IMAGE,
    "table": ROLE_TABLE, "datagrid": ROLE_TABLE,
    "header": ROLE_ROW, "headeritem": ROLE_CELL,
    "tree": ROLE_TREE, "treeitem": ROLE_TREEITEM,
    "toolbar": ROLE_TOOLBAR,
    "group": ROLE_GROUP, "pane": ROLE_GROUP, "custom": ROLE_GROUP,
    "scrollbar": ROLE_SCROLLBAR,
    "progressbar": ROLE_PROGRESS,
    "window": ROLE_WINDOW, "titlebar": ROLE_WINDOW,
}

_AX_ROLES = {
    "button": ROLE_BUTTON, "popupbutton": ROLE_BUTTON,
    "menubutton": ROLE_BUTTON, "togglebutton": ROLE_BUTTON,
    "link": ROLE_LINK,
    "textfield": ROLE_EDIT, "textarea": ROLE_EDIT, "searchfield": ROLE_EDIT,
    "statictext": ROLE_TEXT,
    "checkbox": ROLE_CHECKBOX,
    "radiobutton": ROLE_RADIO,
    "combobox": ROLE_COMBOBOX,
    "list": ROLE_LIST, "table": ROLE_TABLE, "outline": ROLE_TREE,
    "row": ROLE_ROW, "cell": ROLE_CELL, "outlinerow": ROLE_TREEITEM,
    "menu": ROLE_MENU, "menubar": ROLE_MENU,
    "menuitem": ROLE_MENUITEM, "menubaritem": ROLE_MENUITEM,
    "tabgroup": ROLE_LIST, "radiogroup": ROLE_GROUP,
    "slider": ROLE_SLIDER, "incrementor": ROLE_SLIDER,
    "image": ROLE_IMAGE,
    "toolbar": ROLE_TOOLBAR,
    "group": ROLE_GROUP, "splitgroup": ROLE_GROUP, "scrollarea": ROLE_GROUP,
    "scrollbar": ROLE_SCROLLBAR,
    "progressindicator": ROLE_PROGRESS,
    "window": ROLE_WINDOW, "sheet": ROLE_DIALOG, "dialog": ROLE_DIALOG,
}

_ATSPI_ROLES = {
    "push button": ROLE_BUTTON, "toggle button": ROLE_BUTTON,
    "link": ROLE_LINK,
    "entry": ROLE_EDIT, "text": ROLE_EDIT, "password text": ROLE_EDIT,
    "label": ROLE_TEXT, "static": ROLE_TEXT, "heading": ROLE_TEXT,
    "check box": ROLE_CHECKBOX, "check menu item": ROLE_CHECKBOX,
    "radio button": ROLE_RADIO, "radio menu item": ROLE_RADIO,
    "combo box": ROLE_COMBOBOX,
    "list": ROLE_LIST, "list box": ROLE_LIST, "list item": ROLE_LISTITEM,
    "menu": ROLE_MENU, "menu bar": ROLE_MENU, "menu item": ROLE_MENUITEM,
    "page tab list": ROLE_LIST, "page tab": ROLE_TAB,
    "slider": ROLE_SLIDER, "spin button": ROLE_SLIDER,
    "image": ROLE_IMAGE, "icon": ROLE_IMAGE,
    "table": ROLE_TABLE, "table row": ROLE_ROW, "table cell": ROLE_CELL,
    "tree": ROLE_TREE, "tree table": ROLE_TREE, "tree item": ROLE_TREEITEM,
    "tool bar": ROLE_TOOLBAR,
    "panel": ROLE_GROUP, "filler": ROLE_GROUP, "scroll pane": ROLE_GROUP,
    "scroll bar": ROLE_SCROLLBAR,
    "progress bar": ROLE_PROGRESS,
    "frame": ROLE_WINDOW, "window": ROLE_WINDOW,
    "dialog": ROLE_DIALOG, "alert": ROLE_DIALOG,
}

SCAN_BUDGET_S = 1.2
MAX_ELEMENTS = 900
MAX_DEPTH = 28
MIN_SIZE_PX = 3
MODEL_ELEMENT_CAP = 220
THIN_INTERACTABLE = 3
THIN_MIN_WIDTH = 400
THIN_MIN_HEIGHT = 300

_BROWSER_EXES = frozenset({
    "chrome", "chromium", "msedge", "opera", "opera_gx", "operagx",
    "brave", "vivaldi", "yandex", "firefox", "librewolf", "waterfox",
    "safari", "arc", "zen", "thorium", "ungoogled-chromium",
})

def _looks_like_browser(process_name: str) -> bool:
    stem = str(process_name or "").rsplit(".", 1)[0]
    return fold(stem) in {fold(name) for name in _BROWSER_EXES}

_slow_windows: set[str] = set()
_slow_lock = threading.Lock()

def _is_slow(key: str) -> bool:
    with _slow_lock:
        return key in _slow_windows

def _mark_slow(key: str) -> None:
    with _slow_lock:
        _slow_windows.add(key)

def forget_slow_windows() -> None:
    with _slow_lock:
        _slow_windows.clear()

@dataclass(frozen=True)
class Element:
    eid: int
    role: str
    name: str
    value: str
    left: int
    top: int
    width: int
    height: int
    enabled: bool = True
    focused: bool = False
    scrollable: bool = False
    depth: int = 0
    protected: bool = False

    @property
    def center(self) -> tuple[int, int]:
        return self.left + self.width // 2, self.top + self.height // 2

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.width, self.height

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def interactable(self) -> bool:
        return self.role in INTERACTABLE and self.enabled

    @property
    def label(self) -> str:
        return self.name or self.value

    def to_dict(self, *, verbose: bool = False) -> dict:
        d: dict[str, Any] = {"id": self.eid, "role": self.role}
        if self.name:
            d["name"] = self.name
        if self.value and self.value != self.name and not self.protected:
            d["value"] = self.value
        d["rect"] = [self.left, self.top, self.width, self.height]
        if not self.enabled:
            d["disabled"] = True
        if self.focused:
            d["focused"] = True
        if self.scrollable:
            d["scrollable"] = True
        if self.protected:
            d["protected"] = True
        if verbose:
            d["depth"] = self.depth
        return d

@dataclass
class View:
    os_name: str = _OS
    source: str = "none"
    degraded: bool = True
    reason: str = ""
    app: str = ""
    title: str = ""
    pid: int = 0
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    window_rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    elements: list[Element] = field(default_factory=list)
    windows: list[tuple[str, str]] = field(default_factory=list)
    digest: str = ""
    stable_digest: str = ""
    scan_ms: float = 0.0

    def find(self, text: str = "", *, role: str = "", roles: Iterable[str] = (),
             interactable_only: bool = False, limit: int = 12) -> list[Element]:
        want = fold(text)
        wanted_roles = {r for r in ([role] if role else []) + list(roles) if r}
        scored: list[tuple[int, int, Element]] = []
        for el in self.elements:
            if wanted_roles and el.role not in wanted_roles:
                continue
            if interactable_only and not el.interactable:
                continue
            if not want:
                scored.append((5, el.area, el))
                continue
            hay_name = fold(el.name)
            hay_value = fold(el.value)
            rank = None
            if hay_name and hay_name == want: rank = 0
            elif hay_value and hay_value == want: rank = 1
            elif hay_name and hay_name.startswith(want): rank = 2
            elif hay_name and want in hay_name: rank = 3
            elif hay_value and want in hay_value: rank = 4
            elif hay_name and want and hay_name in want: rank = 5
            if rank is None: continue
            if not el.interactable: rank = rank * 2 + 1
            else: rank = rank * 2
            scored.append((rank, el.area, el))
        scored.sort(key=lambda t: (t[0], t[1]))
        return [el for _r, _a, el in scored[:max(1, limit)]]

    def first(self, text: str = "", **kw) -> Optional[Element]:
        hits = self.find(text, limit=1, **kw)
        return hits[0] if hits else None

    def by_id(self, eid: int) -> Optional[Element]:
        for el in self.elements:
            if el.eid == eid: return el
        return None

    def contains_text(self, text: str) -> bool:
        want = fold(text)
        if not want: return False
        if want in fold(self.title): return True
        for _p, title in self.windows:
            if want in fold(title): return True
        for el in self.elements:
            if want in fold(el.name) or want in fold(el.value): return True
        return False

    def window_titled(self, text: str) -> bool:
        want = fold(text)
        if not want: return False
        if want in fold(self.title): return True
        return any(want in fold(t) for _p, t in self.windows)

    def app_running(self, name: str) -> bool:
        want = fold(str(name).rsplit(".", 1)[0])
        if not want: return False
        for process, title in self.windows:
            have = fold(str(process).rsplit(".", 1)[0])
            if have and (want in have or have in want): return True
            if want and want in fold(title): return True
        return False

    @property
    def dialog(self) -> Optional[Element]:
        for el in self.elements:
            if el.role == ROLE_DIALOG: return el
        return None

    @property
    def usable(self) -> bool:
        return (not self.degraded) and any(el.interactable for el in self.elements)

    def to_model_json(self, *, cap: int = MODEL_ELEMENT_CAP, verbose: bool = False) -> str:
        chosen = self.elements
        if len(chosen) > cap:
            ranked = sorted(chosen, key=lambda e: (0 if e.interactable else (1 if e.role in READABLE else 2), e.depth))
            chosen = sorted(ranked[:cap], key=lambda e: e.eid)
        payload = {
            "os": self.os_name,
            "app": self.app,
            "window_title": self.title,
            "screen": {"left": self.bounds[0], "top": self.bounds[1], "width": self.bounds[2], "height": self.bounds[3]},
            "perception": self.source,
            "open_windows": [{"app": app, "title": title} for app, title in self.windows[:40]],
            "elements": [el.to_dict(verbose=verbose) for el in chosen],
        }
        if self.degraded:
            payload["degraded"] = True
            payload["degraded_reason"] = self.reason or "no accessibility data"
        if len(self.elements) > len(chosen):
            payload["elements_omitted"] = len(self.elements) - len(chosen)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def to_model_block(self, **kw) -> str:
        from core import outcome
        return outcome.untrusted("screen", self.to_model_json(**kw))

    def summary(self) -> str:
        if self.degraded:
            return f"{self.app or '?'} - degraded, {len(self.elements)} elements ({self.reason or 'unknown'})"
        kinds: dict[str, int] = {}
        for el in self.elements:
            if el.interactable: kinds[el.role] = kinds.get(el.role, 0) + 1
        parts = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
        return f"{self.app or '?'} - {len(self.elements)} elements via {self.source} ({parts or 'nothing interactable'}) in {self.scan_ms:.0f} ms"

def _physical_to_logical() -> float:
    if not (_HAS_PYAUTOGUI and _HAS_MSS): return 1.0
    try:
        import pyautogui
        with _mss() as sct: mons = sct.monitors
        primary = mons[1] if len(mons) > 1 else mons[0]
        logical_w, _ = pyautogui.size()
        physical_w = float(primary.get("width") or 0)
        return float(logical_w) / physical_w if physical_w > 0 else 1.0
    except Exception: return 1.0

def _logical_screen() -> tuple[int, int, int, int]:
    if _HAS_PYAUTOGUI:
        try:
            import pyautogui
            w, h = pyautogui.size()
            return 0, 0, int(w), int(h)
        except Exception: pass
    if _HAS_MSS:
        try:
            with _mss() as sct: m = sct.monitors[0]
            return int(m["left"]), int(m["top"]), int(m["width"]), int(m["height"])
        except Exception: pass
    return 0, 0, 0, 0

def _foreground() -> tuple[str, str, int, Any]:
    try:
        if _OS == "windows": return _foreground_windows()
        if _OS == "mac": return _foreground_mac()
        return _foreground_linux()
    except Exception: return "", "", 0, None

def all_windows() -> list[tuple[str, str]]:
    try:
        if _OS == "windows": return _all_windows_windows()
        if _OS == "mac": return _all_windows_mac()
        return _all_windows_linux()
    except Exception: return []

def _all_windows_windows() -> list[tuple[str, str]]:
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found, names = [], {}
    callback = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    def visit(hwnd, _param):
        try:
            if not user32.IsWindowVisible(hwnd): return True
            length = user32.GetWindowTextLengthW(hwnd)
            if not length: return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value or ""
            if not title.strip(): return True
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            key = int(pid.value)
            if key not in names:
                try:
                    import psutil
                    names[key] = psutil.Process(key).name()
                except Exception: names[key] = ""
            found.append((names[key], title))
        except Exception: pass
        return True
    user32.EnumWindows(callback(visit), None)
    return found

def _all_windows_mac() -> list[tuple[str, str]]:
    try:
        import Quartz
        options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        info = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
    except Exception: return []
    found = []
    for entry in info or []:
        try:
            title = str(entry.get("kCGWindowName") or "")
            owner = str(entry.get("kCGWindowOwnerName") or "")
            if title.strip(): found.append((owner, title))
        except Exception: continue
    return found

def _all_windows_linux() -> list[tuple[str, str]]:
    try:
        import pyatspi
        desktop = pyatspi.Registry.getDesktop(0)
        found = []
        for app in desktop:
            try:
                owner = str(app.name or "")
                for window in app:
                    title = str(window.name or "")
                    if title.strip(): found.append((owner, title))
            except Exception: continue
        return found
    except Exception: return []

def _foreground_windows() -> tuple[str, str, int, Any]:
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd: return "", "", 0, None
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    name = ""
    try:
        import psutil
        name = psutil.Process(int(pid.value)).name()
    except Exception: pass
    return name, buf.value or "", int(pid.value), int(hwnd)

def _foreground_mac() -> tuple[str, str, int, Any]:
    from AppKit import NSWorkspace
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return (str(app.localizedName() or ""), "", int(app.processIdentifier()), int(app.processIdentifier())) if app else ("", "", 0, None)

def _foreground_linux() -> tuple[str, str, int, Any]:
    import pyatspi
    desktop = pyatspi.Registry.getDesktop(0)
    for app in desktop:
        try:
            for window in app:
                if window.getState().contains(pyatspi.STATE_ACTIVE):
                    try: pid = int(app.get_process_id())
                    except Exception: pid = 0
                    return str(app.name or ""), str(window.name or ""), pid, window
        except Exception: continue
    return "", "", 0, None

def _scan_windows(hwnd: Any, scale: float, deadline: float) -> list[Element]:
    from pywinauto.uia_element_info import UIAElementInfo
    root = UIAElementInfo(hwnd)
    out, frontier, visited = [], [(root, 0)], 0
    while frontier and len(out) < MAX_ELEMENTS:
        if time.monotonic() > deadline: raise TimeoutError("accessibility scan exceeded its budget")
        visited += 1
        if visited % 50 == 0: time.sleep(0.001)
        node, depth = frontier.pop(0)
        try: children = node.children() if depth < MAX_DEPTH else []
        except Exception: children = []
        el = _element_from_uia(node, len(out), depth, scale)
        if el is not None: out.append(el)
        for child in children: frontier.append((child, depth + 1))
    return out

_UIA_VALUE_PATTERN = 10002
_UIA_TEXT_PATTERN = 10014
_UIA_TEXT_LIMIT = 400
_TEXTUAL_ROLES = frozenset({ROLE_EDIT, ROLE_COMBOBOX, ROLE_TEXT, ROLE_SLIDER})

def _uia_value(info: Any, role: str, name: str) -> str:
    if role not in _TEXTUAL_ROLES: return ""
    raw = getattr(info, "element", None)
    if raw is None: return ""
    try:
        from comtypes.gen import UIAutomationClient as _UIA
        pattern = raw.GetCurrentPattern(_UIA_VALUE_PATTERN)
        if pattern:
            text = pattern.QueryInterface(_UIA.IUIAutomationValuePattern).CurrentValue
            if isinstance(text, str) and text: return text[:_UIA_TEXT_LIMIT]
    except Exception: pass
    try:
        pattern = raw.GetCurrentPattern(_UIA_TEXT_PATTERN)
        if pattern:
            text = pattern.QueryInterface(_UIA.IUIAutomationTextPattern).DocumentRange.GetText(_UIA_TEXT_LIMIT)
            if isinstance(text, str) and text.strip(): return text[:_UIA_TEXT_LIMIT]
    except Exception: pass
    try:
        rich = getattr(info, "rich_text", None)
        if isinstance(rich, str) and rich and rich != name: return rich[:_UIA_TEXT_LIMIT]
    except Exception: pass
    return ""

def _element_from_uia(info: Any, eid: int, depth: int, scale: float) -> Optional[Element]:
    try:
        rect = getattr(info, "rectangle", None)
        if rect is None: return None
        left, top, right, bottom = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    except Exception: return None
    width, height = right - left, bottom - top
    if width < MIN_SIZE_PX or height < MIN_SIZE_PX: return None
    try: visible = bool(getattr(info, "visible", True))
    except Exception: visible = True
    if not visible: return None
    try: name = str(getattr(info, "name", "") or "")
    except Exception: name = ""
    try: ctrl = str(getattr(info, "control_type", "") or "")
    except Exception: ctrl = ""
    try: enabled = bool(getattr(info, "enabled", True))
    except Exception: enabled = True
    role = _UIA_ROLES.get(ctrl.replace(" ", "").lower(), ROLE_OTHER)
    protected = False
    try:
        raw = getattr(info, "element", None)
        protected = bool(getattr(raw, "CurrentIsPassword", False))
    except Exception: pass
    value = "" if protected else _uia_value(info, role, name)
    if depth > 0 and not name and not value and role in (ROLE_OTHER, ROLE_GROUP): return None
    return Element(eid=eid, role=role, name=name, value=value, left=int(round(left * scale)), top=int(round(top * scale)), width=int(round(width * scale)), height=int(round(height * scale)), enabled=enabled, focused=False, scrollable=role in (ROLE_LIST, ROLE_TABLE, ROLE_TREE, ROLE_GROUP), depth=depth, protected=protected)

def _scan_mac(pid: int, deadline: float) -> tuple[list[Element], str]:
    import ApplicationServices as AS
    if not AS.AXIsProcessTrusted(): raise PermissionError("Accessibility required")
    app = AS.AXUIElementCreateApplication(pid)
    if app is None: raise RuntimeError("No accessibility tree")
    out, title, frontier = [], "", [(app, 0)]
    while frontier and len(out) < MAX_ELEMENTS:
        if time.monotonic() > deadline: raise TimeoutError("Budget exceeded")
        node, depth = frontier.pop(0)
        el, node_title = _element_from_ax(AS, node, len(out), depth)
        if el is not None: out.append(el)
        if node_title and not title: title = node_title
        if depth < MAX_DEPTH:
            for child in _ax_children(AS, node): frontier.append((child, depth + 1))
    return out, title

def _ax_attr(AS: Any, node: Any, attribute: str) -> Any:
    try:
        err, value = AS.AXUIElementCopyAttributeValue(node, attribute, None)
        return value if err == 0 else None
    except Exception: return None

def _ax_children(AS: Any, node: Any) -> list[Any]:
    kids = _ax_attr(AS, node, "AXChildren")
    return list(kids) if kids else []

def _element_from_ax(AS: Any, node: Any, eid: int, depth: int) -> tuple[Optional[Element], str]:
    raw_role = _ax_attr(AS, node, "AXRole") or ""
    role_key = str(raw_role).replace("AX", "", 1).lower()
    role = _AX_ROLES.get(role_key, ROLE_OTHER)
    window_title = str(_ax_attr(AS, node, "AXTitle") or "") if role in (ROLE_WINDOW, ROLE_DIALOG) else ""
    position, size = _ax_attr(AS, node, "AXPosition"), _ax_attr(AS, node, "AXSize")
    if position is None or size is None: return None, window_title
    try:
        ok_p, point = AS.AXValueGetValue(position, AS.kAXValueCGPointType, None)
        ok_s, extent = AS.AXValueGetValue(size, AS.kAXValueCGSizeType, None)
        if not (ok_p and ok_s): return None, window_title
        left, top, width, height = int(point.x), int(point.y), int(extent.width), int(extent.height)
    except Exception: return None, window_title
    if width < MIN_SIZE_PX or height < MIN_SIZE_PX: return None, window_title
    name = (str(_ax_attr(AS, node, "AXTitle") or "") or str(_ax_attr(AS, node, "AXDescription") or "") or str(_ax_attr(AS, node, "AXHelp") or ""))
    subrole = str(_ax_attr(AS, node, "AXSubrole") or "")
    protected = "secure" in subrole.lower()
    value_raw = _ax_attr(AS, node, "AXValue")
    value = str(value_raw) if isinstance(value_raw, (str, int, float)) else ""
    if value == name or protected: value = ""
    if not name and not value and role in (ROLE_OTHER, ROLE_GROUP): return None, window_title
    return Element(eid=eid, role=role, name=name, value=value, left=left, top=top, width=width, height=height, enabled=bool(_ax_attr(AS, node, "AXEnabled")), focused=bool(_ax_attr(AS, node, "AXFocused")), scrollable=role in (ROLE_LIST, ROLE_TABLE, ROLE_TREE, ROLE_GROUP), depth=depth, protected=protected), window_title

def _scan_linux(window: Any, deadline: float) -> list[Element]:
    import pyatspi
    if window is None: raise RuntimeError("no active window")
    out, frontier = [], [(window, 0)]
    while frontier and len(out) < MAX_ELEMENTS:
        if time.monotonic() > deadline: raise TimeoutError("budget exceeded")
        node, depth = frontier.pop(0)
        el = _element_from_atspi(pyatspi, node, len(out), depth)
        if el is not None: out.append(el)
        if depth < MAX_DEPTH:
            try:
                for child in node:
                    if child is not None: frontier.append((child, depth + 1))
            except Exception: pass
    return out

def _element_from_atspi(pyatspi: Any, node: Any, eid: int, depth: int) -> Optional[Element]:
    try: role_key = str(node.getRoleName() or "").strip().lower()
    except Exception: return None
    role = _ATSPI_ROLES.get(role_key, ROLE_OTHER)
    protected = role_key == "password text"
    try:
        extents = node.queryComponent().getExtents(pyatspi.DESKTOP_COORDS)
        left, top, width, height = int(extents.x), int(extents.y), int(extents.width), int(extents.height)
    except Exception: return None
    if width < MIN_SIZE_PX or height < MIN_SIZE_PX: return None
    try: name = str(node.name or description) if (description := str(node.description or "")) else str(node.name or "")
    except Exception: name = ""
    value = ""
    if not protected:
        try:
            text_iface = node.queryText()
            value = str(text_iface.getText(0, -1) or "")
            if value == name: value = ""
        except Exception: pass
    state = node.getState()
    enabled = state.contains(pyatspi.STATE_ENABLED) or state.contains(pyatspi.STATE_SENSITIVE)
    if not state.contains(pyatspi.STATE_SHOWING): return None
    if not name and not value and role in (ROLE_OTHER, ROLE_GROUP): return None
    return Element(eid=eid, role=role, name=name, value=value, left=left, top=top, width=width, height=height, enabled=enabled, focused=state.contains(pyatspi.STATE_FOCUSED), scrollable=role in (ROLE_LIST, ROLE_TABLE, ROLE_TREE, ROLE_GROUP), depth=depth, protected=protected)

_ocr_engine: Any = None
_ocr_lock = threading.Lock()

def _ocr_reader() -> Optional[Callable[[Any], Any]]:
    global _ocr_engine
    with _ocr_lock:
        if _ocr_engine is not None: return _ocr_engine
        try:
            if _HAS_RAPIDOCR:
                from rapidocr_onnxruntime import RapidOCR
                _ocr_engine = RapidOCR()
            elif _HAS_PADDLEOCR:
                from paddleocr import PaddleOCR
                _ocr_engine = PaddleOCR(show_log=False)
            else: return None
        except Exception: _ocr_engine = None
        return _ocr_engine

def _scan_ocr(monitor: dict, deadline: float) -> list[Element]:
    engine = _ocr_reader()
    if engine is None or not (_HAS_MSS and _HAS_PIL): raise RuntimeError("OCR unavailable")
    import numpy as np
    image, monitor, px = capture(monitor)
    if time.monotonic() > deadline: raise TimeoutError("budget exceeded")
    result = engine(np.array(image))
    rows = result[0] if isinstance(result, tuple) else result
    out = []
    for row in rows or []:
        try:
            box, text = row[0], (row[1][0] if isinstance(row[1], (list, tuple)) else row[1])
            text = str(text or "").strip()
            if not text: continue
            left, top, width, height = int(min(p[0] for p in box)), int(min(p[1] for p in box)), int(max(p[0] for p in box) - min(p[0] for p in box)), int(max(p[1] for p in box) - min(p[1] for p in box))
            if width < MIN_SIZE_PX or height < MIN_SIZE_PX: continue
            out.append(Element(eid=len(out), role=ROLE_TEXT, name=text, value="", left=int(round(monitor["left"] + left / px)), top=int(round(monitor["top"] + top / px)), width=int(round(width / px)), height=int(round(height / px))))
        except Exception: continue
        if len(out) >= MAX_ELEMENTS: break
    return out

def _digest_elements(app: str, title: str, elements: list[Element]) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(fold(app).encode("utf-8", "ignore")); h.update(b"\x00")
    h.update(fold(title).encode("utf-8", "ignore"))
    for el in elements:
        h.update(b"\x01"); h.update(el.role.encode("ascii", "ignore"))
        h.update(b"\x02"); h.update(el.name.encode("utf-8", "ignore"))
        h.update(b"\x03"); h.update(el.value.encode("utf-8", "ignore"))
        h.update(b"\x04" if el.enabled else b"\x05")
    return h.hexdigest()

def _digest_stable(app: str, title: str, elements: list[Element]) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(fold(app).encode("utf-8", "ignore")); h.update(b"\x00")
    h.update(fold(title).encode("utf-8", "ignore"))
    for el in elements:
        if not (el.interactable or el.role in (ROLE_DIALOG, ROLE_WINDOW)): continue
        h.update(b"\x01"); h.update(el.role.encode("ascii", "ignore"))
        h.update(b"\x02"); h.update(el.name.encode("utf-8", "ignore"))
        h.update(b"\x03" if el.enabled else b"\x04")
    return h.hexdigest()

def _digest_pixels() -> str:
    if not (_HAS_MSS and _HAS_PIL): return ""
    try:
        import PIL.Image
        with _mss() as sct: shot = sct.grab(sct.monitors[0])
        image = PIL.Image.frombytes("RGB", shot.size, shot.rgb).convert("L").resize((48, 48), PIL.Image.BILINEAR)
        coarse = bytes((p >> 4) for p in image.tobytes())
        return hashlib.blake2b(coarse, digest_size=12).hexdigest()
    except Exception: return ""

def changed(before: Optional[View], after: Optional[View]) -> bool:
    return before is None or after is None or not before.digest or not after.digest or before.digest != after.digest

def capabilities() -> dict:
    backend = {"windows": ("uia", _HAS_PYWINAUTO, "pywinauto"), "mac": ("ax", _HAS_PYOBJC, "pyobjc"), "linux": ("atspi", _HAS_ATSPI, "pyatspi")}[_OS]
    return {"os": _OS, "accessibility_backend": backend[0], "accessibility_available": backend[1], "accessibility_package": backend[2], "ocr_available": _HAS_OCR, "capture_available": _HAS_MSS and _HAS_PIL}

def scale_factor() -> float: return _physical_to_logical()

def monitors() -> list[dict]:
    if not _HAS_MSS: return [dict(_NO_MONITOR)]
    try:
        with _mss() as sct: return [{"left": int(m["left"]), "top": int(m["top"]), "width": int(m["width"]), "height": int(m["height"])} for m in sct.monitors]
    except Exception: return [dict(_NO_MONITOR)]

def virtual_rect() -> dict: return monitors()[0]

def monitor_rect(view: Optional["View"] = None) -> dict:
    mons = monitors()
    screens = mons[1:] or mons
    if view is not None:
        left, top, width, height = view.window_rect
        if width > 0 and height > 0:
            cx, cy = left + width / 2, top + height / 2
            for m in screens:
                if (m["left"] <= cx < m["left"] + m["width"] and m["top"] <= cy < m["top"] + m["height"]): return m
    return screens[0]

def capture(monitor: Optional[dict] = None) -> tuple[Any, dict, float]:
    import PIL.Image
    monitor = dict(monitor or monitor_rect())
    with _mss() as sct: shot = sct.grab({"left": monitor["left"], "top": monitor["top"], "width": monitor["width"], "height": monitor["height"]})
    image = PIL.Image.frombytes("RGB", shot.size, shot.rgb)
    px = (image.width / float(monitor["width"])) if monitor["width"] else 1.0
    return image, monitor, (px if px > 0 else 1.0)

def is_own_pid(pid: int) -> bool: return _is_own_window(pid)

def _is_own_window(pid: int) -> bool:
    if not pid or pid == os.getpid(): return pid == os.getpid()
    try:
        import psutil
        from core.appidentity import self_exes
        exe = psutil.Process(int(pid)).exe()
        return bool(exe) and os.path.normcase(exe) in self_exes()
    except Exception: return False

def foreground_pid() -> int:
    try:
        if _OS == "linux":
            pid = _x11_active_pid()
            if pid: return pid
        return int(_foreground()[2] or 0)
    except Exception: return 0

def window_pid_at(x: int, y: int) -> int:
    try:
        if _OS == "windows":
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.WinDLL("user32")
            hwnd = user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            return int(pid.value) if hwnd else 0
        if _OS == "mac":
            for pid, (left, top, width, height) in _quartz_windows(False):
                if left <= x < left + width and top <= y < top + height: return pid
            return 0
        disp = _x11_display()
        if disp is None: return 0
        try:
            pointer = disp.screen().root.query_pointer()
            return _x11_pid(disp, pointer.child) if (int(pointer.root_x), int(pointer.root_y)) == (int(x), int(y)) and pointer.child else 0
        finally: disp.close()
    except Exception: return 0

def own_window_rects() -> list[tuple[int, int, int, int]]:
    me = os.getpid()
    try:
        if _OS == "windows":
            import ctypes
            from ctypes import wintypes
            user32 = ctypes.WinDLL("user32")
            scale = _physical_to_logical()
            found = []
            def visit(hwnd, _param):
                try:
                    if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                        pid = wintypes.DWORD(0)
                        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                        if int(pid.value) == me:
                            rect = wintypes.RECT()
                            if user32.GetWindowRect(hwnd, ctypes.byref(rect)) and (rect.right - rect.left) > 0:
                                found.append((int(rect.left * scale), int(rect.top * scale), int((rect.right - rect.left) * scale), int((rect.bottom - rect.top) * scale)))
                except Exception: pass
                return True
            user32.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)(visit), 0)
            return found
        if _OS == "mac": return [rect for pid, rect in _quartz_windows(False) if pid == me]
        disp = _x11_display()
        if disp is None: return []
        try:
            from Xlib import X
            clients = disp.screen().root.get_full_property(disp.intern_atom("_NET_CLIENT_LIST"), X.AnyPropertyType)
            found = []
            for wid in (clients.value if clients is not None else []):
                window = disp.create_resource_object("window", int(wid))
                if _x11_pid(disp, window) == me:
                    geom = window.get_geometry(); origin = window.translate_coords(disp.screen().root, 0, 0)
                    found.append((-int(origin.x), -int(origin.y), int(geom.width), int(geom.height)))
            return found
        finally: disp.close()
    except Exception: return []

def _foreground_rect(handle: Any, pid: int, scale: float) -> tuple[int, int, int, int]:
    try:
        if _OS == "windows" and handle:
            import ctypes
            from ctypes import wintypes
            rect = wintypes.RECT()
            if ctypes.WinDLL("user32").GetWindowRect(wintypes.HWND(int(handle)), ctypes.byref(rect)) and (rect.right - rect.left) > 0: return (int(round(rect.left * scale)), int(round(rect.top * scale)), int(round((rect.right - rect.left) * scale)), int(round((rect.bottom - rect.top) * scale)))
        elif _OS == "mac" and pid:
            for owner, rect in _quartz_windows():
                if owner == pid: return rect
        elif _OS == "linux" and handle is not None:
            import pyatspi
            ext = handle.queryComponent().getExtents(pyatspi.DESKTOP_COORDS)
            return int(ext.x), int(ext.y), int(ext.width), int(ext.height)
    except Exception: pass
    return 0, 0, 0, 0

def _accessibility_source() -> str: return {"windows": "uia", "mac": "ax", "linux": "atspi"}[_OS]

def _thinness_reason(app: str, elements: list[Element], bounds: tuple[int, int, int, int]) -> str:
    interactable = sum(1 for el in elements if el.interactable)
    if interactable >= THIN_INTERACTABLE: return ""
    _, _, width, height = bounds
    if width and height and (width < THIN_MIN_WIDTH or height < THIN_MIN_HEIGHT): return ""
    return ("this is a web browser..." if _looks_like_browser(app) else "this window draws its own controls...")

def missing_packages() -> list[str]:
    out = []
    if _OS == "windows" and not _HAS_PYWINAUTO: out.append("pywinauto")
    if _OS == "mac" and not _HAS_PYOBJC: out.append("pyobjc-framework-ApplicationServices")
    if _OS == "linux" and not _HAS_ATSPI: out.append("pyatspi")
    if not _HAS_MSS: out.append("mss")
    if not _HAS_PIL: out.append("pillow")
    return out

def look(*, budget_s: float = SCAN_BUDGET_S, allow_ocr: bool = True) -> View:
    started, deadline = time.monotonic(), time.monotonic() + max(0.2, budget_s)
    scale, bounds = _physical_to_logical(), _logical_screen()
    app, title, pid, handle = _foreground()
    view = View(os_name=_OS, app=app, title=title, pid=pid, bounds=bounds, windows=all_windows(), window_rect=_foreground_rect(handle, pid, scale))
    window_key = f"{fold(app)}|{fold(title)}"
    if _is_own_window(pid):
        view.degraded, view.reason, view.source, view.digest, view.stable_digest = True, "own window", "self", f"self:{fold(title)}", f"self:{fold(title)}"
        view.scan_ms = (time.monotonic() - started) * 1000.0
        return view
    if _is_slow(window_key): reason = "slow window"
    else:
        try:
            elements = []
            if _OS == "windows" and _HAS_PYWINAUTO and handle: elements, view.source = _scan_windows(handle, scale, deadline), "uia"
            elif _OS == "mac" and _HAS_PYOBJC and pid:
                elements, ax_title = _scan_mac(pid, deadline)
                view.source, view.title = "ax", ax_title or view.title
            elif _OS == "linux" and _HAS_ATSPI: elements, view.source = _scan_linux(handle, deadline), "atspi"
            else: reason = "missing packages: " + ", ".join(missing_packages())
            if elements and not view.window_rect[2]:
                shell = next((el for el in elements if el.role == ROLE_WINDOW), None)
                if shell: view.window_rect = shell.rect
            if elements:
                thin = _thinness_reason(view.app, elements, view.window_rect if view.window_rect[2] else bounds)
                if not thin:
                    view.elements, view.degraded, view.digest, view.stable_digest = elements, False, _digest_elements(view.app, view.title, elements), _digest_stable(view.app, view.title, elements)
                    view.scan_ms = (time.monotonic() - started) * 1000.0
                    return view
                salvage, reason = elements, thin
            else: reason = reason or "accessibility empty"
        except TimeoutError:
            _mark_slow(window_key); reason = "slow"
        except Exception as e: reason = f"read error: {e}"
    if allow_ocr and _HAS_OCR:
        try:
            ocr = _scan_ocr(monitor_rect(view), started + max(0.2, budget_s) * 2)
            if ocr:
                view.source, view.elements, view.degraded, view.reason = "ocr", ocr, True, (reason or "no data") + "; OCR read"
                view.digest, view.stable_digest = _digest_elements(view.app, view.title, ocr), _digest_stable(view.app, view.title, ocr)
                view.scan_ms = (time.monotonic() - started) * 1000.0
                return view
        except Exception: pass
    if salvage: view.source, view.elements, view.degraded, view.reason, view.digest, view.stable_digest = _accessibility_source(), salvage, True, reason, _digest_elements(view.app, view.title, salvage), _digest_stable(view.app, view.title, salvage)
    else: view.source, view.degraded, view.reason, view.digest, view.stable_digest = "none", True, reason or "unreadable", _digest_pixels(), _digest_pixels()
    view.scan_ms = (time.monotonic() - started) * 1000.0
    return view

def wait_stable(*, timeout_s: float = 6.0, quiet_s: float = 0.35, poll_s: float = 0.12, budget_s: float = SCAN_BUDGET_S, stop: Optional[threading.Event] = None) -> View:
    deadline, last = time.monotonic() + max(0.2, timeout_s), look(budget_s=budget_s)
    stable_since = time.monotonic()
    while time.monotonic() < deadline:
        if stop and stop.is_set(): return last
        remaining = deadline - time.monotonic()
        if remaining <= 0: break
        gap = max(poll_s, last.scan_ms / 1000.0)
        time.sleep(min(gap, max(0.01, remaining)))
        current = look(budget_s=budget_s)
        if current.stable_digest and current.stable_digest == last.stable_digest:
            if time.monotonic() - stable_since >= quiet_s: return current
        else: stable_since = time.monotonic()
        last = current
    return last

def _self_test() -> None:
    caps = capabilities()
    print("screenview capabilities:"); [print(f"  {k:26} {v}") for k, v in caps.items()]
    missing = missing_packages()
    if missing: print(f"\n  missing: pip install {' '.join(missing)}")
    print("\nlooking..."); view = look()
    print(f"  {view.summary()}"); print(f"  digest {view.digest or '(none)'}"); [print(f"    [{el.eid:4}] {el.role:11} {el.center}  {el.label[:60]!r}") for el in [el for el in view.elements if el.interactable][:20]]
    if view.dialog: print(f"\n  a dialog is on top: {view.dialog.label!r}")

if __name__ == "__main__": _self_test()
