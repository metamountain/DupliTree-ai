"""Move files or folders to the OS trash - restorable there, never
deleted permanently.

Used when the user turns the Duplitree bin off in the settings: a
"Delete…" then lands in the Windows Recycle Bin (``IFileOperation``
with ``FOFX_RECYCLEONDELETE``: recycle-only, any refusal - including a
Recycle Bin that cannot take the path - raises :class:`TrashError` and
nothing is ever deleted permanently) or, on macOS, in the Trash
through ``NSFileManager.trashItemAtURL`` (the standard-library
``ctypes`` bridge to the Objective-C runtime).  On other platforms an
importable ``send2trash`` is used when present.  A path the trash
refuses stays where it is and is reported through :class:`TrashError`.
"""

from __future__ import annotations

import ctypes
import os
import sys

__all__ = ["TrashError", "send_to_trash", "trash_name"]


def trash_name() -> str:
    """The OS trash as the user knows it (confirmation and result texts)."""
    if os.name == "nt":
        return "Windows Recycle Bin"
    if sys.platform == "darwin":
        return "macOS Trash"
    return "trash"


class TrashError(OSError):
    """The OS trash refused one or more paths (nothing was deleted)."""


# --------------------------------------------------------------------------- #
# Windows: IFileOperation (Recycle Bin, recycle-only)                         #
# --------------------------------------------------------------------------- #

if os.name == "nt":
    #: The ``IFileOperation`` flags of the recycle-only delete:
    #: ``FOFX_RECYCLEONDELETE`` (recycle instead of delete),
    #: ``FOF_ALLOWUNDO``, ``FOF_SILENT``, ``FOF_NOCONFIRMATION``,
    #: ``FOF_NOERRORUI`` and ``FOFX_EARLYFAILURE`` (the whole operation
    #: fails as soon as any item cannot be handled, so nothing behind
    #: the failure point is ever touched).
    _RECYCLE_FLAGS = (
        0x00080000  # FOFX_RECYCLEONDELETE
        | 0x00000040  # FOF_ALLOWUNDO
        | 0x00000004  # FOF_SILENT
        | 0x00000010  # FOF_NOCONFIRMATION
        | 0x00000400  # FOF_NOERRORUI
        | 0x00100000  # FOFX_EARLYFAILURE
    )

    #: The Recycle Bin keeps its items under ``MAX_PATH`` bookkeeping;
    #: a longer path cannot be stored there, and Windows would delete
    #: such an item permanently despite ``FOFX_RECYCLEONDELETE``.  The
    #: limit is counted in UTF-16 code units (a supplementary character
    #: such as an emoji is one Python character but two code units), and
    #: paths at and above it are refused before the shell call.
    _RECYCLE_MAX_PATH = 260

    #: ``GetDriveTypeW`` kinds that host a Recycle Bin.  The shell
    #: deletes permanently on every other kind (remote shares, CDs, ...),
    #: so only these volumes may be handed to the recycle call.
    _TRASH_DRIVE_TYPES = (2, 3)    # removable, fixed

    # The ``i64NumItems`` the ``SHQUERYRBINFO`` the query fills is the
    # number of items the bin holds, not a state code: a healthy bin
    # reports a positive count, so the count never refuses anything.
    # Only a non-zero ``SHQueryRecycleBinW`` result (the HRESULT) means
    # the volume's bin is unavailable.

    class _RecycleBinState(ctypes.Structure):
        """``SHQUERYRBINFO`` (shell32), the structure
        ``SHQueryRecycleBinW`` fills with a volume's bin state."""
        _fields_ = (
            ("cbSize", ctypes.c_ulong),
            ("i64Size", ctypes.c_longlong),
            ("i64NumItems", ctypes.c_longlong),
        )

    class _RecycleSink:
        """The full ``IFileOperationProgressSink`` of the recycle-only
        delete.  The veto lives in ``PreDeleteItem``: an item whose
        delete flags lack ``TSF_DELETE_RECYCLE_IF_POSSIBLE`` the shell
        would remove permanently - that is vetoed with ``E_ABORT`` so the
        recycle-only contract holds item by item, not just as a post-hoc
        abort check.  Every other callback only reports: returning
        ``S_OK`` (0) leaves the operation untouched.
        """

        @property
        def _com_interfaces_(self):
            # imported here: the sink is only ever wrapped on Windows,
            # where the import exists
            import win32com.shell.shell as winshell
            return (winshell.IID_IFileOperationProgressSink,)

        _public_methods_ = (
            "StartOperations", "FinishOperations",
            "PreRenameItem", "PostRenameItem",
            "PreMoveItem", "PostMoveItem",
            "PreCopyItem", "PostCopyItem",
            "PreDeleteItem", "PostDeleteItem",
            "PreNewItem", "PostNewItem",
            "UpdateProgress", "ResetTimer",
            "PauseTimer", "ResumeTimer",
        )

        def StartOperations(self):
            return 0

        def FinishOperations(self, hrResult):
            return 0

        def PreRenameItem(self, dwFlags, psiItem, pszNewName):
            return 0

        def PostRenameItem(self, dwFlags, psiItem, pszNewName, hrRename,
                           psiNewlyCreated):
            return 0

        def PreMoveItem(self, dwFlags, psiItem, psiDestinationFolder,
                        pszNewName):
            return 0

        def PostMoveItem(self, dwFlags, psiItem, psiDestinationFolder,
                         pszNewName, hrMove, psiNewlyCreated):
            return 0

        def PreCopyItem(self, dwFlags, psiItem, psiDestinationFolder,
                        pszNewName):
            return 0

        def PostCopyItem(self, dwFlags, psiItem, psiDestinationFolder,
                         pszNewName, hrCopy, psiNewlyCreated):
            return 0

        def PreDeleteItem(self, dwFlags, psiItem):
            if not (dwFlags & 0x0080):  # TSF_DELETE_RECYCLE_IF_POSSIBLE
                # a COMException, not a bare com_error: only the
                # framework-understood type propagates its scode, so the
                # shell sees E_ABORT, not E_FAIL
                from win32com.server.exception import COMException
                raise COMException(
                    scode=-2147467260,   # E_ABORT
                    desc="the Recycle Bin cannot take this item")
            return 0

        def PostDeleteItem(self, dwFlags, psiItem, hrDelete,
                           psiNewlyCreated):
            return 0

        def PreNewItem(self, dwFlags, psiDestinationFolder, pszNewName):
            return 0

        def PostNewItem(self, dwFlags, psiDestinationFolder, pszNewName,
                        pszTemplateName, dwFileAttributes, hrNew,
                        psiNewItem):
            return 0

        def UpdateProgress(self, iWorkTotal, iWorkSoFar):
            return 0

        def ResetTimer(self):
            return 0

        def PauseTimer(self):
            return 0

        def ResumeTimer(self):
            return 0


    def _recycle_flags() -> int:
        """The ``IFileOperation`` flags of the recycle-only delete.

        Exposed so a test can assert ``FOFX_RECYCLEONDELETE`` and
        ``FOFX_EARLYFAILURE`` are really set, without touching the Recycle
        Bin.
        """
        return _RECYCLE_FLAGS


    def _windows_preflight(paths: list[str]) -> None:
        """Refuse everything the Recycle Bin cannot take, before the shell
        gets the chance to delete it permanently.

        Raises :class:`TrashError` for a path at and above the Recycle
        Bin's ``MAX_PATH`` bookkeeping limit (counted in UTF-16 code
        units, as Windows counts them), a path on a volume kind
        (remote, CD, ...) without a Recycle Bin, and a path on a volume
        whose Recycle Bin is unavailable (``SHQueryRecycleBinW`` with a
        non-zero result, checked once per volume root).
        """
        import ctypes

        checked_roots: set[str] = set()
        for path in paths:
            absolute = os.path.abspath(path)
            # the shell counts the path in UTF-16 code units, not Python
            # characters: a supplementary character (an emoji) is one
            # character but two code units
            if len(absolute.encode("utf-16-le")) // 2 >= _RECYCLE_MAX_PATH:
                raise TrashError(
                    f"the path is too long for the Recycle Bin: {path}")
            drive = os.path.splitdrive(absolute)[0]
            if not drive:
                continue
            key = drive if drive.endswith("\\") else drive + "\\"
            if ctypes.windll.kernel32.GetDriveTypeW(key) not in _TRASH_DRIVE_TYPES:
                raise TrashError(
                    f"no Recycle Bin on the volume of: {path}")
            if key not in checked_roots:
                # The shell can still decline at PerformOperations time
                # (the abort check and the progress sink below stay the
                # last lines); this only keeps an unavailable bin out of
                # the call at all.
                checked_roots.add(key)
                state = _RecycleBinState()
                state.cbSize = ctypes.sizeof(_RecycleBinState)
                result = ctypes.windll.shell32.SHQueryRecycleBinW(
                    key.encode("utf-16-le") + b"\x00\x00",
                    ctypes.byref(state))
                # A non-zero result means the volume's bin is unusable.
                # A success only leaves the item count in
                # state.i64NumItems, which is never a reason to refuse:
                # a healthy, non-empty bin reports a positive count.
                if result != 0:
                    raise TrashError(
                        f"the Recycle Bin of {key} is unavailable: {path}")


    def _trash_windows(paths: list[str]) -> None:
        """Send every path to the Recycle Bin through ``IFileOperation``.

        The call runs on the worker thread that called in: COM is
        initialised for that thread (``CoInitialize``) and released
        again.  Any failure - a locked file, a vanished file, a volume
        without a Recycle Bin, a path the Recycle Bin cannot take -
        raises :class:`TrashError` naming the paths; nothing is ever
        deleted permanently.
        """
        _windows_preflight(paths)
        try:
            import pywintypes
            import pythoncom
            import win32com.server.util as comutil
            import win32com.shell.shell as winshell
        except ImportError as exc:
            raise TrashError(
                "the Windows Recycle Bin API is unavailable "
                f"(pywin32 is required): {exc}") from exc
        pythoncom.CoInitialize()
        try:
            # CLSCTX_INPROC_SERVER: the FileOperation object is in-proc
            fop = pythoncom.CoCreateInstance(
                winshell.CLSID_FileOperation, None, 1,
                pywintypes.IID(str(winshell.IID_IFileOperation)))
            fop.SetOperationFlags(_recycle_flags())

            sink = comutil.wrap(_RecycleSink())
            cookie = fop.Advise(sink)
            try:
                desktop = winshell.SHGetDesktopFolder()
                for path in paths:
                    # the desktop folder parses absolute paths into
                    # PIDLs; a file that vanished before this call fails
                    # here and is reported through TrashError, never
                    # deleted
                    _flags, pidl, _state = desktop.ParseDisplayName(
                        None, None, path)
                    fop.DeleteItem(
                        winshell.SHCreateShellItem(None, None, pidl), None)
                fop.PerformOperations()
                # PerformOperations can return success while one of the
                # items was aborted (the shell could not recycle it):
                # without this check a vetoed item would be reported as
                # binned although it never reached the Recycle Bin
                if fop.GetAnyOperationsAborted():
                    raise TrashError(
                        f"the Recycle Bin aborted the operation: "
                        f"{', '.join(paths)}")
            finally:
                fop.Unadvise(cookie)
        except TrashError:
            raise
        except Exception as exc:
            raise TrashError(
                f"the Recycle Bin refused: {', '.join(paths)} ({exc})") from exc
        finally:
            pythoncom.CoUninitialize()


# --------------------------------------------------------------------------- #
# macOS: NSFileManager trashItemAtURL (Objective-C through ctypes)             #
# --------------------------------------------------------------------------- #

def _trash_macos(paths: list[str]) -> None:
    try:
        import ctypes
        lib = ctypes.CDLL(
            "/System/Library/Frameworks/Foundation.framework/Foundation")
    except OSError as exc:
        raise TrashError(f"the Objective-C runtime is unavailable: {exc}") \
            from None
    objc_id = ctypes.c_void_p
    lib.objc_getClass.argtypes = [ctypes.c_char_p]
    lib.objc_getClass.restype = objc_id
    lib.sel_registerName.argtypes = [ctypes.c_char_p]
    lib.sel_registerName.restype = objc_id
    msg = lib.objc_msgSend

    def sel(name: str) -> int:
        return lib.sel_registerName(name.encode("utf-8"))

    def call(obj: int, selector: str, *args, restype=objc_id) -> int:
        # objc_msgSend is variadic: declare the arg types per call
        msg.argtypes = [objc_id, objc_id, *([ctypes.c_void_p] * len(args))]
        msg.restype = restype
        return msg(obj, sel(selector), *args)

    nsstring_cls = lib.objc_getClass(b"NSString")
    nsurl_cls = lib.objc_getClass(b"NSURL")
    manager_cls = lib.objc_getClass(b"NSFileManager")
    pool_cls = lib.objc_getClass(b"NSAutoreleasePool")
    if not manager_cls or not nsstring_cls or not nsurl_cls or not pool_cls:
        raise TrashError(
            "NSFileManager/NSString/NSURL/NSAutoreleasePool are unavailable")
    # every autoreleased object of the loop (URLs, strings) is drained
    # with the pool; a leak per path would grow unbounded in a long run
    pool = call(call(pool_cls, "alloc"), "init")
    try:
        manager = call(manager_cls, "defaultManager")
        ns_error = objc_id()      # allocated: the API writes into it
        kept: list = []           # keep the byte buffers alive per call

        def url_of(path: str) -> int:
            # create_string_buffer NUL-terminates without truncation
            # (an explicit len(data) size would drop the last byte)
            data = os.path.abspath(path).encode("utf-8")
            buffer = ctypes.create_string_buffer(data)
            kept.append(buffer)
            text = call(nsstring_cls, "stringWithUTF8String:", buffer)
            return call(nsurl_cls, "fileURLWithPath:", text)

        failed: list[str] = []
        for path in paths:
            ns_error.value = None
            url = url_of(path)
            ok = call(manager, "trashItemAtURL:resultingItemURL:error:", url,
                      None, ctypes.byref(ns_error), restype=ctypes.c_bool)
            if not ok:
                note = ""
                error = ns_error.value
                if error:
                    text = call(call(error, "localizedDescription"),
                                "UTF8String", restype=ctypes.c_char_p)
                    if text:
                        value = ctypes.cast(text, ctypes.c_char_p).value
                        note = f": {value.decode('utf-8', 'replace')}"
                failed.append(f"{path}{note}")
    finally:
        call(pool, "drain")
    if failed:
        raise TrashError("the Trash refused: " + "; ".join(failed))


# --------------------------------------------------------------------------- #
# entry point                                                                  #
# --------------------------------------------------------------------------- #

def send_to_trash(paths) -> None:
    """Move every path to the OS trash (Recycle Bin / Trash).

    Nothing is ever deleted permanently: a path the trash refuses stays
    where it is and the call raises :class:`TrashError` naming it (the
    accepted paths have already been moved).  An empty sequence does
    nothing.
    """
    paths = [str(path) for path in paths]
    if not paths:
        return
    if os.name == "nt":
        _trash_windows(paths)
    elif sys.platform == "darwin":
        _trash_macos(paths)
    else:
        try:
            import send2trash
        except ImportError:
            raise TrashError("no OS trash available on this platform") \
                from None
        try:
            send2trash.send2trash(paths)
        except OSError as exc:
            raise TrashError(
                f"the trash refused: {', '.join(paths)} ({exc})") from exc
