//! Win32 directory enumeration and metadata conversion.
//!
//! This is the only module of the crate with handwritten `unsafe`: every
//! FFI call (`FindFirstFileExW`, `FindNextFileW`, `FindClose`,
//! `GetFileAttributesW`, `GetLastError`) and every `WIN32_FIND_DATAW`
//! buffer read lives behind the `DirEnumerator` trait, so the rest of
//! the crate (and all worker threads) only ever see the pure-data
//! `RawDirItem` values.
//!
//! The error format matches the Python scanner's exception class prefix:
//! `PermissionError: ...` for `ERROR_ACCESS_DENIED`,
//! `FileNotFoundError: ...` for `ERROR_FILE_NOT_FOUND` /
//! `ERROR_PATH_NOT_FOUND`, `OSError: ...` otherwise.

use std::ffi::c_void;
use std::mem;
use std::sync::atomic::{AtomicBool, Ordering};

use windows_sys::Win32::Foundation::{
    ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER,
    ERROR_NO_MORE_FILES, ERROR_PATH_NOT_FOUND, GetLastError, INVALID_HANDLE_VALUE,
};
// Re-exported for the walk module's mock enumerator (link classification).
pub use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
use windows_sys::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_DIRECTORY, FIND_FIRST_EX_LARGE_FETCH,
    FindClose, FindExInfoBasic, FindExSearchNameMatch, FindFirstFileExW, FindNextFileW,
    INVALID_FILE_ATTRIBUTES, WIN32_FIND_DATAW,
};

/// `ERROR_NOT_DIRECTORY` (267): the pinned `windows-sys` version does not
/// export this constant, but the Win32 value is stable.
const ERROR_NOT_DIRECTORY: u32 = 267;

// `kernel32!GetFileAttributesW`, declared locally: the pinned
// `windows-sys` version only exposes the ANSI variant, and an ANSI
// (code page) conversion would mangle non-ASCII path components.
unsafe extern "system" {
    fn GetFileAttributesW(lpfilename: *const u16) -> u32;
}

/// NTFS reparse tag of a symbolic link (file or directory symlink).
pub const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;

/// NTFS reparse tag of a mount point (junction).  A junction reports
/// `FILE_ATTRIBUTE_DIRECTORY` even for the link itself, so it must be
/// classified as a link by its reparse tag, not by its file attributes.
pub const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;

/// One directory entry, Win32 types stripped: pure data that is `Send`
/// and can cross worker-thread boundaries.
#[derive(Debug, Clone)]
pub struct RawDirItem {
    /// Entry name in UTF-16 code units.
    pub name_utf16: Vec<u16>,
    /// True for directories (including links that report as directories).
    pub is_dir: bool,
    /// True iff `FILE_ATTRIBUTE_REPARSE_POINT` is set AND `dwReserved0`
    /// is `IO_REPARSE_TAG_SYMLINK` or `IO_REPARSE_TAG_MOUNT_POINT`.
    /// Non-link reparse points (e.g. offline files, dedup/cloud tags)
    /// are NOT links and are scanned like ordinary entries.
    pub is_link: bool,
    /// `0` for directories, `((nFileSizeHigh as u64) << 32 | nFileSizeLow
    /// as u64) as i64` for files.
    pub size: i64,
    /// Exact CPython FILETIME -> unix seconds conversion (see
    /// [`filetime_to_unix_f64`]).
    pub mtime: f64,
}

/// Directory listing backend.  `walk` depends on this trait only, so the
/// walk logic is unit-testable with injected mock enumerators.
pub trait DirEnumerator: Send + Sync {
    /// List `dir_utf16` (an absolute path, `/` or `\` separators, no
    /// embedded NUL); returns one item per entry, without `.` and `..`.
    /// The whole listing is materialized before returning: if the
    /// enumeration fails midway, the partial items are discarded and the
    /// error is returned instead (the atomic-directory semantics of
    /// `list(os.scandir(...))`).  A path that names a file (not a
    /// directory) is an error, not an empty listing.
    fn list_dir(&self, dir_utf16: &[u16]) -> Result<Vec<RawDirItem>, (u32, String)>;

    /// Like [`list_dir`], but checks `cancel` periodically during a long
    /// directory listing and returns early when cancelled.
    fn list_dir_cancellable(
        &self,
        dir_utf16: &[u16],
        _cancel: &AtomicBool,
    ) -> Result<Vec<RawDirItem>, (u32, String)> {
        self.list_dir(dir_utf16)
    }
}

/// `FILE_FLAGS_AND_ATTRIBUTES` value carrying the link classification of a
/// reparse point (its reparse tag is the low 16 bits of `dwReserved0`).
pub fn reparse_tag_is_link(attrs: u32, reserved0: u32) -> bool {
    if attrs & FILE_ATTRIBUTE_REPARSE_POINT == 0 {
        return false;
    }
    let tag = reserved0 & 0xFFFF_FFFF;
    tag == IO_REPARSE_TAG_SYMLINK || tag == IO_REPARSE_TAG_MOUNT_POINT
}

const SECS_BETWEEN_EPOCHS: i64 = 11_644_473_600;
const TICKS_PER_SEC: i64 = 10_000_000;

/// FILETIME (1601-based) -> unix seconds, exactly as CPython's Windows
/// `st_mtime` is computed: `100 ns` ticks divided by `10 000 000` (the
/// integer part as whole seconds, the remainder converted to nanoseconds),
/// minus the 344-year offset to the 1970 epoch.
pub fn filetime_to_unix_f64(low: u32, high: u32) -> f64 {
    let ticks = (((high as u64) << 32) | (low as u64)) as i64;
    let secs = ticks.div_euclid(TICKS_PER_SEC) - SECS_BETWEEN_EPOCHS;
    let nsecs = ticks.rem_euclid(TICKS_PER_SEC) * 100;
    (secs as f64) + 1e-9 * (nsecs as f64)
}

/// The `\\?\`-prefixed path of `dir` (no wildcard), NUL-terminated.
///
/// Operates directly on UTF-16 code units: `/` is normalized to `\`, and
/// a `\\?\` (or, for a `\\server\share` root, `\\?\UNC\`) prefix is added
/// when absent; nothing else is rewritten.  In particular trailing spaces
/// and dots of the final component are preserved: the kernel strips them
/// from the components of normal paths but not from `\\?\`-extended
/// paths, so a name spelled `foo.` or `foo ` must keep that exact
/// spelling in the query (NTFS forbids such names on normal paths, which
/// is why the Python scanner never produces them).  A bare drive letter
/// (`D:`) denotes its root; trailing separators are kept as given
/// (`D:\` -> `\\?\D:\`).
pub fn prefixed_path(dir_utf16: &[u16]) -> Vec<u16> {
    let path: Vec<u16> = dir_utf16
        .iter()
        .map(|&u| if u == '/' as u16 { '\\' as u16 } else { u })
        .collect();
    let mut out: Vec<u16> = Vec::with_capacity(8 + path.len() + 1);
    let prefixed = path
        .starts_with(&[0x005C, 0x005C, 0x003F, 0x005C]);
    if prefixed {
        out.extend_from_slice(&path);
    } else if path.len() >= 2 && path[0] == '\\' as u16 && path[1] == '\\' as u16 {
        // UNC: \\server\share... -> \\?\UNC\server\share...
        out.extend("\\\\?\\UNC\\".encode_utf16());
        out.extend_from_slice(&path[2..]);
    } else {
        out.extend("\\\\?\\".encode_utf16());
        out.extend_from_slice(&path);
    }
    out.push(0);
    out
}

/// The `\\?\`-prefixed search pattern `<dir>\*` for `FindFirstFileExW`.
///
/// The input must be an absolute path (`C:\a\b`, `C:\`, `\\server\share`);
/// separators may be `/` or `\`; see [`prefixed_path`] for the
/// normalisation.  The pattern is `prefixed_path` + `\*`: only trailing
/// separators are stripped before `\*` is appended (never trailing
/// spaces or dots, so `foo` and `foo.` keep distinct patterns and are
/// enumerated as distinct directories).  The result is NUL-terminated
/// UTF-16.  Only this query buffer is normalized; stored relative paths
/// are never touched.
pub fn search_pattern(dir_utf16: &[u16]) -> Vec<u16> {
    let mut out = prefixed_path(dir_utf16);
    out.pop(); // drop the NUL: `\*` goes between the path and the terminator
    while let Some(u) = out.last() {
        if *u == '\\' as u16 {
            out.pop();
        } else {
            break;
        }
    }
    out.push('\\' as u16);
    out.push('*' as u16);
    out.push(0);
    out
}

/// Decode UTF-16 code units to a Rust `String`; lone surrogates are
/// replaced with U+FFFD (they cannot occur in real Win32 names).
pub fn utf16_to_string(units: &[u16]) -> String {
    String::from_utf16_lossy(units)
}

/// Decode a UTF-16 slice into Unicode code points.  A lone surrogate
/// keeps its own `u16` code-unit value (not U+FFFD), so distinct lone
/// surrogates stay distinct in comparisons and sort keys.
pub fn utf16_codepoints(units: &[u16]) -> Vec<u32> {
    let mut out = Vec::with_capacity(units.len());
    let mut i = 0usize;
    while i < units.len() {
        let u = units[i] as u32;
        if u >= 0xD800 && u <= 0xDBFF {
            if i + 1 < units.len() {
                let v = units[i + 1] as u32;
                if v >= 0xDC00 && v <= 0xDFFF {
                    out.push(0x10_000 + ((u - 0xD800) << 10) + (v - 0xDC00));
                    i += 2;
                    continue;
                }
            }
        }
        out.push(u);
        i += 1;
    }
    out
}

/// Strict UTF-8 conversion of a UTF-16 slice for the future SQLite
/// boundary (task R2): `Err` when the code units do not decode to valid
/// text; the Python-facing conversions use the lossy variant instead.
#[allow(dead_code)] // consumed by the SQLite writer in task R2
pub fn utf16_to_str(units: &[u16]) -> Result<String, String> {
    String::from_utf16(units)
        .map_err(|_| "relative path is not valid UTF-16 text".to_string())
}

/// The Win32 enumerator: `FindFirstFileExW` + `FindNextFileW` with an RAII
/// handle guard.
pub struct Win32Enumerator;

impl Default for Win32Enumerator {
    fn default() -> Self {
        Win32Enumerator
    }
}

/// RAII guard for a `FindFirstFileExW` search handle.
struct FindHandle(*mut c_void);

impl FindHandle {
    fn open(pattern: &[u16], first: &mut WIN32_FIND_DATAW) -> Option<Self> {
        // `lpfindfiledata` is typed `*mut c_void` in windows-sys 0.61.
        let data = first as *mut WIN32_FIND_DATAW as *mut c_void;
        let h = unsafe {
            FindFirstFileExW(
                pattern.as_ptr(),
                FindExInfoBasic,
                data,
                FindExSearchNameMatch,
                std::ptr::null(),
                FIND_FIRST_EX_LARGE_FETCH,
            )
        };
        if h != INVALID_HANDLE_VALUE {
            return Some(FindHandle(h));
        }
        // Large-fetch can be rejected on older filesystems; retry once
        // with the plain flags (the data layout is identical).
        if unsafe { GetLastError() } == ERROR_INVALID_PARAMETER {
            let h = unsafe {
                FindFirstFileExW(
                    pattern.as_ptr(),
                    FindExInfoBasic,
                    data,
                    FindExSearchNameMatch,
                    std::ptr::null(),
                    0,
                )
            };
            if h != INVALID_HANDLE_VALUE {
                return Some(FindHandle(h));
            }
        }
        None
    }
}

impl Drop for FindHandle {
    fn drop(&mut self) {
        if self.0 != INVALID_HANDLE_VALUE {
            unsafe { FindClose(self.0) };
        }
    }
}

/// Translate a Win32 error code into the Python scanner's error string
/// format (`<exception class>: <detail>`).
pub fn format_os_error(code: u32) -> String {
    let detail = std::io::Error::from_raw_os_error(code as i32).to_string();
    let class = match code {
        ERROR_ACCESS_DENIED => "PermissionError",
        ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND => "FileNotFoundError",
        _ => "OSError",
    };
    format!("{class}: {detail}")
}

/// `Ok(true)` iff `dir_utf16` exists and is a directory (or a directory
/// root).  Uses the exact `\\?\`-extended path with `GetFileAttributesW`
/// so both short paths with trailing dots/spaces and paths > MAX_PATH
/// are queried verbatim without parent-directory fallback.
fn dir_exists(dir_utf16: &[u16]) -> Result<bool, (u32, String)> {
    let mut query = prefixed_path(dir_utf16);
    query.pop(); // remove trailing NUL while adjusting root separator
    // Bare drive root `\\?\D:` needs trailing `\` (`\\?\D:\`).
    if query.len() == 6
        && (query[4] as u8).is_ascii_alphabetic()
        && query[5] == ':' as u16
    {
        query.push('\\' as u16);
    } else {
        // Bare UNC share root `\\?\UNC\server\share` (exactly 1 backslash
        // after `\\?\UNC\`) also needs a trailing `\` for GetFileAttributesW.
        const EXT_UNC: &[u16] = &[0x5C, 0x5C, 0x3F, 0x5C, 0x55, 0x4E, 0x43, 0x5C];
        if query.starts_with(EXT_UNC) {
            let tail = &query[EXT_UNC.len()..];
            let slashes = tail.iter().filter(|&&u| u == '\\' as u16).count();
            if slashes == 1 && !tail.ends_with(&['\\' as u16]) {
                query.push('\\' as u16);
            }
        }
    }
    query.push(0);
    let attrs = unsafe { GetFileAttributesW(query.as_ptr()) };
    if attrs == INVALID_FILE_ATTRIBUTES {
        let code = unsafe { GetLastError() };
        return Err((code, format_os_error(code)));
    }
    Ok(attrs & FILE_ATTRIBUTE_DIRECTORY != 0)
}

impl Win32Enumerator {
    fn list_dir_inner(
        &self,
        dir_utf16: &[u16],
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<RawDirItem>, (u32, String)> {
        if dir_utf16.contains(&0) {
            // An embedded NUL would truncate the query path at the NUL
            // and make every child query re-enumerate the same prefix.
            return Err((
                ERROR_INVALID_PARAMETER,
                "OSError: directory path contains an embedded NUL".to_string(),
            ));
        }
        let pattern = search_pattern(dir_utf16);
        let mut first = unsafe { mem::zeroed::<WIN32_FIND_DATAW>() };
        let Some(handle) = FindHandle::open(&pattern, &mut first) else {
            let code = unsafe { GetLastError() };
            if code == ERROR_FILE_NOT_FOUND {
                match dir_exists(dir_utf16) {
                    Ok(true) => {
                        // Empty (or special-volume root) directory:
                        // `os.scandir` yields nothing here too.
                        return Ok(Vec::new());
                    }
                    Ok(false) => {
                        // The path names a file (or a link to one): it
                        // is not a directory, so it is not listable.
                        return Err((
                            ERROR_NOT_DIRECTORY,
                            format_os_error(ERROR_NOT_DIRECTORY),
                        ));
                    }
                    Err(e) => return Err(e),
                }
            }
            return Err((code, format_os_error(code)));
        };
        let mut items: Vec<RawDirItem> = Vec::new();
        let mut seen: usize = 0;
        loop {
            if let Some(c) = cancel {
                if (seen & 0xFF) == 0 && c.load(Ordering::Relaxed) {
                    return Ok(Vec::new());
                }
            }
            seen += 1;
            if let Some(item) = make_item(&first) {
                items.push(item);
            }
            let mut next = unsafe { mem::zeroed::<WIN32_FIND_DATAW>() };
            let found = unsafe { FindNextFileW(handle.0, &mut next) } != 0;
            if !found {
                let code = unsafe { GetLastError() };
                if code == ERROR_NO_MORE_FILES {
                    break;
                }
                // Mid-listing failure: discard the partial items (the
                // directory is atomic, like `list(os.scandir(...))`).
                return Err((code, format_os_error(code)));
            }
            first = next;
        }
        drop(handle);
        Ok(items)
    }
}

impl DirEnumerator for Win32Enumerator {
    fn list_dir(&self, dir_utf16: &[u16]) -> Result<Vec<RawDirItem>, (u32, String)> {
        self.list_dir_inner(dir_utf16, None)
    }

    fn list_dir_cancellable(
        &self,
        dir_utf16: &[u16],
        cancel: &AtomicBool,
    ) -> Result<Vec<RawDirItem>, (u32, String)> {
        self.list_dir_inner(dir_utf16, Some(cancel))
    }
}

/// The UTF-16 spellings of `.` and `..` (raw code units, so the check
/// works even when the rest of the name is unpaired surrogates).
const DOT: &[u16] = &[0x002E];
const DOTDOT: &[u16] = &[0x002E, 0x002E];

/// Extract one `RawDirItem` from `fd`, skipping `.` / `..`.  The name
/// is copied as raw UTF-16 code units: unpaired surrogates are
/// preserved (they cannot be represented in a `String`) and the name
/// never round-trips through a lossy UTF-8 decode.
fn make_item(fd: &WIN32_FIND_DATAW) -> Option<RawDirItem> {
    let len = find_name_len(fd);
    if len == 0 {
        return None;
    }
    let name = &fd.cFileName[..len];
    if name == DOT || name == DOTDOT {
        return None;
    }
    let is_dir = fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0;
    let is_link = reparse_tag_is_link(fd.dwFileAttributes, fd.dwReserved0);
    let size = if is_dir || is_link {
        0
    } else {
        (((fd.nFileSizeHigh as u64) << 32) | (fd.nFileSizeLow as u64)) as i64
    };
    let mtime = filetime_to_unix_f64(
        fd.ftLastWriteTime.dwLowDateTime,
        fd.ftLastWriteTime.dwHighDateTime,
    );
    Some(RawDirItem {
        name_utf16: name.to_vec(),
        is_dir,
        is_link,
        size,
        mtime,
    })
}

/// Length in UTF-16 code units of `cFileName` (NUL-terminated, capped at
/// the 260-unit buffer).
fn find_name_len(fd: &WIN32_FIND_DATAW) -> usize {
    let mut len = 0;
    while len < fd.cFileName.len() && fd.cFileName[len] != 0 {
        len += 1;
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------
    // filetime_to_unix_f64
    // -----------------------------------------------------------------

    fn filetime_for_unix(secs: i64, subticks: u32) -> (u32, u32) {
        // FILETIME = (unix seconds + 11 644 473 600 s) * 10^7 + subticks.
        let ticks =
            (secs + SECS_BETWEEN_EPOCHS) * 10_000_000 + subticks as i64;
        (ticks as u32, (ticks >> 32) as u32)
    }

    #[test]
    fn filetime_unix_epoch() {
        // 1970-01-01T00:00:00Z
        let (low, high) = filetime_for_unix(0, 0);
        assert_eq!(filetime_to_unix_f64(low, high), 0.0);
    }

    #[test]
    fn filetime_fractional() {
        // 1970-01-01T00:00:00.5Z
        let (low, high) = filetime_for_unix(0, 5_000_000);
        assert_eq!(filetime_to_unix_f64(low, high), 0.5);
    }

    #[test]
    fn filetime_modern_2026() {
        // 2026-06-15T17:50:45.1234567Z (123 456 700 ns = 1 234 567 ticks)
        let (low, high) = filetime_for_unix(1_781_545_845, 1_234_567);
        let got = filetime_to_unix_f64(low, high);
        // f64 granularity at this magnitude is ~2e-7 s: compare with a
        // tolerance well above one ulp but far below one 100-ns tick.
        assert!((got - 1_781_545_845.123_456_7f64).abs() < 1e-6);
    }

    #[test]
    fn filetime_pre_epoch() {
        // 1969-12-31T23:59:59.5Z = -0.5 s: -1 s + 5 000 000 ticks
        // (the ticks of the negative second plus the 0.5 s remainder).
        let (low, high) = filetime_for_unix(-1, 5_000_000);
        assert_eq!(filetime_to_unix_f64(low, high), -0.5);
    }

    #[test]
    fn filetime_zero_is_year_1601() {
        // FILETIME 0 = 1601-01-01T00:00:00Z.
        assert_eq!(
            filetime_to_unix_f64(0, 0),
            -(SECS_BETWEEN_EPOCHS as f64)
        );
    }

    // -----------------------------------------------------------------
    // reparse tag classification
    // -----------------------------------------------------------------

    #[test]
    fn symlink_tag_is_a_link() {
        assert!(reparse_tag_is_link(FILE_ATTRIBUTE_REPARSE_POINT, IO_REPARSE_TAG_SYMLINK));
        assert!(reparse_tag_is_link(
            FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY,
            IO_REPARSE_TAG_SYMLINK,
        ));
    }

    #[test]
    fn mount_point_tag_is_a_link() {
        assert!(reparse_tag_is_link(
            FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY,
            IO_REPARSE_TAG_MOUNT_POINT,
        ));
    }

    #[test]
    fn non_link_reparse_tags_are_not_links() {
        // IO_REPARSE_TAG_CLOUD and a synthetic device tag are reparse
        // points that are NOT links.
        assert!(!reparse_tag_is_link(FILE_ATTRIBUTE_REPARSE_POINT, 0x9000_001A));
        assert!(!reparse_tag_is_link(FILE_ATTRIBUTE_REPARSE_POINT, 0x8000_0017));
        // Without the reparse attribute the tag is irrelevant.
        assert!(!reparse_tag_is_link(FILE_ATTRIBUTE_DIRECTORY, IO_REPARSE_TAG_SYMLINK));
    }

    // -----------------------------------------------------------------
    // search pattern builder
    // -----------------------------------------------------------------

    fn pattern(dir: &str) -> String {
        let u = dir.encode_utf16().collect::<Vec<u16>>();
        let pat = search_pattern(&u);
        let end = pat.iter().position(|&u| u == 0).unwrap_or(pat.len());
        utf16_to_string(&pat[..end])
    }

    #[test]
    fn pattern_drive_root() {
        assert_eq!(pattern(r"D:\"), r"\\?\D:\*");
        assert_eq!(pattern("D:"), r"\\?\D:\*");
        assert_eq!(pattern(r"D:\\"), r"\\?\D:\*");
        assert_eq!(pattern("C:/"), r"\\?\C:\*");
    }

    #[test]
    fn pattern_normal_folder() {
        assert_eq!(pattern(r"D:\a\b"), r"\\?\D:\a\b\*");
        assert_eq!(pattern("D:/a/b"), r"\\?\D:\a\b\*");
    }

    #[test]
    fn pattern_long_path() {
        let long = format!("D:\\{}", "s".repeat(300));
        assert_eq!(pattern(&long), format!("\\\\?\\{long}\\*"));
    }

    #[test]
    fn pattern_already_prefixed() {
        assert_eq!(pattern(r"\\?\D:\a"), r"\\?\D:\a\*");
        assert_eq!(pattern(r"\\?\D:\"), r"\\?\D:\*");
    }

    #[test]
    fn pattern_unc() {
        assert_eq!(pattern(r"\\server\share"), r"\\?\UNC\server\share\*");
        assert_eq!(pattern(r"\\server\share\dir"), r"\\?\UNC\server\share\dir\*");
        assert_eq!(
            pattern(r"\\?\UNC\server\share\dir"),
            r"\\?\UNC\server\share\dir\*"
        );
    }

    #[test]
    fn pattern_trailing_space_and_dot_are_kept() {
        // Only trailing separators are stripped before `\*`: trailing
        // spaces and dots of the final component are preserved, so `a`
        // and `a.` produce distinct patterns over distinct directories.
        assert_eq!(pattern(r"D:\a"), r"\\?\D:\a\*");
        assert_eq!(pattern(r"D:\a "), r"\\?\D:\a \*");
        assert_eq!(pattern(r"D:\a."), r"\\?\D:\a.\*");
        // A name ending in space and dot keeps both (the old builder
        // stripped them and scanned the wrong sibling directory).
        assert_eq!(pattern(r"D:\a ."), r"\\?\D:\a .\*");
        // On `\\?\`-extended spellings the same name keeps the space.
        assert_eq!(pattern(r"\\?\D:\a "), r"\\?\D:\a \*");
    }

    #[test]
    fn pattern_bare_unc_share() {
        assert_eq!(pattern(r"\\server\share\"), r"\\?\UNC\server\share\*");
    }

    // -----------------------------------------------------------------
    // UTF-16 decoding (surrogate handling)
    // -----------------------------------------------------------------

    #[test]
    fn codepoints_preserve_lone_surrogates_distinctly() {
        // Two distinct lone surrogates keep their own code-unit values
        // (not U+FFFD), so names that differ only by them stay distinct
        // and sort stably.
        let a = vec![0xD800];
        let b = vec![0xD801];
        let c = vec![0xDC00];
        assert_eq!(utf16_codepoints(&a), vec![0xD800]);
        assert_eq!(utf16_codepoints(&b), vec![0xD801]);
        assert_eq!(utf16_codepoints(&c), vec![0xDC00]);
        assert_ne!(utf16_codepoints(&a), utf16_codepoints(&b));
        assert_ne!(utf16_codepoints(&a), utf16_codepoints(&c));
        // A lone high surrogate followed by a non-low unit: the pair is
        // not a valid pair, both units keep their own values.
        assert_eq!(utf16_codepoints(&[0xD800, 0x41]), vec![0xD800, 0x41]);
    }

    #[test]
    fn codepoints_decode_surrogate_pairs_to_codepoints() {
        // U+1F4C1 (folder emoji) encodes as the surrogate pair 0xD83D
        // 0xDCC1 and must decode back to the code point.
        let units = "\u{1F4C1}".encode_utf16().collect::<Vec<u16>>();
        assert_eq!(units, vec![0xD83D, 0xDCC1]);
        assert_eq!(utf16_codepoints(&units), vec![0x1F4C1]);
        // A valid pair followed by a lone surrogate keeps both.
        let mixed = [units, vec![0xD800]].concat();
        assert_eq!(utf16_codepoints(&mixed), vec![0x1F4C1, 0xD800]);
        // BMP characters pass through unchanged.
        let bmp = "Aß中".encode_utf16().collect::<Vec<u16>>();
        assert_eq!(utf16_codepoints(&bmp), vec![0x41, 0xDF, 0x4E2D]);
    }

    #[test]
    fn make_item_keeps_raw_names_and_skips_dots() {
        // A name with a lone surrogate (impossible on disk, but the
        // buffer must not mangle it) is copied verbatim, not replaced
        // by U+FFFD.
        let mut fd = unsafe { mem::zeroed::<WIN32_FIND_DATAW>() };
        let name: Vec<u16> = vec![0x41, 0xD800, 0x42];
        for (i, &u) in name.iter().enumerate() {
            fd.cFileName[i] = u;
        }
        let item = make_item(&fd).unwrap();
        assert_eq!(item.name_utf16, name);
        assert!(!item.is_dir);
        // `.` and `..` are skipped.
        let mut dot = unsafe { mem::zeroed::<WIN32_FIND_DATAW>() };
        dot.cFileName[0] = '.' as u16;
        assert!(make_item(&dot).is_none());
        let mut dotdot = unsafe { mem::zeroed::<WIN32_FIND_DATAW>() };
        dotdot.cFileName[0] = '.' as u16;
        dotdot.cFileName[1] = '.' as u16;
        assert!(make_item(&dotdot).is_none());
    }

    #[test]
    fn win32_list_embedded_nul_is_rejected() {
        // A NUL inside the directory path must be rejected, not
        // truncated by Win32 (which would re-enumerate the prefix).
        let en = Win32Enumerator;
        let mut path = "D:\\a".encode_utf16().collect::<Vec<u16>>();
        path.insert(3, 0); // D:\\0a
        let (code, msg) = en.list_dir(&path).unwrap_err();
        assert_eq!(code, ERROR_INVALID_PARAMETER);
        assert!(msg.contains("embedded NUL"), "{msg}");
    }

    #[test]
    fn win32_list_regular_file_is_not_listable() {
        // A path that names a regular file is not a directory: it must
        // be an error (not `Ok(vec![])`), while a real empty directory
        // still lists empty.
        let root = temp_root("notadir");
        std::fs::write(root.join("file.txt"), b"x").unwrap();
        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let en = Win32Enumerator;
        let (code, msg) = en.list_dir(&u16_of(&root.join("file.txt"))).unwrap_err();
        assert_eq!(code, ERROR_NOT_DIRECTORY);
        assert!(msg.starts_with("OSError:"), "{msg}");
        assert!(en.list_dir(&u16_of(&empty)).unwrap().is_empty());
        cleanup(&root);
    }

    #[test]
    fn win32_list_drive_root_uses_dir_metadata() {
        // A drive root is a valid enumeration target even though no
        // name matches the bare path: the metadata check (not the
        // single-name FindFirstFile query) must recognise it.
        let en = Win32Enumerator;
        let items = en.list_dir(&u16_of(std::path::Path::new("C:\\"))).unwrap();
        assert!(!items.is_empty(), "C:\\ must list its entries");
    }

    #[test]
    fn dir_exists_classifies_dirs_files_and_missing_paths() {
        // The empty-directory / file / missing distinction the `\*`
        // enumeration alone cannot make (all three can fail it with
        // ERROR_FILE_NOT_FOUND), plus the bare-drive-letter spelling of
        // the root.
        let root = temp_root("dircheck");
        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        std::fs::write(root.join("file.txt"), b"x").unwrap();
        assert!(dir_exists(&u16_of(&empty)).unwrap(), "an empty directory is a directory");
        assert!(!dir_exists(&u16_of(&root.join("file.txt"))).unwrap(), "a file is not a directory");
        let (code, msg) = dir_exists(&u16_of(&root.join("missing"))).unwrap_err();
        assert!(
            code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND,
            "unexpected code {code}: {msg}"
        );
        let drive = "C:".encode_utf16().collect::<Vec<u16>>();
        assert!(dir_exists(&drive).unwrap(), "C: denotes the C: root");
        cleanup(&root);
    }

    // -----------------------------------------------------------------
    // Win32Enumerator against real temporary trees
    // -----------------------------------------------------------------

    fn temp_root(tag: &str) -> std::path::PathBuf {
        let base = std::env::temp_dir();
        let root = base.join(format!("duplitree-rust-walker-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn u16_of(path: &std::path::Path) -> Vec<u16> {
        path.to_string_lossy().encode_utf16().collect()
    }

    fn cleanup(root: &std::path::Path) {
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn win32_list_simple_tree() {
        let root = temp_root("simple");
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(root.join("f.txt"), b"12345").unwrap();
        let en = Win32Enumerator;
        let items = en.list_dir(&u16_of(&root)).unwrap();
        let names: Vec<String> = items.iter().map(|i| utf16_to_string(&i.name_utf16)).collect();
        assert!(names.contains(&"sub".to_string()));
        assert!(names.contains(&"f.txt".to_string()));
        let f = items.iter().find(|i| utf16_to_string(&i.name_utf16) == "f.txt").unwrap();
        assert!(!f.is_dir);
        assert!(!f.is_link);
        assert_eq!(f.size, 5);
        assert!(f.mtime > 0.0);
        let d = items.iter().find(|i| utf16_to_string(&i.name_utf16) == "sub").unwrap();
        assert!(d.is_dir);
        assert_eq!(d.size, 0);
        // Empty subdirectory lists fine (no `.` / `..` leaked).
        assert!(en.list_dir(&u16_of(&sub)).unwrap().is_empty());
        cleanup(&root);
    }

    #[test]
    fn win32_list_missing_dir_is_file_not_found() {
        let root = temp_root("missing");
        let en = Win32Enumerator;
        let missing = root.join("nope");
        let (code, msg) = en.list_dir(&u16_of(&missing)).unwrap_err();
        cleanup(&root);
        assert!(
            code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND,
            "unexpected code {code}: {msg}"
        );
        assert!(msg.starts_with("FileNotFoundError:"), "{msg}");
    }

    #[test]
    fn win32_list_long_path() {
        // A path well beyond MAX_PATH (260): only works with the
        // `\\?\` extended-length prefix the builder adds.
        let base = temp_root("longbase");
        let mut deep = base.clone();
        for i in 0..13 {
            let name = format!("L{i:02}-{}", "x".repeat(24));
            deep = deep.join(&name);
            std::fs::create_dir_all(&deep).unwrap();
        }
        std::fs::write(deep.join("deep.txt"), b"deep").unwrap();
        // An EMPTY directory at the same (long) depth: its `\*`
        // enumeration fails with ERROR_FILE_NOT_FOUND exactly like a
        // missing path, so the metadata check must classify it via the
        // parent's `\\?\` listing (GetFileAttributesW cannot address
        // this length in every process).
        let deep_empty = deep.join("empty");
        std::fs::create_dir_all(&deep_empty).unwrap();
        let deep_abs = deep.to_string_lossy().to_string();
        assert!(deep_abs.len() > 260);
        let en = Win32Enumerator;
        let items = en
            .list_dir(&deep_abs.encode_utf16().collect::<Vec<_>>())
            .unwrap();
        let names: Vec<String> = items.iter().map(|i| utf16_to_string(&i.name_utf16)).collect();
        assert!(names.contains(&"deep.txt".to_string()), "{names:?}");
        assert!(
            en.list_dir(&u16_of(&deep_empty)).unwrap().is_empty(),
            "an empty long-path directory must list empty, not error"
        );
        cleanup(&base);
    }

    #[test]
    fn win32_list_junction_is_classified_link() {
        // A real junction points at a directory: without the reparse-tag
        // check it would be misread as a plain directory.
        let root = temp_root("junction");
        let target = root.join("target");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("data.txt"), b"t").unwrap();
        let link = root.join("link");
        let out = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J", &link.to_string_lossy(), &target.to_string_lossy()])
            .output()
            .unwrap();
        assert!(out.status.success(), "mklink failed: {:?}", out);
        let en = Win32Enumerator;
        let items = en.list_dir(&u16_of(&root)).unwrap();
        let link_item = items
            .iter()
            .find(|i| utf16_to_string(&i.name_utf16) == "link")
            .expect("junction not listed");
        assert!(link_item.is_link, "junction must be classified as a link");
        let target_item = items
            .iter()
            .find(|i| utf16_to_string(&i.name_utf16) == "target")
            .unwrap();
        assert!(target_item.is_dir && !target_item.is_link);
        cleanup(&root);
    }

    #[test]
    fn format_os_error_matches_python_exception_classes() {
        // The Python scanner records `f"{type(exc).__name__}: {exc}"`; the
        // class prefix must match (the detail text may differ per runtime).
        assert!(format_os_error(ERROR_ACCESS_DENIED).starts_with("PermissionError:"));
        assert!(format_os_error(ERROR_FILE_NOT_FOUND).starts_with("FileNotFoundError:"));
        assert!(format_os_error(ERROR_PATH_NOT_FOUND).starts_with("FileNotFoundError:"));
        assert!(format_os_error(1234).starts_with("OSError:"));
    }

    #[test]
    fn win32_list_unreadable_or_missing_dir_errors() {
        // A path that does not exist surfaces as FileNotFoundError; the
        // permission case (ERROR_ACCESS_DENIED -> PermissionError) is
        // covered by the mapping test above, since a live deny ACE is
        // unreliable under elevated processes.
        let root = temp_root("errors");
        let en = Win32Enumerator;
        let (code, msg) = en.list_dir(&u16_of(&root.join("nope"))).unwrap_err();
        assert!(
            code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND,
            "unexpected code {code}: {msg}"
        );
        assert!(msg.starts_with("FileNotFoundError:"), "{msg}");
        cleanup(&root);
    }
}
