//! Work below an opened directory, without following symbolic links.
//!
//! A check of a path followed by a removal by path can hit another place: a
//! link can be put in between. Here every name is looked up in an opened
//! directory (`openat`, `unlinkat`, `renameat`), and no lookup follows a link.
//! [`Place`] adds that the directory is still where it was: it is opened again
//! from the base, level by level, right before each removal.
//!
//! The methods with `linked` in their name follow a link in the last name, for
//! the operations that write only their own files. They resolve it once, when
//! the directory is opened, and stay in that directory.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{Error, ErrorKind, Read, Result, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub(super) const LINK: &str = "symbolic links are not followed";

/// What tells one directory from another that takes its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Identity {
    device: u64,
    inode: u64,
}

#[cfg_attr(not(any(target_os = "linux", target_os = "macos")), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    File,
    Directory,
    Link,
    Other,
}

/// Metadata of a name itself, not of what a link leads to.
#[derive(Debug, Clone, Copy)]
pub(super) struct Found {
    pub(super) kind: Kind,
    pub(super) bytes: u64,
    pub(super) modified: SystemTime,
}

#[derive(Debug)]
pub(super) struct Directory {
    file: File,
    /// Whether the names in it can be listed. Without that permission, names
    /// that are known can still be used, but the directory cannot be
    /// synchronized.
    listable: bool,
}

impl Directory {
    /// Open the directory at a path of the caller, whose links are followed.
    pub(super) fn open(path: &Path) -> Result<Self> {
        Self::listable_or_not(|search| sys::open_path(path, search))
    }

    fn listable_or_not(open: impl Fn(bool) -> Result<File>) -> Result<Self> {
        let denied = match open(false) {
            Ok(file) => return Ok(Self::listable(file)),
            Err(error) if error.kind() == ErrorKind::PermissionDenied => error,
            Err(error) => return Err(error),
        };
        match open(true) {
            Ok(file) => Ok(Self {
                file,
                listable: false,
            }),
            Err(_) => Err(denied),
        }
    }

    fn listable(file: File) -> Self {
        Self {
            file,
            listable: true,
        }
    }

    /// Open a child directory. A link or a file is an error.
    pub(super) fn child(&self, name: impl AsRef<OsStr>) -> Result<Self> {
        let name = name.as_ref();
        sys::open_directory(&self.file, name, false, false)
            .map(Self::listable)
            .map_err(|error| match self.find(name) {
                Ok(Some(found)) if found.kind == Kind::Link => {
                    Error::new(ErrorKind::NotADirectory, LINK)
                }
                _ => error,
            })
    }

    /// Like [`Self::child`], with `None` if nothing has the name.
    pub(super) fn child_if_present(&self, name: impl AsRef<OsStr>) -> Result<Option<Self>> {
        present(self.child(name))
    }

    /// Open a child directory, also through a link.
    pub(super) fn linked_child(&self, name: impl AsRef<OsStr>) -> Result<Self> {
        Self::listable_or_not(|search| sys::open_directory(&self.file, name.as_ref(), true, search))
    }

    /// Like [`Self::linked_child`], with `None` if nothing has the name.
    pub(super) fn linked_child_if_present(&self, name: impl AsRef<OsStr>) -> Result<Option<Self>> {
        present(self.linked_child(name))
    }

    pub(super) fn find(&self, name: impl AsRef<OsStr>) -> Result<Option<Found>> {
        present(sys::find(&self.file, name.as_ref(), false))
    }

    /// Metadata of what a link leads to.
    pub(super) fn find_linked(&self, name: impl AsRef<OsStr>) -> Result<Option<Found>> {
        present(sys::find(&self.file, name.as_ref(), true))
    }

    /// Sorted names of the children.
    pub(super) fn names(&self) -> Result<Vec<OsString>> {
        let mut names = sys::names(&self.file)?;
        names.sort();
        Ok(names)
    }

    /// Open a regular file for reading.
    pub(super) fn open_file(&self, name: impl AsRef<OsStr>) -> Result<File> {
        regular(sys::open_file(&self.file, name.as_ref(), false)?)
    }

    pub(super) fn read(&self, name: impl AsRef<OsStr>) -> Result<Vec<u8>> {
        let mut content = Vec::new();
        self.open_file(name)?.read_to_end(&mut content)?;
        Ok(content)
    }

    pub(super) fn read_linked(&self, name: impl AsRef<OsStr>) -> Result<Vec<u8>> {
        let mut content = Vec::new();
        sys::open_file(&self.file, name.as_ref(), true)?.read_to_end(&mut content)?;
        Ok(content)
    }

    pub(super) fn append_linked(&self, name: &str) -> Result<File> {
        sys::append_file(&self.file, name.as_ref())
    }

    /// Open the lock file and create it if it is missing. A link is followed
    /// for the callers whose own path it is.
    pub(super) fn lock_file(&self, name: &str, follow: bool) -> Result<File> {
        let name = name.as_ref();
        // Two processes that create one file at the same moment without
        // `O_EXCL` can get "not found" from `openat` on macOS.
        for _ in 0..16 {
            if let Some(file) = present(sys::open_lock(&self.file, name, false, follow))? {
                return if follow { Ok(file) } else { regular(file) };
            }
            space_for(NewName::File)?;
            match sys::create_lock(&self.file, name) {
                Err(error)
                    if matches!(error.kind(), ErrorKind::AlreadyExists | ErrorKind::NotFound) => {}
                created => return created,
            }
        }
        sys::open_lock(&self.file, name, true, follow)
    }

    /// Create a file that must not exist.
    pub(super) fn create_new(&self, name: impl AsRef<OsStr>) -> Result<File> {
        space_for(NewName::File)?;
        sys::create_file(&self.file, name.as_ref())
    }

    /// Create a file that must not exist, and synchronize it.
    pub(super) fn create(&self, name: impl AsRef<OsStr>, content: &[u8]) -> Result<()> {
        let mut file = self.create_new(name)?;
        file.write_all(content)?;
        file.sync_all()
    }

    pub(super) fn create_directory(&self, name: &str) -> Result<()> {
        space_for(NewName::File)?;
        sys::create_directory(&self.file, name.as_ref())
    }

    pub(super) fn rename(&self, from: &str, to: &str) -> Result<()> {
        space_for(NewName::Rename)?;
        sys::rename(&self.file, from.as_ref(), to.as_ref())
    }

    /// Remove a file or a link.
    pub(super) fn remove_file(&self, name: impl AsRef<OsStr>) -> Result<()> {
        sys::remove(&self.file, name.as_ref(), false)
    }

    pub(super) fn remove_directory(&self, name: impl AsRef<OsStr>) -> Result<()> {
        sys::remove(&self.file, name.as_ref(), true)
    }

    pub(super) fn sync(&self) -> Result<()> {
        if self.listable {
            self.file.sync_all()
        } else {
            Err(sys::denied())
        }
    }

    fn is_at(&self, path: &Path) -> bool {
        match (
            fs::metadata(path).and_then(|found| sys::identity(&found)),
            self.identity(),
        ) {
            (Ok(there), Ok(here)) => there == here,
            _ => false,
        }
    }

    pub(super) fn identity(&self) -> Result<Identity> {
        sys::identity(&self.file.metadata()?)
    }
}

/// `None` for the error that nothing has the name.
pub(super) fn present<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(found) => Ok(Some(found)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn regular(file: File) -> Result<File> {
    if file.metadata()?.is_file() {
        Ok(file)
    } else {
        Err(Error::other("not a regular file"))
    }
}

/// The directory where a [`Place`] begins.
#[derive(Debug)]
pub(super) struct Base {
    directory: Directory,
    path: PathBuf,
    /// The path without links, as it was when the directory was opened.
    resolved: Option<PathBuf>,
}

impl Base {
    /// Open the directory at a path of the caller. Links in the path itself are
    /// followed now and may not change later.
    pub(super) fn open(path: &Path) -> Result<Self> {
        let resolved = fs::canonicalize(path).ok();
        Ok(Self {
            directory: Directory::open(path)?,
            path: path.to_path_buf(),
            resolved,
        })
    }

    pub(super) fn directory(&self) -> &Directory {
        &self.directory
    }

    /// Whether the path leads to this directory now.
    pub(super) fn is_current(&self) -> bool {
        self.directory.is_at(&self.path)
    }

    /// Fail if the path leads to another directory now, or to the same one at
    /// another place.
    fn check_place(&self) -> Result<()> {
        if self.is_current() && fs::canonicalize(&self.path).ok() == self.resolved {
            Ok(())
        } else {
            Err(replaced())
        }
    }
}

fn replaced() -> Error {
    Error::other("the directory was replaced")
}

/// A directory below a [`Base`], known by its names and its identity.
///
/// Each use opens it again from the base. It fails if a level is a link now,
/// or if another directory has the name. What remains is that the directory
/// itself is moved away between two system calls, after it was opened and
/// before the one name in it is removed.
#[derive(Debug, Clone)]
pub(super) struct Place<'a> {
    base: &'a Base,
    names: Vec<OsString>,
    identity: Identity,
}

impl<'a> Place<'a> {
    pub(super) fn base(base: &'a Base) -> Result<Self> {
        Self::find(base, Vec::new())
    }

    /// The directory that has these names now.
    fn find(base: &'a Base, names: Vec<OsString>) -> Result<Self> {
        let identity = open_from(base, &names)?.identity()?;
        Ok(Self {
            base,
            names,
            identity,
        })
    }

    /// The same names, with the directory that has them now.
    pub(super) fn again(&self) -> Result<Self> {
        Self::find(self.base, self.names.clone())
    }

    pub(super) fn open(&self) -> Result<Directory> {
        let directory = open_from(self.base, &self.names)?;
        if directory.identity()? == self.identity {
            Ok(directory)
        } else {
            Err(replaced())
        }
    }

    pub(super) fn child(&self, name: impl AsRef<OsStr>) -> Result<Place<'a>> {
        let identity = self.open()?.child(name.as_ref())?.identity()?;
        let mut names = self.names.clone();
        names.push(name.as_ref().to_owned());
        Ok(Place {
            base: self.base,
            names,
            identity,
        })
    }

    pub(super) fn child_if_present(&self, name: impl AsRef<OsStr>) -> Result<Option<Place<'a>>> {
        present(self.child(name))
    }

    /// Names from the base, joined with `/`.
    pub(super) fn relative_path(&self) -> String {
        self.names
            .iter()
            .map(|name| name.to_string_lossy())
            .collect::<Vec<_>>()
            .join("/")
    }

    /// The same for a child.
    pub(super) fn relative(&self, name: impl AsRef<OsStr>) -> String {
        let name = name.as_ref().to_string_lossy();
        if self.names.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{name}", self.relative_path())
        }
    }

    /// Remove a file or a link; one that is gone is no error.
    pub(super) fn remove_file(&self, name: impl AsRef<OsStr>) -> Result<()> {
        present(self.open()?.remove_file(name)).map(|_| ())
    }

    /// Remove a directory that is empty; one that is gone is no error.
    pub(super) fn remove_directory(&self, name: impl AsRef<OsStr>) -> Result<()> {
        present(self.open()?.remove_directory(name)).map(|_| ())
    }

    /// Remove a child directory with its content, or a link itself.
    pub(super) fn remove_tree(&self, name: impl AsRef<OsStr>) -> Result<()> {
        let name = name.as_ref();
        match self.open()?.find(name)? {
            None => return Ok(()),
            Some(found) if found.kind == Kind::Link => return self.remove_file(name),
            Some(_) => {}
        }
        let tree = self.child(name)?;
        let directory = tree.open()?;
        for child in directory.names()? {
            match directory.find(&child)? {
                Some(found) if found.kind == Kind::Directory => tree.remove_tree(&child)?,
                _ => tree.remove_file(&child)?,
            }
            super::native::test_failpoint("after_tree_file_removal");
        }
        self.remove_directory(name)
    }
}

fn open_from(base: &Base, names: &[OsString]) -> Result<Directory> {
    base.check_place()?;
    let mut directory = Directory {
        file: base.directory.file.try_clone()?,
        listable: base.directory.listable,
    };
    for name in names {
        directory = directory.child(name)?;
    }
    Ok(directory)
}

/// What a test can refuse for want of space.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NewName {
    File,
    Rename,
}

/// With `files`, no file can be created. With `names`, no file can be renamed
/// either.
#[cfg(feature = "exact-cache-test-failpoints")]
fn space_for(new: NewName) -> Result<()> {
    let full = std::env::var_os("SIDEREON_TEST_EXACT_CACHE_NO_SPACE");
    match full.as_deref().and_then(OsStr::to_str) {
        Some("names") => Err(ErrorKind::StorageFull.into()),
        Some("files") if new == NewName::File => Err(ErrorKind::StorageFull.into()),
        _ => Ok(()),
    }
}

#[cfg(not(feature = "exact-cache-test-failpoints"))]
fn space_for(new: NewName) -> Result<()> {
    match new {
        NewName::File | NewName::Rename => Ok(()),
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod sys {
    use super::{Found, Identity, Kind};
    use std::ffi::{CStr, CString, OsStr, OsString};
    use std::fs::{File, Metadata, OpenOptions};
    use std::io::{Error, ErrorKind, Result};
    use std::mem::MaybeUninit;
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::path::Path;
    use std::time::{Duration, UNIX_EPOCH};

    // With 32-bit glibc the plain names have 32-bit sizes and inode numbers and
    // fail for larger ones. macOS and musl have 64-bit widths only.
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    use libc::{fstatat, openat, readdir, stat};
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    use libc::{fstatat64 as fstatat, openat64 as openat, readdir64 as readdir, stat64 as stat};

    /// Open a directory for the use of names in it, without the permission to
    /// list them.
    #[cfg(target_os = "linux")]
    const SEARCH: libc::c_int = libc::O_PATH | libc::O_DIRECTORY;
    /// `O_SEARCH` of `fcntl.h`, that is `O_EXEC | O_DIRECTORY`.
    #[cfg(target_os = "macos")]
    const SEARCH: libc::c_int = 0x4000_0000 | libc::O_DIRECTORY;

    fn directory_flags(search: bool) -> libc::c_int {
        if search {
            SEARCH
        } else {
            libc::O_RDONLY | libc::O_DIRECTORY
        }
    }

    /// The error of the system for a missing permission.
    pub(super) fn denied() -> Error {
        Error::from_raw_os_error(libc::EACCES)
    }

    pub(super) fn open_path(path: &Path, search: bool) -> Result<File> {
        OpenOptions::new()
            .read(true)
            .custom_flags(directory_flags(search))
            .open(path)
    }

    /// One name. A path with separators would leave the opened directory.
    fn one_name(name: &OsStr) -> Result<CString> {
        let bytes = name.as_bytes();
        if bytes.is_empty() || bytes == b"." || bytes == b".." || bytes.contains(&b'/') {
            return Err(Error::new(ErrorKind::InvalidInput, "not a single name"));
        }
        Ok(CString::new(bytes)?)
    }

    fn check(result: libc::c_int) -> Result<libc::c_int> {
        if result == -1 {
            Err(Error::last_os_error())
        } else {
            Ok(result)
        }
    }

    fn follow_flag(follow: bool) -> libc::c_int {
        if follow {
            0
        } else {
            libc::O_NOFOLLOW
        }
    }

    fn open_at(parent: &File, name: &CStr, flags: libc::c_int) -> Result<File> {
        loop {
            let mode: libc::c_uint = 0o666;
            // SAFETY: `name` ends with a NUL, the descriptor is open for the
            // whole call, and the mode is passed as the promoted type.
            let opened = check(unsafe {
                openat(
                    parent.as_raw_fd(),
                    name.as_ptr(),
                    flags | libc::O_CLOEXEC,
                    mode,
                )
            });
            match opened {
                // SAFETY: the descriptor is new and has no other owner.
                Ok(descriptor) => return Ok(unsafe { File::from_raw_fd(descriptor) }),
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
    }

    pub(super) fn open_directory(
        parent: &File,
        name: &OsStr,
        follow: bool,
        search: bool,
    ) -> Result<File> {
        let flags = directory_flags(search) | follow_flag(follow);
        open_at(parent, &one_name(name)?, flags)
    }

    // Without waiting for the other end if the name is a pipe.
    pub(super) fn open_file(parent: &File, name: &OsStr, follow: bool) -> Result<File> {
        let flags = libc::O_RDONLY | libc::O_NONBLOCK | follow_flag(follow);
        open_at(parent, &one_name(name)?, flags)
    }

    pub(super) fn append_file(parent: &File, name: &OsStr) -> Result<File> {
        let flags = libc::O_WRONLY | libc::O_APPEND | libc::O_NONBLOCK;
        open_at(parent, &one_name(name)?, flags)
    }

    pub(super) fn open_lock(
        parent: &File,
        name: &OsStr,
        create: bool,
        follow: bool,
    ) -> Result<File> {
        let mut flags = libc::O_RDWR;
        if create {
            flags |= libc::O_CREAT;
        }
        if !follow {
            flags |= libc::O_NOFOLLOW | libc::O_NONBLOCK;
        }
        open_at(parent, &one_name(name)?, flags)
    }

    pub(super) fn create_file(parent: &File, name: &OsStr) -> Result<File> {
        let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW;
        open_at(parent, &one_name(name)?, flags)
    }

    pub(super) fn create_lock(parent: &File, name: &OsStr) -> Result<File> {
        let flags = libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW;
        open_at(parent, &one_name(name)?, flags)
    }

    pub(super) fn create_directory(parent: &File, name: &OsStr) -> Result<()> {
        let name = one_name(name)?;
        // SAFETY: `name` ends with a NUL and the descriptor is open.
        check(unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o777) }).map(|_| ())
    }

    pub(super) fn rename(parent: &File, from: &OsStr, to: &OsStr) -> Result<()> {
        let (from, to) = (one_name(from)?, one_name(to)?);
        let parent = parent.as_raw_fd();
        // SAFETY: both names end with a NUL and the descriptor is open.
        check(unsafe { libc::renameat(parent, from.as_ptr(), parent, to.as_ptr()) }).map(|_| ())
    }

    pub(super) fn remove(parent: &File, name: &OsStr, directory: bool) -> Result<()> {
        let name = one_name(name)?;
        let flags = if directory { libc::AT_REMOVEDIR } else { 0 };
        // SAFETY: `name` ends with a NUL and the descriptor is open.
        check(unsafe { libc::unlinkat(parent.as_raw_fd(), name.as_ptr(), flags) }).map(|_| ())
    }

    pub(super) fn identity(metadata: &Metadata) -> Result<Identity> {
        Ok(Identity {
            device: metadata.dev(),
            inode: metadata.ino(),
        })
    }

    // The widths of the fields differ between the systems.
    #[allow(clippy::unnecessary_cast)]
    pub(super) fn find(parent: &File, name: &OsStr, follow: bool) -> Result<Found> {
        let flags = if follow { 0 } else { libc::AT_SYMLINK_NOFOLLOW };
        let name = one_name(name)?;
        let mut found = MaybeUninit::<stat>::uninit();
        // SAFETY: `name` ends with a NUL, the descriptor is open, and the
        // buffer has the size of the structure.
        check(unsafe { fstatat(parent.as_raw_fd(), name.as_ptr(), found.as_mut_ptr(), flags) })?;
        // SAFETY: the call succeeded and filled the structure.
        let found = unsafe { found.assume_init() };
        let seconds = Duration::from_secs((found.st_mtime as i64).unsigned_abs());
        let modified = if (found.st_mtime as i64) < 0 {
            UNIX_EPOCH.checked_sub(seconds)
        } else {
            UNIX_EPOCH.checked_add(seconds)
        }
        .and_then(|time| time.checked_add(Duration::from_nanos(found.st_mtime_nsec as u64)))
        .ok_or_else(|| Error::other("file time out of range"))?;
        Ok(Found {
            kind: match found.st_mode & libc::S_IFMT {
                libc::S_IFREG => Kind::File,
                libc::S_IFDIR => Kind::Directory,
                libc::S_IFLNK => Kind::Link,
                _ => Kind::Other,
            },
            bytes: found.st_size as u64,
            modified,
        })
    }

    struct Stream(*mut libc::DIR);

    impl Drop for Stream {
        fn drop(&mut self) {
            // SAFETY: the stream is open and nothing uses it afterwards.
            unsafe { libc::closedir(self.0) };
        }
    }

    pub(super) fn names(directory: &File) -> Result<Vec<OsString>> {
        // Opened again, because the position of a stream belongs to the open
        // file and not to the descriptor.
        let flags = directory_flags(false);
        let descriptor = open_at(directory, c".", flags)?.into_raw_fd();
        // SAFETY: the descriptor is open and passes to the stream on success.
        let stream = unsafe { libc::fdopendir(descriptor) };
        if stream.is_null() {
            let error = Error::last_os_error();
            // SAFETY: the call failed, so the descriptor is still owned here.
            drop(unsafe { File::from_raw_fd(descriptor) });
            return Err(error);
        }
        let stream = Stream(stream);
        let mut names = Vec::new();
        loop {
            // SAFETY: the location is that of this thread. `readdir` tells its
            // end from an error only by the error number.
            unsafe { *error_number() = 0 };
            // SAFETY: the stream is open and used by this thread alone.
            let entry = unsafe { readdir(stream.0) };
            if entry.is_null() {
                let error = Error::last_os_error();
                return match error.raw_os_error() {
                    Some(0) | None => Ok(names),
                    Some(_) => Err(error),
                };
            }
            // SAFETY: the entry is valid until the next call, and its name
            // ends with a NUL.
            let name = unsafe { CStr::from_ptr((&raw const (*entry).d_name).cast()) };
            if !matches!(name.to_bytes(), b"." | b"..") {
                names.push(OsString::from_vec(name.to_bytes().to_vec()));
            }
        }
    }

    #[cfg(target_os = "linux")]
    unsafe fn error_number() -> *mut libc::c_int {
        // SAFETY: the function has no requirements.
        unsafe { libc::__errno_location() }
    }

    #[cfg(target_os = "macos")]
    unsafe fn error_number() -> *mut libc::c_int {
        // SAFETY: the function has no requirements.
        unsafe { libc::__error() }
    }
}

/// The native cache reports `UnsupportedPlatform` before it gets here.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod sys {
    use super::{Found, Identity};
    use std::ffi::{OsStr, OsString};
    use std::fs::{File, Metadata};
    use std::io::{Error, ErrorKind, Result};
    use std::path::Path;

    fn unsupported<T>() -> Result<T> {
        Err(ErrorKind::Unsupported.into())
    }

    pub(super) fn denied() -> Error {
        ErrorKind::PermissionDenied.into()
    }
    pub(super) fn open_path(_: &Path, _: bool) -> Result<File> {
        unsupported()
    }
    pub(super) fn open_directory(_: &File, _: &OsStr, _: bool, _: bool) -> Result<File> {
        unsupported()
    }
    pub(super) fn open_file(_: &File, _: &OsStr, _: bool) -> Result<File> {
        unsupported()
    }
    pub(super) fn append_file(_: &File, _: &OsStr) -> Result<File> {
        unsupported()
    }
    pub(super) fn open_lock(_: &File, _: &OsStr, _: bool, _: bool) -> Result<File> {
        unsupported()
    }
    pub(super) fn create_file(_: &File, _: &OsStr) -> Result<File> {
        unsupported()
    }
    pub(super) fn create_lock(_: &File, _: &OsStr) -> Result<File> {
        unsupported()
    }
    pub(super) fn create_directory(_: &File, _: &OsStr) -> Result<()> {
        unsupported()
    }
    pub(super) fn rename(_: &File, _: &OsStr, _: &OsStr) -> Result<()> {
        unsupported()
    }
    pub(super) fn remove(_: &File, _: &OsStr, _: bool) -> Result<()> {
        unsupported()
    }
    pub(super) fn identity(_: &Metadata) -> Result<Identity> {
        unsupported()
    }
    pub(super) fn find(_: &File, _: &OsStr, _: bool) -> Result<Found> {
        unsupported()
    }
    pub(super) fn names(_: &File) -> Result<Vec<OsString>> {
        unsupported()
    }
}
