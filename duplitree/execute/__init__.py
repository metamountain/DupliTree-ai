"""Plan executor: apply an accepted plan to a real folder tree, safely.

This package turns an accepted :class:`~duplitree.plan.Plan` into filesystem
operations under a root directory:

* ``mkdir``            - create a folder,
* ``move`` / ``copy``  - relocate or duplicate files and folders,
* ``rename``           - change a name inside the current folder,
* ``merge_folder``     - move the children of one folder into another
  (clashing children are kept in place, never overwritten),
* ``remove``           - move the item into the bin folder instead
  of deleting it.

Safety rules:

* the bin root must be outside the scanned tree and on the same
  volume; a run with any other configuration is refused before anything
  is created.  The one exception is a volume-root scan (``D:\\``,
  ``C:/``, a UNC share), whose root has no parent folder on its volume:
  the top-level ``.duplitree-bin`` folder inside the root is
  accepted as the in-tree bin, and the scanners never list it.
  A pre-rename ``.duplitree-quarantine`` folder on the volume is
  migrated (renamed, or merged without overwriting) before a real run,
* plan paths that are rooted, drive-qualified, or contain ``..`` or NUL
  are rejected, and the resolved source/target paths are verified to stay
  inside the resolved root (a junction or symlink that points outside the
  root redirects the operation and is therefore skipped),
* before every operation the preconditions are re-checked on disk (the
  source exists, the target is free); a mismatch skips the operation with a
  reason, so a run never overwrites and never raises in the middle,
* moves, renames and bin moves never replace an existing entry:
  the target is re-checked immediately before the move and the move
  itself refuses to overwrite (on Windows ``os.rename`` raises if the
  target exists); a case-only rename is only applied when both spellings
  resolve to the same entry,
* ``remove`` bins: the item is moved to
  ``bin_root/<run id>/<relative path>`` and is never deleted,
* every filesystem step is journaled as JSON lines
  (``bin_root/<run id>/journal.jsonl``): before each step a
  ``"record": "step"`` line with the exact absolute source and destination
  (for ``remove``: the final, collision-free bin path) is written
  and flushed, and a result line (``"status": "done"`` or
  ``"skipped"``) follows it.  Operation summaries are ``"record": "op"``
  lines; they carry no filesystem step and are ignored by undo.  Steps
  that move an item record its identity (size and ``mtime_ns`` and, for
  files, ``st_ino`` when it is non-zero),
* ``dry_run=True`` (the default) only reports what would be done or
  skipped; it checks the preconditions read-only and touches nothing,
* ``undo(journal_path)`` reverses the successful step records in reverse
  order and restores the tree as it was before the run.  It never deletes
  and never overwrites: reversing a ``move`` or ``rename`` moves the item
  back only when its recorded identity still matches the item at the
  destination and the original location is free (a case-only rename
  reverses on case-insensitive folders, where both spellings are the same
  entry); reversing a ``remove`` moves the item back from the bin;
  reversing a ``copy`` moves the copy into
  ``<run id>/undo/<relative path>`` (a unique, collision-free name) even
  when the original still exists, so nothing is ever deleted.  A
  truncated final journal line (including a broken UTF-8 tail) is
  reported and ignored; a step whose before line survived but whose
  result line was lost is still reversed when its effect is visible on
  disk (the rename had happened before the loss), while a step that
  never happened is recognised at the original location and left alone.
  When a tree parent was replaced by a junction or symlink after the
  run, the steps whose paths now resolve outside the scanned root are
  refused, so undo never writes into a foreign tree.  Undo is
  re-runnable: a step whose reversal is
  already visible on disk is recognised and skipped, not treated as an
  error, and each undo run appends its own records to ``undo.jsonl``
  next to the journal.

Operation paths are relative to the root with ``/`` separators; absolute
paths are built with :func:`os.path.join` and, on Windows, gain the
``\\\\?\\`` extended-length prefix when they are longer than 260
characters so deep trees work as well.  Only the standard library is used.

The package is split into small modules by responsibility:

* ``paths``    - path construction, containment, validation,
* ``migration``- the pre-rename bin folder rename and old-path remapping,
* ``journal``  - journal record writing and lenient reading,
* ``steps``    - filesystem step primitives (apply side),
* ``revert``   - filesystem step primitives (reverse side),
* ``verify``   - byte comparison and keeper checks of duplicate removals,
* ``ops``      - per-operation planning (read-only precondition checks),
* ``run``      - the :func:`execute` orchestration,
* ``undo``     - the :func:`undo` orchestration.
"""

from .journal import _Journal, _RECORD_STEP
from .ops import _Steps
from .paths import _invalid_rel_path, _same_entry, _with_prefix
from .run import ExecResult, execute
from .steps import _apply_step, _move_no_replace, shutil
from .undo import restore_item, undo

__all__ = ["ExecResult", "execute", "restore_item", "undo"]
