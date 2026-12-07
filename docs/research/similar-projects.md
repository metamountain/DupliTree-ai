# Similar Projects — Research

Task D2 (2026-12-01). All facts below were read on the cited pages (GitHub repo pages
including their README, or vendor websites) on 2026-12-01. Star/commit counts are the
GitHub sidebar values at fetch time. Where a planned source turned out to be
unavailable, that is noted next to the affected row instead of guessing.

Legend for "what Duplitree can learn": DUPL = the dual-tree plan UI (size tree + plan
tree), BIN = per-run bin + journal.jsonl + undo, FAST = Everything-based fast
scan / hash cache, LLM = local-LLM folder classification, CONF = conflicts computed
at plan time and shown in the UI.

## 1. AI file organisers

| Project | URL | Licence | Platform | Activity | What it does | What Duplitree can learn |
|---|---|---|---|---|---|---|
| AI File Sorter | https://github.com/hyperfield/ai-file-sorter | AGPL-3.0 | Windows (Qt6/C++) | 1,135 commits, ~1.9k stars | AI auto-sorts files into category folders. Dry-run preview, "Undo last run", protection of project folders, per-category whitelists, refined/consistent modes, Johnny.Decimal plugin, Windows Explorer shell extension; learns behaviour from user actions. | Idea 10 (learn from corrections). AGPL means no code reuse — UI patterns only. |
| Local-File-Organizer | https://github.com/QiuYannnn/Local-File-Organizer | MIT and Apache-2.0 (dual) | Python 3.12, any OS | v0.0.2 (2024-09), 33 commits, ~3.4k stars | Local LLM (Llama 3.2 3B / LLaVA 1.6 via Nexa SDK) restructures local text and image files; dry-run mode. | Confirms the "local LLM organises a folder" concept; no dupes, no plan UI, no journal — DUPL+BIN stay unique. |
| LlamaFS | https://github.com/iyaja/llama-fs | MIT | macOS/Windows/Linux (Electron UI + CLI) | 102 commits, ~5.8k stars | Daemon that watches a folder and reorganises it with a local LLM (Ollama); batch mode; incognito mode so files are not written to LLM logs. | Watch mode + incognito (LLM calls with no side effects) are worth mirroring for LLM-classified plan entries. |

## 2. Duplicate finders

| Project | URL | Licence | Platform | Activity | What it does | What Duplitree can learn |
|---|---|---|---|---|---|---|
| Czkawka / Krokiet | https://github.com/qarmin/czkawka | core MIT; Krokiet and Cedinia GPL-3.0-only | Windows/Linux/macOS | 764 commits, ~35.7k stars; Krokiet active, GTK Czkawka ended at 12.0 | 15 tool categories: duplicates, similar images/videos, empty files/dirs, broken symlinks, invalid symlinks, etc. Scan cache, no internet use. | The category breadth (empty dirs, broken symlinks) is a cheap "extra pass" list for DUPL; Krokiet's GPL code cannot be vendored. |
| dupeGuru | https://github.com/arsenetar/dupeguru | GPL-3.0 | Windows/Linux/macOS (Python/PyQt) | 2,090 commits, ~8k stars | Cross-platform dup finder for files, photos (perceptual), videos, music; hash cache; GUI and CLI. | Mode separation (files/photo/video/music) mirrors DUPL's per-kind plan ops; GPL, patterns only. |
| AllDup | https://alldup.de/en/alldup/ | freeware (private and commercial), closed | Windows (NTFS/FAT/exFAT, network) | Vendor page © 2000–2026 MTSD; active | Duplicates by content or file properties; similar images and music; video/audio duration search; hard links; checksum database for incremental searches; scans ZIP/RAR/7Z archives; profiles; preview; auto-select commands; export to text/Excel; delete → shortcut / hard link / Recycle Bin / backup folder / secure delete; 25 languages; paths up to 32,767 chars. | Closest feature match overall: checksum DB (incremental re-scan), profiles, archive scanning, "replace with hard link/shortcut" outcomes. Ideas 7, 8, 9. |
| rmlint | https://github.com/sahib/rmlint | GPL-3.0 | Linux/macOS/Windows (C + Python) | 3,792 commits, ~2.5k stars | CLI dup finder; "paranoia mode" (full re-read verification), duplicate-directory detection, empty files/dirs, broken symlinks, Btrfs support. | Paranoia mode = Duplitree's byte-verified removal idea, but for finding; supports adding a verify-level option. |
| jdupes | https://github.com/jbruchon/jdupes | MIT | Linux (C, static builds) | 1,289 commits (repo shows 1 star, 0 forks at fetch) | Streaming-hash dup finder with hash DB; dedupes hard links, symlinks and reflinks; safety checks. | Reflink/hard-link handling is the right baseline on Windows (file-id based); MIT code is technically vendorable but C. |
| fclones | https://github.com/pkolaczk/fclones | MIT | CLI any OS; fclones-gui is GTK4 | 451 commits, ~3k stars | CLI group/remove/link/dedupe actions, `--dry-run`, `--cache`, JSON/CSV output; device-aware tuning (HDD vs SSD strategy). | `--dry-run` + cache + JSON report is exactly DUPL's plan JSON shape; device-aware hashing (SSD parallel / HDD sequential) is a good scan option. |

## 3. Disk-usage visualisers

| Project | URL | Licence | Platform | Activity | What it does | What Duplitree can learn |
|---|---|---|---|---|---|---|
| TreeSize (JAM Software, formerly j-soft) | https://www.jam-software.com/treesize (jsoft-aus.com no longer resolves; vendor rebranded) | closed, commercial (Free 0 € private; Personal €20.40/yr; Professional from €41/yr) | Windows | Active; "25+ years, millions of users" | Tree + pie/bar/treemap; duplicate search and dedup (Personal+); compare disk usage over time; save/load scan index files; CLI + task scheduler; PDF/Excel/HTML export; ZIP search; regex search; network/UNC/cloud targets; bulk delete/move/bulk-rename/archive; portable edition; 100 % on-premise. | Time-compare of two scans (Idea 5) and index files (Idea 4) are proven selling points; on-premise-only marketing matches Duplitree's local-only stance. |
| WizTree | https://www.diskanalyzer.com | closed; free for personal use, paid supporter/enterprise codes | Windows (+ new macOS and Linux editions) | Active (© 2026) | Reads the NTFS MFT directly (like Everything) — "46× faster than WinDirStat"; tree + file list + treemap; hard links counted once so totals match Windows; duplicate finder; CSV export; command-line MFT dump/CSV. | The MFT fast path is Duplitree's FAST idea proven at scale; correct hard-link accounting is a correctness requirement. |
| WinDirStat | https://windirstat.net (repo https://github.com/windirstat/windirstat) | GPL-3.0-or-later (C#) | Windows | Active | Scans multiple folders/drives/network shares/MTP devices; elevated NTFS fast scan; treemap, sunburst, flame graph; largest files; file-type list; logical vs physical size; search by name/size/type/owner; duplicate detection via content hashes incl. sparse hashing; permission entries; storage-tier cost estimates from size + age; save/reopen scan snapshots; CSV/JSON export; CLI automation; filesystem watching; cleanup tools; deleted-file recovery. | Sparse hashing for "probable duplicates" (cheap first pass) + sunburst/flame as alternate views; snapshot save/reopen (Idea 4). GPL, patterns only. |
| SpaceSniffer | http://www.uderzo.it/main_products/space_sniffer/index.html | freeware (donations), closed | Windows (portable) | Latest release 2.2.0.27 | Treemap-only visualiser; single-click drill-down, double-click zoom; one filter field combining type, size, age and tags (`*.jpg;>1mb;<3months;\|:yellow`, `:red`); 4-color file tagging (Ctrl+1..4); textual report export module. | The single-expression filter field is an elegant UX for "show me exactly this slice" (Idea 6 context); color tags as a user mark. |
| QDirStat | https://github.com/shundhammer/qdirstat | GPL-2.0 (C++/Qt6) | Linux/BSD/macOS; Windows via Docker | v2.0.1 (2026-11-22), updated 2026-11-26, 1,923 commits, ~2.7k stars | Tree + treemap with multi-selection in both; unlimited user-defined cleanup actions; package-manager views (dpkg/rpm/pacman, incl. "unpackaged files"); file-type statistics; size histogram; file-age view; mounted-filesystems view; "Discover" menu (largest/newest/oldest files, hard links, broken symlinks, sparse files); Btrfs subvolume handling; documented cache-file format (read/write, Perl writer for servers). | "Discover" one-click views and the file-age histogram are cheap high-value add-ons for the DUPL size tree; cache format is a good snapshot spec (Idea 4). GPL, patterns only. |
| dua (dua-cli) | https://github.com/Byron/dua-cli | MIT (Rust) | Windows/macOS/Linux | 1,376 commits, ~6.5k stars, 189 forks | Parallel-by-default disk usage analyser; interactive TUI with a multi-stage, deliberate delete flow; `dua clean` finds regenerable directories (node_modules, `__pycache__`, venvs, Cargo `target`, caches) — nothing is deleted automatically, candidates are grouped under shared parents; flame-graph output; gitignore-style `--ignore-from` pattern files; APFS clone dedup; snapshot import/export. | `dua clean` maps directly to a pre-built "remove" plan with source=rule (Idea 6); multi-stage delete confirmation as the BIN gate. |
| gdu | https://github.com/dundee/gdu | MIT (Go) | Windows/macOS/Linux | 1,007 commits, ~6.2k stars, 268 forks | Parallel disk usage analyser; TUI **and** embedded web UI (donut chart + sortable table + treemap, token-authenticated URL, loopback-only actions); persistent scan storage in SQLite/BadgerDB (`--db`, re-read with `-r`); `--exclusive-size` reports only the bytes a deletion would actually free on reflink/APFS filesystems (Linux FIEMAP, macOS getattrlist); "cleanup projection" recolors the treemap by candidate class (safe vs review-first: caches, build dirs, ML models, toolchains) with per-category sizes and removal hints (e.g. `ollama rm`); mtime/age filters; hard links counted once; custom trash command; sequential mode for HDDs. | Best source set in this report: cleanup projection (Idea 1), honest "space actually freed" (Idea 2), DB-backed scans (Idea 4), background non-blocking deletes. |

## 4. Folder comparison

| Project | URL | Licence | Platform | Activity | What it does | What Duplitree can learn |
|---|---|---|---|---|---|---|
| Beyond Compare | https://www.scootersoftware.com | closed, commercial (free trial) | Windows/macOS/Linux | v5.2.8 (2026) | Compare, merge (3-way) and synchronize files/folders; local, FTP, cloud and zip targets; specialized viewers: text (syntax highlighting), images (block/overlay diff), tables, binary; filters; scripting language callable from CLI for scheduled syncs; VCS integration. | The compare→review→apply pipeline with per-item accept/reject is the professional form of DUPL's plan review. |
| Meld | https://gitlab.gnome.org/GNOME/meld (mirror https://github.com/GNOME/meld, site https://meld.app/) | GPL-2.0-or-later (Python 3.10, GTK4/libadwaita) | Windows/macOS/Linux | 6,442 commits, ~1.4k stars | Visual diff/merge of files and directories, 2-way and 3-way; version-control integration (Git, Mercurial, Bazaar, CVS, Subversion). | 2-way directory comparison is what DUPL's conflict step needs (target vs source before a move); GPL, patterns only. |
| WinMerge | https://winmerge.org (repo https://github.com/WinMerge/winmerge) | GPL-2.0 (C++/MFC) | Windows | Active since 2000; 14,649 commits, ~9.4k stars; latest stable 2.16.60.2 | 2/3-way file compare with inline differences; folder compare with regex filter expressions (size/date/name predicates); merge; syntax highlighting; patch generation (normal/context/unified); ignore options (whitespace/case/regex); shell integration; 7-Zip archive comparison; image comparison (blocks/overlay); CSV/TSV table compare; webpage diff. | Filter expressions over size/date/name are the same predicate language DUPL rules use; CSV/TSV table diff is a good "preview" surface for merge_folder plans. GPL, patterns only. |

## 5. Reorganisation / dry-run tools

| Project | URL | Licence | Platform | Activity | What it does | What Duplitree can learn |
|---|---|---|---|---|---|---|
| FileBot | https://www.filebot.net | closed, commercial (free evaluation; US$8/yr or US$80 lifetime, per-user, all platforms) | Windows/macOS/Linux/NAS/Docker | v5.3.0 (2026), Point Planck | Renames/organises media against TMDb/TVDB/AniDB; highly customizable naming schemes with MediaInfo; subtitles (hash-matched, viewer, encoding fixes); computes and verifies sfv/md5/sha1/sha256; matches 8-digit checksums in file names; compares two or more directory trees; batch archive/ISO extraction; CLI + built-in scripting engine; internal rename history that reverts operations; renames arbitrary files via custom AI prompts. | Internal rename history (revert) is the same idea as BIN undo; checksum verify + compare is the "verify before commit" discipline. Closed — UX only. |
| AI File Sorter, LlamaFS, Local-File-Organizer | see section 1 | as listed | as listed | as listed | All three already offer a dry-run/preview before moving (AI File Sorter: dry-run + "Undo last run"; Local-File-Organizer: dry-run mode; LlamaFS: incognito mode). | Dry-run-before-commit is table stakes in the AI segment; Duplitree's plan JSON with per-op status is strictly more fine-grained (per-file accept/reject instead of run-wide). |

Note: the originally planned `tsherman/FileOrganizer` no longer exists — the owner's
profile (github.com/tsherman, checked 2026-12-01) lists a single unrelated repository,
and GitHub's search API returns no repository by that name; the row was dropped rather
than citing a dead link. A search for "FileOrganizer" finds only small hobby repos
(e.g. piyx/FileOrganizer, 58 stars, no licence file), none of which add learning value.

## 6. Gaps — what none of the surveyed tools cover

1. **No tool combines duplicates + AI organisation in one workflow.** AI organisers do
   no duplicate detection; duplicate finders do no LLM folder classification. Only
   Duplitree's plan JSON unifies both, with per-operation `sources` (rule / local_llm /
   claude / user) and statuses (proposed/accepted/rejected/done).
2. **No audit-grade undo.** Closest are AI File Sorter's run-wide "Undo last run" and
   FileBot's rename history; none pair byte-verified duplicate removal with per-run
   bin + append-only journal (`journal.jsonl`) + multi-step undo.
3. **No size/dup overlay.** Visualisers show sizes; dup finders show hash groups.
   Nothing paints duplicate-group membership and plan status onto the size tree —
   Duplitree's dual-tree layout is the gap filler.
4. **No persistent cross-device duplicate index.** AllDup/jdupes keep a per-invocation
   checksum store; none maintain a long-lived hash index that flags "already exists on
   E:\" as a first-class, incremental feature.
5. **Conflicts are never part of the plan.** All tools either silently overwrite,
   refuse, or offer post-hoc undo; none compute target-exists / name-collision /
   multi-group conflicts at plan time and surface them in the UI before execution
   (Duplitree's CONF design).
6. **No combined fast-path + verify.** WizTree's MFT read and the Everything index are
   Windows-only; no cross-platform tool pairs an index-based instant pass with a
   hash-verification pass and caches LLM classification so unchanged files are never
   re-sent to the model.
7. **No explainable placement.** No tool shows, per file, why it is proposed where
   (rule match vs LLM verdict) and feeds user corrections back as persistent rules
   (AI File Sorter's learned behaviour is the only partial case, and it does not mix
   with duplicate removal).
8. **No "what changed and why" report tied to a journal.** TreeSize/WinDirStat/SpaceSniffer
   export scan reports, but none emit a per-run report that links every executed
   operation to its rationale and the journal entries (Duplitree's HTML report).
9. **No open, native Windows GUI in the AI/dry-run space.** AllDup is closed freeware;
   fclones-gui is GTK; the AI organisers are Electron/Qt with weak Windows
   integration (shell extension, Explorer integration) — a PySide6 app with dry run
   has no direct open competitor.
10. **No incremental LLM classification cache.** None of the three AI organisers record
    which files were classified so a re-run skips them; only AllDup-style checksum
    databases exist in the dup segment.

## 7. Ten concrete feature/UX ideas for Duplitree

1. **Cleanup projection in the size tree** — recolor the treemap/tree by candidate
   class: "safe" (regenerable: caches, `__pycache__`, build dirs, virtualenvs) vs
   "review first" (ML models, toolchains, installers, archives), with a legend showing
   per-category totals and a hover hint on how to free each class.
   *Source: gdu (cleanup projection), dua (`dua clean`).*
2. **Honest "space freed" numbers** — for reflink/clone/hard-linked copies show the
   bytes a deletion would *actually* free (Windows: dedupe by file ID; report
   allocated vs apparent size), and guarantee totals match what the OS reports.
   *Source: gdu (`--exclusive-size`), WizTree (hard-link correctness).*
3. **Snapshot persistence + reopen** — save each scan to a local DB (paths, sizes,
   mtimes, hashes, group IDs) so re-opens are instant and scans can be diffed;
   document the format like QDirStat does.
   *Source: gdu (`--db` SQLite/BadgerDB), TreeSize (index files), WinDirStat
   (save/reopen snapshots), QDirStat (cache-file spec).*
4. **Before/after time compare** — rescan the same roots and show per-folder growth
   deltas (size over time), the classic "what filled my drive" answer.
   *Source: TreeSize Personal ("compare your disk usage over time"), WinDirStat
   (filesystem watching).*
5. **Two-stage delete with non-blocking execution** — select → mark → explicit
   confirm; deletions run in the background while the UI stays usable (items shown
   as pending, failures restored with a reason). This is the BIN gate in UX form.
   *Source: dua (multi-stage delete), gdu (delete-in-background/parallel).*
6. **One-click "Discover" views** — largest files, newest, oldest, files with multiple
   hard links, broken symlinks, sparse files, empty dirs; each opens a filtered plan.
   Cheap to build on the existing SQLite snapshot; high perceived value.
   *Source: QDirStat (Discover menu), WinDirStat (largest files/file types),
   SpaceSniffer (single filter expression as the UI entry point).*
7. **Similarity passes beyond exact hashes** — optional perceptual near-duplicates for
   images, and video/audio duration matching, kept off by default and shown as their
   own group kind.
   *Source: Czkawka (similar images/videos), AllDup (similar images/music, duration).*
8. **Checksum database for incremental scans** — persist (path, size, mtime, hash)
   and skip re-hashing unchanged files; pair with device-aware strategy
   (SSD: parallel hashing; HDD: sequential).
   *Source: AllDup (checksum database), jdupes (hash DB), fclones (device tuning).*
9. **Saved profiles** — named, reusable scan/plan configurations (roots, filters,
   group kinds, LLM on/off), e.g. "Weekly Downloads" or "Photo dedupe".
   *Source: AllDup (profiles), FileBot (naming schemes as reusable configuration).*
10. **Learn from corrections** — when the user rejects an LLM-proposed destination or
    moves a file elsewhere, record it as a durable rule/whitelist entry that outranks
    future LLM suggestions for that pattern; show the learned rule in the plan entry.
    *Source: AI File Sorter (learned behaviour, refined mode); extended to Duplitree's
    rule-vs-LLM source priority.*

## 8. Licence notes for Duplitree (PySide6/Python, own licence)

- **Safe to vendor/adapt code from (permissive):** AI File Sorter is AGPL-3.0 and
  *cannot* be reused despite its similarity. Permissive code found in this research:
  LlamaFS (MIT), Local-File-Organizer (MIT/Apache-2.0), jdupes (MIT), fclones
  (MIT), dua (MIT), gdu (MIT), Czkawka *core* (MIT). Note Czkawka's Krokiet/Cedinia
  apps are GPL-3.0-only, so only the MIT core is in scope. In practice: take *ideas*,
  not code — every useful feature above is small enough to implement natively, and
  mixing in Rust/Go/C++ code would not help a PySide6 app.
- **Do not vendor (copyleft):** dupeGuru (GPL-3.0), rmlint (GPL-3.0), WinDirStat
  (GPL-3.0+), QDirStat (GPL-2.0), Czkawka Krokiet/Cedinia (GPL-3.0-only),
  AI File Sorter (AGPL-3.0), Meld (GPL-2.0+), WinMerge (GPL-2.0). Study their
  behaviour and write clean-room Python implementations.
- **Closed / no source at all:** TreeSize, WizTree, AllDup, Beyond Compare, FileBot,
  SpaceSniffer (freeware but proprietary). No code access; treat as pure UX
  references.
- **Practical rule:** the only licence-compatibility risk in this space is touching
  GPL/AGPL source; Duplitree should keep third-party code limited to permissively
  licensed Python packages (e.g. hash libraries), which none of the surveyed tools
  force.
