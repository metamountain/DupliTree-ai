"""Mouse and keyboard interaction and the CloudView context menu."""
from __future__ import annotations

import math
import os
import time

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtWidgets import QApplication, QMenu

from duplitree import platform
from duplitree.ui import shortcuts, theme
from duplitree.ui.settings_dialog import SettingsDialog
from duplitree.ui.style import use_font


def menu_css() -> str:
    """Stylesheet of the right-click menu, built from the active theme."""
    return ("QMenu { background: %s; color: %s; border: 1px solid %s; padding: 4px 0; }"
            "QMenu::item { padding: 5px 18px; }"
            "QMenu::item:selected { background: %s; color: %s; }"
            "QMenu::separator { height: 1px; background: %s; margin: 4px 8px; }"
            % (theme.color("menu_bg").name(), theme.color("menu_text").name(),
               theme.color("menu_border").name(), theme.color("menu_text").name(),
               theme.color("menu_bg").name(), theme.color("menu_sep").name()))


class CloudInput:
    def mouseMoveEvent(self, event) -> None:
        """O(1) mouse move: only record the pointer position; hover resolves once per frame."""
        p = event.position()
        self.mouse = (p.x(), p.y())
        self._mouse_dirty = True

    def _dot_grid(self, ci: int, c) -> tuple[float, dict[tuple[int, int], list[int]]]:
        """Cached per-cloud spatial hash grid over dot home positions (+ hover pad)."""
        grids = self.__dict__.setdefault("_hit_grids", {})
        cached = grids.get(ci)
        if cached is not None and cached[0] is c.dots and cached[1] == len(c.dots):
            return cached[2], cached[3]
        cell = max(c.r / 12.0, 1e-6)
        grid: dict[tuple[int, int], list[int]] = {}
        pad = c.r * 0.12
        for di, d in enumerate(c.dots):
            reach = d.r * 1.15 + pad
            x0, x1 = int((d.x - reach) // cell), int((d.x + reach) // cell)
            y0, y1 = int((d.y - reach) // cell), int((d.y + reach) // cell)
            for gx in range(x0, x1 + 1):
                for gy in range(y0, y1 + 1):
                    grid.setdefault((gx, gy), []).append(di)
        grids[ci] = (c.dots, len(c.dots), cell, grid)
        return cell, grid

    def _update_hover(self) -> None:
        """Resolve hover state once per frame from self.mouse using the spatial grid."""
        self._mouse_dirty = False
        if self.mouse is None:
            return
        p = QPointF(*self.mouse)
        px, py = p.x(), p.y()
        self.hover_crumb = next((i for i, (r, _) in enumerate(self.crumb_rects) if r.contains(p)), -1)
        self.hover_menu = self._menu_contains(p)
        self.hover_bar = None
        if self.search_open:
            self.hover_cloud, self.hover_ring, self.hover_dot, self.hover_group, self.hover_link = -1, -1, None, None, -1
            self._search_hover(p)
            return
        s, ox, oy = self._fit()
        t = self._now()
        self.hover_cloud, self.hover_ring, self.hover_dot = -1, -1, None
        self.hover_bar = None if (self.help_open or self.panel is not None) else self._bar_hover_name(p)
        best = None
        inv_s = 1.0 / max(s, 1e-9)
        hover_ci = -1
        hover_d = 0.0
        for ci, c in enumerate(self.clouds):
            cx, cy = ox + c.x * s, oy + c.y * s
            # Tiny bubbles get an 8 px screen hit radius; among several
            # containing bubbles the closest wins (smallest radius breaks ties),
            # so a 3-6 px satellite is effortless to hover and click.
            rr_c = max(c.r * s, 8.0)
            dist_c = math.hypot(px - cx, py - cy)
            if dist_c <= rr_c:
                if hover_ci < 0 or dist_c < hover_d:
                    hover_ci, hover_d = ci, dist_c
                elif dist_c == hover_d and c.r < self.clouds[hover_ci].r:
                    hover_ci, hover_d = ci, dist_c
            if not c.dots or dist_c > c.r * s + 6.0:
                continue
            cell, grid = self._dot_grid(ci, c)
            wx, wy = (px - cx) * inv_s, (py - cy) * inv_s
            cand = grid.get((int(wx // cell), int(wy // cell)))
            if cand:
                for di in cand:
                    d = c.dots[di]
                    x, y, rr = self._dot_pos(c, d, s, ox, oy, t)
                    if math.hypot(px - x, py - y) <= max(rr, 3.0) and (best is None or d.r < best[0]):
                        best = (d.r, ci, di)
        # A folder's drawn name label hovers and opens it like its bubble.
        label = next(((ring, i) for box, ring, i in getattr(self, "_label_hits", ()) if box.contains(p)), None)
        if hover_ci < 0 and best is None and label is not None and not label[0] and label[1] < len(self.clouds):
            hover_ci = label[1]
        self.hover_cloud = hover_ci
        if hover_ci < 0 and label is not None and label[0] and label[1] < len(getattr(self, "_ring_clouds", ())):
            self.hover_ring = label[1]
        elif hover_ci < 0:
            ring_ri = -1
            ring_d = 0.0
            ring_clouds = getattr(self, "_ring_clouds", ())
            for ri, rc in enumerate(ring_clouds):
                if getattr(rc, "_body_alpha", 1.0) < 0.08:
                    continue
                rcx, rcy = ox + rc.x * s, oy + rc.y * s
                rr_r = max(rc.r * s, 8.0)
                dist_r = math.hypot(px - rcx, py - rcy)
                if dist_r <= rr_r:
                    if ring_ri < 0 or dist_r < ring_d:
                        ring_ri, ring_d = ri, dist_r
                    elif dist_r == ring_d and rc.r < ring_clouds[ring_ri].r:
                        ring_ri, ring_d = ri, dist_r
            self.hover_ring = ring_ri
        keep = (self.focus is not None and self.focus[0] < len(self.clouds) and self.focus[0] == self.hover_cloud
                and math.hypot(px - self.focus_anchor[0], py - self.focus_anchor[1]) < 24)
        if keep:
            best = (0.0, *self.focus)
        elif best is not None and not self.clouds[best[1]].dots[best[2]].dust:
            self.focus, self.focus_anchor = (best[1], best[2]), (px, py)
        else:
            self.focus = None
        if best is not None:
            self.hover_dot = (best[1], best[2])
            self.hover_cloud = best[1]
        self.hover_group = None
        if self.hover_dot is not None:
            hc = self.clouds[self.hover_dot[0]]
            self.hover_group = (self.hover_dot[0], hc.dots[self.hover_dot[1]].g)
        elif 0 <= self.hover_cloud < len(self.clouds):
            hc = self.clouds[self.hover_cloud]
            gi = next((i for i, g in enumerate(hc.groups)
                       if math.hypot(px - ox - (hc.x + g.x + g.px) * s,
                                     py - oy - (hc.y + g.y + g.py) * s) <= g.r * s), -1)
            self.hover_group = (self.hover_cloud, gi)
        if not self.show_subfolders:
            self.hover_group = None        # hidden subfolders stay non-interactive
        self.hover_link = -1
        if self.panel is not None:
            self.panel["hover"] = self._panel_hit(p)[1]
        elif self.links:
            near = 1e9
            clouds_l = self.clouds
            for n, (ci, di, cj, dj, _sz) in enumerate(self.links):
                a, b = clouds_l[ci], clouds_l[cj]
                if di >= len(a.dots) or dj >= len(b.dots):
                    continue
                da, db = a.dots[di], b.dots[dj]
                ax, ay = ox + (a.x + da.x) * s, oy + (a.y + da.y) * s
                bx, by = ox + (b.x + db.x) * s, oy + (b.y + db.y) * s
                # Fast midpoint reject before full Bezier + wave evaluation.
                span = max(abs(bx - ax), abs(by - ay)) * 0.35 + 48.0
                if abs((ax + bx) * 0.5 - px) > span or abs((ay + by) * 0.5 - py) > span:
                    continue
                cp = self._link_ctrl(n, s, ox, oy, t)
                qx, qy = self._poly_point(self._link_poly(n, cp, t), 0.5)
                dist = math.hypot(qx - px, qy - py)
                if dist < self._syn_radius(n, s) + 4 and dist < near:
                    near, self.hover_link = dist, n
            if self.hover_link >= 0:
                self.hover_dot = None

    def mousePressEvent(self, event) -> None:
        if self._mouse_dirty:
            self._update_hover()
        button = event.button()
        # The menu mark stays above the help and search overlays.
        if button == Qt.LeftButton and self._menu_contains(event.position()):
            self._open_corner_menu()
            return
        if self.search_open and self._search_click(event.position()):
            # A row picked the hit (it navigates), or the click outside closed the
            # field; either way the scene beneath takes no press.
            self.update()
            return
        if self.help_open:
            if button in (Qt.LeftButton, Qt.RightButton):
                self._close_help()
            self.update()      # the overlay's scrim and panel must paint on a static scene (F13)
            return
        if self.panel is not None:
            inside, key = self._panel_hit(event.position())
            if button == Qt.LeftButton and inside:
                self._panel_click(key)
            else:
                self._close_panel()
            return
        if button == Qt.LeftButton:
            # Clickable 5-tuple toasts: "open_bin" opens the bin view,
            # "cancel_analysis" cancels the running folder analysis.
            toast = self.toast
            rect = self._toast_rect()
            if (toast is not None and len(toast) == 5
                    and rect is not None and rect.adjusted(-6, -6, 6, 6).contains(event.position())):
                if toast[4] == "open_bin":
                    self.toast = None
                    self._open_bin_view()
                    self.update()
                    return
                if toast[4] == "cancel_analysis":
                    self._cancel_analysis()
                    self.update()
                    return
        if button == Qt.LeftButton:
            seg = self._bar_segment_at(event.position())
            if seg is not None:
                # The bottom type bar takes the click: fly to the biggest folder of
                # that type (Ctrl+click opens it in Explorer instead).
                self._type_bar_click(seg, event)
                self.update()
                return
        if button == Qt.LeftButton and 0 <= self.hover_link < len(self.links):
            # One click opens the link's action panel at the cursor; the camera
            # never moves on a link click (the old flight sent it into empty space).
            self._open_panel(self.hover_link, event.position())
            self.update()
            return
        if button == Qt.RightButton:
            if not self._context_menu(event):
                self.go_up()
        elif button == Qt.BackButton:
            self.go_back()
        elif button == Qt.ForwardButton:
            self.go_forward()
        elif button == Qt.LeftButton and self.hover_crumb >= 0:
            self.navigate(self.crumb_rects[self.hover_crumb][1])
        elif button == Qt.LeftButton and self.hover_cloud >= 0:
            self.navigate(self._hover_folder())
        elif button == Qt.LeftButton and getattr(self, "hover_ring", -1) >= 0:
            ring_clouds = getattr(self, "_ring_clouds", ())
            if self.hover_ring < len(ring_clouds):
                rc = ring_clouds[self.hover_ring]
                if rc.kind == "dir" and rc.id is not None:
                    self.navigate(rc.id)
        self.update()      # panel close/open and toasts must paint without a running animation (F13)

    def wheelEvent(self, event) -> None:
        """Wheel works like the clicks: forward dives into the folder under the pointer, back goes up."""
        if self._mouse_dirty:
            self._update_hover()
        delta = event.angleDelta().y()
        if (not delta or self.help_open or self.panel is not None
                or getattr(self, "_nav_pending", None) is not None):
            return                          # one step per pending navigation
        if self.search_open:
            return                          # like the help overlay: the field takes the input
        if delta < 0:
            self.go_up()
        elif self.hover_cloud >= 0:
            self.navigate(self._hover_folder())
        elif getattr(self, "hover_ring", -1) >= 0:
            ring_clouds = getattr(self, "_ring_clouds", ())
            if self.hover_ring < len(ring_clouds):
                rc = ring_clouds[self.hover_ring]
                if rc.kind == "dir" and rc.id is not None:
                    self.navigate(rc.id)

    def _hover_folder(self) -> int | None:
        """The folder under the pointer: the hovered subfolder bubble (the one its
        tooltip names), else the hovered cloud when it is a folder."""
        c = self.clouds[self.hover_cloud]
        hg = self.hover_group
        if self.hover_dot is None and hg is not None and hg[0] == self.hover_cloud and 0 <= hg[1] < len(c.groups):
            return c.groups[hg[1]].id
        return c.id if c.kind == "dir" else None

    def _clip(self, text: str, note: str, at: QPointF) -> None:
        QApplication.clipboard().setText(text)
        self.toast = (note, time.monotonic(), at)

    def _open_path(self, path: str, at: QPointF) -> None:
        """Open a file or folder with the system; an error becomes a toast."""
        try:
            platform.open_path(path)
        except Exception as exc:      # OSError for a bad path; anything else off Windows
            self.toast = (f"could not open: {exc}", time.monotonic(), at)

    def _persist_feature(self, key: str, value, note: str) -> None:
        """Remember a feature flipped by its key (D / T / M) in the settings
        store and toast the new state at the cursor (or under the header)."""
        data = shortcuts.load_settings()
        data[key] = value
        shortcuts.save_settings(None, data)
        at = QPointF(*self.mouse) if self.mouse is not None else QPointF(self.width() / 2, self.HEAD)
        self.toast = (note, time.monotonic(), at)

    # -- the bottom type bar: hover, click, Ctrl+click --------------------------------
    # A type key is ("ext", extension) for one extension, ("none",) for extensionless
    # files, or ("other", top extensions) for every extension outside the bar's top N.

    def _bar_segment_at(self, p) -> tuple | None:
        """The (name, colour, bytes, x0, x1) type-bar segment under the point, or None
        (a few pixels of reach around the 12 px bar make it easy to hit)."""
        if not self.show_type_bar:
            return None
        x, y, w, h = self._type_bar_rect()
        if not (x - 2.0 <= p.x() <= x + w + 2.0 and y - 4.0 <= p.y() <= y + h + 4.0):
            return None
        for segment in self._type_bar_segments():
            if segment[3] - 0.5 <= p.x() <= segment[4] + 0.5:
                return segment
        return None

    def _bar_hover_name(self, p) -> str | None:
        segment = self._bar_segment_at(p)
        return segment[0] if segment is not None else None

    def _type_key_of(self, name: str) -> tuple:
        if name == "Other":
            top = tuple(ext for ext, _ in self._extension_totals()[0][:self.TYPE_BAR_TOP])
            return ("other", top)
        if name == "No ext":
            return ("none",)
        return ("ext", name[1:].lower())

    def _type_label(self, key: tuple) -> str:
        if key[0] == "other":
            return "other types"
        if key[0] == "none":
            return "no extension"
        return f".{key[1]}"

    def _type_pred(self, key: tuple) -> tuple[str, tuple]:
        """The snapshot-wide SQL predicate of the type (file_extension matches)."""
        if key[0] == "other":
            top = key[1]
            if not top:
                return "1 = 1", ()
            return "file_extension(name) NOT IN (%s)" % ",".join("?" * len(top)), top
        if key[0] == "none":
            return "file_extension(name) = ''", ()
        return "file_extension(name) = ?", (key[1],)

    @staticmethod
    def _type_match(ext: str, key: tuple) -> bool:
        if key[0] == "other":
            return ext not in key[1]
        if key[0] == "none":
            return ext == ""
        return ext == key[1]

    def _type_bytes_of(self, c: "Cloud", key: tuple) -> int:
        """Bytes of the type in one cloud: the loader's exact totals, or the shown
        dots while they are still loading."""
        if c.extension_bytes:
            return sum(n for ext, n in c.extension_bytes.items() if self._type_match(ext, key))
        total = 0
        for d in c.dots:
            if d.dust or d.gone:
                continue
            if self._type_match(theme.file_extension(d.name), key):
                total += d.size
        return total

    def _type_folder_in_view(self, key: tuple) -> int | None:
        """The id of the current view's folder cloud holding the most bytes of the
        type, or None when no shown folder has any (the whole snapshot is asked)."""
        best_id, best_bytes = None, 0
        for c in self.clouds:
            if c.kind != "dir" or c.id is None:
                continue
            nbytes = self._type_bytes_of(c, key)
            if nbytes > best_bytes:
                best_id, best_bytes = c.id, nbytes
        return best_id

    def _type_folder_in_snapshot(self, db: str, key: tuple) -> tuple[int, str] | None:
        """Worker thread: the (id, path) of the folder with the most bytes of the
        type in the whole snapshot (a fresh read-only connection, like the search
        worker uses)."""
        from duplitree.ui.cloud_loader import most_type_folder
        return most_type_folder(db, *self._type_pred(key))

    def _type_open_folder(self, path: str, at: QPointF) -> None:
        """Ctrl+click on a segment: open the folder at its snapshot-relative ``path``
        in the file manager (an error becomes a toast)."""
        abs_path = os.path.join(self.root_dir, path.replace("/", os.sep)) if path else self.root_dir
        self._open_path(abs_path, at)

    def _type_bar_click(self, segment: tuple, event) -> None:
        """One click on a type-bar segment: fly to the folder with the most bytes of
        that type (in the current view, else in the whole snapshot), open it, and
        pulse its files of that type.  Ctrl+click opens that folder in the file
        manager (an error becomes a toast)."""
        at = event.position()
        name = segment[0]
        if name == "Loading":
            self.toast = ("files still loading", time.monotonic(), at)
            return
        key = self._type_key_of(name)
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        target = self._type_folder_in_view(key)
        if target is not None:
            if ctrl:
                c = next((c for c in self.clouds if c.id == target), None)
                if c is not None:
                    self._type_open_folder(c.path, at)
            else:
                self._arm_type_pulse(key, target)
            return
        # The current view has no bytes of the type: ask the whole snapshot on the
        # worker thread, so the UI stays free while it runs.
        if self.loader is None:
            self.toast = ("no snapshot to search", time.monotonic(), at)
            return
        if self.type_lookup is not None:
            return      # one lookup at a time: the second click waits for the first
        self.type_lookup = (self.type_executor.submit(self._type_folder_in_snapshot, self.loader.db, key),
                            key, ctrl, at)

    def _open_settings(self) -> None:
        """Show the modal settings window and return to the event loop."""
        dialog = SettingsDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setModal(True)
        dialog.show()

    def _new_menu(self) -> QMenu:
        """A fresh popup menu in the view's look: Spleen 16 plus the themed
        stylesheet (a plain setFont loses against the app stylesheet)."""
        menu = QMenu(self)
        use_font(menu, 16)
        menu.setStyleSheet(menu_css())
        return menu

    def _corner_menu(self) -> QMenu:
        """Build the corner menu for the current view."""
        menu = self._new_menu()
        if self._on_open_folder is not None:
            menu.addAction("Open folder…", self._open_folder_picker)
        if self._home_visible():
            menu.addAction("Home", self._return_home)
        menu.addAction("Settings…", self._open_settings)
        menu.addAction("Exit", self.window().close)
        return menu

    def _open_corner_menu(self) -> None:
        """Show the corner menu below the mark, right-aligned to it."""
        menu = self._corner_menu()
        rect = self._menu_rect()
        pos = self.mapToGlobal(QPoint(int(rect.right()) - menu.sizeHint().width(),
                                      int(rect.bottom())))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(pos)

    def _toggle_help(self) -> None:
        """F1 / ?: the shortcut overlay, on or off."""
        self.help_open = not self.help_open

    def _close_help(self) -> None:
        self.help_open = False

    def _context_menu(self, event) -> bool:
        """Right click on a file, a duplicate link or a folder: copy and show actions.

        Returns False on empty space, where right click keeps zooming out.
        """
        at = event.position()
        dot = None
        if 0 <= self.hover_link < len(self.links):
            ci, di = self.links[self.hover_link][:2]
            dot = self.clouds[ci].dots[di]
        elif self.hover_dot is not None:
            ci, di = self.hover_dot
            d = self.clouds[ci].dots[di]
            dot = None if d.dust else d
        group = None
        if dot is None and self.hover_group is not None and self.hover_group[1] >= 0 \
                and self.show_subfolders:
            hc = self.clouds[self.hover_group[0]]
            if self.hover_group[1] < len(hc.groups):
                group = hc.groups[self.hover_group[1]]
        provisional_folder = False
        is_folder_target = False
        can_delete = False
        folder_rel = ""
        if dot is not None:
            name, path = dot.name, self._abs(dot)
            delete_kind, delete_rel, delete_size, delete_n = "file", dot.path, dot.size, 1
            can_delete = True
        elif group is not None:
            name, path = group.name.rsplit("/", 1)[-1], os.path.join(self.root_dir, group.path.replace("/", os.sep))
            delete_kind, delete_rel, delete_size, delete_n = "folder", group.path, group.bytes, group.files
            is_folder_target = True
            folder_rel = group.path
            can_delete = True
        elif 0 <= self.hover_cloud < len(self.clouds) and self.clouds[self.hover_cloud].kind == "dir":
            c = self.clouds[self.hover_cloud]
            provisional_folder = c.id is None or c.id < 0
            name, path = c.name, os.path.join(self.root_dir, c.path.replace("/", os.sep))
            delete_kind, delete_rel, delete_size, delete_n = "folder", c.path, c.bytes, c.files
            is_folder_target = True
            folder_rel = c.path
            can_delete = True
        elif 0 <= self.hover_cloud < len(self.clouds) and self.clouds[self.hover_cloud].kind == "loose":
            name = self.folder_name or self.root_label
            path = self._folder_abs()
            delete_kind, delete_rel, delete_size, delete_n = "folder", self.folder_path, self.total, self.total_files
            is_folder_target = True
            folder_rel = self.folder_path
            can_delete = False
        elif (0 <= getattr(self, "hover_ring", -1) < len(getattr(self, "_ring_clouds", ()))
              and self._ring_clouds[self.hover_ring].kind == "dir"):
            rc = self._ring_clouds[self.hover_ring]
            provisional_folder = rc.id is None or rc.id < 0
            name, path = rc.name, os.path.join(self.root_dir, rc.path.replace("/", os.sep))
            delete_kind, delete_rel, delete_size, delete_n = "folder", rc.path, rc.bytes, rc.files
            is_folder_target = True
            folder_rel = rc.path
            can_delete = True
        else:
            return False
        menu = self._new_menu()

        def add(label, fn):
            menu.addAction(label).triggered.connect(fn)

        # The open item leads the menu: files open in their program, folders in Explorer.
        if dot is not None:
            add("open file", lambda: self._open_path(path, at))
        else:
            add("open folder", lambda: self._open_path(path, at))
        add("copy name", lambda: self._clip(name, "name copied", at))
        add("copy path", lambda: self._clip(path, "path copied", at))
        if dot is not None:
            add("copy folder path", lambda: self._clip(os.path.dirname(path), "folder path copied", at))
            copies = self._copies_of(dot)
            if len(copies) > 1:
                menu.addSeparator()
                add(f"copy paths of all {len(copies)} copies", lambda: self._clip(
                    "\n".join(self._abs(d) for d, _ in copies) + "\n", f"{len(copies)} paths copied", at))
        menu.addSeparator()
        manager = platform.file_manager_name()
        if dot is not None:
            add(f"show in {manager}", lambda: platform.reveal_path(path))
        else:
            add(f"open in {manager}", lambda: platform.open_folder(path))
        ready = (not getattr(self, "live_scan", False)
                 and getattr(self, "loader", None) is not None
                 and not provisional_folder)
        if is_folder_target and ready:
            menu.addSeparator()
            add("Analyse folder …", lambda: self._start_analysis(folder_rel, at))
        menu.addSeparator()
        # "Move to folder …" relocates the item into a folder the picker chose
        # inside the scan root.  "Delete…" moves the item to the volume's
        # Duplitree bin through the plan executor (journal + undo, never a hard
        # delete; Ctrl+Z undoes it), or to the OS trash when the settings send
        # deletions there.  While the scan is still streaming no snapshot is
        # bound and the clouds carry only provisional sizes: a delete could
        # move a real folder the scanner is still reading, so the actions are
        # omitted (open and copy stay).
        if can_delete and ready:
            add("Move to folder …", lambda: self._start_move(delete_kind, delete_rel, delete_size, at))
            add("Delete…", lambda: self._start_delete(delete_kind, delete_rel, delete_size, delete_n, at))
        add("Settings…", self._open_settings)
        menu.exec(event.globalPosition().toPoint())
        return True

    def leaveEvent(self, event) -> None:
        self.mouse = None
        self._mouse_dirty = False
        self.hover_cloud, self.hover_ring, self.hover_dot = -1, -1, None
        self.hover_link, self.hover_group = -1, None
        self.hover_bar = None
        self.hover_menu = False
        self.focus = None      # the focused cell glides home and settles (F13)
        self.update()

    def keyPressEvent(self, event) -> None:
        """The view's keyboard bindings, dispatched from the one table in
        ``shortcuts.BINDINGS`` - the same table the help overlay lists - so
        the overlay and the keys can never drift apart.  Esc takes the open
        search field first, then the help overlay, then the pinned panel,
        and only then zooms out.  While the search field is open it owns
        the keystrokes; otherwise Ctrl+F, "/" or the first plain typed
        letter opens it.
        """
        action = shortcuts.action_for(event)
        if self.search_open:
            if self._search_key(event):
                self.update()
                return
        elif action == "search":
            self._search_open()      # keeps the previous term and its rows
            self.update()
            return
        if action == "help":
            self._toggle_help()
        elif action == "escape":
            if self.help_open:
                self._close_help()
            elif self.panel is not None:
                self._close_panel()
            elif self._analysis_job is not None:
                self._cancel_analysis()
            else:
                self.go_up()
        elif action == "up":
            self.go_up()
        elif action == "home":
            self._return_home()
        elif action == "down":
            self.go_down()
        elif action == "back":
            self.go_back()
        elif action == "forward":
            self.go_forward()
        elif action == "motion":
            self.motion = not self.motion
        elif action == "look":
            self._set_look("mono" if self.look == "colour" else "colour")
            self._persist_feature(shortcuts.LOOK_KEY, self.look,
                                  "mono look on" if self.look == "mono"
                                  else "colour look on")
        elif action == "dupes":
            self.show_dupes = not self.show_dupes
            self._rebuild_dupes()
            self._persist_feature(shortcuts.SHOW_DUPES_KEY, self.show_dupes,
                                  "duplicate links off" if not self.show_dupes
                                  else "duplicate links on")
        elif action == "type_bar":
            self.show_type_bar = not self.show_type_bar
            if not self.show_type_bar:
                self.hover_bar = None      # the bar is gone: its tooltip is stale
            self._persist_feature(shortcuts.SHOW_TYPE_BAR_KEY, self.show_type_bar,
                                  "file-type bar off" if not self.show_type_bar
                                  else "file-type bar on")
        elif action == "open_bin":
            self._open_bin_view()
        elif action == "analyse":
            self._start_analysis()
        elif action == "undo":
            self._undo_last_removal()
        elif action == "settings":
            self._open_settings()
        elif action == "fullscreen":
            win = self.window()
            win.showNormal() if win.isFullScreen() else win.showFullScreen()
        elif action == "quit":
            self.window().close()
        else:
            # A plain typed letter with the view focused and nothing else open
            # (no overlay, no panel, no search): the search field opens on it,
            # like the first letter in Everything's search box.
            text = event.text()
            if (action is None and not self.help_open and self.panel is None
                    and text and len(text) == 1 and text.isprintable() and not text.isspace()):
                self._search_open(text)
                self.update()
                return
        self.update()      # e.g. closing the panel or toggling the motion must paint on a static scene (F13)
