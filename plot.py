import sys
import os
import copy
import fnmatch
import re
import pandas as pd
import numpy as np

# PyQt6 核心组件
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QTreeWidget, QTreeWidgetItem, QSplitter, QFileDialog, QMenu, 
    QInputDialog, QDialog, QLabel, QLineEdit, QDialogButtonBox, 
    QFormLayout, QCheckBox, QMessageBox, QAbstractItemView, QToolBar,
    QStyle, QTabWidget, QTabBar, QColorDialog, QPushButton
)
from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QAction, QKeySequence, QIcon, QColor

# Matplotlib 绘图组件
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

# ==============================================================================
# 1. 数据模型层 (Model) - 保持不变
# ==============================================================================
class OpenSimFile:
    def __init__(self, filepath):
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self.header_lines = []
        self.data = None
        self.time_col_name = 'time' 
        self.load_file()

    def load_file(self):
        try:
            with open(self.filepath, 'r') as f:
                lines = f.readlines()
        except Exception: return

        header_end_idx = 0
        for i, line in enumerate(lines):
            if 'endheader' in line: 
                header_end_idx = i + 1
                break
            if 'time' in line.lower() and '=' not in line:
                header_end_idx = i
                break
        self.header_lines = lines[:header_end_idx]
        try:
            self.data = pd.read_csv(self.filepath, skiprows=header_end_idx, sep='\t')
            if self.data.shape[1] < 2:
                self.data = pd.read_csv(self.filepath, skiprows=header_end_idx, delim_whitespace=True)
        except Exception: return

        for col in self.data.columns:
            if col.lower() == 'time':
                self.time_col_name = col
                break

    def get_snapshot(self):
        return {
            'data': self.data.copy(deep=True),
            'header': copy.deepcopy(self.header_lines),
            'time_col': self.time_col_name
        }

    def restore_snapshot(self, snapshot):
        self.data = snapshot['data']
        self.header_lines = snapshot['header']
        self.time_col_name = snapshot['time_col']

    def get_column_data(self, col_name, zero_align=False):
        if self.data is None or col_name not in self.data.columns: return None, None
        t = self.data[self.time_col_name].values
        y = self.data[col_name].values
        if zero_align and len(t) > 0: t = t - t[0]
        return t, y

    def rename_column(self, old, new):
        if old in self.data.columns:
            self.data.rename(columns={old: new}, inplace=True)
            return True
        return False

    def delete_column(self, col):
        if col in self.data.columns:
            self.data.drop(columns=[col], inplace=True)
            return True
        return False

    def crop_data(self, s, e, align):
        if self.data is None: return
        mask = (self.data[self.time_col_name] >= s) & (self.data[self.time_col_name] <= e)
        self.data = self.data.loc[mask].copy()
        if align and not self.data.empty:
            self.data[self.time_col_name] -= self.data[self.time_col_name].iloc[0]

    def save_file(self, new_path):
        if self.data is None:
            return

        new_header = []
        for line in self.header_lines:
            if 'nRows=' in line:
                new_header.append(f'nRows={len(self.data)}\n')
            elif 'nColumns=' in line:
                new_header.append(f'nColumns={len(self.data.columns)}\n')
            else:
                new_header.append(line)

        if new_header and not new_header[-1].endswith('\n'):
            new_header[-1] += '\n'

        try:
            with open(new_path, 'w', encoding='utf-8') as f:
                f.writelines(new_header)

            # Pandas 2.0+ uses lineterminator (no underscore)
            self.data.to_csv(
                new_path,
                mode='a',
                sep='\t',
                index=False,
                float_format='%.6f',
                lineterminator='\n'
            )
            print(f"Saved: {new_path}")
        except TypeError:
            # Fallback for older pandas versions
            try:
                self.data.to_csv(
                    new_path,
                    mode='a',
                    sep='\t',
                    index=False,
                    float_format='%.6f',
                    line_terminator='\n'
                )
                print(f"Saved: {new_path}")
            except Exception as e:
                print(f"Save failed (legacy pandas): {e}")
        except Exception as e:
            print(f"Save Error: {e}")

# ==============================================================================
# 2. 视图组件：单个标签页 (Tab)
# ==============================================================================
class PlotTab(QWidget):
    """代表右侧的一个标签页，包含自己的 Canvas, Toolbar 和 勾选状态记录"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        
        # 绘图区域
        self.figure = Figure(figsize=(5, 4), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)
        self.toolbar = NavigationToolbar(self.canvas, self)
        
        # Bottom controls
        ctrl_layout = QHBoxLayout()
        self.chk_align_zero = QCheckBox("Align Time to 0 (Visual Only)")
        self.chk_show_sd = QCheckBox("Show SD band (avg)")
        ctrl_layout.addWidget(self.chk_align_zero)
        ctrl_layout.addWidget(self.chk_show_sd)
        ctrl_layout.addStretch()

        self.layout.addWidget(self.toolbar)
        self.layout.addWidget(self.canvas)
        self.layout.addLayout(ctrl_layout)

        # Per-tab checked columns and plot styles
        self.checked_items = set()
        # key -> {"label": str|None, "color": str|None}
        self.series_styles = {}

# ==============================================================================
# 3. Tree Widget with Group Drag/Drop
# ==============================================================================
class GroupTreeWidget(QTreeWidget):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)

    def dropEvent(self, event):
        if self.editor.handle_tree_drop(event):
            event.accept()
            return
        super().dropEvent(event)

# ==============================================================================
# 4. 主窗口控制器
# ==============================================================================
class OpenSimEditor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OpenSim Multi-Tab Editor")
        self.resize(1400, 900)
        self.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), "icon.png")))
        
        self.files = {} # 全局文件数据
        self.undo_stack = []
        self.redo_stack = []

        # Grouping (file -> group) and group metadata
        self.groups = {}  # group_id -> {"name": str, "files": [filepath, ...]}
        self.file_group = {}  # filepath -> group_id
        self.next_group_id = 1

        # 标志位：防止代码修改 Tree 时触发信号
        self.is_updating_tree = False 

        # 绘图防抖
        self.plot_timer = QTimer()
        self.plot_timer.setSingleShot(True)
        self.plot_timer.setInterval(150)
        self.plot_timer.timeout.connect(self.real_update_plot)

        self._init_ui()
        self._update_history_buttons()

    def _init_ui(self):
        # --- Toolbar ---
        toolbar = QToolBar()
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(toolbar)

        self.act_undo = QAction(self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowBack), "Undo", self)
        self.act_undo.setShortcut("Ctrl+Z")
        self.act_undo.triggered.connect(self.undo)
        toolbar.addAction(self.act_undo)

        self.act_redo = QAction(self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowForward), "Redo", self)
        self.act_redo.setShortcut("Ctrl+Shift+Z")
        self.act_redo.triggered.connect(self.redo)
        toolbar.addAction(self.act_redo)
        
        toolbar.addSeparator()
        act_load = QAction(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton), "Load File", self)
        act_load.triggered.connect(self.load_file_dialog)
        toolbar.addAction(act_load)

        act_add_tab = QAction(self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogNewFolder), "Add Plot Tab", self)
        act_add_tab.triggered.connect(self.add_new_tab)
        toolbar.addAction(act_add_tab)

        # --- Main Layout ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # Left: Tree
        self.tree = GroupTreeWidget(self)
        self.tree.setHeaderLabel("Files")
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.itemChanged.connect(self.on_tree_item_changed)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.open_context_menu)
        splitter.addWidget(self.tree)

        # Right: Tab Widget
        self.tab_widget = QTabWidget()
        self.tab_widget.setTabsClosable(True)
        self.tab_widget.tabCloseRequested.connect(self.close_tab)
        self.tab_widget.currentChanged.connect(self.on_tab_changed) # 切换标签页事件
        splitter.addWidget(self.tab_widget)
        splitter.setStretchFactor(1, 4)

        # 默认添加一个标签页
        self.add_new_tab()

    # ==========================================================================
    # Tab 管理逻辑 (核心)
    # ==========================================================================
    
    def add_new_tab(self):
        tab = PlotTab()
        # 连接 Tab 内部控件信号
        tab.chk_align_zero.stateChanged.connect(self.trigger_plot_update)
        tab.chk_show_sd.stateChanged.connect(self.trigger_plot_update)
        
        idx = self.tab_widget.addTab(tab, f"Plot {self.tab_widget.count() + 1}")
        self.tab_widget.setCurrentIndex(idx)

    def close_tab(self, index):
        if self.tab_widget.count() > 1:
            self.tab_widget.removeTab(index)
        else:
            self.statusBar().showMessage("At least one tab must remain.", 2000)

    def on_tab_changed(self, index):
        """当用户切换标签页时，需要把左侧 Tree 的勾选状态恢复成当前 Tab 的状态"""
        if index == -1: return
        
        current_tab = self.tab_widget.widget(index)
        if not current_tab: return

        # 暂停信号，防止 update_tree_visuals 触发 itemChanged 导致数据死循环
        self.is_updating_tree = True
        self.update_tree_visuals(current_tab.checked_items)
        self.is_updating_tree = False
        
        # 刷新状态栏
        self.statusBar().showMessage(f"Switched to {self.tab_widget.tabText(index)}")

    def update_tree_visuals(self, checked_set):
        """Sync tree checkboxes from checked_set (set of (filepath, col))."""
        def update_file_item(file_item, filepath):
            all_checked = True
            any_checked = False
            for j in range(file_item.childCount()):
                col_item = file_item.child(j)
                if self._item_kind(col_item) != "col":
                    continue
                _, col = self._item_col_data(col_item)
                key = (filepath, col)
                if key in checked_set:
                    col_item.setCheckState(0, Qt.CheckState.Checked)
                    any_checked = True
                else:
                    col_item.setCheckState(0, Qt.CheckState.Unchecked)
                    all_checked = False

            if file_item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                if all_checked and file_item.childCount() > 0:
                    file_item.setCheckState(0, Qt.CheckState.Checked)
                elif any_checked:
                    file_item.setCheckState(0, Qt.CheckState.PartiallyChecked)
                else:
                    file_item.setCheckState(0, Qt.CheckState.Unchecked)

        for file_item, filepath, _ in self._iter_file_items():
            update_file_item(file_item, filepath)

    def _iter_tabs(self):
        for i in range(self.tab_widget.count()):
            tab = self.tab_widget.widget(i)
            if tab:
                yield tab

    def _sync_tabs_remove(self, filepath, cols):
        if not cols:
            return
        cols_set = set(cols)
        for tab in self._iter_tabs():
            tab.checked_items = {
                x for x in tab.checked_items
                if not (x[0] == filepath and x[1] in cols_set)
            }

    def _sync_tabs_rename(self, filepath, rename_map):
        if not rename_map:
            return
        for tab in self._iter_tabs():
            updated = set()
            changed = False
            for fp, col in tab.checked_items:
                if fp == filepath and col in rename_map:
                    updated.add((fp, rename_map[col]))
                    changed = True
                else:
                    updated.add((fp, col))
            if changed:
                tab.checked_items = updated

    def _prune_tabs_for_file(self, filepath):
        if filepath not in self.files:
            return
        valid_cols = set(self.files[filepath].data.columns)
        valid_cols.discard(self.files[filepath].time_col_name)
        for tab in self._iter_tabs():
            tab.checked_items = {
                x for x in tab.checked_items
                if x[0] != filepath or x[1] in valid_cols
            }

    def _refresh_tree_checks(self):
        current_tab = self.tab_widget.currentWidget()
        if not current_tab:
            return
        self.is_updating_tree = True
        self.update_tree_visuals(current_tab.checked_items)
        self.is_updating_tree = False

    def _rebuild_checked_items(self, tab):
        tab.checked_items.clear()
        for col_item, filepath, col in self._iter_column_items():
            if col_item.checkState(0) == Qt.CheckState.Checked:
                tab.checked_items.add((filepath, col))

    # ==========================================================================
    # Tree helpers and grouping
    # ==========================================================================

    def _item_kind(self, item):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and data:
            if data[0] in ("group", "file", "col"):
                return data[0]
        return None

    def _item_group_id(self, item):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and len(data) >= 2 and data[0] == "group":
            return data[1]
        return None

    def _item_file_path(self, item):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and len(data) >= 2 and data[0] == "file":
            return data[1]
        return None

    def _item_col_data(self, item):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and len(data) >= 3 and data[0] == "col":
            return data[1], data[2]
        return None, None

    def _iter_file_items(self):
        root = self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            top = root.child(i)
            kind = self._item_kind(top)
            if kind == "group":
                for j in range(top.childCount()):
                    file_item = top.child(j)
                    if self._item_kind(file_item) == "file":
                        yield file_item, self._item_file_path(file_item), top
            elif kind == "file":
                yield top, self._item_file_path(top), None

    def _iter_column_items(self):
        for file_item, filepath, _ in self._iter_file_items():
            for j in range(file_item.childCount()):
                col_item = file_item.child(j)
                if self._item_kind(col_item) == "col":
                    _, col = self._item_col_data(col_item)
                    yield col_item, filepath, col

    def _find_file_item(self, filepath):
        for file_item, fp, _ in self._iter_file_items():
            if fp == filepath:
                return file_item
        return None

    def _find_group_item(self, group_id):
        root = self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            top = root.child(i)
            if self._item_kind(top) == "group":
                if self._item_group_id(top) == group_id:
                    return top
        return None

    def _files_compatible(self, a, b):
        if a not in self.files or b not in self.files:
            return False
        fa = self.files[a]
        fb = self.files[b]
        if list(fa.data.columns) != list(fb.data.columns):
            return False
        if len(fa.data) != len(fb.data):
            return False
        ta = fa.data[fa.time_col_name].to_numpy()
        tb = fb.data[fb.time_col_name].to_numpy()
        return np.allclose(ta, tb, rtol=1e-6, atol=1e-8)

    def _check_group_compatibility(self, filepaths):
        if not filepaths:
            return False
        ref = filepaths[0]
        for fp in filepaths[1:]:
            if not self._files_compatible(ref, fp):
                return False
        return True

    def _create_group_item(self, group_id, name):
        group_item = QTreeWidgetItem(self.tree)
        group_item.setText(0, name)
        group_item.setData(0, Qt.ItemDataRole.UserRole, ("group", group_id))
        group_item.setFlags(group_item.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsDropEnabled)
        group_item.setExpanded(True)
        return group_item

    def _add_file_to_group(self, group_id, filepath):
        if group_id not in self.groups:
            return
        group = self.groups[group_id]
        if filepath in group["files"]:
            return
        group["files"].append(filepath)
        self.file_group[filepath] = group_id

        group_item = self._find_group_item(group_id)
        if not group_item:
            group_item = self._create_group_item(group_id, group["name"])

        file_item = self._find_file_item(filepath)
        if file_item:
            parent = file_item.parent()
            if parent:
                parent.removeChild(file_item)
            else:
                idx = self.tree.indexOfTopLevelItem(file_item)
                if idx != -1:
                    self.tree.takeTopLevelItem(idx)
            group_item.addChild(file_item)

    def _ungroup(self, group_id):
        group = self.groups.get(group_id)
        if not group:
            return
        group_item = self._find_group_item(group_id)
        files = list(group["files"])
        for fp in files:
            self.file_group.pop(fp, None)
        if group_item:
            while group_item.childCount() > 0:
                child = group_item.takeChild(0)
                self.tree.addTopLevelItem(child)
        if group_item:
            idx = self.tree.indexOfTopLevelItem(group_item)
            if idx != -1:
                self.tree.takeTopLevelItem(idx)
        self.groups.pop(group_id, None)
        self._refresh_tree_checks()
        self.trigger_plot_update()

    def _remove_file_from_group(self, filepath):
        group_id = self.file_group.pop(filepath, None)
        if not group_id:
            return
        group = self.groups.get(group_id)
        if not group:
            return
        if filepath in group["files"]:
            group["files"].remove(filepath)
        if len(group["files"]) < 2:
            self._ungroup(group_id)

    def _set_group_column_state(self, group_id, col, state, exclude_path=None):
        group = self.groups.get(group_id)
        if not group:
            return
        for fp in group["files"]:
            if exclude_path and fp == exclude_path:
                continue
            file_item = self._find_file_item(fp)
            if not file_item:
                continue
            for j in range(file_item.childCount()):
                col_item = file_item.child(j)
                if self._item_kind(col_item) != "col":
                    continue
                _, c = self._item_col_data(col_item)
                if c == col:
                    col_item.setCheckState(0, state)
                    break

    def _sync_group_checks(self, group_id):
        group = self.groups.get(group_id)
        if not group:
            return

        checked_cols = set()
        for fp in group["files"]:
            file_item = self._find_file_item(fp)
            if not file_item:
                continue
            for j in range(file_item.childCount()):
                col_item = file_item.child(j)
                if self._item_kind(col_item) != "col":
                    continue
                _, col = self._item_col_data(col_item)
                if col_item.checkState(0) == Qt.CheckState.Checked:
                    checked_cols.add(col)

        for fp in group["files"]:
            file_item = self._find_file_item(fp)
            if not file_item:
                continue
            for j in range(file_item.childCount()):
                col_item = file_item.child(j)
                if self._item_kind(col_item) != "col":
                    continue
                _, col = self._item_col_data(col_item)
                state = Qt.CheckState.Checked if col in checked_cols else Qt.CheckState.Unchecked
                col_item.setCheckState(0, state)

    def _ensure_not_grouped(self, filepath):
        if filepath in self.file_group:
            QMessageBox.warning(
                self,
                "Grouped File",
                "This file is in a group. Ungroup it before editing columns or time range.",
            )
            return False
        return True

    def handle_tree_drop(self, event):
        target = self.tree.itemAt(event.position().toPoint())
        if not target:
            return False

        dragged = self.tree.selectedItems()
        if len(dragged) != 1:
            return False
        src_item = dragged[0]
        if src_item is target:
            return True

        if self._item_kind(src_item) != "file":
            return False

        src_path = self._item_file_path(src_item)
        if not src_path:
            return False

        target_kind = self._item_kind(target)
        target_gid = None
        target_path = None
        if target_kind == "file":
            target_path = self._item_file_path(target)
            target_gid = self.file_group.get(target_path)
        elif target_kind == "group":
            target_gid = self._item_group_id(target)
        else:
            return False

        src_gid = self.file_group.get(src_path)
        if target_gid and src_gid == target_gid:
            return True

        combined = []
        if target_gid and target_gid in self.groups:
            combined += self.groups[target_gid]["files"]
        elif target_path:
            combined.append(target_path)

        if src_gid and src_gid in self.groups:
            for fp in self.groups[src_gid]["files"]:
                if fp not in combined:
                    combined.append(fp)
        else:
            if src_path not in combined:
                combined.append(src_path)

        if not self._check_group_compatibility(combined):
            QMessageBox.warning(
                self,
                "Incompatible Files",
                "Cannot group files: time series length or column headers differ.",
            )
            return True

        self.is_updating_tree = True
        final_gid = None
        if target_gid:
            # Add/merge into target group
            final_gid = target_gid
            if src_gid and src_gid != target_gid:
                for fp in list(self.groups[src_gid]["files"]):
                    self._add_file_to_group(target_gid, fp)
                self.groups.pop(src_gid, None)
                src_group_item = self._find_group_item(src_gid)
                if src_group_item:
                    idx = self.tree.indexOfTopLevelItem(src_group_item)
                    if idx != -1:
                        self.tree.takeTopLevelItem(idx)
            else:
                self._add_file_to_group(target_gid, src_path)
        else:
            # No target group, create or extend source group
            if src_gid:
                final_gid = src_gid
                self._add_file_to_group(src_gid, target_path)
            else:
                group_id = f"group_{self.next_group_id}"
                name = f"Group {self.next_group_id}"
                self.next_group_id += 1
                self.groups[group_id] = {"name": name, "files": []}
                self._create_group_item(group_id, name)
                self._add_file_to_group(group_id, src_path)
                self._add_file_to_group(group_id, target_path)
                final_gid = group_id
        if final_gid:
            self._sync_group_checks(final_gid)
        self.is_updating_tree = False

        current_tab = self.tab_widget.currentWidget()
        if current_tab:
            self._rebuild_checked_items(current_tab)
        self._refresh_tree_checks()
        self.trigger_plot_update()
        return True

    # ==========================================================================
    # 交互逻辑 (Tree <-> Tab)
    # ==========================================================================

    def on_tree_item_changed(self, item, column):
        """Handle checkbox changes in the tree."""
        if self.is_updating_tree:
            return
        current_tab = self.tab_widget.currentWidget()
        if not current_tab:
            return

        kind = self._item_kind(item)
        self.is_updating_tree = True

        if kind == "file":
            state = item.checkState(0)
            filepath = self._item_file_path(item)
            for j in range(item.childCount()):
                col_item = item.child(j)
                if self._item_kind(col_item) != "col":
                    continue
                col_item.setCheckState(0, state)
                if filepath and filepath in self.file_group:
                    _, col = self._item_col_data(col_item)
                    self._set_group_column_state(self.file_group[filepath], col, state, exclude_path=filepath)

        elif kind == "col":
            filepath, col = self._item_col_data(item)
            if filepath and filepath in self.file_group:
                self._set_group_column_state(
                    self.file_group[filepath],
                    col,
                    item.checkState(0),
                    exclude_path=filepath,
                )

        self.is_updating_tree = False

        # Rebuild checked_items from tree
        current_tab.checked_items.clear()
        for col_item, filepath, col in self._iter_column_items():
            if col_item.checkState(0) == Qt.CheckState.Checked:
                current_tab.checked_items.add((filepath, col))

        self._refresh_tree_checks()
        self.trigger_plot_update()

    def trigger_plot_update(self):
        self.plot_timer.start()

    def real_update_plot(self):
        """Render only the active tab."""
        tab = self.tab_widget.currentWidget()
        if not tab:
            return

        tab.axes.clear()
        has_plot = False
        align = tab.chk_align_zero.isChecked()
        show_sd = tab.chk_show_sd.isChecked()

        plot_list = list(tab.checked_items)
        seen = set()

        def get_style(key, default_label):
            style = tab.series_styles.get(key, {})
            label = style.get("label") or default_label
            color = style.get("color") or None
            return label, color

        for filepath, col in plot_list:
            if len(seen) >= 50:
                break

            gid = self.file_group.get(filepath)
            if gid:
                series_key = ("group", gid, col)
                if series_key in seen:
                    continue
                seen.add(series_key)

                group = self.groups.get(gid)
                if not group:
                    continue
                files = [fp for fp in group["files"] if fp in self.files]
                if not files:
                    continue

                ys = []
                t = None
                ok = True
                for fp in files:
                    obj = self.files[fp]
                    if col not in obj.data.columns:
                        ok = False
                        break
                    t, y = obj.get_column_data(col, zero_align=align)
                    if t is None or len(t) == 0:
                        ok = False
                        break
                    ys.append(y)
                if not ok:
                    continue

                y_stack = np.vstack(ys)
                mean = y_stack.mean(axis=0)
                sd = y_stack.std(axis=0, ddof=0)

                step = 1 if len(t) < 3000 else max(1, len(t) // 2000)
                t_plot = t[::step]
                mean_plot = mean[::step]
                sd_plot = sd[::step]

                group_name = group.get("name", "Group")
                default_label = f"[{group_name}] {col} (avg)"
                label, color = get_style(series_key, default_label)
                line, = tab.axes.plot(t_plot, mean_plot, label=label, lw=1.5, color=color)
                if show_sd:
                    tab.axes.fill_between(
                        t_plot,
                        mean_plot - sd_plot,
                        mean_plot + sd_plot,
                        color=line.get_color(),
                        alpha=0.2,
                    )
                has_plot = True
            else:
                if filepath not in self.files:
                    continue
                series_key = ("file", filepath, col)
                if series_key in seen:
                    continue
                seen.add(series_key)

                obj = self.files[filepath]
                if col not in obj.data.columns:
                    continue

                t, y = obj.get_column_data(col, zero_align=align)
                if t is None or len(t) == 0:
                    continue

                step = 1 if len(t) < 3000 else max(1, len(t) // 2000)
                default_label = f"[{obj.filename}] {col}"
                label, color = get_style(series_key, default_label)
                tab.axes.plot(t[::step], y[::step], label=label, lw=1.5, color=color)
                has_plot = True

        tab.axes.set_xlabel("Time (s)")
        tab.axes.grid(True, linestyle='--', alpha=0.5)

        if has_plot:
            tab.axes.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
                            fancybox=True, shadow=False, ncol=3, fontsize='small')
            tab.figure.subplots_adjust(bottom=0.25)
        else:
            tab.figure.subplots_adjust(bottom=0.15)

        tab.canvas.draw()

    # ==========================================================================
    # 文件管理与 Undo/Redo (适配多 Tab)
    # ==========================================================================
    
    def load_file_dialog(self):
        fnames, _ = QFileDialog.getOpenFileNames(self, "Load", "", "OpenSim (*.mot *.sto)")
        if fnames:
            for f in fnames:
                if f not in self.files: self.add_file_node(f)

    def add_file_node(self, filepath):
        osim = OpenSimFile(filepath)
        if osim.data is None: return
        self.files[filepath] = osim

        # 添加到 Tree (UI)
        root = QTreeWidgetItem(self.tree)
        root.setText(0, osim.filename)
        root.setData(0, Qt.ItemDataRole.UserRole, ("file", filepath))
        root.setFlags(
            root.flags()
            | Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsDragEnabled
            | Qt.ItemFlag.ItemIsDropEnabled
        )
        root.setCheckState(0, Qt.CheckState.Unchecked)

        for col in osim.data.columns:
            if col == osim.time_col_name: continue
            child = QTreeWidgetItem(root)
            child.setText(0, col)
            child.setFlags(child.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            child.setCheckState(0, Qt.CheckState.Unchecked)
            child.setData(0, Qt.ItemDataRole.UserRole, ("col", filepath, col))
        
        root.setExpanded(True)

    def unload_file(self, item, filepath):
        """Remove a file from UI and memory (and update groups)."""
        res = QMessageBox.question(
            self,
            "Remove",
            f"Remove {os.path.basename(filepath)}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if res != QMessageBox.StandardButton.Yes:
            return

        if filepath in self.files:
            del self.files[filepath]

        parent = item.parent()
        if parent:
            parent.removeChild(item)
        else:
            idx = self.tree.indexOfTopLevelItem(item)
            if idx != -1:
                self.tree.takeTopLevelItem(idx)

        self._remove_file_from_group(filepath)

        for i in range(self.tab_widget.count()):
            tab = self.tab_widget.widget(i)
            tab.checked_items = {x for x in tab.checked_items if x[0] != filepath}

        self.trigger_plot_update()

    # --- Undo/Redo ---
    def push_undo_state(self, filepath):
        if filepath not in self.files: return
        state = {'filepath': filepath, 'snapshot': self.files[filepath].get_snapshot()}
        self.undo_stack.append(state)
        self.redo_stack.clear()
        if len(self.undo_stack) > 20: self.undo_stack.pop(0)
        self._update_history_buttons()

    def undo(self):
        if not self.undo_stack: return
        prev = self.undo_stack.pop()
        self._restore(prev, self.redo_stack)

    def redo(self):
        if not self.redo_stack: return
        nxt = self.redo_stack.pop()
        self._restore(nxt, self.undo_stack)

    def _restore(self, state, target_stack):
        fp = state['filepath']
        if fp not in self.files: return
        
        # Save current to target stack
        curr = {'filepath': fp, 'snapshot': self.files[fp].get_snapshot()}
        target_stack.append(curr)
        
        # Restore
        self.files[fp].restore_snapshot(state['snapshot'])
        self._prune_tabs_for_file(fp)
        self.refresh_tree_node(fp) # 刷新 Tree 结构
        
        # 刷新当前 Tab 状态 (因为列名可能变了，需要重新匹配 checked_items)
        # 注意：这里有个潜在的小问题，如果列名变了，Tab里的旧列名记录就失效了。
        # 简单起见，这里只刷新图表，用户可能需要重新勾选
        self.trigger_plot_update()
        self._update_history_buttons()

    def _update_history_buttons(self):
        self.act_undo.setEnabled(bool(self.undo_stack))
        self.act_redo.setEnabled(bool(self.redo_stack))

    def refresh_tree_node(self, filepath):
        """Rebuild column nodes for a file item (after undo/redo)."""
        target = self._find_file_item(filepath)
        if not target:
            return

        is_exp = target.isExpanded()
        self.is_updating_tree = True
        target.takeChildren()

        file_obj = self.files[filepath]
        current_tab = self.tab_widget.currentWidget()

        for col in file_obj.data.columns:
            if col == file_obj.time_col_name:
                continue
            child = QTreeWidgetItem(target)
            child.setText(0, col)
            child.setFlags(child.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            child.setData(0, Qt.ItemDataRole.UserRole, ("col", filepath, col))

            if current_tab and (filepath, col) in current_tab.checked_items:
                child.setCheckState(0, Qt.CheckState.Checked)
            else:
                child.setCheckState(0, Qt.CheckState.Unchecked)

        target.setExpanded(is_exp)
        self.is_updating_tree = False

    # --- Context Menu (功能保持不变) ---
    # --- Context Menu ---
    def open_context_menu(self, pos):
        sel = self.tree.selectedItems()
        if not sel:
            return
        menu = QMenu()

        if len(sel) == 1:
            item = sel[0]
            kind = self._item_kind(item)

            if kind == "group":
                gid = self._item_group_id(item)
                menu.addAction("Rename Group...", lambda: self.rename_group(gid))
                menu.addAction("Ungroup", lambda: self._ungroup(gid))

            elif kind == "file":
                path = self._item_file_path(item)
                menu.addAction("Advanced Delete...", lambda: self.dlg_adv_del(item, path))
                menu.addAction("Advanced Rename...", lambda: self.dlg_adv_ren(item, path))
                menu.addSeparator()
                menu.addAction("Crop...", lambda: self.dlg_crop(path))
                menu.addAction("Save As...", lambda: self.dlg_save(path))
                menu.addSeparator()
                menu.addAction(
                    self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCloseButton),
                    "Unload",
                    lambda: self.unload_file(item, path),
                )

            elif kind == "col":
                path, col = self._item_col_data(item)
                menu.addAction(f"Rename '{col}'", lambda: self.ren_one(item, path, col))
                menu.addAction(f"Delete '{col}'", lambda: self.del_items([item]))
                menu.addSeparator()
                menu.addAction("Edit Label/Color...", lambda: self.dlg_edit_style(path, col))

        elif len(sel) > 1:
            cols = [i for i in sel if self._item_kind(i) == "col"]
            if cols:
                menu.addAction(f"Delete {len(cols)} Columns", lambda: self.del_items(cols))

        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def del_items(self, items):
        groups = {}
        grouped_paths = set()
        for it in items:
            if self._item_kind(it) != "col":
                continue
            p, c = self._item_col_data(it)
            if not p:
                continue
            if p in self.file_group:
                grouped_paths.add(p)
            groups.setdefault(p, []).append((it, c))

        if grouped_paths:
            QMessageBox.warning(
                self,
                "Grouped File",
                "This file is in a group. Ungroup it before deleting columns.",
            )
            return

        if not groups:
            return

        total = sum(len(v) for v in groups.values())
        if QMessageBox.question(
            self,
            "Delete",
            f"Delete {total} columns?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        self.is_updating_tree = True
        removed_by_file = {}
        for p, pairs in groups.items():
            self.push_undo_state(p)
            removed_cols = []
            for it, c in pairs:
                if self.files[p].delete_column(c):
                    it.parent().removeChild(it)
                    removed_cols.append(c)
            if removed_cols:
                removed_by_file[p] = removed_cols
        self.is_updating_tree = False

        for p, cols in removed_by_file.items():
            self._sync_tabs_remove(p, cols)

        self._refresh_tree_checks()
        self.trigger_plot_update()

    def ren_one(self, item, path, old):
        if not self._ensure_not_grouped(path):
            return
        new, ok = QInputDialog.getText(self, "Rename", "New:", text=old)
        if ok and new and new != old:
            self.push_undo_state(path)
            if self.files[path].rename_column(old, new):
                item.setText(0, new)
                item.setData(0, Qt.ItemDataRole.UserRole, ("col", path, new))

                self._sync_tabs_rename(path, {old: new})
                self._refresh_tree_checks()
                self.trigger_plot_update()

    def dlg_save(self, path):
        default = path.replace(".mot", "_edit.mot").replace(".sto", "_edit.sto")
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save As",
            default,
            "OpenSim Files (*.mot *.sto)",
        )
        if save_path:
            self.files[path].save_file(save_path)
            QMessageBox.information(self, "Saved", f"Saved to:\n{save_path}")

    def rename_group(self, group_id):
        if not group_id or group_id not in self.groups:
            return
        current = self.groups[group_id]["name"]
        new, ok = QInputDialog.getText(self, "Rename Group", "Group name:", text=current)
        if ok and new and new != current:
            self.groups[group_id]["name"] = new
            item = self._find_group_item(group_id)
            if item:
                item.setText(0, new)
            self.trigger_plot_update()

    def dlg_edit_style(self, filepath, col):
        tab = self.tab_widget.currentWidget()
        if not tab:
            return

        gid = self.file_group.get(filepath)
        if gid and gid in self.groups:
            key = ("group", gid, col)
            group_name = self.groups[gid].get("name", "Group")
            default_label = f"[{group_name}] {col} (avg)"
        else:
            key = ("file", filepath, col)
            default_label = f"[{os.path.basename(filepath)}] {col}"

        style = tab.series_styles.get(key, {})
        label_init = style.get("label") or default_label
        color_init = style.get("color") or ""

        dlg = QDialog(self)
        dlg.setWindowTitle("Edit Label / Color")
        form = QFormLayout(dlg)

        lbl_ed = QLineEdit(label_init)
        color_ed = QLineEdit(color_init)
        pick_btn = QPushButton("Pick...")

        def pick_color():
            c = QColorDialog.getColor()
            if c.isValid():
                color_ed.setText(c.name())

        pick_btn.clicked.connect(pick_color)

        form.addRow("Label:", lbl_ed)
        row = QHBoxLayout()
        row.addWidget(color_ed)
        row.addWidget(pick_btn)
        form.addRow("Color (hex):", row)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            label = lbl_ed.text().strip()
            color = color_ed.text().strip()

            if color:
                try:
                    if not QColor(color).isValid():
                        QMessageBox.warning(self, "Color Error", "Invalid color value.")
                        return
                except Exception:
                    QMessageBox.warning(self, "Color Error", "Invalid color value.")
                    return

            label = label if label else None
            color = color if color else None

            if not label and not color:
                tab.series_styles.pop(key, None)
            else:
                tab.series_styles[key] = {"label": label, "color": color}

            self.trigger_plot_update()

    def dlg_adv_del(self, parent_item, path):
        if not self._ensure_not_grouped(path):
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Advanced Delete")
        dlg.setMinimumWidth(450)
        layout = QVBoxLayout(dlg)

        layout.addWidget(QLabel("<b>Enter column name pattern (supports * and ?)</b>"))
        inp = QLineEdit()
        inp.setPlaceholderText("e.g. value, *joint*, force_?")
        layout.addWidget(inp)

        hint = QLabel(
            "<div style='background-color:#f0f0f0; padding:10px; border-radius:5px;'>"
            "<b>Examples:</b><br>"
            "1. <b>Plain:</b> value -> delete columns containing 'value'<br>"
            "2. <b>Wildcard *:</b> joint* -> columns starting with 'joint'<br>"
            "3. <b>Wildcard ?:</b> force_? -> force_x, force_y (not force_10)"
            "</div>"
        )
        hint.setWordWrap(True)
        hint.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(hint)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            txt = inp.text().strip()
            if not txt:
                return
            pattern = txt if ("*" in txt or "?" in txt) else f"*{txt}*"
            to_del = []
            for i in range(parent_item.childCount()):
                child = parent_item.child(i)
                if fnmatch.fnmatch(child.text(0), pattern):
                    to_del.append(child)
            if to_del:
                self.del_items(to_del)
            else:
                QMessageBox.information(
                    self, "No Match", f"No columns match '{pattern}'."
                )

    def dlg_adv_ren(self, parent_item, path):
        if not self._ensure_not_grouped(path):
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Advanced Rename / Clean")
        dlg.setMinimumWidth(450)
        form = QFormLayout(dlg)

        inp_find = QLineEdit()
        inp_replace = QLineEdit()
        chk_regex = QCheckBox("Use Regex")

        form.addRow("Find:", inp_find)
        form.addRow("Replace:", inp_replace)
        form.addRow("", chk_regex)

        hint = QLabel(
            "<div style='background-color:#f0f0f0; padding:10px; border-radius:5px;'>"
            "<b>Examples:</b><br>"
            "1. <b>Delete text:</b> Find='_filtered', Replace=''<br>"
            "2. <b>Replace text:</b> Find='old', Replace='new'<br>"
            "3. <b>Regex:</b> _v\\d+ -> remove version suffix"
            "</div>"
        )
        hint.setTextFormat(Qt.TextFormat.RichText)
        hint.setWordWrap(True)
        form.addRow(hint)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            find_s = inp_find.text()
            repl_s = inp_replace.text()
            use_re = chk_regex.isChecked()
            if not find_s:
                return

            pattern = None
            if use_re:
                try:
                    pattern = re.compile(find_s)
                except re.error as e:
                    QMessageBox.warning(self, "Regex Error", str(e))
                    return

            planned = []
            for i in range(parent_item.childCount()):
                item = parent_item.child(i)
                old_name = item.text(0)
                if use_re:
                    new_name = pattern.sub(repl_s, old_name)
                else:
                    new_name = old_name.replace(find_s, repl_s)
                if new_name != old_name:
                    planned.append((item, old_name, new_name))

            if not planned:
                return

            self.push_undo_state(path)
            obj = self.files[path]
            rename_map = {}
            self.is_updating_tree = True
            for item, old_name, new_name in planned:
                if obj.rename_column(old_name, new_name):
                    item.setText(0, new_name)
                    item.setData(0, Qt.ItemDataRole.UserRole, ("col", path, new_name))
                    rename_map[old_name] = new_name
            self.is_updating_tree = False

            if rename_map:
                self._sync_tabs_rename(path, rename_map)

            self._refresh_tree_checks()
            self.trigger_plot_update()
            QMessageBox.information(
                self, "Done", f"Renamed {len(rename_map)} columns."
            )

    def dlg_crop(self, path):
        if not self._ensure_not_grouped(path):
            return
        obj = self.files[path]
        if obj.data is None:
            return
        t = obj.data[obj.time_col_name]

        dlg = QDialog(self)
        dlg.setWindowTitle("Crop Time")
        form = QFormLayout(dlg)
        s_ed = QLineEdit(str(t.min()))
        e_ed = QLineEdit(str(t.max()))
        chk = QCheckBox("Shift start time to 0")
        form.addRow("Start time:", s_ed)
        form.addRow("End time:", e_ed)
        form.addRow(chk)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                start = float(s_ed.text())
                end = float(e_ed.text())
            except ValueError:
                QMessageBox.warning(self, "Error", "Invalid time values.")
                return

            self.push_undo_state(path)
            obj.crop_data(start, end, chk.isChecked())
            self.refresh_tree_node(path)
            self._refresh_tree_checks()
            self.trigger_plot_update()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), "icon.png")))
    window = OpenSimEditor()
    window.show()
    sys.exit(app.exec())
