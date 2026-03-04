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
    QStyle, QTabWidget, QTabBar, QColorDialog, QPushButton, QGroupBox,
    QTableWidget, QTableWidgetItem, QHeaderView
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
        self.is_normalized = False
        self.normalized_points = None
        self.original_snapshot = None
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
        self.is_normalized = False
        self.normalized_points = None
        self.original_snapshot = self.get_snapshot()

    def get_snapshot(self):
        return {
            'data': self.data.copy(deep=True),
            'header': copy.deepcopy(self.header_lines),
            'time_col': self.time_col_name,
            'normalized': self.is_normalized,
            'norm_points': self.normalized_points,
        }

    def restore_snapshot(self, snapshot):
        self.data = snapshot['data']
        self.header_lines = snapshot['header']
        self.time_col_name = snapshot['time_col']
        self.is_normalized = snapshot.get('normalized', False)
        self.normalized_points = snapshot.get('norm_points', None)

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

    def normalize_points(self, n_points):
        if self.data is None:
            return
        if n_points < 2:
            return
        t = self.data[self.time_col_name].to_numpy()
        if len(t) < 2:
            return

        order = np.argsort(t)
        t_sorted = t[order]
        t_unique, unique_idx = np.unique(t_sorted, return_index=True)
        if len(t_unique) < 2:
            return

        new_t = np.linspace(t_unique[0], t_unique[-1], n_points)
        new_df = pd.DataFrame({self.time_col_name: new_t})

        for col in self.data.columns:
            if col == self.time_col_name:
                continue
            y = self.data[col].to_numpy()[order]
            y_unique = y[unique_idx]
            new_df[col] = np.interp(new_t, t_unique, y_unique)

        self.data = new_df[self.data.columns]
        self.is_normalized = True
        self.normalized_points = int(n_points)

    def reset_normalization(self):
        if not self.original_snapshot:
            return False
        snap = copy.deepcopy(self.original_snapshot)
        self.restore_snapshot(snap)
        return True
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
        ctrl_layout.addSpacing(10)
        ctrl_layout.addWidget(QLabel("Start:"))
        self.ed_range_start = QLineEdit()
        self.ed_range_start.setPlaceholderText("e.g. 0")
        self.ed_range_start.setFixedWidth(80)
        ctrl_layout.addWidget(self.ed_range_start)
        ctrl_layout.addWidget(QLabel("End:"))
        self.ed_range_end = QLineEdit()
        self.ed_range_end.setPlaceholderText("e.g. 1.0")
        self.ed_range_end.setFixedWidth(80)
        ctrl_layout.addWidget(self.ed_range_end)
        ctrl_layout.addStretch()

        self.layout.addWidget(self.toolbar)
        self.layout.addWidget(self.canvas)
        self.layout.addLayout(ctrl_layout)

        # Per-tab checked columns and plot styles
        self.checked_items = set()
        self.checked_events = set()
        # key -> {"label": str|None, "color": str|None}
        self.series_styles = {}
        # Matplotlib artist -> series key
        self.artist_to_series = {}
        # Legend label -> series key (best-effort)
        self.label_to_series = {}

# ==============================================================================
# 3. Tree Widget with Group Drag/Drop
# ==============================================================================
class GroupTreeWidget(QTreeWidget):
    def __init__(self, editor, workspace_id):
        super().__init__()
        self.editor = editor
        self.workspace_id = workspace_id
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        # Use CopyAction to prevent Qt from auto-removing items on cross-tree drops.
        self.setDefaultDropAction(Qt.DropAction.CopyAction)

    def dropEvent(self, event):
        event.setDropAction(Qt.DropAction.CopyAction)
        handled = self.editor.handle_tree_drop(event, self)
        if not handled:
            event.ignore()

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

        # Events per file
        self.file_events = {}  # filepath -> list of event sets
        self.next_event_id = 1

        # Workspaces
        self.workspaces = {}
        self.file_workspace = {}  # filepath -> workspace_id
        self.next_workspace_id = 1
        self.default_workspace_id = "ws_ungrouped"
        self.workspaces[self.default_workspace_id] = {"name": "未分组", "fixed": True}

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

        # Left: Workspaces
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        left_layout.addWidget(self.workspace_splitter)
        splitter.addWidget(left_widget)

        # Default workspace
        self._create_workspace_panel(
            self.default_workspace_id,
            self.workspaces[self.default_workspace_id]["name"],
            fixed=True,
        )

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
        tab.canvas.mpl_connect("pick_event", self.on_plot_pick)
        tab.ed_range_start.editingFinished.connect(self.trigger_plot_update)
        tab.ed_range_end.editingFinished.connect(self.trigger_plot_update)
        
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
        self.update_tree_visuals(current_tab.checked_items, current_tab.checked_events)
        self.is_updating_tree = False
        
        # 刷新状态栏
        self.statusBar().showMessage(f"Switched to {self.tab_widget.tabText(index)}")

    def update_tree_visuals(self, checked_set, checked_events=None):
        """Sync tree checkboxes from checked_set (set of (filepath, col))."""
        if checked_events is None:
            checked_events = set()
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

            # Sync event items
            for j in range(file_item.childCount()):
                evt_item = file_item.child(j)
                if self._item_kind(evt_item) != "event":
                    continue
                _, evt_id = self._item_event_data(evt_item)
                key = (filepath, evt_id)
                if key in checked_events:
                    evt_item.setCheckState(0, Qt.CheckState.Checked)
                else:
                    evt_item.setCheckState(0, Qt.CheckState.Unchecked)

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
        self.update_tree_visuals(current_tab.checked_items, current_tab.checked_events)
        self.is_updating_tree = False

    def _rebuild_checked_items(self, tab):
        tab.checked_items.clear()
        for col_item, filepath, col in self._iter_column_items():
            if col_item.checkState(0) == Qt.CheckState.Checked:
                tab.checked_items.add((filepath, col))
        tab.checked_events.clear()
        for evt_item, filepath, evt_id in self._iter_event_items():
            if evt_item.checkState(0) == Qt.CheckState.Checked:
                tab.checked_events.add((filepath, evt_id))

    def _push_undo_for_files(self, filepaths):
        fps = [fp for fp in filepaths if fp in self.files]
        if not fps:
            return
        if len(fps) == 1:
            self.push_undo_state(fps[0])
        else:
            self.push_group_undo(fps)

    def _remove_style_keys(self, group_id=None, filepath=None, cols=None):
        if not cols:
            return
        for tab in self._iter_tabs():
            for col in cols:
                if group_id:
                    tab.series_styles.pop(("group", group_id, col), None)
                if filepath:
                    tab.series_styles.pop(("file", filepath, col), None)

    def _rename_style_keys(self, rename_map, group_id=None, filepath=None):
        if not rename_map:
            return
        for tab in self._iter_tabs():
            new_styles = {}
            changed = False
            for key, style in tab.series_styles.items():
                if group_id and key[0] == "group" and key[1] == group_id and key[2] in rename_map:
                    new_styles[("group", group_id, rename_map[key[2]])] = style
                    changed = True
                elif filepath and key[0] == "file" and key[1] == filepath and key[2] in rename_map:
                    new_styles[("file", filepath, rename_map[key[2]])] = style
                    changed = True
                else:
                    new_styles[key] = style
            if changed:
                tab.series_styles = new_styles

    # ==========================================================================
    # Tree helpers and grouping
    # ==========================================================================

    def _item_kind(self, item):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and data:
            if data[0] in ("group", "file", "col", "event"):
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

    def _item_event_data(self, item):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and len(data) >= 3 and data[0] == "event":
            return data[1], data[2]
        return None, None

    def _iter_workspace_items(self):
        for ws_id, ws in self.workspaces.items():
            tree = ws.get("tree")
            if tree:
                yield tree, ws_id

    def _find_workspace_item(self, ws_id):
        ws = self.workspaces.get(ws_id)
        if not ws:
            return None
        return ws.get("tree")


    def _iter_file_items(self):
        for ws_tree, _ in self._iter_workspace_items():
            root = ws_tree.invisibleRootItem()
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

    def _iter_event_items(self):
        for file_item, filepath, _ in self._iter_file_items():
            for j in range(file_item.childCount()):
                evt_item = file_item.child(j)
                if self._item_kind(evt_item) == "event":
                    _, evt_id = self._item_event_data(evt_item)
                    yield evt_item, filepath, evt_id

    def _find_file_item(self, filepath):
        for file_item, fp, _ in self._iter_file_items():
            if fp == filepath:
                return file_item
        return None

    def _find_group_item(self, group_id):
        for ws_tree, _ in self._iter_workspace_items():
            root = ws_tree.invisibleRootItem()
            for i in range(root.childCount()):
                top = root.child(i)
                if self._item_kind(top) == "group":
                    if self._item_group_id(top) == group_id:
                        return top
        return None

    def _create_workspace_panel(self, ws_id, name, fixed=False):
        box = QGroupBox(name)
        box_layout = QVBoxLayout(box)
        tree = GroupTreeWidget(self, ws_id)
        tree.setHeaderLabel("Files")
        tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        tree.itemChanged.connect(self.on_tree_item_changed)
        tree.itemDoubleClicked.connect(self.on_tree_item_double_clicked)
        tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        tree.customContextMenuRequested.connect(lambda pos, t=tree: self.open_context_menu(t, pos))
        box_layout.addWidget(tree)
        self.workspace_splitter.addWidget(box)
        self.workspaces[ws_id] = {"name": name, "fixed": fixed, "tree": tree, "box": box}
        return tree

    def add_workspace(self):
        name, ok = QInputDialog.getText(self, "Add Workspace", "Workspace name:")
        if not ok:
            return
        name = name.strip() if name else ""
        if not name:
            name = f"Workspace {self.next_workspace_id}"
        ws_id = f"ws_{self.next_workspace_id}"
        self.next_workspace_id += 1
        self._create_workspace_panel(ws_id, name, fixed=False)

    def rename_workspace(self, ws_id):
        ws = self.workspaces.get(ws_id)
        if not ws:
            return
        name, ok = QInputDialog.getText(self, "Rename Workspace", "Name:", text=ws["name"])
        if not ok:
            return
        name = name.strip()
        if not name:
            return
        ws["name"] = name
        box = ws.get("box")
        if box:
            box.setTitle(name)

    def remove_workspace(self, ws_id):
        ws = self.workspaces.get(ws_id)
        if not ws or ws.get("fixed"):
            return
        ws_tree = ws.get("tree")
        if not ws_tree:
            return

        # Move all items to default workspace
        default_tree = self._find_workspace_item(self.default_workspace_id)
        if default_tree:
            while ws_tree.topLevelItemCount() > 0:
                child = ws_tree.takeTopLevelItem(0)
                default_tree.addTopLevelItem(child)
                kind = self._item_kind(child)
                if kind == "file":
                    fp = self._item_file_path(child)
                    if fp:
                        self.file_workspace[fp] = self.default_workspace_id
                elif kind == "group":
                    gid = self._item_group_id(child)
                    if gid in self.groups:
                        self.groups[gid]["workspace"] = self.default_workspace_id
                        for fp in self.groups[gid]["files"]:
                            self.file_workspace[fp] = self.default_workspace_id

        box = ws.get("box")
        if box:
            box.setParent(None)
            box.deleteLater()
        self.workspaces.pop(ws_id, None)

    def _move_file_to_workspace(self, filepath, ws_id):
        if filepath not in self.files:
            return
        ws_tree = self._find_workspace_item(ws_id)
        if not ws_tree:
            return
        file_item = self._find_file_item(filepath)
        if not file_item:
            return
        parent = file_item.parent()
        if parent:
            parent.removeChild(file_item)
        else:
            tree = file_item.treeWidget()
            if tree:
                idx = tree.indexOfTopLevelItem(file_item)
                if idx != -1:
                    tree.takeTopLevelItem(idx)
        ws_tree.addTopLevelItem(file_item)
        self.file_workspace[filepath] = ws_id

    def _move_group_to_workspace(self, group_id, ws_id):
        if group_id not in self.groups:
            return
        ws_tree = self._find_workspace_item(ws_id)
        if not ws_tree:
            return
        group_item = self._find_group_item(group_id)
        if group_item:
            parent = group_item.parent()
            if parent:
                parent.removeChild(group_item)
            else:
                tree = group_item.treeWidget()
                if tree:
                    idx = tree.indexOfTopLevelItem(group_item)
                    if idx != -1:
                        tree.takeTopLevelItem(idx)
            ws_tree.addTopLevelItem(group_item)
        self.groups[group_id]["workspace"] = ws_id
        for fp in self.groups[group_id]["files"]:
            self.file_workspace[fp] = ws_id
    def _update_group_title(self, group_id):
        group = self.groups.get(group_id)
        if not group:
            return
        names = [os.path.basename(fp) for fp in group["files"]]
        if len(names) > 3:
            shown = ", ".join(names[:3]) + ", ..."
        else:
            shown = ", ".join(names)
        title = group["name"]
        if shown:
            title = f"{group['name']}: {shown}"
        item = self._find_group_item(group_id)
        if item:
            item.setText(0, title)

    def _files_compatible(self, a, b):
        if a not in self.files or b not in self.files:
            return False
        fa = self.files[a]
        fb = self.files[b]

        cols_a = [c for c in fa.data.columns if c != fa.time_col_name]
        cols_b = [c for c in fb.data.columns if c != fb.time_col_name]
        if set(cols_a) != set(cols_b):
            return False
        if len(fa.data) != len(fb.data):
            return False
        return True

    def _check_group_compatibility(self, filepaths):
        if not filepaths:
            return False
        ref = filepaths[0]
        for fp in filepaths[1:]:
            if not self._files_compatible(ref, fp):
                return False
        return True

    def _create_group_item(self, group_id, name, workspace_id=None):
        if workspace_id is None:
            workspace_id = self.default_workspace_id
        ws_item = self._find_workspace_item(workspace_id)
        if not ws_item:
            ws_item = self._create_workspace_panel(
                workspace_id,
                self.workspaces.get(workspace_id, {}).get("name", "Workspace"),
                fixed=(workspace_id == self.default_workspace_id),
            )
        group_item = QTreeWidgetItem(ws_item)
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

        if "workspace" not in group or not group["workspace"]:
            group["workspace"] = self.file_workspace.get(filepath, self.default_workspace_id)
        ws_id = group["workspace"]

        group_item = self._find_group_item(group_id)
        if not group_item:
            group_item = self._create_group_item(group_id, group["name"], workspace_id=ws_id)
        else:
            # Ensure group is in correct workspace
            self._move_group_to_workspace(group_id, ws_id)

        file_item = self._find_file_item(filepath)
        if file_item:
            parent = file_item.parent()
            if parent:
                parent.removeChild(file_item)
            else:
                tree = file_item.treeWidget()
                if tree:
                    idx = tree.indexOfTopLevelItem(file_item)
                    if idx != -1:
                        tree.takeTopLevelItem(idx)
            group_item.addChild(file_item)
        self.file_workspace[filepath] = ws_id
        self._update_group_title(group_id)

    def _ungroup(self, group_id):
        group = self.groups.get(group_id)
        if not group:
            return
        group_item = self._find_group_item(group_id)
        files = list(group["files"])
        ws_id = group.get("workspace", self.default_workspace_id)
        ws_item = self._find_workspace_item(ws_id)
        for fp in files:
            self.file_group.pop(fp, None)
            self.file_workspace[fp] = ws_id
        if group_item:
            while group_item.childCount() > 0:
                child = group_item.takeChild(0)
                if ws_item:
                    ws_item.addTopLevelItem(child)
                else:
                    self._find_workspace_item(self.default_workspace_id).addTopLevelItem(child)
        if group_item:
            parent = group_item.parent()
            if parent:
                parent.removeChild(group_item)
            else:
                tree = group_item.treeWidget()
                if tree:
                    idx = tree.indexOfTopLevelItem(group_item)
                    if idx != -1:
                        tree.takeTopLevelItem(idx)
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
        else:
            self._update_group_title(group_id)

    def _detach_file_from_group(self, filepath, target_ws_id=None):
        group_id = self.file_group.pop(filepath, None)
        if not group_id:
            return
        group = self.groups.get(group_id)
        if not group:
            return
        if filepath in group["files"]:
            group["files"].remove(filepath)
        if target_ws_id is None:
            target_ws_id = group.get("workspace", self.default_workspace_id)
        ws_item = self._find_workspace_item(target_ws_id)

        file_item = self._find_file_item(filepath)
        if file_item:
            parent = file_item.parent()
            if parent:
                parent.removeChild(file_item)
            if ws_item:
                ws_item.addTopLevelItem(file_item)
            else:
                self._find_workspace_item(self.default_workspace_id).addTopLevelItem(file_item)
        self.file_workspace[filepath] = target_ws_id

        if len(group["files"]) < 2:
            self._ungroup(group_id)
        else:
            self._update_group_title(group_id)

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

    def handle_tree_drop(self, event, target_tree):
        target = target_tree.itemAt(event.position().toPoint())
        source_tree = event.source()
        if isinstance(source_tree, QTreeWidget):
            dragged = source_tree.selectedItems()
        else:
            dragged = target_tree.selectedItems()
        if not dragged:
            event.ignore()
            return True

        # Disallow dragging columns
        for it in dragged:
            if self._item_kind(it) in ("col", "event"):
                event.ignore()
                return True

        target_kind = self._item_kind(target) if target else None

        # Drop to workspace (empty area)
        if target_kind is None:
            dest_ws = getattr(target_tree, "workspace_id", self.default_workspace_id)

            handled_files = set()
            selected_groups = set()

            # Move groups
            for it in dragged:
                if self._item_kind(it) == "group":
                    gid = self._item_group_id(it)
                    if gid:
                        selected_groups.add(gid)
                        self._move_group_to_workspace(gid, dest_ws)

            # Move files (detach from group if needed)
            for it in dragged:
                if self._item_kind(it) != "file":
                    continue
                fp = self._item_file_path(it)
                if not fp or fp in handled_files:
                    continue
                gid = self.file_group.get(fp)
                if gid and gid in selected_groups:
                    continue
                handled_files.add(fp)
                if gid:
                    self._detach_file_from_group(fp, target_ws_id=dest_ws)
                else:
                    self._move_file_to_workspace(fp, dest_ws)

            event.accept()
            current_tab = self.tab_widget.currentWidget()
            if current_tab:
                self._rebuild_checked_items(current_tab)
            self._refresh_tree_checks()
            self.trigger_plot_update()
            return True

        # Group merge: only allow single file drag
        if target_kind not in ("file", "group"):
            event.ignore()
            return True

        file_items = [it for it in dragged if self._item_kind(it) == "file"]
        group_items = [it for it in dragged if self._item_kind(it) == "group"]
        if group_items or len(file_items) != 1:
            QMessageBox.warning(self, "Drag", "Please drag a single file to group.")
            event.ignore()
            return True

        src_item = file_items[0]
        src_path = self._item_file_path(src_item)
        if not src_path:
            event.ignore()
            return True

        target_gid = None
        target_path = None
        target_ws = getattr(target_tree, "workspace_id", self.default_workspace_id)

        if target_kind == "file":
            target_path = self._item_file_path(target)
            if target_path == src_path:
                event.ignore()
                return True
            target_gid = self.file_group.get(target_path)
            if target_gid and target_gid in self.groups:
                target_ws = self.groups[target_gid].get("workspace", target_ws)
            else:
                target_ws = self.file_workspace.get(target_path, target_ws)
        elif target_kind == "group":
            target_gid = self._item_group_id(target)
            if target_gid in self.groups:
                target_ws = self.groups[target_gid].get("workspace", target_ws)
            else:
                event.ignore()
                return True

        src_gid = self.file_group.get(src_path)
        if target_gid and src_gid == target_gid:
            event.ignore()
            return True

        # Build combined list for compatibility check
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
                "Cannot group files: column headers or row count differ.",
            )
            event.ignore()
            return True

        self.is_updating_tree = True
        final_gid = None

        if target_gid:
            final_gid = target_gid
            if src_gid and src_gid != target_gid:
                # Merge groups into target
                for fp in list(self.groups[src_gid]["files"]):
                    self._add_file_to_group(target_gid, fp)
                self.groups.pop(src_gid, None)
                src_group_item = self._find_group_item(src_gid)
                if src_group_item:
                    parent = src_group_item.parent()
                    if parent:
                        parent.removeChild(src_group_item)
                    else:
                        tree = src_group_item.treeWidget()
                        if tree:
                            idx = tree.indexOfTopLevelItem(src_group_item)
                            if idx != -1:
                                tree.takeTopLevelItem(idx)
            else:
                self._add_file_to_group(target_gid, src_path)
            self._move_group_to_workspace(target_gid, target_ws)
        else:
            if src_gid:
                # Move source group to target workspace and add target file
                final_gid = src_gid
                self._move_group_to_workspace(src_gid, target_ws)
                self._add_file_to_group(src_gid, target_path)
            else:
                # Create new group in target workspace
                group_id = f"group_{self.next_group_id}"
                name = f"Group {self.next_group_id}"
                self.next_group_id += 1
                self.groups[group_id] = {"name": name, "files": [], "workspace": target_ws}
                self._create_group_item(group_id, name, workspace_id=target_ws)
                self._add_file_to_group(group_id, src_path)
                self._add_file_to_group(group_id, target_path)
                final_gid = group_id

        if final_gid:
            self._sync_group_checks(final_gid)
            self._update_group_title(final_gid)
        self.is_updating_tree = False

        current_tab = self.tab_widget.currentWidget()
        if current_tab:
            self._rebuild_checked_items(current_tab)
        self._refresh_tree_checks()
        self.trigger_plot_update()
        event.accept()
        return True

    # ==========================================================================
    # 交互逻辑 (Tree <-> Tab)
    # ==========================================================================

    def on_tree_item_changed(self, item, column):
        """Handle checkbox changes in the tree."""
        if self.is_updating_tree:
            return
        if not hasattr(self, "tab_widget") or self.tab_widget is None:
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
        elif kind == "event":
            pass

        self.is_updating_tree = False

        # Rebuild checked_items from tree
        current_tab.checked_items.clear()
        for col_item, filepath, col in self._iter_column_items():
            if col_item.checkState(0) == Qt.CheckState.Checked:
                current_tab.checked_items.add((filepath, col))
        current_tab.checked_events.clear()
        for evt_item, filepath, evt_id in self._iter_event_items():
            if evt_item.checkState(0) == Qt.CheckState.Checked:
                current_tab.checked_events.add((filepath, evt_id))

        self._refresh_tree_checks()
        self.trigger_plot_update()

    def on_tree_item_double_clicked(self, item, column):
        kind = self._item_kind(item)
        if kind != "event":
            return
        filepath, evt_id = self._item_event_data(item)
        if not filepath or not evt_id:
            return
        self.dlg_edit_event(filepath, evt_id)

    def _find_tab_by_canvas(self, canvas):
        for i in range(self.tab_widget.count()):
            tab = self.tab_widget.widget(i)
            if getattr(tab, "canvas", None) == canvas:
                return tab
        return None

    def _apply_file_item_style(self, item, filepath):
        obj = self.files.get(filepath)
        if not obj:
            return
        if obj.is_normalized:
            n = obj.normalized_points
            prefix = f"N{n}" if n else "N"
            item.setText(0, f"{prefix} {obj.filename}")
            item.setForeground(0, QColor("#1E88E5"))
        else:
            item.setText(0, obj.filename)
            item.setForeground(0, QColor(Qt.GlobalColor.black))

    def _load_event_file(self, path):
        try:
            with open(path, "r") as f:
                lines = f.readlines()
        except Exception:
            return None

        header_end_idx = 0
        for i, line in enumerate(lines):
            if "endheader" in line.lower():
                header_end_idx = i + 1
                break
            if "event" in line.lower() and "=" not in line:
                header_end_idx = i
                break

        try:
            df = pd.read_csv(path, skiprows=header_end_idx, sep="\t")
            if df.shape[1] < 2:
                df = pd.read_csv(path, skiprows=header_end_idx, delim_whitespace=True)
        except Exception:
            return None

        if df is None or df.shape[1] < 2:
            return None

        cols = list(df.columns)
        lower = [c.lower() for c in cols]
        label_col = None
        time_col = None
        for i, c in enumerate(lower):
            if "label" in c:
                label_col = cols[i]
            if "time" in c:
                time_col = cols[i]
        if label_col is None:
            label_col = cols[0]
        if time_col is None:
            time_col = cols[1] if len(cols) > 1 else cols[0]

        out = df[[label_col, time_col]].copy()
        out.columns = ["eventlabel", "eventtime"]
        out["eventlabel"] = out["eventlabel"].astype(str)
        out["eventtime"] = pd.to_numeric(out["eventtime"], errors="coerce")
        out = out.dropna(subset=["eventtime"])
        return out

    def _assign_event_colors(self, labels, existing=None):
        palette = [
            "#E53935", "#1E88E5", "#43A047", "#FB8C00",
            "#8E24AA", "#00ACC1", "#FDD835", "#6D4C41",
            "#3949AB", "#D81B60",
        ]
        colors = {}
        if existing:
            for k, v in existing.items():
                colors[k] = v
        idx = 0
        for label in labels:
            if label in colors:
                continue
            colors[label] = palette[idx % len(palette)]
            idx += 1
        return colors

    def _find_event_set(self, filepath, evt_id):
        for evt in self.file_events.get(filepath, []):
            if evt.get("id") == evt_id:
                return evt
        return None

    def _add_event_item(self, file_item, filepath, evt):
        item = QTreeWidgetItem(file_item)
        item.setText(0, f"Event: {evt.get('name', 'events')}")
        item.setData(0, Qt.ItemDataRole.UserRole, ("event", filepath, evt.get("id")))
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
        item.setCheckState(0, Qt.CheckState.Unchecked)
        return item

    def _build_event_items(self, file_item, filepath, current_tab=None):
        for evt in self.file_events.get(filepath, []):
            item = self._add_event_item(file_item, filepath, evt)
            if current_tab and (filepath, evt.get("id")) in current_tab.checked_events:
                item.setCheckState(0, Qt.CheckState.Checked)

    def on_plot_pick(self, event):
        tab = self._find_tab_by_canvas(event.canvas)
        if not tab:
            return
        if getattr(tab.toolbar, "mode", ""):
            return
        if hasattr(event, "mouseevent") and event.mouseevent.button != 1:
            return

        key = tab.artist_to_series.get(event.artist)
        if not key:
            return

        if key[0] == "group":
            gid, col = key[1], key[2]
            group = self.groups.get(gid)
            if not group or not group.get("files"):
                return
            filepath = group["files"][0]
        else:
            filepath, col = key[1], key[2]

        if filepath and col:
            self.dlg_edit_style(filepath, col)

    def trigger_plot_update(self):
        self.plot_timer.start()

    def real_update_plot(self):
        """Render only the active tab."""
        tab = self.tab_widget.currentWidget()
        if not tab:
            return

        tab.axes.clear()
        tab.artist_to_series = {}
        tab.label_to_series = {}
        has_plot = False
        align = tab.chk_align_zero.isChecked()
        show_sd = tab.chk_show_sd.isChecked()
        max_norm_points = None
        range_start = None
        range_end = None

        def _parse_range(text):
            if text is None:
                return None
            text = text.strip()
            if not text:
                return None
            try:
                return float(text)
            except Exception:
                return None

        range_start = _parse_range(tab.ed_range_start.text())
        range_end = _parse_range(tab.ed_range_end.text())
        if range_start is not None and range_end is not None and range_start > range_end:
            range_start, range_end = range_end, range_start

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
                ts = []
                ok = True
                any_norm = False
                norm_points = None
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
                    ts.append(t)
                    if obj.is_normalized:
                        any_norm = True
                        if obj.normalized_points:
                            norm_points = max(norm_points or 0, obj.normalized_points)
                if not ok:
                    continue
                try:
                    y_stack = np.vstack(ys)
                    t_stack = np.vstack(ts)
                except ValueError:
                    continue
                mean = y_stack.mean(axis=0)
                sd = y_stack.std(axis=0, ddof=0)
                if any_norm:
                    n_points = norm_points or len(mean)
                    t_ref = np.arange(len(mean), dtype=float)
                    max_norm_points = max(max_norm_points or 0, n_points)
                else:
                    t_ref = t_stack.mean(axis=0)

                if range_start is not None or range_end is not None:
                    mask = np.ones_like(t_ref, dtype=bool)
                    if range_start is not None:
                        mask &= t_ref >= range_start
                    if range_end is not None:
                        mask &= t_ref <= range_end
                    if not np.any(mask):
                        continue
                    t_ref = t_ref[mask]
                    mean = mean[mask]
                    sd = sd[mask]

                step = 1 if len(t_ref) < 3000 else max(1, len(t_ref) // 2000)
                t_plot = t_ref[::step]
                mean_plot = mean[::step]
                sd_plot = sd[::step]

                group_name = group.get("name", "Group")
                default_label = f"[{group_name}] {col} (avg)"
                label, color = get_style(series_key, default_label)
                tab.label_to_series[label] = series_key
                line, = tab.axes.plot(t_plot, mean_plot, label=label, lw=1.5, color=color)
                line.set_picker(5)
                tab.artist_to_series[line] = series_key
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
                if obj.is_normalized:
                    n_points = obj.normalized_points or len(t)
                    t = np.arange(len(t), dtype=float)
                    max_norm_points = max(max_norm_points or 0, n_points)

                if range_start is not None or range_end is not None:
                    mask = np.ones_like(t, dtype=bool)
                    if range_start is not None:
                        mask &= t >= range_start
                    if range_end is not None:
                        mask &= t <= range_end
                    if not np.any(mask):
                        continue
                    t = t[mask]
                    y = y[mask]

                step = 1 if len(t) < 3000 else max(1, len(t) // 2000)
                default_label = f"[{obj.filename}] {col}"
                label, color = get_style(series_key, default_label)
                tab.label_to_series[label] = series_key
                line, = tab.axes.plot(t[::step], y[::step], label=label, lw=1.5, color=color)
                line.set_picker(5)
                tab.artist_to_series[line] = series_key
                has_plot = True

        # Plot events
        for filepath, evt_id in list(tab.checked_events):
            evt = self._find_event_set(filepath, evt_id)
            if not evt:
                continue
            obj = self.files.get(filepath)
            if not obj or obj.data is None:
                continue

            t_time = obj.data[obj.time_col_name].to_numpy()
            idx = np.arange(len(t_time), dtype=float)
            align_zero = align and not obj.is_normalized
            t0 = t_time[0] if len(t_time) > 0 else 0.0
            if obj.is_normalized:
                n_points = obj.normalized_points or len(t_time)
                max_norm_points = max(max_norm_points or 0, n_points)

            for _, row in evt["data"].iterrows():
                label = str(row["eventlabel"])
                t_val = float(row["eventtime"])
                if obj.is_normalized:
                    if len(t_time) < 2:
                        continue
                    x = np.interp(t_val, t_time, idx)
                else:
                    x = t_val - t0 if align_zero else t_val

                if range_start is not None and x < range_start:
                    continue
                if range_end is not None and x > range_end:
                    continue

                color = evt.get("colors", {}).get(label, "#1E88E5")
                tab.axes.axvline(x, linestyle="--", color=color, linewidth=1.0, alpha=0.9)
                tab.axes.text(
                    x,
                    0.98,
                    label,
                    transform=tab.axes.get_xaxis_transform(),
                    rotation=90,
                    va="top",
                    ha="center",
                    color=color,
                    fontsize="x-small",
                )
                has_plot = True

        if range_start is not None or range_end is not None:
            if range_start is not None and range_end is not None:
                tab.axes.set_xlim(range_start, range_end)
            elif range_start is not None:
                tab.axes.set_xlim(left=range_start)
            elif range_end is not None:
                tab.axes.set_xlim(right=range_end)
            tab.axes.set_xlabel("Time / Index")
        elif max_norm_points is not None:
            tab.axes.set_xlabel("Index (normalized points)")
            tab.axes.set_xlim(0, max_norm_points)
        else:
            tab.axes.set_xlabel("Time (s)")
        tab.axes.grid(True, linestyle='--', alpha=0.5)

        handles, labels = tab.axes.get_legend_handles_labels()
        if handles and labels:
            leg = tab.axes.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
                                  fancybox=True, shadow=False, ncol=3, fontsize='small')
            if leg:
                for text in leg.get_texts():
                    key = tab.label_to_series.get(text.get_text())
                    if key:
                        text.set_picker(True)
                        tab.artist_to_series[text] = key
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

        # Add to default workspace
        ws_item = self._find_workspace_item(self.default_workspace_id)
        if not ws_item:
            ws_item = self._create_workspace_panel(
                self.default_workspace_id,
                self.workspaces[self.default_workspace_id]["name"],
                fixed=True,
            )
        root = QTreeWidgetItem(ws_item)
        root.setData(0, Qt.ItemDataRole.UserRole, ("file", filepath))
        root.setFlags(
            root.flags()
            | Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsDragEnabled
            | Qt.ItemFlag.ItemIsDropEnabled
        )
        root.setCheckState(0, Qt.CheckState.Unchecked)
        self.file_workspace[filepath] = self.default_workspace_id
        self._apply_file_item_style(root, filepath)

        for col in osim.data.columns:
            if col == osim.time_col_name: continue
            child = QTreeWidgetItem(root)
            child.setText(0, col)
            child.setFlags(child.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
            child.setCheckState(0, Qt.CheckState.Unchecked)
            child.setData(0, Qt.ItemDataRole.UserRole, ("col", filepath, col))
        
        self._build_event_items(root, filepath, current_tab=self.tab_widget.currentWidget())
        root.setExpanded(True)

    def _unload_file_internal(self, filepath):
        """Remove a file from UI and memory (and update groups) without confirmation."""
        if filepath in self.files:
            del self.files[filepath]
        self.file_workspace.pop(filepath, None)
        self.file_events.pop(filepath, None)

        item = self._find_file_item(filepath)
        if item:
            parent = item.parent()
            if parent:
                parent.removeChild(item)
            else:
                tree = item.treeWidget()
                if tree:
                    idx = tree.indexOfTopLevelItem(item)
                    if idx != -1:
                        tree.takeTopLevelItem(idx)

        self._remove_file_from_group(filepath)

        for i in range(self.tab_widget.count()):
            tab = self.tab_widget.widget(i)
            tab.checked_items = {x for x in tab.checked_items if x[0] != filepath}
            tab.checked_events = {x for x in tab.checked_events if x[0] != filepath}

    def unload_file(self, filepath):
        res = QMessageBox.question(
            self,
            "Remove",
            f"Remove {os.path.basename(filepath)}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if res != QMessageBox.StandardButton.Yes:
            return

        self._unload_file_internal(filepath)
        self.trigger_plot_update()

    def unload_files(self, filepaths):
        targets = []
        seen = set()
        for fp in filepaths:
            if fp and fp not in seen and fp in self.files:
                seen.add(fp)
                targets.append(fp)
        if not targets:
            return

        res = QMessageBox.question(
            self,
            "Remove Files",
            f"Remove {len(targets)} selected files?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if res != QMessageBox.StandardButton.Yes:
            return

        for fp in targets:
            self._unload_file_internal(fp)

        self.trigger_plot_update()

    # --- Undo/Redo ---
    def push_undo_state(self, filepath):
        if filepath not in self.files: return
        state = {'filepath': filepath, 'snapshot': self.files[filepath].get_snapshot()}
        self.undo_stack.append(state)
        self.redo_stack.clear()
        if len(self.undo_stack) > 20: self.undo_stack.pop(0)
        self._update_history_buttons()

    def push_group_undo(self, filepaths):
        fps = [fp for fp in filepaths if fp in self.files]
        if not fps:
            return
        snapshots = {fp: self.files[fp].get_snapshot() for fp in fps}
        state = {'filepaths': fps, 'snapshots': snapshots}
        self.undo_stack.append(state)
        self.redo_stack.clear()
        if len(self.undo_stack) > 20:
            self.undo_stack.pop(0)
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
        if 'filepaths' in state:
            fps = [fp for fp in state.get('filepaths', []) if fp in self.files]
            if not fps:
                return
            curr_snaps = {fp: self.files[fp].get_snapshot() for fp in fps}
            target_stack.append({'filepaths': fps, 'snapshots': curr_snaps})

            for fp in fps:
                snap = state.get('snapshots', {}).get(fp)
                if not snap:
                    continue
                self.files[fp].restore_snapshot(snap)
                self._prune_tabs_for_file(fp)
                self.refresh_tree_node(fp)

            self._refresh_tree_checks()
            self.trigger_plot_update()
            self._update_history_buttons()
            return

        fp = state['filepath']
        if fp not in self.files:
            return

        curr = {'filepath': fp, 'snapshot': self.files[fp].get_snapshot()}
        target_stack.append(curr)

        self.files[fp].restore_snapshot(state['snapshot'])
        self._prune_tabs_for_file(fp)
        self.refresh_tree_node(fp)
        self._refresh_tree_checks()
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
        self._apply_file_item_style(target, filepath)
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

        self._build_event_items(target, filepath, current_tab=current_tab)

        target.setExpanded(is_exp)
        self.is_updating_tree = False

    # --- Context Menu (功能保持不变) ---
    # --- Context Menu ---
    # --- Context Menu ---
    def open_context_menu(self, tree, pos):
        sel = tree.selectedItems()
        menu = QMenu()

        if not sel:
            ws_id = getattr(tree, "workspace_id", None)
            menu.addAction("Add Workspace...", self.add_workspace)
            if ws_id and ws_id in self.workspaces:
                menu.addAction("Rename Workspace...", lambda: self.rename_workspace(ws_id))
                if not self.workspaces.get(ws_id, {}).get("fixed"):
                    menu.addAction("Remove Workspace", lambda: self.remove_workspace(ws_id))
            menu.exec(tree.viewport().mapToGlobal(pos))
            return

        if len(sel) == 1:
            item = sel[0]
            kind = self._item_kind(item)

            if kind == "group":
                gid = self._item_group_id(item)
                menu.addAction("Rename Group...", lambda: self.rename_group(gid))
                menu.addAction("Ungroup", lambda: self._ungroup(gid))

            elif kind == "file":
                path = self._item_file_path(item)
                menu.addAction("Normalize...", lambda: self.dlg_normalize_files([path]))
                if path and path in self.files and self.files[path].is_normalized:
                    menu.addAction("Remove Normalization", lambda: self.dlg_denormalize_files([path]))
                menu.addAction("Add Event...", lambda: self.add_event_dialog(path))
                if path in self.file_group:
                    menu.addAction("Move out of Group", lambda: self.move_out_of_group(path))
                menu.addSeparator()
                menu.addAction("Advanced Delete...", lambda: self.dlg_adv_del(item, path))
                menu.addAction("Advanced Rename...", lambda: self.dlg_adv_ren(item, path))
                menu.addSeparator()
                menu.addAction("Crop...", lambda: self.dlg_crop(path))
                menu.addAction("Save As...", lambda: self.dlg_save(path))
                menu.addSeparator()
                menu.addAction(
                    self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCloseButton),
                    "Unload",
                    lambda: self.unload_file(path),
                )

            elif kind == "col":
                path, col = self._item_col_data(item)
                menu.addAction(f"Rename '{col}'", lambda: self.ren_one(item, path, col))
                menu.addAction(f"Delete '{col}'", lambda: self.del_items([item]))

            elif kind == "event":
                path, evt_id = self._item_event_data(item)
                menu.addAction("Edit Events...", lambda: self.dlg_edit_event(path, evt_id))

        else:
            file_paths = [self._item_file_path(i) for i in sel if self._item_kind(i) == "file"]
            col_items = [i for i in sel if self._item_kind(i) == "col"]

            if file_paths:
                menu.addAction("Normalize...", lambda: self.dlg_normalize_files(file_paths))
                if any(p in self.files and self.files[p].is_normalized for p in file_paths):
                    menu.addAction("Remove Normalization", lambda: self.dlg_denormalize_files(file_paths))
                menu.addSeparator()
                menu.addAction(
                    self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCloseButton),
                    f"Unload {len(set(file_paths))} Files",
                    lambda: self.unload_files(file_paths),
                )

            if col_items:
                menu.addAction(f"Delete {len(col_items)} Columns", lambda: self.del_items(col_items))

        menu.exec(tree.viewport().mapToGlobal(pos))

    def del_items(self, items):
        group_cols = {}
        file_cols = {}
        for it in items:
            if self._item_kind(it) != "col":
                continue
            p, c = self._item_col_data(it)
            if not p:
                continue
            gid = self.file_group.get(p)
            if gid:
                group_cols.setdefault(gid, set()).add(c)
            else:
                file_cols.setdefault(p, set()).add(c)

        if not group_cols and not file_cols:
            return

        total_ops = 0
        affected_files = set()
        for gid, cols in group_cols.items():
            files = list(self.groups.get(gid, {}).get("files", []))
            affected_files.update(files)
            total_ops += len(cols) * len(files)
        for fp, cols in file_cols.items():
            affected_files.add(fp)
            total_ops += len(cols)

        if QMessageBox.question(
            self,
            "Delete",
            f"Delete {total_ops} columns across {len(affected_files)} files?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        self._push_undo_for_files(list(affected_files))

        self.is_updating_tree = True
        removed_by_file = {}

        for gid, cols in group_cols.items():
            files = list(self.groups.get(gid, {}).get("files", []))
            for fp in files:
                obj = self.files.get(fp)
                if not obj:
                    continue
                for c in cols:
                    if obj.delete_column(c):
                        removed_by_file.setdefault(fp, []).append(c)
            for fp in files:
                self.refresh_tree_node(fp)
            self._remove_style_keys(group_id=gid, cols=list(cols))

        for fp, cols in file_cols.items():
            obj = self.files.get(fp)
            if not obj:
                continue
            for c in cols:
                if obj.delete_column(c):
                    removed_by_file.setdefault(fp, []).append(c)
            self.refresh_tree_node(fp)
            self._remove_style_keys(filepath=fp, cols=list(cols))

        self.is_updating_tree = False

        for fp, cols in removed_by_file.items():
            self._sync_tabs_remove(fp, cols)

        self._refresh_tree_checks()
        self.trigger_plot_update()

    def ren_one(self, item, path, old):
        new, ok = QInputDialog.getText(self, "Rename", "New:", text=old)
        if not ok or not new or new == old:
            return

        gid = self.file_group.get(path)
        rename_map = {old: new}

        if gid and gid in self.groups:
            files = list(self.groups[gid]["files"])
            self._push_undo_for_files(files)
            for fp in files:
                self.files[fp].rename_column(old, new)
                self.refresh_tree_node(fp)
                self._sync_tabs_rename(fp, rename_map)
            self._rename_style_keys(rename_map, group_id=gid)
        else:
            self._push_undo_for_files([path])
            if self.files[path].rename_column(old, new):
                item.setText(0, new)
                item.setData(0, Qt.ItemDataRole.UserRole, ("col", path, new))
                self._sync_tabs_rename(path, rename_map)
                self._rename_style_keys(rename_map, filepath=path)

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

    def dlg_normalize_files(self, filepaths):
        if not filepaths:
            return
        n_points, ok = QInputDialog.getInt(
            self,
            "Normalize",
            "Number of points:",
            value=101,
            min=2,
            max=100000,
        )
        if not ok:
            return

        targets = set()
        for fp in filepaths:
            gid = self.file_group.get(fp)
            if gid and gid in self.groups:
                targets.update(self.groups[gid]["files"])
            else:
                targets.add(fp)

        if not targets:
            return

        self._push_undo_for_files(list(targets))
        for fp in targets:
            self.files[fp].normalize_points(n_points)
            self.refresh_tree_node(fp)

        self.trigger_plot_update()

    def dlg_denormalize_files(self, filepaths):
        if not filepaths:
            return

        targets = set()
        for fp in filepaths:
            gid = self.file_group.get(fp)
            if gid and gid in self.groups:
                targets.update(self.groups[gid]["files"])
            else:
                targets.add(fp)

        targets = [fp for fp in targets if fp in self.files and self.files[fp].is_normalized]
        if not targets:
            return

        self._push_undo_for_files(list(targets))
        for fp in targets:
            if self.files[fp].reset_normalization():
                self.refresh_tree_node(fp)

        self.trigger_plot_update()

    def add_event_dialog(self, filepath):
        start_dir = os.path.dirname(filepath) if filepath else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Add Event File",
            start_dir,
            "Event Files (*.mot *.sto *.csv *.txt);;All Files (*)",
        )
        if not path:
            return
        self._add_event_to_file(filepath, path)

    def _add_event_to_file(self, filepath, event_path):
        if filepath not in self.files:
            return
        df = self._load_event_file(event_path)
        if df is None or df.empty:
            QMessageBox.warning(self, "Event", "Failed to read event file or file is empty.")
            return

        evt_id = f"event_{self.next_event_id}"
        self.next_event_id += 1
        labels = list(df["eventlabel"].astype(str).unique())
        colors = self._assign_event_colors(labels, existing=None)
        evt = {
            "id": evt_id,
            "name": os.path.basename(event_path),
            "data": df,
            "colors": colors,
            "path": event_path,
        }
        self.file_events.setdefault(filepath, []).append(evt)

        file_item = self._find_file_item(filepath)
        if file_item:
            self._add_event_item(file_item, filepath, evt)
            file_item.setExpanded(True)

    def rename_group(self, group_id):
        if not group_id or group_id not in self.groups:
            return
        current = self.groups[group_id]["name"]
        new, ok = QInputDialog.getText(self, "Rename Group", "Group name:", text=current)
        if ok and new and new != current:
            self.groups[group_id]["name"] = new
            self._update_group_title(group_id)
            self.trigger_plot_update()

    def move_out_of_group(self, filepath):
        if filepath not in self.file_group:
            return
        self.is_updating_tree = True
        self._detach_file_from_group(filepath, target_ws_id=self.default_workspace_id)
        self.is_updating_tree = False
        current_tab = self.tab_widget.currentWidget()
        if current_tab:
            self._rebuild_checked_items(current_tab)
        self._refresh_tree_checks()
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

    def dlg_edit_event(self, filepath, evt_id):
        evt = self._find_event_set(filepath, evt_id)
        if not evt:
            return
        df = evt.get("data")
        if df is None or df.empty:
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("Edit Events")
        dlg.setMinimumWidth(520)
        layout = QVBoxLayout(dlg)

        table = QTableWidget(len(df), 2)
        table.setHorizontalHeaderLabels(["eventlabel", "eventtime"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for i, row in df.iterrows():
            lab = QTableWidgetItem(str(row["eventlabel"]))
            t = QTableWidgetItem(str(row["eventtime"]))
            table.setItem(i, 0, lab)
            table.setItem(i, 1, t)
        layout.addWidget(table)

        layout.addWidget(QLabel("Event Colors (per label):"))
        labels = list(df["eventlabel"].astype(str).unique())
        colors = evt.get("colors", {})
        colors = self._assign_event_colors(labels, existing=colors)

        color_table = QTableWidget(len(labels), 2)
        color_table.setHorizontalHeaderLabels(["label", "color"])
        color_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        color_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        color_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        def set_color_cell(row, color_str):
            item = QTableWidgetItem(color_str)
            item.setForeground(QColor(color_str))
            color_table.setItem(row, 1, item)

        for i, label in enumerate(labels):
            color_table.setItem(i, 0, QTableWidgetItem(label))
            set_color_cell(i, colors.get(label, "#1E88E5"))

        def pick_color(row, _col):
            label_item = color_table.item(row, 0)
            if not label_item:
                return
            label = label_item.text()
            cur = colors.get(label, "#1E88E5")
            c = QColorDialog.getColor(QColor(cur), self, "Pick Color")
            if c.isValid():
                colors[label] = c.name()
                set_color_cell(row, c.name())

        color_table.cellDoubleClicked.connect(pick_color)
        layout.addWidget(color_table)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        rows = []
        for r in range(table.rowCount()):
            lab_item = table.item(r, 0)
            time_item = table.item(r, 1)
            if not lab_item or not time_item:
                continue
            label = lab_item.text().strip()
            if not label:
                continue
            try:
                t = float(time_item.text())
            except Exception:
                continue
            rows.append({"eventlabel": label, "eventtime": t})

        if not rows:
            QMessageBox.warning(self, "Event", "No valid event rows.")
            return

        new_df = pd.DataFrame(rows)
        new_labels = list(new_df["eventlabel"].astype(str).unique())
        new_colors = self._assign_event_colors(new_labels, existing=colors)

        evt["data"] = new_df
        evt["colors"] = new_colors
        self.trigger_plot_update()

    def dlg_adv_del(self, parent_item, path):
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

            cols = []
            for i in range(parent_item.childCount()):
                child = parent_item.child(i)
                if fnmatch.fnmatch(child.text(0), pattern):
                    cols.append(child.text(0))

            if not cols:
                QMessageBox.information(
                    self, "No Match", f"No columns match '{pattern}'."
                )
                return

            gid = self.file_group.get(path)
            if gid and gid in self.groups:
                files = list(self.groups[gid]["files"])
                self._push_undo_for_files(files)
                for fp in files:
                    obj = self.files.get(fp)
                    if not obj:
                        continue
                    for c in cols:
                        obj.delete_column(c)
                    self.refresh_tree_node(fp)
                    self._sync_tabs_remove(fp, cols)
                self._remove_style_keys(group_id=gid, cols=cols)
            else:
                self._push_undo_for_files([path])
                obj = self.files.get(path)
                if obj:
                    for c in cols:
                        obj.delete_column(c)
                self.refresh_tree_node(path)
                self._sync_tabs_remove(path, cols)
                self._remove_style_keys(filepath=path, cols=cols)

            self._refresh_tree_checks()
            self.trigger_plot_update()

    def dlg_adv_ren(self, parent_item, path):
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

            rename_map = {}
            for i in range(parent_item.childCount()):
                item = parent_item.child(i)
                old_name = item.text(0)
                if use_re:
                    new_name = pattern.sub(repl_s, old_name)
                else:
                    new_name = old_name.replace(find_s, repl_s)
                if new_name != old_name:
                    rename_map[old_name] = new_name

            if not rename_map:
                return

            gid = self.file_group.get(path)
            if gid and gid in self.groups:
                files = list(self.groups[gid]["files"])
                self._push_undo_for_files(files)
                for fp in files:
                    obj = self.files.get(fp)
                    if not obj:
                        continue
                    for old_name, new_name in rename_map.items():
                        obj.rename_column(old_name, new_name)
                    self.refresh_tree_node(fp)
                    self._sync_tabs_rename(fp, rename_map)
                self._rename_style_keys(rename_map, group_id=gid)
            else:
                self._push_undo_for_files([path])
                obj = self.files.get(path)
                if obj:
                    for old_name, new_name in rename_map.items():
                        obj.rename_column(old_name, new_name)
                self.refresh_tree_node(path)
                self._sync_tabs_rename(path, rename_map)
                self._rename_style_keys(rename_map, filepath=path)

            self._refresh_tree_checks()
            self.trigger_plot_update()
            QMessageBox.information(
                self, "Done", f"Renamed {len(rename_map)} columns."
            )

    def dlg_crop(self, path):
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

            gid = self.file_group.get(path)
            if gid and gid in self.groups:
                files = list(self.groups[gid]["files"])
                self._push_undo_for_files(files)
                for fp in files:
                    self.files[fp].crop_data(start, end, chk.isChecked())
            else:
                self._push_undo_for_files([path])
                obj.crop_data(start, end, chk.isChecked())

            self._refresh_tree_checks()
            self.trigger_plot_update()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), "icon.png")))
    window = OpenSimEditor()
    window.show()
    sys.exit(app.exec())
