"""Desktop editing mode for the Arena 2027 public map."""
import argparse
from copy import deepcopy
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .action_points import CONTRACT, TEAMS, PointStore, check_document, check_point, open_document, public_geometry
from .live_map import LiveMap


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[3] / 'config' / 'rl_action_points'
COLORS = {'red': '#b33639', 'blue': '#245ea4'}
SIDES = {'red': '红方', 'blue': '蓝方'}
GROUPS = {'A': '进攻', 'D': '防守', 'M': '机动', 'R': '恢复'}


class PointEditor:
    def __init__(self, root, directory):
        self.root, self.store = root, PointStore(directory)
        self.map = LiveMap.load()
        self.layout = public_geometry().layout
        self.team, self.action_id = 'red', next(iter(CONTRACT['actions']))
        self.doc = self.saved = self.token = self.transform = None
        self.history = []
        self.drag = None
        self.entry_dirty = False
        self.filling = False
        self.pending_input = None
        root.title('Arena 2027 · 导航点编辑器')
        root.geometry('1370x760')
        root.minsize(1000, 590)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(1, weight=1)
        top = ttk.Frame(root, padding=(10, 7))
        top.grid(row=0, column=0, columnspan=3, sticky='ew')
        self.side = tk.StringVar(value=self.team)
        self.side_buttons = {}
        for team in TEAMS:
            btn = ttk.Radiobutton(top, text=SIDES[team], value=team, variable=self.side,
                                  command=lambda side=team: self.choose(side, self.action_id))
            btn.pack(side='left', padx=4)
            self.side_buttons[team] = btn
        self.header = ttk.Label(top, padding=(15, 0), anchor='w')
        self.header.pack(side='left', fill='x', expand=True)
        self.tree = ttk.Treeview(root, show='tree headings', columns=('status',), selectmode='browse')
        self.tree.heading('#0', text='语义动作')
        self.tree.heading('status', text='检查')
        self.tree.column('#0', width=245, stretch=False)
        self.tree.column('status', width=66, anchor='center', stretch=False)
        self.tree.grid(row=1, column=0, sticky='nsew', padx=(8, 0))
        for group, title in GROUPS.items():
            self.tree.insert('', 'end', iid=group, text=title, open=True)
        for action_id, item in CONTRACT['actions'].items():
            self.tree.insert(action_id[0], 'end', iid=action_id, text=f"{action_id} {item['semantic_name']}")
        self.tree.bind('<<TreeviewSelect>>', self._tree_select)
        canvas_box = ttk.Frame(root, padding=(6, 0))
        canvas_box.grid(row=1, column=1, sticky='nsew')
        self.canvas = tk.Canvas(canvas_box, width=240, height=260, background='#f9f9f6', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.pointer = ttk.Label(canvas_box, text='单位 m · 原点右下 · +X 向左 · +Y 向上')
        self.pointer.pack(anchor='w')
        for event, callback in (('<Configure>', self._background), ('<Motion>', self._motion),
                                ('<ButtonPress-1>', self._press), ('<B1-Motion>', self._drag),
                                ('<ButtonRelease-1>', self._release)):
            self.canvas.bind(event, callback)
        panel = ttk.Frame(root, padding=(8, 7))
        panel.grid(row=1, column=2, sticky='nsw')
        self.detail = ttk.Label(panel, width=25, wraplength=192, justify='left')
        self.detail.pack(fill='x', pady=(0, 12))
        self.entries = {}
        self.variables = {}
        for key, label in (('x', 'X（米）'), ('y', 'Y（米）'), ('yaw_rad', 'yaw（弧度，可留空）')):
            ttk.Label(panel, text=label).pack(anchor='w')
            variable = tk.StringVar(root)
            self.variables[key] = variable
            entry = ttk.Entry(panel, textvariable=variable, width=20)
            entry.pack(fill='x', pady=(2, 8))
            variable.trace_add('write', self._typed)
            entry.bind('<Return>', lambda _: self.apply_values())
            entry.bind('<Escape>', lambda _: self._refresh())
            self.entries[key] = entry
        self.apply_button = ttk.Button(panel, text='应用数值', command=self.apply_values)
        self.apply_button.pack(fill='x')
        # Changing the warning text must not resize the map under the pointer.
        self.notes = ttk.Label(panel, width=25, wraplength=192, justify='left', foreground='#544419')
        self.notes.pack(fill='x', pady=9)
        bar = ttk.Frame(root, padding=8)
        bar.grid(row=2, column=0, columnspan=3, sticky='ew')
        self.buttons = {}
        for name, callback in (('删除当前点', self.delete), ('撤销', self.undo), ('恢复已保存', self.restore),
                               ('保存草稿', self.save), ('重新加载', self.reload), ('打开配置', self.open_copy),
                               ('导出草稿', self.export), ('导出正式', lambda: self.export('active')),
                               ('完整性检查', self.review), ('激活正式配置', self.activate)):
            button = ttk.Button(bar, text=name, command=callback)
            button.pack(side='left', padx=2)
            self.buttons[name] = button
        self.status = ttk.Label(root, padding=(10, 2, 10, 6), anchor='w', wraplength=1020)
        self.status.grid(row=3, column=0, columnspan=3, sticky='ew')
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.reload(initial=True)

    def _confirm(self, question):
        return messagebox.askyesno('导航点编辑器', question, parent=self.root)

    def _notice(self, text):
        self.status.configure(text=text)

    def _is_dirty(self):
        return self.entry_dirty or self.doc != self.saved

    def _point(self):
        if self.doc and self.action_id in self.doc['points']:
            return self.doc['points'][self.action_id][self.team]
        return None

    def _fill(self):
        if self.pending_input is not None:
            self.root.after_cancel(self.pending_input)
            self.pending_input = None
        self.filling = True
        point = self._point() or {}
        for key, entry in self.entries.items():
            entry.configure(state='normal')
            self.variables[key].set('' if point.get(key) is None else str(point[key]))
            if self.doc is None or self.action_id not in CONTRACT['points']:
                entry.configure(state='disabled')
        self.entry_dirty = False
        self.filling = False

    def _typed(self, *_):
        if self.filling:
            return
        self.entry_dirty = True
        if self.pending_input is None:
            self.pending_input = self.root.after_idle(self._preview)

    def _preview(self):
        self.pending_input = None
        if self.entry_dirty:
            self.apply_values(typing=True)

    def apply_values(self, typing=False):
        if not self.doc or self.action_id not in CONTRACT['points']:
            return False
        try:
            values = {key: entry.get().strip() for key, entry in self.entries.items()}
            point = {key: None if key == 'yaw_rad' and not value else float(value) for key, value in values.items()}
            self._set(point, refill=not typing)
        except ValueError as error:
            self.entry_dirty = True
            self.notes.configure(text=f'输入无效 · {error}')
            self._header()
            return False
        return True

    def _flush(self):
        return not self.entry_dirty or self.apply_values()

    def _set(self, point, *, refill=True):
        if point is not None:
            failures, _ = check_point(self.team, self.action_id, point)
            if failures:
                raise ValueError('、'.join(failures))
        old = self._point()
        if old != point:
            self.history.append((self.team, self.action_id, old))
            self.doc['points'][self.action_id][self.team] = point
        self.entry_dirty = False
        self._refresh(refill=refill)

    def _tree_select(self, _event):
        selected = self.tree.selection()
        if selected and selected[0] in CONTRACT['actions'] and selected[0] != self.action_id:
            self.choose(self.team, selected[0])

    def choose(self, team, action_id):
        if self._flush():
            self.team, self.action_id = team, action_id
        self.side.set(self.team)
        self.tree.selection_set(self.action_id)
        self._refresh()

    def _header(self):
        label = '读取失败' if self.doc is None else f"v{self.doc['config_version']} · " + (
            '有未保存修改' if self._is_dirty() else ('已保存' if self.token else '新草稿'))
        count = sum(point is not None for sides in self.doc['points'].values() for point in sides.values()) if self.doc else 0
        verification = '输入无效' if self.entry_dirty else f'通过硬性检查 {count}/22'
        self.header.configure(text=f'Action Space V1.0　 rmuc2027 / {self.map.revision}　 {label}　 {verification}')

    def _refresh(self, *, refill=True):
        if refill:
            self._fill()
        self._header()
        for action_id, item in CONTRACT['actions'].items():
            if item['target_type'] == 'dynamic':
                state = '动态'
            elif self.doc is None:
                state = '不可用'
            else:
                state = '已校验' if self.doc['points'][action_id][self.team] else '未配置'
            self.tree.set(action_id, 'status', state)
        item = CONTRACT['actions'][self.action_id]
        self.detail.configure(text=f"{SIDES[self.team]} · {self.action_id}\n{item['semantic_name']}\n{item['target_key']}")
        fixed = self.action_id in CONTRACT['points']
        point = self._point()
        self.apply_button.state(['!disabled'] if self.doc and fixed else ['disabled'])
        if point:
            _, remarks, _ = check_document(self.doc, stored=False)
            note = '\n'.join(remarks[f'{self.action_id}.{self.team}']) or '点位通过静态检查'
        elif fixed:
            note = '点击地图或输入坐标。Ctrl+单击可在已有标记上取点。'
        else:
            note = '动态目标 · NOT_IMPLEMENTED\n缺少队友目标来源'
        self.notes.configure(text=note)
        for name, button in self.buttons.items():
            button.state(['!disabled'] if self.doc or name == '重新加载' else ['disabled'])
        self._markers()

    def _background(self, event):
        transform = self.transform = self.map.transform(event.width, event.height, padding=27)
        self.map.draw(self.canvas, transform)
        self.canvas.delete('labels')
        for coord in range(int(self.map.width) + 1):
            left, top = transform.field(coord, self.map.height)
            _, bottom = transform.field(coord, 0)
            self.canvas.create_line(left, top, left, bottom, fill='#babbb2', dash=(1, 5), tags='labels')
            if coord % 2 == 0:
                self.canvas.create_text(left, bottom + 10, text=str(coord), tags='labels')
        for coord in range(int(self.map.height) + 1):
            left, top = transform.field(self.map.width, coord)
            right, _ = transform.field(0, coord)
            self.canvas.create_line(left, top, right, top, fill='#babbb2', dash=(1, 5), tags='labels')
            self.canvas.create_text(right + 11, top, text=str(coord), tags='labels')
        for structure in self.map.structures.values():
            px, py = transform.field(*structure.field)
            self.canvas.create_rectangle(px-5, py-5, px+5, py+5, fill=COLORS[structure.team], tags='labels')
            self.canvas.create_text(px, py-12, text=structure.label, tags='labels')
        for zone in self.layout['zones']:
            label = {'central': '高地卡', 'fortress': '堡垒', 'supply': '补给', 'road': '通道'}.get(zone['kind'])
            if zone['kind'] == 'tunnel' and zone['id'].endswith('_1'):
                label = '洞口区'
            if label and (zone['kind'] != 'road' or zone['id'].endswith('_0')):
                self.canvas.create_text(*transform.native(zone['x'], zone['y']), text=label, fill='#4a514a',
                                        font=('TkDefaultFont', 8), tags='labels')
        self._markers()

    def _markers(self):
        self.canvas.delete('point')
        if not self.transform or not self.doc:
            return
        used = []
        for side in sorted(TEAMS, key=lambda side: side == self.team):
            for action_id, sides in self.doc['points'].items():
                point = sides[side]
                if point is None:
                    continue
                px, py = self.transform.field(point['x'], point['y'])
                selected = (side, action_id) == (self.team, self.action_id)
                color = COLORS[side] if side == self.team else {'red': '#bd898b', 'blue': '#8dabc7'}[side]
                tag = ('point', f'point-{side}-{action_id}')
                self.canvas.create_oval(px-5, py-5, px+5, py+5, fill=color, outline='#171717' if selected else color,
                                        width=3 if selected else 1, tags=tag)
                label_y = py-9
                while any(abs(px-old_x) < 45 and abs(label_y-old_y) < 14 for old_x, old_y in used):
                    label_y += 15
                used.append((px, label_y))
                self.canvas.create_text(px+7, label_y, text=action_id, anchor='w', fill=color, tags=tag)

    def _coords(self, event):
        if not self.transform:
            raise ValueError('等待地图布局')
        return tuple(round(number, 2) for number in self.transform.pixel_to_field(event.x, event.y))

    def _motion(self, event):
        try:
            field_x, field_y = self._coords(event)
            self.pointer.configure(text=f'X {field_x:.2f} m　 Y {field_y:.2f} m　 |　+X 向左　+Y 向上')
        except ValueError:
            self.pointer.configure(text='场地外')

    def _press(self, event):
        if not self.doc or not self._flush():
            return
        if not event.state & 0x4:
            for hit in reversed(self.canvas.find_overlapping(event.x-2, event.y-2, event.x+2, event.y+2)):
                for tag in self.canvas.gettags(hit):
                    if tag.startswith(f'point-{self.team}-'):
                        self.choose(self.team, tag.rsplit('-', 1)[1])
                        self.drag = (event.x, event.y)
                        return
        if self.action_id in CONTRACT['points']:
            self._place(event)

    def _place(self, event):
        try:
            field_x, field_y = self._coords(event)
            self._set({'x': field_x, 'y': field_y, 'yaw_rad': (self._point() or {}).get('yaw_rad')})
        except ValueError as error:
            self._notice(f'{self.action_id}.{self.team} · {error}')

    def _drag(self, event):
        self._motion(event)
        if self.drag:
            try:
                field_x, field_y = self._coords(event)
                self.pointer.configure(text=f'移动 {self.action_id} 至 X {field_x:.2f} m　Y {field_y:.2f} m · 松开确认')
                self.filling = True
                self.variables['x'].set(str(field_x))
                self.variables['y'].set(str(field_y))
                self.filling = False
                self.canvas.delete('drag')
                self.canvas.create_oval(event.x-6, event.y-6, event.x+6, event.y+6, outline=COLORS[self.team], width=2, tags='drag')
            except ValueError:
                pass

    def _release(self, event):
        if self.drag is None:
            return
        if self.drag and self.drag != (event.x, event.y):
            self._place(event)
        self.drag = None
        self.canvas.delete('drag')
        self._fill()

    def delete(self):
        if self._point() and self._confirm(f'删除 {self.action_id}.{self.team} 点位？'):
            self._set(None)

    def undo(self):
        if self.history:
            self.team, self.action_id, point = self.history.pop()
            self.doc['points'][self.action_id][self.team] = point
            self.entry_dirty = False
            self.choose(self.team, self.action_id)

    def restore(self):
        if self._confirm('放弃当前编辑，恢复最近保存的状态？'):
            self.doc = deepcopy(self.saved)
            self.history.clear()
            self._refresh()

    def reload(self, initial=False):
        if not initial and self._is_dirty() and not self._confirm('放弃未保存编辑并读取磁盘配置？'):
            return
        try:
            self.saved, self.token = self.store.load()
            self.doc = deepcopy(self.saved)
            self._notice(f'草稿路径　{self.store.draft}')
        except (OSError, ValueError) as error:
            self.doc = self.saved = self.token = None
            self._notice(f'读取失败 · {error}')
        self.history.clear()
        self.entry_dirty = False
        self.choose(self.team, self.action_id)

    def save(self):
        if not self.doc or not self._flush():
            return
        try:
            self.saved, self.token = self.store.save(self.doc, self.token)
            self.doc = deepcopy(self.saved)
            self._notice(f'已保存并读回草稿　{self.store.draft}')
            self._refresh()
        except (OSError, ValueError) as error:
            self._notice(f'保存失败 · {error}')

    def review(self):
        if not self.doc or not self._flush():
            return
        summary, warnings, missing = check_document(self.doc, stored=False)
        window = tk.Toplevel(self.root)
        window.title('导航点完整性检查')
        report = tk.Text(window, width=76, height=22, wrap='word')
        scroll = ttk.Scrollbar(window, command=report.yview)
        scroll.pack(side='right', fill='y')
        report.configure(yscrollcommand=scroll.set)
        report.pack(fill='both', expand=True)
        lines = [f"已配置 {summary['configured']}/22", '待配置　' + ('、'.join(missing) or '无')]
        lines += [f'{label}　' + ('；'.join(notes) or '已通过') for label, notes in warnings.items()]
        report.insert('1.0', '\n'.join(lines))
        report.configure(state='disabled')

    def activate(self):
        if not self.doc or self._is_dirty() or not self.token:
            return self._notice('请先保存草稿，再激活')
        try:
            summary, _, missing = check_document(self.doc)
            if not summary['complete']:
                raise ValueError('未配置 ' + ', '.join(missing))
            if self._confirm(f"激活已保存的 v{self.doc['config_version']}？请确认已审核完整性检查中的警告。"):
                self.store.activate(self.token)
                self._notice(f'已激活并读回正式配置　{self.store.active}')
        except (OSError, ValueError) as error:
            self._notice(f'激活失败 · {error}')

    def open_copy(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[('JSON', '*.json')])
        if not path:
            return
        try:
            incoming = open_document(path)
            if not self._confirm('将所选文件载入当前编辑区？保存草稿后才写入磁盘。'):
                return
            self.doc['points'] = incoming['points']
            self.history.clear()
            self._refresh()
            self._notice(f'已读取点位　{path}')
        except (OSError, ValueError) as error:
            self._notice(f'打开失败 · {error}。当前草稿仍是原文件。')

    def export(self, state='draft'):
        if state == 'draft' and (self._is_dirty() or not self.token):
            return self._notice('请先保存要导出的草稿')
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension='.json', initialfile=f'action-points-{state}.json')
        if path:
            try:
                self.store.export(path, self.token, state=state)
                self._notice(f'已导出　{path}')
            except (OSError, ValueError) as error:
                self._notice(f'导出失败 · {error}')

    def close(self):
        if not self._is_dirty() or self._confirm('放弃未保存修改并退出？'):
            self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-dir', type=Path, default=DEFAULT_DIRECTORY)
    args = parser.parse_args(argv)
    try:
        root = tk.Tk()
        PointEditor(root, args.config_dir)
    except (tk.TclError, OSError, ValueError) as error:
        parser.exit(2, f'无法打开编辑器 · {error}\n')
    root.mainloop()
    return 0
