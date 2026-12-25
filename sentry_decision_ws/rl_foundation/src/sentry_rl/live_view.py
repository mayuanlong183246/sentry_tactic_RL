"""Open the local Arena 2027 observation window."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import signal
import sys
import tempfile
import tkinter as tk
from tkinter import ttk

from .engine import RunConfig
from .execution import ActionRegistry
from .live_fields import LiveFields
from .live_map import LiveMap
from .live_match import LiveMatch, LiveState
from .session import Phase


TITLE = "哨兵实时观测 · Arena 2027"
TEAM_COLORS = {"red": "#bd3939", "blue": "#2b65a4"}
PHASE_LABELS = {
    Phase.NEW: "待启动", Phase.READY: "就绪", Phase.RUNNING: "运行中", Phase.PAUSED: "已暂停",
    Phase.ENDED: "已结束", Phase.BROKEN: "故障", Phase.CLOSED: "已关闭",
}
MISSING = "UNAVAILABLE"
FOUNDATION_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = Path(__file__).with_name("config") / "live_view.json"


class LiveWindow:
    def __init__(self, root: tk.Tk, match: LiveMatch, arena: LiveMap, *, team: str,
                 geometry: str = "1280x860") -> None:
        self.root, self.match, self.arena = root, match, arena
        self.team = team
        self.closing = False
        self.revision = -1
        self.fields: LiveFields | None = None
        self.layout = None
        self.last_overlay = None
        self.last_panel = ()
        self.last_event = 0
        self.pending_command = ""

        root.title(TITLE)
        root.geometry(geometry)
        root.minsize(940, 650)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        toolbar = ttk.Frame(root, padding=(10, 7))
        toolbar.grid(row=0, column=0, sticky="ew")
        self.start = ttk.Button(toolbar, text="启动", command=lambda: self._send(match.start))
        self.pause = ttk.Button(toolbar, text="暂停", command=self._pause_or_resume)
        self.end = ttk.Button(toolbar, text="结束本局", command=lambda: self._send(match.end))
        self.restart = ttk.Button(toolbar, text="重新开局", command=lambda: self._send(match.restart))
        for button in (self.start, self.pause, self.end, self.restart):
            button.pack(side="left", padx=(0, 6))
        self.controls = (self.start, self.pause, self.end, self.restart)
        self.phase = ttk.Label(toolbar, anchor="e")
        self.phase.pack(side="right", fill="x", expand=True)

        self.top = ttk.Label(root, padding=(10, 2, 10, 7), anchor="w", justify="left")
        self.top.grid(row=1, column=0, sticky="ew")

        content = ttk.Frame(root, padding=(8, 0, 8, 0))
        content.grid(row=2, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, minsize=342)
        content.rowconfigure(0, weight=1)
        field = ttk.Frame(content)
        field.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        field.columnconfigure(0, weight=1)
        field.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(field, background="#faf9f5", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._resize)
        self.score = ttk.Label(field, padding=(5, 5), anchor="w", justify="left")
        self.score.grid(row=1, column=0, sticky="ew")
        legend = "红蓝方块＝建筑　圆形编号＝己方已授权位置　细圆＝Arena 定义的区域半径"
        self.legend = ttk.Label(field, text=legend, padding=(5, 0, 5, 3))
        self.legend.grid(row=2, column=0, sticky="w")

        self.panel = self._build_panels(content)
        self.panel.tag_configure("section", font=("TkDefaultFont", 10, "bold"), spacing3=3)

        events = ttk.Frame(root, padding=(8, 2, 8, 8))
        events.grid(row=3, column=0, sticky="ew")
        events.columnconfigure(0, weight=1)
        ttk.Label(events, text="事件").grid(row=0, column=0, sticky="w")
        self.log = self._text_area(events, 1, 0, width=1, height=6)
        root.protocol("WM_DELETE_WINDOW", self.shutdown)
        self._poll()

    def _build_panels(self, content: ttk.Frame) -> tk.Text:
        return self._text_area(content, 0, 1, width=41, height=20)

    def _panel_groups(self, fields: LiveFields) -> tuple[tuple[str, tuple[str, ...]], ...]:
        return fields.panel()

    @staticmethod
    def _text_area(parent: ttk.Frame, row: int, column: int, *, width: int, height: int) -> tk.Text:
        holder = ttk.Frame(parent)
        holder.grid(row=row, column=column, sticky="nsew")
        holder.rowconfigure(0, weight=1)
        holder.columnconfigure(0, weight=1)
        text = tk.Text(holder, width=width, height=height, state="disabled", wrap="word",
                       padx=8, pady=5, relief="flat", borderwidth=0, background="#faf9f5",
                       foreground="#202020", font="TkDefaultFont")
        scroll = ttk.Scrollbar(holder, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        return text

    def _resize(self, event: tk.Event) -> None:
        self.layout = self.arena.transform(event.width, event.height)
        self.arena.draw(self.canvas, self.layout)
        self.last_overlay = None
        self._draw_overlay()

    def _draw_overlay(self) -> None:
        if self.layout is None:
            return
        buildings = self.fields.structures() if self.fields else ()
        robots = self.fields.robots() if self.fields else ()
        overlay = (buildings, robots)
        if overlay == self.last_overlay:
            return
        self.last_overlay = overlay
        self.canvas.delete("observation")
        statuses = {entry.structure_id: entry for entry in buildings}
        for ident, building in self.arena.structures.items():
            x, y = self.layout.field(*building.field)
            status = statuses.get(ident)
            hp = status.hp if status else MISSING
            control = status.control if status else MISSING
            self.canvas.create_rectangle(x - 8, y - 8, x + 8, y + 8, fill=TEAM_COLORS[building.team],
                                         outline="#313131", tags=("observation", f"structure-{ident}"))
            self.canvas.create_text(x, y - 13, text=f"{building.label} {hp}\n{control}", anchor="s",
                                    fill="#202020", justify="center", tags=("observation",))
        for robot in robots:
            if robot.position is None:
                continue
            x, y = self.layout.field(*robot.position)
            self.canvas.create_oval(x - 10, y - 10, x + 10, y + 10, fill=TEAM_COLORS[robot.team],
                                    outline="#202020", width=3 if robot.slot == 7 else 1,
                                    tags=("observation", f"robot-{robot.entity_id}"))
            self.canvas.create_text(x, y, text=str(robot.entity_id), fill="white",
                                    font=("TkDefaultFont", 8, "bold"), tags=("observation",))

    def _write_panel(self, groups: tuple) -> None:
        if groups == self.last_panel:
            return
        self.last_panel = groups
        offset = self.panel.yview()[0]
        self.panel.configure(state="normal")
        self.panel.delete("1.0", "end")
        for heading, lines in groups:
            self.panel.insert("end", heading + "\n", "section")
            self.panel.insert("end", "\n".join(lines) + "\n\n")
        self.panel.configure(state="disabled")
        self.panel.yview_moveto(offset)

    def _render(self, state: LiveState) -> None:
        self.fields = LiveFields(state.model, telemetry=state.telemetry) if state.model else None
        fields = self.fields
        self._draw_overlay()
        self.score.configure(text="\n".join(fields.summary_lines()) if fields else f"建筑与控制度 {MISSING}")
        self._write_panel(self._panel_groups(fields) if fields else (("观测", (MISSING,)),))
        team = "红方" if self.team == "red" else "蓝方"
        ended = f"  ·  终局 {state.end_reason}" if state.end_reason else ""
        message = state.error or self.pending_command
        self.phase.configure(text=f"{team}  ·  {PHASE_LABELS[state.phase]}{ended}" + (f"  ·  {message}" if message else ""))
        timing = fields.top_time() if fields else f"t={MISSING}"
        episode = state.model.snapshot.episode_id if state.model else MISSING
        action = state.task or MISSING
        if state.target_key:
            action += f" → {state.target_key}"
        acquisition = fields.timing_line() if fields else f"采集与接收 {MISSING}"
        self.top.configure(text=(f"哨兵 {timing}  ·  Episode {episode}\n"
                                 f"任务 {action}  ·  决策原因 {state.decision_reason or MISSING}\n"
                                 f"中断原因 {state.interrupt_reason or MISSING}  ·  执行 {state.execution_state or MISSING}\n"
                                 f"{acquisition}"))
        active = state.phase in (Phase.READY, Phase.RUNNING, Phase.PAUSED)
        self.start.configure(state="disabled" if active else "normal")
        self.pause.configure(state="normal" if state.phase in (Phase.RUNNING, Phase.PAUSED) else "disabled",
                             text="继续" if state.phase == Phase.PAUSED else "暂停")
        self.end.configure(state="normal" if active else "disabled")
        self.restart.configure(state="normal" if state.phase != Phase.NEW else "disabled")
        events = [event for event in state.events if event.sequence > self.last_event]
        if events:
            self.last_event = events[-1].sequence
            at_bottom = self.log.yview()[1] >= .99
            self.log.configure(state="normal")
            self.log.insert("end", "".join(f"t={event.sim_seconds:06.2f}s  {event.message}\n" for event in events))
            if int(self.log.index("end-1c").split(".")[0]) > 301:
                self.log.delete("1.0", "end-301lines")
            self.log.configure(state="disabled")
            if at_bottom:
                self.log.see("end")

    def _send(self, action) -> None:
        if not action():
            self.pending_command = "控制请求未入队"
            self.revision = -1
        else:
            self.pending_command = ""

    def _pause_or_resume(self) -> None:
        self._send(self.match.resume if self.match.snapshot().phase == Phase.PAUSED else self.match.pause)

    def _poll(self) -> None:
        if self.closing:
            if not self.match.alive:
                self.root.destroy()
                return
        else:
            state = self.match.snapshot()
            if self.revision != state.revision:
                self.revision = state.revision
                self._render(state)
        self.root.after(50, self._poll)

    def shutdown(self) -> None:
        if not self.closing:
            self.closing = True
            for button in self.controls:
                button.configure(state="disabled")
            self.phase.configure(text="正在回收本局 Arena 进程")
            self.match.request_close()


def main() -> int:
    if sys.argv[1:2] == ["--point-editor"]:
        from .point_editor import main as editor_main
        return editor_main(sys.argv[2:])
    if sys.argv[1:2] == ["--battle"]:
        from .battle_view import main as battle_main
        return battle_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.epilog = "Use --battle for a two-sided match, or --point-editor for the offline Arena 2027 map editor."
    try:
        settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.exit(2, f"无法读取窗口配置 · {error}\n")
    parser.add_argument("--team", choices=("red", "blue"), default=settings["team"])
    parser.add_argument("--duration", type=float, default=settings["duration_s"], help="match duration in simulation seconds")
    parser.add_argument("--seed", type=int, default=settings["seed"])
    parser.add_argument("--output-root", type=Path, default=FOUNDATION_ROOT.parent / "artifacts" / "rl_live")
    parser.add_argument("--fixture-motion", action="store_true", help="enable the existing short movement and hold fixture")
    parser.add_argument("--no-autostart", action="store_true")
    args = parser.parse_args()
    try:
        config = RunConfig(team=args.team, duration=args.duration, seed=args.seed)
        registry = ActionRegistry.load(FOUNDATION_ROOT / "tests/fixtures/actions.json") if args.fixture_motion else None
        arena = LiveMap.load()
        root = tk.Tk()
    except (OSError, ValueError, tk.TclError) as error:
        parser.exit(2, f"无法打开 Arena 实时窗口 · {error}\n")

    try:
        args.output_root.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(dir=args.output_root, prefix=datetime.now().strftime("%Y%m%d-live.")))
        print(f"Arena live viewer evidence {output.resolve()}", flush=True)
        match = LiveMatch(config, output, action_registry=registry, fixture_motion=args.fixture_motion,
                          autostart=not args.no_autostart)
        try:
            window = LiveWindow(root, match, arena, team=config.team, geometry=settings["geometry"])
            signal.signal(signal.SIGINT, lambda *_: window.shutdown())
            signal.signal(signal.SIGTERM, lambda *_: window.shutdown())
            root.mainloop()
        finally:
            match.close()
    except (OSError, RuntimeError, TimeoutError, tk.TclError) as error:
        print(f"Arena 实时窗口 · {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
