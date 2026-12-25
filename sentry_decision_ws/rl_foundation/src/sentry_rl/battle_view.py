"""Desktop spectator and authorized observation panes for one native Battle."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import signal
import sys
import tempfile
import tkinter as tk
from tkinter import ttk

from rmuc_arena.engine import MATCH_DURATION

from .battle_session import BattleSession, BattleState
from .battle_review import load_terminal_review
from .engine import RunConfig
from .live_fields import LiveFields
from .live_map import LiveMap
from .live_view import FOUNDATION_ROOT, LiveWindow, TEAM_COLORS


TITLE = "哨兵完整比赛验收 · Arena 2027"
DIAGNOSTIC_TITLE = "DIAGNOSTIC / ARENA GROUND TRUTH"
TEAM_NAMES = {"red": "红方", "blue": "蓝方", "draw": "平局"}
TRAIL_COLORS = {"red": "#bf9992", "blue": "#8eacc7"}


def _shown(value: object) -> str:
    if type(value) is float:
        return f"{value:g}"
    return "UNAVAILABLE" if value is None else str(value)


class BattleWindow(LiveWindow):
    def __init__(self, root: tk.Tk, match: BattleSession, arena: LiveMap, *, team: str) -> None:
        self.battle = BattleState()
        self._spectator_text = ""
        self._title = ""
        super().__init__(root, match, arena, team=team, geometry="1440x910")
        self.legend.configure(text="方块＝建筑　圆形编号＝原生双方机器人　线段＝诊断轨迹　区域轮廓＝Arena 几何")

    def _build_panels(self, content: ttk.Frame) -> tk.Text:
        panes = ttk.Panedwindow(content, orient="vertical")
        panes.grid(row=0, column=1, sticky="nsew")
        authorized = ttk.Frame(panes)
        spectator = ttk.Frame(panes)
        for section in (authorized, spectator):
            section.columnconfigure(0, weight=1)
            section.rowconfigure(1, weight=1)
            panes.add(section, weight=1)
        ttk.Label(authorized, text="哨兵实际 Observation", padding=(5, 3)).grid(row=0, column=0, sticky="w")
        ttk.Label(spectator, text=DIAGNOSTIC_TITLE, padding=(5, 3)).grid(row=0, column=0, sticky="w")
        self.spectator = self._text_area(spectator, 1, 0, width=52, height=10)
        return self._text_area(authorized, 1, 0, width=52, height=10)

    def _panel_groups(self, fields: LiveFields) -> tuple[tuple[str, tuple[str, ...]], ...]:
        return (*fields.panel(), fields.model_fields())

    def _draw_overlay(self) -> None:
        diagnostic = self.battle.diagnostic
        if self.layout is None or diagnostic is None:
            super()._draw_overlay()
            return
        overlay = (diagnostic.tick, diagnostic.phase, self.battle.battle_id)
        if overlay == self.last_overlay:
            return
        self.last_overlay = overlay
        self.canvas.delete("observation")
        for trail in self.battle.trails:
            for segment in trail.segments:
                if len(segment) >= 2:
                    coords = [value for point in segment for value in self.layout.field(*point)]
                    self.canvas.create_line(*coords, fill=TRAIL_COLORS[trail.team], tags=("observation", "trail"))

        by_id = {row.structure_id: row for row in diagnostic.structures}
        for ident, landmark in self.arena.structures.items():
            structure = by_id.get(ident)
            point = structure.position if structure and structure.position is not None else landmark.field
            x, y = self.layout.field(*point)
            hp = _shown(structure.hp if structure else None)
            self.canvas.create_rectangle(x - 8, y - 8, x + 8, y + 8, fill=TEAM_COLORS[landmark.team],
                                         outline="#333333", tags=("observation", f"structure-{ident}"))
            label_offset = 53 if landmark.kind == "base" else 14
            self.canvas.create_text(x, y - label_offset, text=f"{landmark.label} {hp} HP", anchor="s",
                                    fill="#202020", tags=("observation",))

        for robot in diagnostic.robots:
            if robot.position is None:
                continue
            x, y = self.layout.field(*robot.position)
            radius = 11 if robot.slot == 7 else 9
            color = TEAM_COLORS[robot.team] if robot.alive else "#777777"
            if robot.yaw_rad is not None:
                heading = (robot.position[0] + .60 * math.cos(robot.yaw_rad),
                           robot.position[1] + .60 * math.sin(robot.yaw_rad))
                end_x, end_y = self.layout.field(*heading)
                self.canvas.create_line(x, y, end_x, end_y, fill=color, width=2, tags=("observation",))
            self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=color,
                                    outline="#202020", width=3 if robot.slot == 7 else 1,
                                    tags=("observation", f"robot-{robot.entity_id}"))
            self.canvas.create_text(x, y, text=str(robot.entity_id), fill="white", font=("TkDefaultFont", 8, "bold"),
                                    tags=("observation",))

    def _render(self, state: BattleState) -> None:
        self.battle = state
        title = TITLE + (" · 终局回看" if state.recorded else "")
        if title != self._title:
            self._title = title
            self.root.title(title)
        super()._render(state)
        diagnostic = state.diagnostic
        if diagnostic is None:
            self._write_diagnostic("等待原生 Battle")
            return
        winner = TEAM_NAMES.get(diagnostic.winner, _shown(diagnostic.winner))
        episode = state.model.snapshot.episode_id
        task = state.task or "UNAVAILABLE"
        if state.target_key:
            task += f" → {state.target_key}"
        result = f" · 终局 {winner} / {_shown(diagnostic.reason)}" if diagnostic.phase == "finished" else ""
        phase = "paused" if state.phase.value == "PAUSED" else diagnostic.phase
        source = "已记录终局  ·  " if state.recorded else ""
        self.top.configure(text=(
            f"{source}阶段 {phase}  ·  仿真 {diagnostic.sim_seconds:.2f} s  ·  剩余 {diagnostic.remaining_seconds:.2f} s"
            f"  ·  tick {diagnostic.tick}  ·  墙钟 {state.wall_seconds:.1f} s  ·  {state.speed:.2f}×{result}\n"
            f"Episode {episode}  ·  Battle {state.battle_id}  ·  {state.control_mode}\n"
            f"任务 {task}  ·  原因 {state.decision_reason or 'UNAVAILABLE'}"
            f"  ·  执行 {state.execution_state or 'UNAVAILABLE'}  ·  中断 {state.interrupt_reason or 'UNAVAILABLE'}"
        ))
        buildings = {row.structure_id: row for row in diagnostic.structures}
        score = "  ·  ".join(f"{self.arena.structures[ident].label} {_shown(buildings[ident].hp)} HP"
                            for ident in (1, 3, 4, 2) if ident in buildings and ident in self.arena.structures)
        degree = "  ·  ".join(f"{TEAM_NAMES[row.team]} {_shown(row.control_degree)}" for row in diagnostic.teams)
        self.score.configure(text=f"{score}\n累计控制度 {degree}  ·  地图标记与轨迹为诊断数据")
        lines = []
        for worker in state.workers:
            state_label = ("禁用" if worker.disabled else "运行") if worker.alive else "已回收"
            lines.append(f"{TEAM_NAMES[worker.team]} worker {state_label}  ·  决策 {worker.calls}  ·  异常 {worker.errors}")
        lines.append("")
        for robot in diagnostic.robots:
            coords = ", ".join(f"{value:.2f}" for value in robot.position) if robot.position else "UNAVAILABLE"
            yaw = f"{robot.yaw_rad:.2f} rad" if robot.yaw_rad is not None else "UNAVAILABLE"
            lines.append(f"{robot.entity_id}  ({coords})  HP {_shown(robot.hp)}/{_shown(robot.max_hp)}  yaw {yaw}  {robot.activity}")
        lines.append("")
        for building in diagnostic.structures:
            lines.append(f"{TEAM_NAMES[building.team]} {building.kind}  HP {_shown(building.hp)}/{_shown(building.max_hp)}"
                         f"  控制 {_shown(building.controller)}  ·  {_shown(building.control)}")
        lines.append("")
        lines.append("字段  |  Arena  |  观测  |  对照")
        for row in state.comparison:
            tick = f" @tick {row.sample_tick}" if row.sample_tick is not None else ""
            lines.append(f"{row.label}  |  {_shown(row.diagnostic)}  |  {_shown(row.observed)}  |  {row.result}{tick}")
        if diagnostic.zones:
            lines.append("\n场地区域")
            lines.extend(f"{zone.zone_id}  控制 {_shown(zone.owner)}  进度 {_shown(zone.progress)}"
                         f"  占用 {', '.join(zone.occupants) or '无'}" for zone in diagnostic.zones)
        self._write_diagnostic("\n".join(lines))

    def _write_diagnostic(self, text: str) -> None:
        if text == self._spectator_text:
            return
        self._spectator_text = text
        offset = self.spectator.yview()[0]
        self.spectator.configure(state="normal")
        self.spectator.delete("1.0", "end")
        self.spectator.insert("end", text)
        self.spectator.configure(state="disabled")
        self.spectator.yview_moveto(offset)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", choices=("red", "blue"), default="red", help="side of the controlled sentry")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=FOUNDATION_ROOT.parent / "artifacts" / "rl_battle")
    parser.add_argument("--no-autostart", action="store_true")
    parser.add_argument("--review", type=Path, help="open the recorded terminal frame without starting another match")
    args = parser.parse_args(argv)
    try:
        review = load_terminal_review(args.review) if args.review else None
        team = review.model.snapshot.team if review else args.team
        config = RunConfig(team=team, duration=MATCH_DURATION, seed=args.seed)
        arena = LiveMap.load()
        root = tk.Tk()
    except (OSError, KeyError, ValueError, tk.TclError) as error:
        parser.exit(2, f"无法打开完整比赛窗口 · {error}\n")
    try:
        args.output_root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(dir=args.output_root, prefix=datetime.now().strftime("%Y%m%d-battle.")))
        print(f"Arena Battle evidence {directory.resolve()}", flush=True)
        match = BattleSession(config, directory, autostart=not args.no_autostart, review=review)
        try:
            window = BattleWindow(root, match, arena, team=config.team)
            signal.signal(signal.SIGINT, lambda *_: window.shutdown())
            signal.signal(signal.SIGTERM, lambda *_: window.shutdown())
            root.mainloop()
        finally:
            match.close()
    except (OSError, RuntimeError, TimeoutError, ValueError, tk.TclError) as error:
        print(f"Arena 完整比赛窗口 · {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
