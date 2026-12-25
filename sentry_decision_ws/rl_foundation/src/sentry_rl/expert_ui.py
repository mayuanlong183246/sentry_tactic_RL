"""Paused Arena demonstration desk. No spectator, engine or diagnostic feed."""
import argparse
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from .decision import DecisionSession, ExpertAPI, ORDER, Phase
from .engine import RunConfig
from .live_map import LiveMap
from .observation import Status
from .policy_observation import NAMES, VERSION


def positions(model):
    fields = {f.key: f for f in model.facts}
    for slot in (1, 3, 4, 7):
        x, y = [fields[f"data.robots[{slot}].position.{axis}"] for axis in "xy"]
        identity = slot + (100 if model.snapshot.team == "blue" else 0)
        if x.sample_tick == y.sample_tick and all(
                f.status == Status.VALID and f.entity_id == identity and f.frame == "rmuc_2027_field" for f in (x, y)):
            yield slot, x.value, y.value


class Desk:
    def __init__(self, root, session, expert):
        self.root, self.session = root, session
        self.api = ExpertAPI(session, expert)
        self.pending = self.request = None
        self.running = False
        self.map = LiveMap.load()
        root.title("Arena 2027   /   示范采集   ·   "+session.source)
        root.geometry("1210x820")
        root.protocol("WM_DELETE_WINDOW", self.stop)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.header = ttk.Label(root, font=("", 14, "bold"), padding=10)
        self.header.grid(row=0, column=0, columnspan=2, sticky="w")
        self.canvas = tk.Canvas(root, width=730, height=374, bg="#eef2f5", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _: self.render_map())
        self.detail = tk.Text(root, width=49, height=28, font=("TkFixedFont", 10), padx=8, pady=8)
        self.detail.grid(row=1, column=1, rowspan=2, sticky="nsew")
        bar = ttk.Frame(root, padding=5)
        bar.grid(row=2, column=0, sticky="ew")
        self.buttons, self.reasons = {}, {}
        for i, action in enumerate(session.registry.actions):
            key = action.action_id
            r, c = i % 6, i//6
            cell = ttk.Frame(bar, padding=2)
            cell.grid(row=r, column=c, sticky="ew")
            bar.columnconfigure(c, weight=1)
            btn = ttk.Button(cell, text=key+"   "+action.semantic_name, command=lambda k=key: self.choose(k))
            btn.pack(fill="x")
            self.buttons[key] = btn
            self.reasons[key] = ttk.Label(cell, foreground="#8b4b2b", wraplength=344, font=("", 9))
            self.reasons[key].pack(anchor="w")
        foot = ttk.Frame(root, padding=8)
        foot.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.notice = ttk.Label(foot, foreground="#184f79")
        self.notice.pack(anchor="w")
        ttk.Label(foot, text="理由").pack(side="left")
        self.note = ttk.Entry(foot, width=22)
        self.note.pack(side="left")
        ttk.Label(foot, text="  置信度 0–1").pack(side="left")
        self.confidence = ttk.Entry(foot, width=6)
        self.confidence.pack(side="left")
        for title, cmd in [("取消选择", self.cancel), ("提交并推进", self.submit),
                           ("跳过本轮", lambda: self.submit(skip=True)), ("接管并截断", self.takeover),
                           ("停止", self.stop)]:
            ttk.Button(foot, text=title, command=cmd).pack(side="left", padx=4)
        self.refresh()

    def render_map(self):
        if not hasattr(self, "ref"):
            return
        c = self.canvas
        t = self.map.transform(c.winfo_width(), c.winfo_height())
        c.delete("all")
        self.map.draw(c, t)
        for slot, x, y in positions(self.ref.display.model):
            u, v = t.field(x, y)
            color = "#005b58" if slot == 7 else "#375677"
            c.create_oval(u-10, v-10, u+10, v+10, fill=color, outline="white", width=2)
            c.create_text(u, v, text=str(slot), fill="white")
        if self.pending and self.pending.action_id:
            reg = self.session.registry
            point = reg.resolve_target(self.pending.action_id, self.session.config.team, reg.config_version)
            x, y = t.field(point.x, point.y)
            c.create_oval(x-7, y-7, x+7, y+7, outline="#d45710", width=3)

    def refresh(self):
        s = self.session
        self.ref = self.api.present()
        snap = self.ref.display.model.snapshot
        last = s.last or {}
        self.header.configure(text=f"{snap.team}  ·  {snap.sim_seconds:.2f} s   /   决策 {s.count+1}   ·   暂停"
                              f"      上轮 {last.get('selected') or '—'}   {last.get('result','')}"
                              f"    在途 {s.in_flight() or '—'}")
        self.notice.configure(text=f"{self.api.expert_id}  ·  {VERSION}   |   选择合法动作后提交，跳过会保持在途任务")
        p = s.policy(self.ref.display)
        lines = []
        for i, name in enumerate(NAMES):
            if i in (0, 30, 36, 45, 54, 63, 68):
                lines.append({0: "自身 / 队友 / 比赛", 30: "离散状态", 36: "5 秒变化", 45: "15 秒变化",
                              54: "30 秒变化", 63: "任务记忆", 68: "独立布尔观测"}[i])
            value = p.values[i] if p.status[i] == Status.VALID else Status(p.status[i]).name
            lines.append(f"{name}  {value:.3f}" if type(value) is float else f"{name}  {value}")
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("end", "\n".join(lines))
        self.detail.configure(state="disabled")
        for key, info in s.eligibility().items():
            self.buttons[key].configure(state="normal" if info["available"] else "disabled")
            self.reasons[key].configure(text=" / ".join(info["reasons"]) or ("可选  ·  仅验到达" if info["notes"] else "可选"))
        self.render_map()

    def choose(self, key):
        if self.running or self.session.phase != Phase.PAUSED:
            return
        self.pending = self.api.select(self.ref, key, replaces=self.pending.selection_id if self.pending else None)
        self.notice.configure(text="待提交   "+str(key))
        self.render_map()

    def cancel(self):
        if self.pending and not self.running:
            self.api.cancel_selection(self.pending.selection_id)
            self.pending = None
            self.notice.configure(text="选择已取消")
            self.render_map()

    def pump(self, tick):
        if tick % 4 == 0:
            self.header.configure(text=f"执行中    {tick/20:.2f} s    ·    地图为上次决策快照")
            self.root.update()
        return self.request

    def submit(self, skip=False):
        if self.running or self.session.phase != Phase.PAUSED:
            return
        if skip:
            self.choose(None)
        if not self.pending:
            self.notice.configure(text="请先选择动作")
            return
        self.running = True
        try:
            value = self.confidence.get().strip()
            result = self.api.submit(self.pending, confidence=float(value) if value else None,
                                     rationale=self.note.get(), pump=self.pump)
            self.pending = None
            for entry in (self.confidence, self.note):
                entry.delete(0, "end")
            if self.session.phase == Phase.RUNNING:
                self.refresh()
            if self.session.phase == Phase.ENDED:
                self.header.configure(text="本局结束   "+str(self.session.episode_path))
                self.session.close()
                if self.request == "stop":
                    self.root.destroy()
            elif not result.accepted:
                self.notice.configure(text="提交未接受   "+result.reason)
        except (ValueError, RuntimeError) as exc:
            self.notice.configure(text=str(exc))
        finally:
            self.running = False

    def takeover(self):
        if self.running:
            self.request = "takeover"
        elif self.session.phase == Phase.PAUSED:
            self.cancel()
            self.session.stop(reason="takeover")
            self.session.close()
            self.header.configure(text="接管已截断本局，后续操作不计入示范")

    def stop(self):
        if self.running:
            self.request = "stop"
        else:
            self.session.close()
            self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--team", choices=("red", "blue"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with DecisionSession(RunConfig(seed=args.seed, team=args.team, duration=420), args.output,
                         source="human_expert") as session:
        session.reset()
        app = Desk(tk.Tk(), session, args.expert)
        app.root.mainloop()
