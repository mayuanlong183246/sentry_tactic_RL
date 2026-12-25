"""Render public Arena layout geometry independently of the live observation feed."""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Mapping

from rmuc_arena.engine import arena_map
from .observation import load_arena_backend

if TYPE_CHECKING:
    from tkinter import Canvas


Point = tuple[float, float]
ZONE_COLORS = {"red": "#ca6868", "blue": "#497db9", None: "#aaa8a2"}
_mapping = load_arena_backend("mapping")


def convert_field_axes(x: float, y: float, width: float, height: float) -> Point:
    """The project's 180-degree translation is its own inverse."""
    result = _mapping.field_position({"x": x, "y": y}, {"name": "rmuc2027", "width": width, "height": height})
    if not isinstance(result, dict):
        raise ValueError("坐标超出 rmuc_2027_field 边界")
    return result["x"], result["y"]


@dataclass(frozen=True)
class MapTransform:
    width: float
    height: float
    left: float
    top: float
    scale: float

    def native(self, x: float, y: float) -> Point:
        # Match the Arena MiniMap orientation, including downward-positive native Y.
        return self.left + x * self.scale, self.top + y * self.scale

    def field(self, x: float, y: float) -> Point:
        return self.native(*convert_field_axes(x, y, self.width, self.height))

    def pixel_to_field(self, px: float, py: float) -> Point:
        native_x = (px - self.left) / self.scale
        native_y = (py - self.top) / self.scale
        return convert_field_axes(round(native_x, 12), round(native_y, 12), self.width, self.height)


@dataclass(frozen=True)
class Structure:
    team: str
    kind: str
    label: str
    field: Point


@dataclass(frozen=True)
class Shape:
    layer: Literal["terrain", "restriction", "zone", "obstacle"]
    name: str
    kind: Literal["polygon", "oval"]
    points: tuple[Point, ...]
    fill: str = ""
    outline: str = ""
    dash: tuple[int, ...] = ()


def _rectangle(rect: dict) -> tuple[Point, ...]:
    half_w, half_h = rect["w"] / 2, rect["h"] / 2
    cx, cy = rect["x"] + half_w, rect["y"] + half_h
    # Mirrors the rotation centre in simulation/src/lib.rs wall_coordinates.
    angle = rect.get("rotation", 0)
    cos, sin = math.cos(angle), math.sin(angle)
    corners = ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h))
    return tuple((cx + dx * cos - dy * sin, cy + dx * sin + dy * cos) for dx, dy in corners)


def _points(vertices: list[list[float]]) -> tuple[Point, ...]:
    return tuple((x, y) for x, y in vertices)


def _zone(zone: dict) -> Shape:
    outline = ZONE_COLORS[zone.get("owner")]
    if zone.get("polygon"):
        return Shape("zone", zone["id"], "polygon", _points(zone["polygon"]), outline=outline)
    x, y, radius = zone["x"], zone["y"], zone["radius"]
    # card_contact_2027 uses the configured perimeter when no polygon is specified.
    return Shape("zone", zone["id"], "oval", ((x - radius, y - radius), (x + radius, y + radius)), outline=outline)


@dataclass(frozen=True)
class LiveMap:
    width: float
    height: float
    revision: str
    shapes: tuple[Shape, ...]
    structures: Mapping[int, Structure]
    fixtures: tuple[tuple[str, Point], ...]

    @classmethod
    def load(cls) -> LiveMap:
        layout = arena_map("rmuc2027")
        width, height = layout["width"], layout["height"]
        if (layout["name"], width, height) != ("rmuc2027", 28, 15):
            raise ValueError("public map does not match the RMUC 2027 field frame")

        shapes = []
        ground_color = {"platform": "#deded8", "ramp": "#e6e4dd", "bevel": "#e6e4dd", "bumps": "#e1ded5"}
        for tile in layout["terrain"]:
            points = _points(tile["polygon"]) if tile.get("polygon") else _rectangle(tile)
            shapes.append(Shape("terrain", tile["id"], "polygon", points, ground_color[tile["kind"]], "#c2c2bb"))
        for item in layout["forbidden"]:
            shapes.append(Shape("restriction", item["kind"], "polygon", _rectangle(item), outline="#9c9c95", dash=(3, 3)))
        shapes.extend(_zone(zone) for zone in layout["zones"])
        for wall in layout["obstacles"]:
            shapes.append(Shape("obstacle", wall["id"], "polygon", _rectangle(wall), "#92938f"))

        structures = {}
        # Both BattlefieldState structure IDs and area IDs follow this ordering.
        for kind, collection, name in (("base", "bases", "基地"), ("outpost", "outposts", "前哨")):
            for team, color in (("red", "红"), ("blue", "蓝")):
                x, y = layout[collection][team]
                structures[len(structures) + 1] = Structure(team, kind, f"{color}方{name}", convert_field_axes(x, y, width, height))
        fixtures = tuple(
            (item["kind"], (item["point"][0], item["point"][1])) for item in layout["field_geometry"]["fixtures"]
        )
        return cls(width, height, layout["layout_revision"], tuple(shapes), MappingProxyType(structures), fixtures)

    def transform(self, width: int, height: int, padding: int = 8) -> MapTransform:
        scale = min(max(1, width - 2 * padding) / self.width, max(1, height - 2 * padding) / self.height)
        left = (width - self.width * scale) / 2
        top = (height - self.height * scale) / 2
        return MapTransform(self.width, self.height, left, top, scale)

    def draw(self, canvas: Canvas, transform: MapTransform, tag: str = "map") -> None:
        canvas.delete(tag)
        canvas.create_rectangle(
            *transform.native(0, 0), *transform.native(self.width, self.height),
            fill="#f3f2ec", outline="", tags=tag,
        )
        for shape in self.shapes:
            coordinates = tuple(value for point in shape.points for value in transform.native(*point))
            options = {"fill": shape.fill, "outline": shape.outline, "tags": tag}
            if shape.kind == "oval":
                canvas.create_oval(*coordinates, **options)
            else:
                canvas.create_polygon(*coordinates, dash=shape.dash, **options)
        for _, point in self.fixtures:
            x, y = transform.native(*point)
            canvas.create_rectangle(x - 2, y - 2, x + 2, y + 2, fill="#676962", outline="", tags=tag)
        canvas.create_rectangle(
            *transform.native(0, 0), *transform.native(self.width, self.height),
            outline="#42443e", tags=tag,
        )
        canvas.tag_lower(tag)
