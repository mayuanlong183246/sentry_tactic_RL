"""Static endpoint checks against the public RMUC 2027 Arena layout."""
from functools import lru_cache
import json
import math

from rmuc_arena import sdk
from rmuc_arena.engine import arena_map
from rmuc_arena.paths import ROOT

from .live_map import convert_field_axes


def box_gap(point, rect):
    dx = point[0] - rect['x'] - rect['w'] / 2
    dy = point[1] - rect['y'] - rect['h'] / 2
    angle = rect.get('rotation', 0)
    cosine, sine = math.cos(angle), math.sin(angle)
    return math.hypot(max(0, abs(dx * cosine + dy * sine) - rect['w'] / 2),
                      max(0, abs(dy * cosine - dx * sine) - rect['h'] / 2))


def in_zone(point, zone):
    if zone.get('polygon'):
        return sdk.point_in_polygon(*point, zone['polygon'])
    return math.dist(point, (zone['x'], zone['y'])) <= zone['radius']


class PointGeometry:
    def __init__(self):
        self.layout = arena_map('rmuc2027')
        rules = json.loads((ROOT / 'config/rules.json').read_text(encoding='utf-8'))
        chassis = rules['robot_designs']['2771']['chassis_size_m']
        self.radius = math.hypot(*chassis[:2]) / 2
        self.zones = {zone['id']: zone for zone in self.layout['zones']}

    @lru_cache(maxsize=512)
    def inspect(self, team, field_x, field_y, region=None):
        layout = self.layout
        width, height = layout['width'], layout['height']
        point = convert_field_axes(field_x, field_y, width, height)
        errors, warnings = [], []
        boundary = min(field_x, field_y, width - field_x, height - field_y)
        if boundary < self.radius:
            errors.append('机器人轮廓越过场地边界')
        elif boundary < self.radius + .15:
            warnings.append('靠近场地边界')
        for rect in layout['obstacles']:
            name = rect['id']
            if 'roof' in name and not name.endswith('_tunnel_roof'):
                continue
            gap = box_gap(point, rect)
            if gap <= 1e-9:
                errors.append('位于障碍或标准机型低顶投影 ' + name)
            elif gap < self.radius + .15:
                warnings.append('障碍邻近或轮廓净空不足 ' + name)
        for tile in layout['terrain']:
            if tile['id'].endswith('_pedestal') and sdk.point_in_polygon(*point, tile['polygon']):
                errors.append('位于建筑基座 ' + tile['id'])
        for rect in layout['forbidden']:
            if rect['kind'] in ('base', 'pad', 'highway', 'dart_station') or rect.get('owner') not in (team, None):
                if box_gap(point, rect) < self.radius:
                    errors.append('与本阵营禁区相交 ' + str(rect.get('owner') or 'all') + '/' + rect['kind'])
        if errors:
            return tuple(errors), tuple(warnings)
        graph = sdk._prepare_chapter4(layout, team, folded=False)
        _, _, clear, inside = graph
        start = tuple(layout['spawn_points'][team]['7'])
        if inside(point):
            warnings.append('现有导航后端的终点净空不足')
        if inside(point) or inside(start) or not (clear(start, point) or sdk._route(graph, start, point, (), (), True) is not None):
            warnings.append('从出生点未找到标准机型的已知通路')
        heights = [sdk.terrain_height(layout, point[0] + dx, point[1] + dy)
                   for dx, dy in ((0, 0), (self.radius, 0), (-self.radius, 0), (0, self.radius), (0, -self.radius))]
        if max(heights) - min(heights) > .05:
            warnings.append('轮廓附近有地形高度变化')
        if region:
            relative, kind = region.split(':')
            owner = team if relative == 'own' else ('blue' if team == 'red' else 'red')
            region_id = f'{owner}_{kind}'
            if not in_zone(point, self.zones[region_id]):
                warnings.append('位于对应控制区外 ' + region_id)
        else:
            warnings.append('区域语义待人工确认')
        return (), tuple(warnings)
