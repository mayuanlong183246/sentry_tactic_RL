"""Versioned, user-authored Arena navigation points and their on-disk lifecycle."""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .engine import _finite
from .point_geometry import PointGeometry


TEMPLATE = Path(__file__).with_name('config') / 'action_points_v1.json'
TEAMS = ('red', 'blue')


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'重复的 JSON 字段或 Action ID: {key}')
        result[key] = value
    return result


def decode(payload):
    return json.loads(payload, object_pairs_hook=_unique)


CONTRACT = decode(TEMPLATE.read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def new_draft():
    stamp = now()
    return dict(deepcopy(CONTRACT), config_version=0, state='draft', created_at=stamp, updated_at=stamp,
                validation={'configured': 0, 'required': 22, 'complete': False})


def _keys(value, expected, where):
    if not isinstance(value, dict):
        raise ValueError(f'{where}: 需要对象')
    keys, expected = set(value), set(expected)
    if keys != expected:
        raise ValueError(f'{where}: 缺少 {sorted(expected - keys)}，多出 {sorted(keys - expected)}')


@lru_cache(maxsize=1)
def public_geometry():
    return PointGeometry()


def check_point(team, action_id, point):
    where = f'{action_id}.{team}'
    _keys(point, ('x', 'y', 'yaw_rad'), where)
    for key in ('x', 'y'):
        if not _finite(point[key]):
            raise ValueError(f'{where}.{key}: 需要有限米数')
    yaw = point['yaw_rad']
    if yaw is not None and (not _finite(yaw) or abs(yaw) > math.pi):
        raise ValueError(f'{where}.yaw_rad: 需要 null 或 [-π, π] 内弧度')
    try:
        return public_geometry().inspect(team, point['x'], point['y'], CONTRACT['actions'][action_id].get('zone'))
    except ValueError as error:
        raise ValueError(f'{where}.x/y: {error}') from error


def check_document(doc, *, stored=True, active=False):
    _keys(doc, (*CONTRACT, 'config_version', 'state', 'created_at', 'updated_at', 'validation'), 'config')
    for key, expected in CONTRACT.items():
        if key in ('points', 'actions'):
            continue
        if doc[key] != expected:
            raise ValueError(f'{key}: 需要 {expected}')
    if public_geometry().layout['layout_revision'] != doc['layout_id']:
        raise ValueError('layout_id 与当前 Arena 不一致')
    if doc['state'] not in ('draft', 'active') or (active and doc['state'] != 'active'):
        raise ValueError('state: 需要显式激活的正式配置' if active else 'state 无效')
    if type(doc['config_version']) is not int or doc['config_version'] < int(doc['state'] == 'active'):
        raise ValueError('config_version 无效')
    times = []
    for key in ('created_at', 'updated_at'):
        try:
            stamp = datetime.fromisoformat(doc[key])
            if stamp.utcoffset() is None:
                raise ValueError('缺少时区')
            times.append(stamp)
        except (ValueError, TypeError) as error:
            raise ValueError(f'{key}: 需要带时区的 ISO 时间') from error
    if times[1] < times[0]:
        raise ValueError('updated_at 早于 created_at')
    _keys(doc['actions'], CONTRACT['actions'], 'actions')
    for action_id, spec in CONTRACT['actions'].items():
        _keys(doc['actions'][action_id], spec, f'actions.{action_id}')
        for key, value in spec.items():
            actual = doc['actions'][action_id][key]
            if type(actual) is not type(value) or actual != value:
                raise ValueError(f'actions.{action_id}.{key}: 与 V1.0 不一致')
    _keys(doc['points'], CONTRACT['points'], 'points')
    missing, warnings, errors = [], {}, []
    locations = defaultdict(list)
    for action_id, sides in doc['points'].items():
        _keys(sides, TEAMS, f'points.{action_id}')
        for team, point in sides.items():
            label = f'{action_id}.{team}'
            if point is None:
                missing.append(label)
                continue
            failures, notes = check_point(team, action_id, point)
            errors.extend(f'{label}.x/y: {msg}' for msg in failures)
            warnings[label] = list(notes)
            locations[(point['x'], point['y'])].append(label)
    for labels in locations.values():
        if len(labels) > 1:
            for label in labels:
                warnings[label].append('点位重合 ' + ', '.join(other for other in labels if other != label))
    if errors:
        raise ValueError('\n'.join(errors))
    if (active or doc['state'] == 'active') and missing:
        raise ValueError('未配置 ' + ', '.join(missing))
    total = sum(map(len, CONTRACT['points'].values()))
    validation = {'configured': total - len(missing), 'required': total, 'complete': not missing}
    if stored and json.dumps(doc['validation'], sort_keys=True) != json.dumps(validation, sort_keys=True):
        raise ValueError('validation: 与实际点位不一致')
    return validation, warnings, missing


def _read(path, state):
    payload = path.read_bytes()
    doc = decode(payload)
    check_document(doc, active=state == 'active')
    if doc['state'] != state:
        raise ValueError(f'{path}: 需要 {state} 文件')
    return doc, hashlib.sha256(payload).hexdigest()


def open_document(path):
    doc = decode(Path(path).read_bytes())
    check_document(doc)
    return doc


def _publish(path, payload, *, replace=False):
    with NamedTemporaryFile(dir=path.parent, prefix='.points-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            if replace:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class PointStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.draft = self.directory / 'draft.json'
        self.active = self.directory / 'active.json'

    @contextmanager
    def locked(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / '.points.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def load(self):
        if self.draft.exists():
            return _read(self.draft, 'draft')
        if self.active.exists():
            doc, _ = _read(self.active, 'active')
            doc['state'] = 'draft'
            return doc, None
        return new_draft(), None

    @staticmethod
    def _write(path, doc):
        payload = (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
        if path.exists():
            previous = path.read_bytes()
            backup = path.with_name(f'{path.stem}.{hashlib.sha256(previous).hexdigest()}.bak.json')
            if not backup.exists():
                _publish(backup, previous)
            elif backup.read_bytes() != previous:
                raise ValueError(f'备份内容校验失败 {backup}')
        _publish(path, payload, replace=True)
        readback, token = _read(path, doc['state'])
        if readback != doc or token != hashlib.sha256(payload).hexdigest():
            raise OSError(f'写后校验失败 {path}')
        return readback, token

    def save(self, document, expected_token):
        with self.locked():
            current, token = self.load()
            if token != expected_token:
                raise ValueError('草稿已由其他窗口更新，请重新加载')
            doc = deepcopy(document)
            doc['state'] = 'draft'
            active_version = _read(self.active, 'active')[0]['config_version'] if self.active.exists() else 0
            doc.update(config_version=max(current['config_version'], active_version) + 1, updated_at=now())
            doc['validation'] = check_document(doc, stored=False)[0]
            return self._write(self.draft, doc)

    def activate(self, expected_token):
        with self.locked():
            doc, token = _read(self.draft, 'draft')
            if token != expected_token:
                raise ValueError('草稿已变化，请重新加载')
            doc['state'] = 'active'
            check_document(doc, active=True)
            if self.active.exists():
                previous, previous_token = _read(self.active, 'active')
                if previous == doc:
                    return previous, previous_token
                if previous['config_version'] >= doc['config_version']:
                    raise ValueError('config_version 已使用，请重新保存草稿')
            return self._write(self.active, doc)

    def export(self, path, expected_token=None, *, state='draft'):
        path = Path(path)
        if state not in ('active', 'draft'):
            raise ValueError('未知配置类型')
        if path.resolve() in (self.active.resolve(), self.draft.resolve()):
            raise ValueError('请选择独立的导出文件')
        with self.locked():
            source = self.active if state == 'active' else self.draft
            doc, token = _read(source, state)
            if state == 'draft' and token != expected_token:
                raise ValueError('草稿已变化，请重新加载')
            _publish(path, source.read_bytes())
            if _read(path, state) != (doc, token):
                raise OSError('导出内容校验失败')
