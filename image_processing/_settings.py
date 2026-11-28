import ast
import json
import os
from pathlib import Path
_payload = json.loads(os.environ['SAP_FISH_SETTINGS'])
workspace = _payload['workspace']

def _map_paths(item):
    if isinstance(item, str) and len(item) > 2 and (item[1] == ':') and (item[2] in '/\\') and ('\n' not in item):
        normalized = item.replace('\\', '/')
        for source, destination in sorted(_payload.get('path_map', {}).items(), key=lambda x: -len(x[0])):
            prefix = source.replace('\\', '/').rstrip('/')
            if normalized == prefix or normalized.startswith(prefix + '/'):
                return str(Path(destination) / normalized[len(prefix):].lstrip('/'))
        raise ValueError('Configure path_map for external parameter path: ' + item)
    if isinstance(item, dict):
        return {k: _map_paths(v) for k, v in item.items()}
    if isinstance(item, (list, tuple, set)):
        return type(item)((_map_paths(v) for v in item))
    return item

def value(name):
    original = ast.literal_eval(_payload['defaults'][name])
    if name not in _payload['overrides']:
        return _map_paths(original)
    override = _payload['overrides'][name]
    if isinstance(original, (tuple, set)):
        return _map_paths(type(original)(override))
    return _map_paths(override)
