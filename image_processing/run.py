import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def repository_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()

def prepare(step, configuration):
    steps = json.loads((ROOT / 'configs/steps.json').read_text(encoding='utf-8'))
    defaults = json.loads((ROOT / 'configs/method_defaults.json').read_text(encoding='utf-8'))
    entry = steps[step]
    path = ROOT / entry['path']
    settings = configuration.get('parameters', {}).get(step, {})
    unknown = set(settings) - set(defaults[step])
    if unknown:
        raise ValueError('Unknown settings for this method: ' + ', '.join(sorted(unknown)))
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    path_map = {source: str(repository_path(destination)) for source, destination in configuration.get('path_map', {}).items()}
    unresolved = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if len(value) > 2 and value[1] == ':' and value[0].isalpha() and (value[2] in '/\\') and ('\n' not in value):
                normalized = value.replace('\\', '/')
                found = False
                for source, destination in sorted(path_map.items(), key=lambda x: -len(x[0])):
                    prefix = source.replace('\\', '/').rstrip('/')
                    if normalized == prefix or normalized.startswith(prefix + '/'):
                        node.value = str(Path(destination) / normalized[len(prefix):].lstrip('/'))
                        found = True
                        break
                if not found:
                    unresolved.append(value)
    if unresolved:
        raise ValueError('Configure path_map for these external inputs before running: ' + '; '.join(sorted(set(unresolved))))
    payload = {'workspace': str(repository_path(configuration['project_root'])), 'defaults': defaults[step], 'overrides': settings, 'path_map': path_map}
    return (path, ast.fix_missing_locations(tree), payload)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', help='Method name in configs/steps.json')
    parser.add_argument('--config', type=Path, help='JSON with project_root, parameters and path_map')
    parser.add_argument('--project-root', type=Path, help='Override sample workspace; never inferred from an animal name')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--check', action='store_true', help='Compile and check dependencies without running analysis')
    args, remainder = parser.parse_known_args()
    entries = json.loads((ROOT / 'configs/steps.json').read_text(encoding='utf-8'))
    if args.list:
        for key, entry in entries.items():
            print(key, entry['path'])
        return
    if args.step not in entries or args.config is None:
        parser.error('Provide --step from --list and --config')
    configuration = json.loads(repository_path(args.config).read_text(encoding='utf-8-sig'))
    if args.project_root:
        configuration['project_root'] = str(args.project_root)
    path, tree, payload = prepare(args.step, configuration)
    code = compile(tree, str(path), 'exec')
    if args.check:
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update((x.name.split('.')[0] for x in node.names))
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split('.')[0])
        missing = []
        for module in sorted(modules):
            try:
                if importlib.util.find_spec(module) is None:
                    missing.append(module)
            except (ImportError, ValueError):
                missing.append(module)
        print(json.dumps({'step': args.step, 'compiled': True, 'missing_dependencies': missing}))
        return
    os.environ['SAP_FISH_SETTINGS'] = json.dumps(payload)
    sys.argv = [str(path), *remainder]
    sys.path.insert(0, str(path.parent))
    exec(code, {'__name__': '__main__', '__file__': str(path)})
if __name__ == '__main__':
    main()
