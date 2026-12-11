"""Loads participant names and email aliases from data/private_maps.json.

That file holds identifying information, so it is never committed (see .gitignore).
Set PROJECTA_PRIVATE to use a different path.
"""
import json, os

def load():
    path = os.environ.get('PROJECTA_PRIVATE',
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'private_maps.json'))
    if not os.path.exists(path):
        raise SystemExit(f'Missing {path}: this private file (names and email aliases) is not in the repository. '
                         'Ask the study team for it and put it in data/.')
    with open(path, encoding='utf-8') as f:
        return json.load(f)
