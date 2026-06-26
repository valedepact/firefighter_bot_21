"""Shared multi-robot fire-claim coordination.

Three robots (two Mavic drones and Spot) all read the same
``fire_targets.json`` broadcast from the fire supervisor and, left
unchecked, would each greedily fly/walk to whichever burning tree is
nearest to *them* -- which usually means every robot converges on the
same single fire while the others burn unattended.

This module gives every robot a tiny, file-based "claim" so they can
coordinate without needing a dedicated coordinator process: before a
robot commits to fighting a particular blaze it claims the coordinate,
and skips any coordinate already claimed (recently) by someone else.
Claims expire after CLAIM_TTL seconds so a robot that died, got stuck,
or simply forgot to release its claim doesn't permanently block others
from ever fighting that fire.
"""

import json
import os

COMMON_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLAIMS_PATH = os.path.join(COMMON_DIR, 'fire_claims.json')

# How long (in simulated seconds) a claim is honoured without being
# renewed. Long enough to cover a full approach-and-drop cycle, short
# enough that a crashed/stuck robot doesn't permanently reserve a fire.
CLAIM_TTL = 35.0


def _key(coord):
    return "{:.1f}_{:.1f}".format(coord[0], coord[1])


def _load():
    try:
        with open(CLAIMS_PATH, 'r') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(claims):
    try:
        with open(CLAIMS_PATH, 'w') as f:
            json.dump(claims, f)
    except OSError:
        pass


def claim(coord, robot_name, now):
    """Try to claim (or renew a claim on) a blaze for ``robot_name``.

    Returns True if the claim succeeds (either freshly claimed, already
    expired and re-claimed, or already owned by this same robot).
    """
    claims = _load()
    key = _key(coord)
    existing = claims.get(key)
    if existing is not None:
        owner = existing.get('robot')
        ts = existing.get('time', 0)
        if owner != robot_name and (now - ts) < CLAIM_TTL:
            return False
    claims[key] = {'robot': robot_name, 'time': now}
    _save(claims)
    return True


def release(coord, robot_name):
    """Give up a claim once a fire is out, abandoned, or extinguished."""
    if coord is None:
        return
    claims = _load()
    key = _key(coord)
    existing = claims.get(key)
    if existing is not None and existing.get('robot') == robot_name:
        del claims[key]
        _save(claims)


def is_claimed_by_other(coord, robot_name, now):
    claims = _load()
    existing = claims.get(_key(coord))
    if existing is None:
        return False
    owner = existing.get('robot')
    ts = existing.get('time', 0)
    return owner != robot_name and (now - ts) < CLAIM_TTL
