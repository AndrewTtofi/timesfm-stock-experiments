from __future__ import annotations

import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_STATE_PATH = Path("data/ui_session_state.pkl")


def load_persisted_state(path: str | Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
    """Load persisted UI plans & scenarios from disk so browser refreshes never wipe work."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with p.open("rb") as f:
            data = pickle.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_persisted_values(updates: dict[str, Any], path: str | Path = DEFAULT_STATE_PATH) -> None:
    """Atomically merge and persist selected UI session values to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    current = load_persisted_state(p)
    current.update(updates)
    current["_last_saved_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(current, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, p)


def delete_persisted_keys(keys: list[str], path: str | Path = DEFAULT_STATE_PATH) -> None:
    """Remove specific keys from persisted UI state."""
    p = Path(path)
    if not p.exists():
        return
    current = load_persisted_state(p)
    changed = False
    for k in keys:
        if k in current:
            current.pop(k, None)
            changed = True
    if changed:
        tmp = p.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(current, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p)
