"""Live agent wrapper around Track 2 `decide()` for `run_agent.py`.

Maintains strictly observation-derived state across a live episode:
- Cached doorway glimpses per room (since `last_outcome.glimpses` is ephemeral)
- Walked-edge graph for BFS hop distance back to start and frontier routing
- Failed/locked doorways (including removing stale edges if a door later locks)
- Kitchen/restricted directions via `decision.extract_context()` (DRY)
- Current-step detections only (never reuses stale per-step `det_id`s)
- Tested/refuted prior bookkeeping + optional `load()`/`save()` persistence

Optional env vars (since `run_agent.py` calls `Agent()` with no arguments):
- `CURIO_MODE=llm` (default: `rules`)
- `CURIO_MODEL=qwen2.5:3b`
"""
from __future__ import annotations

import json
import os
import sys
from collections import deque
from pathlib import Path

_STARTER_DIR = Path(__file__).resolve().parent
if str(_STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(_STARTER_DIR))

from decision import (  # noqa: E402
    decide,
    extract_context,
    normalize_memory,
    normalize_observation,
    parse_mission,
)
from llm import DEFAULT_MODEL, make_llm_fn, ollama_chat  # noqa: E402

_OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def _opposite_dir(direction: str) -> str | None:
    return _OPPOSITE.get(direction.upper()) if isinstance(direction, str) else None


def _load_default_priors() -> list[dict]:
    path = _STARTER_DIR.parent / "prior_experiences.json"
    if not path.exists():
        return []
    return json.loads(path.read_text())


def _bfs_next_hop(
    edges: dict[str, dict[str, str]],
    start: str,
    is_goal,
) -> tuple[int, str | None] | None:
    """Return `(distance_hops, first_direction)` to the nearest node where `is_goal(node)` is True.

    Returns `(0, None)` if `is_goal(start)` is already True, or `None` if unreachable.
    Only traverses walked `edges`.
    """
    if is_goal(start):
        return (0, None)

    visited = {start}
    queue: deque[tuple[str, int, str]] = deque()
    for direction, neighbor in sorted(edges.get(start, {}).items()):
        if neighbor not in visited:
            visited.add(neighbor)
            queue.append((neighbor, 1, direction))

    while queue:
        node, dist, first_dir = queue.popleft()
        if is_goal(node):
            return (dist, first_dir)
        for _, neighbor in sorted(edges.get(node, {}).items()):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1, first_dir))
    return None


def _exit_directions(obs: dict) -> list[str]:
    out: list[str] = []
    for e in obs.get("exits", []):
        if isinstance(e, str):
            out.append(e)
        elif isinstance(e, dict) and isinstance(e.get("direction"), str):
            out.append(e["direction"])
    return out


class Agent:
    """Live embodied agent compatible with `run_agent.py`."""

    def __init__(self, *, mode: str | None = None, model: str | None = None, llm_fn=None):
        self._explicit_mode = mode
        self._explicit_model = model
        self._explicit_llm_fn = llm_fn
        self.priors: list[dict] = _load_default_priors()
        self.persisted_notes: list[str] = []
        self.tested_priors: set[str] = set()
        self.refuted_priors: set[str] = set()
        self._init_episode_state("")

    def _init_episode_state(self, mission: str) -> None:
        self.mission = mission
        self.parsed_mission = parse_mission(mission) if mission else {}
        self.start_loc: str | None = None
        self.prev_loc: str | None = None
        self.prev_action: dict | None = None
        self.memory: list[dict] = []
        self.glimpses_by_loc: dict[str, dict[str, list[str]]] = {}
        self.explored_locs: set[str] = set()
        self.visited_locs: set[str] = set()
        self.exits_by_loc: dict[str, list[str]] = {}
        self.edges: dict[str, dict[str, str]] = {}
        self.failed_edges: set[tuple[str, str]] = set()
        self.restricted_dirs: dict[str, set[str]] = {}
        self.objects_by_loc: dict[str, list[str]] = {}
        self.has_photo: bool = False
        self.all_explored_noted: bool = False
        self.last_decision: dict | None = None

        env_mode = os.environ.get("CURIO_MODE", "rules").strip().lower()
        self.mode = self._explicit_mode or (env_mode if env_mode in ("rules", "llm") else "rules")
        if self._explicit_llm_fn is not None:
            self.llm_fn = self._explicit_llm_fn
        elif self.mode == "llm":
            model_name = self._explicit_model or os.environ.get("CURIO_MODEL", DEFAULT_MODEL)
            self.llm_fn = make_llm_fn(ollama_chat, model=model_name, use_schema=True, timeout=60.0)
        else:
            self.llm_fn = None

    def reset(self, mission: str) -> None:
        self._init_episode_state(mission)

    def load(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            return
        data = json.loads(p.read_text())
        self.tested_priors = set(data.get("tested_priors", []))
        self.refuted_priors = set(data.get("refuted_priors", []))
        self.persisted_notes = list(data.get("persisted_notes", []))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tested_priors": sorted(self.tested_priors),
            "refuted_priors": sorted(self.refuted_priors),
            "persisted_notes": self.persisted_notes,
            "visited_locs": sorted(self.visited_locs),
            "failed_edges": sorted([list(edge) for edge in self.failed_edges]),
        }
        p.write_text(json.dumps(payload, indent=2))

    def _record_edge(self, src: str, direction: str, dst: str) -> None:
        self.edges.setdefault(src, {})[direction] = dst
        opp = _opposite_dir(direction)
        if opp:
            self.edges.setdefault(dst, {})[opp] = src

    def _remove_stale_edge(self, src: str, direction: str) -> None:
        neighbor = self.edges.get(src, {}).pop(direction, None)
        if neighbor is not None:
            opp = _opposite_dir(direction)
            if opp and self.edges.get(neighbor, {}).get(opp) == src:
                self.edges[neighbor].pop(opp, None)

    def _record_previous_outcome(self, obs: dict) -> None:
        if self.prev_action is None or self.prev_loc is None:
            return
        curr_loc = obs.get("location_id")
        outcome = obs.get("last_outcome") if isinstance(obs.get("last_outcome"), dict) else {}
        status = outcome.get("status")
        reason = outcome.get("reason")
        act_name = self.prev_action.get("action")

        if status == "success":
            if act_name == "MOVE_TO_ADJACENT_LOCATION":
                direction = self.prev_action.get("direction")
                if direction and curr_loc and curr_loc != self.prev_loc:
                    self._record_edge(self.prev_loc, direction, curr_loc)
            elif act_name == "EXPLORE":
                glimpses = outcome.get("glimpses")
                if isinstance(glimpses, dict) and curr_loc:
                    self.glimpses_by_loc[curr_loc] = {
                        k: list(v) for k, v in glimpses.items() if isinstance(v, list)
                    }
                    self.explored_locs.add(curr_loc)
            elif act_name == "TAKE_PICTURE":
                self.has_photo = True
        elif status == "failed":
            if act_name == "MOVE_TO_ADJACENT_LOCATION":
                direction = self.prev_action.get("direction")
                if direction:
                    self.failed_edges.add((self.prev_loc, direction))
                    self._remove_stale_edge(self.prev_loc, direction)
                    if reason == "door_locked":
                        note = f"Door {direction} from {self.prev_loc} locked."
                        if note not in self.persisted_notes:
                            self.persisted_notes.append(note)
                    if self.last_decision:
                        for p in self.last_decision.get("tested_priors", []):
                            self.refuted_priors.add(p)

        event: dict = {
            "step": obs.get("step"),
            "location_id": self.prev_loc,
            "action": self.prev_action,
            "outcome": outcome if outcome else {"status": "unknown"},
            "arrived_at": curr_loc,
        }
        self.memory.append(event)

    def _untried_safe_exits(self, loc: str) -> list[str]:
        safe: list[str] = []
        blocked = self.restricted_dirs.get(loc, set())
        for d in self.exits_by_loc.get(loc, []):
            if d in blocked:
                continue
            if (loc, d) in self.failed_edges:
                continue
            if d in self.edges.get(loc, {}):
                continue
            safe.append(d)
        return safe

    def _has_frontier_at(self, loc: str) -> bool:
        if loc not in self.explored_locs and self.exits_by_loc.get(loc):
            return True
        return bool(self._untried_safe_exits(loc))

    def _all_accessible_explored(self) -> bool:
        if not self.visited_locs:
            return False
        for loc in self.visited_locs:
            if self._has_frontier_at(loc):
                return False
        return True

    def _build_enriched_obs(self, obs: dict, detections: list) -> dict:
        curr_loc = obs.get("location_id")
        enriched = dict(obs)
        enriched["detections"] = list(detections) if detections else []
        if curr_loc and curr_loc in self.glimpses_by_loc:
            enriched["glimpses"] = self.glimpses_by_loc[curr_loc]
        return enriched

    def _distance_to_start(self, curr_loc: str) -> int | None:
        if not self.start_loc:
            return None
        res = _bfs_next_hop(self.edges, curr_loc, lambda loc: loc == self.start_loc)
        return res[0] if res is not None else None

    def _next_frontier_hop(self, curr_loc: str) -> tuple[int, str | None] | None:
        return _bfs_next_hop(self.edges, curr_loc, self._has_frontier_at)

    def _is_visited_move(self, curr_loc: str, action: dict) -> bool:
        if action.get("action") != "MOVE_TO_ADJACENT_LOCATION":
            return False
        direction = action.get("direction")
        target = self.edges.get(curr_loc, {}).get(direction)
        return target is not None and target in self.visited_locs

    def act(self, obs: dict, detections: list) -> dict:
        curr_loc = obs.get("location_id") or "L0"
        if self.start_loc is None:
            self.start_loc = curr_loc

        self._record_previous_outcome(obs)

        self.visited_locs.add(curr_loc)
        self.exits_by_loc[curr_loc] = _exit_directions(obs)
        if detections:
            labels = sorted({d.get("label") for d in detections if isinstance(d, dict) and d.get("label")})
            self.objects_by_loc[curr_loc] = labels

        enriched_obs = self._build_enriched_obs(obs, detections)
        norm_obs = normalize_observation(enriched_obs)
        norm_mem = normalize_memory(self.memory)
        ctx = extract_context(norm_obs, norm_mem, self.parsed_mission, prior_experiences=self.priors)

        # Record kitchen/restricted directions inferred by extract_context()
        if ctx.get("kitchen_directions"):
            self.restricted_dirs.setdefault(curr_loc, set()).update(ctx["kitchen_directions"].keys())

        # Record top prior ids consulted for this state
        for p in ctx.get("ranked_priors", [])[:3]:
            pid = p.get("id")
            if pid:
                self.tested_priors.add(pid)

        # Inject all_explored note only when the entire visited graph has no safe frontier left
        if not self.all_explored_noted and self._all_accessible_explored():
            self.memory.append(
                {"note": "All rooms explored; no accessible non-restricted doorways left."}
            )
            self.all_explored_noted = True

        # Timely RETURN / completion guard using walked-edge BFS hop count
        remaining = norm_obs.get("actions_remaining")
        finish = self.parsed_mission.get("finish")
        dist_start = self._distance_to_start(curr_loc)
        if self.has_photo and finish == "return to start":
            if curr_loc == self.start_loc:
                action = {
                    "action": "STOP_AND_REPORT",
                    "report": {"found": True, "summary": "Target photographed and returned to start."},
                }
                self.prev_loc = curr_loc
                self.prev_action = action
                return action
            if remaining is not None and dist_start is not None and remaining <= dist_start + 1:
                action = {"action": "RETURN"}
                self.prev_loc = curr_loc
                self.prev_action = action
                return action

        # Call Track 2 decision pipeline
        out = decide(
            self.mission,
            enriched_obs,
            self.priors,
            self.memory,
            llm_fn=self.llm_fn,
            mode=self.mode,
        )
        action = out["action"]
        self.last_decision = {
            "source": out["source"],
            "confidence": out["confidence"],
            "tested_priors": [p["id"] for p in ctx.get("ranked_priors", [])[:3] if p.get("id")],
        }

        # Anti-oscillation: if decide() would move to an already-visited room, route to nearest frontier
        if self._is_visited_move(curr_loc, action):
            hop = self._next_frontier_hop(curr_loc)
            if hop is not None and hop[1] is not None:
                action = {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": hop[1]}
            elif self._all_accessible_explored():
                action = {
                    "action": "STOP_AND_REPORT",
                    "report": {
                        "found": False,
                        "summary": "All rooms explored; no accessible non-restricted doorways left.",
                    },
                }

        self.prev_loc = curr_loc
        self.prev_action = action
        return action
