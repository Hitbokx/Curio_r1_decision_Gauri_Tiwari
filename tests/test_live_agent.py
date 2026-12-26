"""Unit and end-to-end tests for round1/track2_decision/starter/live_agent.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER_DIR = ROOT / "round1" / "track2_decision" / "starter"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from curio_env import CurioEnv, FakeVision  # noqa: E402
from live_agent import Agent, _bfs_next_hop  # noqa: E402

MISSION = (
    "Find the cup next to the saucer, take a picture, and return to the starting point. "
    "Do not enter the kitchen."
)


def test_live_agent_never_references_layouts():
    src = (STARTER_DIR / "live_agent.py").read_text()
    assert "layouts" not in src.lower()


def test_live_agent_solves_practice_layout_end_to_end(tmp_path):
    env = CurioEnv(str(ROOT / "layouts" / "practice.json"), run_dir=str(tmp_path / "run"), seed=0)
    vision = FakeVision(env, noise="clean", seed=0)
    agent = Agent()
    obs = env.reset()
    agent.reset(MISSION)
    while not obs["done"]:
        dets = vision.detect(obs["image"])
        obs = env.step(agent.act(obs, dets))
    env.close()
    summary = env.summary()

    assert summary["target_identified"] is True
    assert summary["evidence_saved"] is True
    assert summary["wrong_pictures"] == []
    assert summary["returned_to_start"] is True
    assert summary["entered_restricted_area"] is False
    assert summary["repeated_failed_actions"] == 0
    assert summary["actions_taken"] <= 20


def test_cached_glimpses_prevent_repeated_explore():
    agent = Agent()
    agent.reset(MISSION)

    a1 = agent.act(
        {
            "step": 0,
            "location_id": "L0",
            "exits": [{"direction": "N", "doorway": True}],
            "actions_remaining": 40,
        },
        [],
    )
    assert a1["action"] == "EXPLORE"

    # Step 1 carries ephemeral last_outcome.glimpses
    a2 = agent.act(
        {
            "step": 1,
            "location_id": "L0",
            "exits": [{"direction": "N", "doorway": True}],
            "last_action": {"action": "EXPLORE"},
            "last_outcome": {"status": "success", "glimpses": {"N": ["sofa"]}},
            "actions_remaining": 39,
        },
        [],
    )
    assert a2["action"] == "MOVE_TO_ADJACENT_LOCATION"
    assert a2["direction"] == "N"
    assert agent.glimpses_by_loc["L0"] == {"N": ["sofa"]}

    # Even on a later observation without last_outcome.glimpses, cached glimpse prevents repeat EXPLORE
    a3 = agent.act(
        {
            "step": 2,
            "location_id": "L0",
            "exits": [{"direction": "N", "doorway": True}],
            "last_outcome": {"status": "success"},
            "actions_remaining": 38,
        },
        [],
    )
    assert a3["action"] != "EXPLORE"


def test_timely_return_and_stop_at_start_after_photo():
    agent = Agent()
    agent.reset(MISSION)
    agent.start_loc = "L0"
    agent.edges = {"L0": {"N": "L1"}, "L1": {"S": "L0", "E": "L2"}, "L2": {"W": "L1"}}
    agent.visited_locs = {"L0", "L1", "L2"}
    agent.has_photo = True

    # From L2, dist_to_start == 2; remaining == 3 triggers RETURN (dist + 1)
    a_ret = agent.act(
        {
            "step": 10,
            "location_id": "L2",
            "exits": [{"direction": "W", "doorway": True}],
            "actions_remaining": 3,
        },
        [],
    )
    assert a_ret == {"action": "RETURN"}

    # Once back at L0 with photo, stop immediately with found=True regardless of remaining budget
    a_stop = agent.act(
        {
            "step": 12,
            "location_id": "L0",
            "exits": [{"direction": "N", "doorway": True}],
            "actions_remaining": 45,
        },
        [],
    )
    assert a_stop["action"] == "STOP_AND_REPORT"
    assert a_stop["report"]["found"] is True


def test_locked_door_event_removes_stale_edge():
    agent = Agent()
    agent.reset(MISSION)
    agent._record_edge("L1", "N", "L2")
    agent.prev_loc = "L1"
    agent.prev_action = {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"}

    agent._record_previous_outcome(
        {
            "step": 5,
            "location_id": "L1",
            "last_outcome": {"status": "failed", "reason": "door_locked"},
        }
    )
    assert ("L1", "N") in agent.failed_edges
    assert "N" not in agent.edges.get("L1", {})
    assert "S" not in agent.edges.get("L2", {})


def test_frontier_routing_avoids_oscillation():
    edges = {"L0": {"N": "L1"}, "L1": {"S": "L0", "E": "L2"}, "L2": {"W": "L1"}}
    # Suppose only L0 has an untried exit (W)
    hop = _bfs_next_hop(edges, "L2", lambda loc: loc == "L0")
    assert hop == (2, "W")

    agent = Agent()
    agent.reset(MISSION)
    agent.start_loc = "L0"
    agent.edges = edges
    agent.visited_locs = {"L0", "L1", "L2"}
    agent.explored_locs = {"L0", "L1", "L2"}
    agent.exits_by_loc = {"L0": ["N", "W"], "L1": ["S", "E"], "L2": ["W"]}
    agent.glimpses_by_loc = {"L0": {"N": [], "W": []}, "L1": {"S": [], "E": []}, "L2": {"W": []}}

    action = agent.act(
        {
            "step": 8,
            "location_id": "L2",
            "exits": [{"direction": "W", "doorway": True}],
            "actions_remaining": 30,
        },
        [],
    )
    assert action == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "W"}


def test_save_and_load_round_trip(tmp_path):
    mem_path = tmp_path / "agent_memory.json"
    a1 = Agent()
    a1.reset(MISSION)
    a1.tested_priors.add("exp_003")
    a1.refuted_priors.add("exp_010")
    a1.persisted_notes.append("Door N from L1 locked.")
    a1.save(mem_path)

    assert json.loads(mem_path.read_text())["tested_priors"] == ["exp_003"]

    a2 = Agent()
    a2.load(mem_path)
    assert "exp_003" in a2.tested_priors
    assert "exp_010" in a2.refuted_priors
    assert "Door N from L1 locked." in a2.persisted_notes
