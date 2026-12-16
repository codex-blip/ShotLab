"""Leakage audit: what did we know at the moment the ball was struck?

Every raw field of a StatsBomb shot is listed here with a label and a reason. The loader uses this
list, so a field that is not allowed cannot reach a model by accident. docs/leakage-audit.md is
generated from it: uv run python -m shotlab.data.fields
"""

from dataclasses import dataclass

from shotlab.data.splits import ROOT

BEFORE, AFTER, UNSURE = "before the strike", "after the strike", "unsure"


@dataclass(frozen=True)
class Field:
    name: str
    timing: str
    allowed: bool  # may it ever be a model input?
    reason: str


def _ok(name: str, reason: str) -> Field:
    return Field(name, BEFORE, True, reason)


def _after(name: str, reason: str) -> Field:
    return Field(name, AFTER, False, reason)


def _unsure(name: str, reason: str) -> Field:
    return Field(name, UNSURE, False, reason)


EVENT_FIELDS = [
    _ok("location", "Where the shot was taken from."),
    _ok("play_pattern", "How the attack began: corner, counter, throw-in and so on."),
    _ok("period", "Which half, or extra time."),
    _ok("minute", "The match clock when the shot was taken."),
    _ok("second", "The match clock when the shot was taken."),
    _ok("timestamp", "The match clock when the shot was taken."),
    _ok("team", "Who is shooting. Known, but it invites the model to learn clubs, not chances."),
    _ok("player", "Who is shooting. Known, but kept out until Step 11 for the same reason."),
    _ok("position", "The shooter's role, fixed before the shot."),
    Field("id", BEFORE, False, "A random identifier. It says nothing about football."),
    Field(
        "index", BEFORE, False, "The event's place in the file. Only used to keep shots in order."
    ),
    Field("type", BEFORE, False, "Always 'Shot' here."),
    Field("possession", BEFORE, False, "A running counter of possessions, used only for joining."),
    Field("possession_team", BEFORE, False, "Repeats the team, or marks a recording quirk."),
    _unsure(
        "under_pressure",
        "Defined as overlapping a pressure event, which could include time after the strike.",
    ),
    _unsure(
        "off_camera",
        "Depends on the broadcast. A goal is replayed, so its details may be recorded better.",
    ),
    _after("duration", "How long the ball travelled after it was struck."),
    _after("related_events", "Links to what followed, such as the goalkeeper's save or a block."),
    _after("out", "The ball went out of play after the shot."),
]

SHOT_FIELDS = [
    _ok("body_part", "Foot or head, decided as the ball is struck."),
    _ok("type", "Open play, free kick, corner or penalty."),
    _ok("freeze_frame", "Documented as player positions at the time of the shot."),
    _ok("key_pass_id", "The pass that created the shot came first."),
    _ok("first_time", "Whether the shooter hit it with the first touch."),
    _ok("follows_dribble", "The dribble happened first."),
    _ok("aerial_won", "The duel in the air is won in order to make the shot."),
    _unsure(
        "technique",
        "Mostly how the ball was hit, but 'Lob' is defined by the flight of the ball afterwards.",
    ),
    _unsure(
        "one_on_one",
        "A person's judgement, not documented. They may have seen the result first.",
    ),
    _unsure(
        "open_goal",
        "A person's judgement. A goal may make the net look emptier than it was.",
    ),
    Field(
        "statsbomb_xg",
        BEFORE,
        False,
        "StatsBomb's own answer to our question. It is the benchmark, never an input or target.",
    ),
    _after("outcome", "This is the answer. Our label, goal or not, comes from it."),
    _after("end_location", "Where the ball ended up. For a goal, that is inside the goal."),
    _after("deflected", "Happened on the way to goal."),
    _after("redirect", "Another player touched the ball after the shot."),
    _after("saved_off_target", "Describes the save."),
    _after("saved_to_post", "Describes the save."),
]


def as_markdown() -> str:
    lines = [
        "# Leakage audit",
        "",
        "Generated from `src/shotlab/data/fields.py`. Do not edit by hand.",
        "",
        "The question for every field: **did we know this at the moment the ball was struck?**",
        "A field marked unsure is treated as forbidden until a later step tests it.",
    ]
    for title, fields in [("Shot details", SHOT_FIELDS), ("General event details", EVENT_FIELDS)]:
        lines += ["", f"## {title}", "", "| Field | Known when? | May be an input? | Why |"]
        lines.append("|---|---|---|---|")
        for f in fields:
            allowed = "yes" if f.allowed else "no"
            lines.append(f"| `{f.name}` | {f.timing} | {allowed} | {f.reason} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / "docs" / "leakage-audit.md").write_text(as_markdown(), encoding="utf-8", newline="\n")
