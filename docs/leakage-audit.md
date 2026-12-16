# Leakage audit

Generated from `src/shotlab/data/fields.py`. Do not edit by hand.

The question for every field: **did we know this at the moment the ball was struck?**
A field marked unsure is treated as forbidden until a later step tests it.

## Shot details

| Field | Known when? | May be an input? | Why |
|---|---|---|---|
| `body_part` | before the strike | yes | Foot or head, decided as the ball is struck. |
| `type` | before the strike | yes | Open play, free kick, corner or penalty. |
| `freeze_frame` | before the strike | yes | Documented as player positions at the time of the shot. |
| `key_pass_id` | before the strike | yes | The pass that created the shot came first. |
| `first_time` | before the strike | yes | Whether the shooter hit it with the first touch. |
| `follows_dribble` | before the strike | yes | The dribble happened first. |
| `aerial_won` | before the strike | yes | The duel in the air is won in order to make the shot. |
| `technique` | unsure | no | Mostly how the ball was hit, but 'Lob' is defined by the flight of the ball afterwards. |
| `one_on_one` | unsure | no | A person's judgement, not documented. They may have seen the result first. |
| `open_goal` | unsure | no | A person's judgement. A goal may make the net look emptier than it was. |
| `statsbomb_xg` | before the strike | no | StatsBomb's own answer to our question. It is the benchmark, never an input or target. |
| `outcome` | after the strike | no | This is the answer. Our label, goal or not, comes from it. |
| `end_location` | after the strike | no | Where the ball ended up. For a goal, that is inside the goal. |
| `deflected` | after the strike | no | Happened on the way to goal. |
| `redirect` | after the strike | no | Another player touched the ball after the shot. |
| `saved_off_target` | after the strike | no | Describes the save. |
| `saved_to_post` | after the strike | no | Describes the save. |

## General event details

| Field | Known when? | May be an input? | Why |
|---|---|---|---|
| `location` | before the strike | yes | Where the shot was taken from. |
| `play_pattern` | before the strike | yes | How the attack began: corner, counter, throw-in and so on. |
| `period` | before the strike | yes | Which half, or extra time. |
| `minute` | before the strike | yes | The match clock when the shot was taken. |
| `second` | before the strike | yes | The match clock when the shot was taken. |
| `timestamp` | before the strike | yes | The match clock when the shot was taken. |
| `team` | before the strike | yes | Who is shooting. Known, but it invites the model to learn clubs, not chances. |
| `player` | before the strike | yes | Who is shooting. Known, but kept out until Step 11 for the same reason. |
| `position` | before the strike | yes | The shooter's role, fixed before the shot. |
| `id` | before the strike | no | A random identifier. It says nothing about football. |
| `index` | before the strike | no | The event's place in the file. Only used to keep shots in order. |
| `type` | before the strike | no | Always 'Shot' here. |
| `possession` | before the strike | no | A running counter of possessions, used only for joining. |
| `possession_team` | before the strike | no | Repeats the team, or marks a recording quirk. |
| `under_pressure` | unsure | no | Defined as overlapping a pressure event, which could include time after the strike. |
| `off_camera` | unsure | no | Depends on the broadcast. A goal is replayed, so its details may be recorded better. |
| `duration` | after the strike | no | How long the ball travelled after it was struck. |
| `related_events` | after the strike | no | Links to what followed, such as the goalkeeper's save or a block. |
| `out` | after the strike | no | The ball went out of play after the shot. |
