# The problem

**Question:** at the moment a shot is struck, how likely is it to become a goal?

| | |
|---|---|
| **Input** | What was known when the ball was struck: where the shooter was, body part, type of play, and the visible defenders and goalkeeper |
| **Output** | One probability between 0 and 1 |
| **Unit** | One shot, penalties excluded |
| **Reference points** | The distance-only model is 0%. StatsBomb's own model is 100%. |

## Who would use it

- **A fan** who wants to know whether a miss was really a sitter.
- **An analyst** who wants to separate the quality of chances from the luck of finishing.
- **A coach** who wants to know which shooting positions are worth working for.

None of them should use it to judge one shot's *result*, or to judge a player from a handful of shots.

## What counts as improvement

A new version improves on the live one only if, on the same frozen validation matches:

1. its log loss is lower, and
2. the 95% interval of the paired difference, resampling whole matches, is entirely below zero.

The headline number is the share of the gap closed:

`gap closed = (distance-only loss - our loss) / (distance-only loss - StatsBomb loss)`

Better accuracy, a nicer chart or a better average without a clear interval does not count.

## What the model must not know

| Never an input | Why |
|---|---|
| `outcome`, `end_location`, `deflected`, `redirect`, `saved_*`, event duration | They describe what happened after the strike |
| `statsbomb_xg` | It is the benchmark. Copying it would prove nothing. |
| Outcomes of the final test matches | Locked until Step 13 |
| Anything from another shot in the same match, across a split | Shots in one match share teams, weather and scoreline |

Step 1 audits every remaining shot field and labels it before the strike, after the strike or unsure.

## What the number does not mean

- 0.30 does not mean this shot "should" have gone in. It means about 30 of 100 such chances would.
- "Such chances" covers only what the data records. A bobbling ball or a tired striker is invisible to it.
- The data is not a random sample of football. Many seasons contain only Barcelona's or Leverkusen's matches.
