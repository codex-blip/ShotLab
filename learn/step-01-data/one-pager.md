# Step 1 on one page

**The question for every field:** did we know this at the moment the ball was struck?

| Leak | Example | Our protection |
|---|---|---|
| Target | `end_location` describes the result | Written audit, safe loader |
| Group | Two shots of one match on both sides | Split by whole match |
| Time | Learning from later matches | Train up to June 2016, validate later |

**Warning sign:** a score that is too good. Ours fell from 0.287 to 0.167 when the model could see where the ball ended.

**Selection bias:** who decided what gets into the table? 79% of our training shots are from one season, and 12% are Barcelona's.

**Missing data:** by accident (harmless), explained by something we know (fixable), or because of the value itself (dangerous).

**Mixing a small sample with its surroundings:**

`rate = (goals + strength × parent rate) / (shots + strength)`

- Many shots: the square's own rate wins.
- No shots: it repeats the parent.

**v0 on validation:** log loss 0.302, against 0.337 for always saying the average and 0.273 for StatsBomb.

**Pitfalls**

- Trusting a field because its name sounds harmless.
- Choosing a setting at the edge of your search without looking further.
- Showing a confident colour where there is almost no data.
