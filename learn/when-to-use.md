# When to use what

| Method | Assumes | Strengths | Weaknesses | Use it when | Avoid it when | Step |
|---|---|---|---|---|---|---|
| Goal rate per zone (counting) | Shots inside one zone are alike | Can be checked by hand; no training needed | Jumps at zone edges; wild where shots are few; the number of zones explodes with more features | You need an honest first baseline on 1 or 2 features | You have many features or little data per zone | 0 |
| Nested zones with smoothing (v0) | Nearby positions behave alike; left and right are mirror images | Few extreme rates; still checkable by hand | Repeats a distant average where a whole region is empty; jumps at edges | You have one or two features and uneven data | You need a sensible answer far from any data, or have many features | 1 |
