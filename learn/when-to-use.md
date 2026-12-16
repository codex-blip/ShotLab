# When to use what

| Method | Assumes | Strengths | Weaknesses | Use it when | Avoid it when | Step |
|---|---|---|---|---|---|---|
| Goal rate per zone (counting) | Shots inside one zone are alike | Can be checked by hand; no training needed | Jumps at zone edges; wild where shots are few; the number of zones explodes with more features | You need an honest first baseline on 1 or 2 features | You have many features or little data per zone | 0 |
| Nested zones with smoothing (v0) | Nearby positions behave alike; left and right are mirror images | Few extreme rates; still checkable by hand | Repeats a distant average where a whole region is empty; jumps at edges | You have one or two features and uneven data | You need a sensible answer far from any data, or have many features | 1 |
| Bootstrap interval (not a model) | The data we have looks like the data we could have had; the redrawn units are independent | Works for almost any number; no new formula | Blind to anything not in the data; slow for heavy models | You need to know how sure a number or a comparison is | You have very few independent units, or need the extreme edge such as a maximum | 2 |
| Comparing like with like (standardising) | Inside each group, the two sides differ only in what you compare | Simple and easy to explain | Only removes what you measured; needs both sides in every group | One or two known confounders | There are many confounders: use a regression (Steps 3 and 4) | 2 |
