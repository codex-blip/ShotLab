# Questions and answers

## Step 0

**Isn't ten chances a very small dataset?**
Yes, but it is not the dataset. No model learns from those ten. They are a quiz that people and models answer side by side. The
models learn from 48,326 real shots. Goals are rare, though, so that is 4,855 goals, and slicing the data makes it small quickly.

**Can't we just get more data from Kaggle?**
We could, but the useful part of our data is where the defenders and goalkeeper stood, and shot collections from elsewhere usually lack
it (from memory, not checked). More rows only help if they record the same things in the same way. Step 5 measures whether more data would still help.

## Step 2

**Why does the bootstrap put each match back after drawing it?**
Take three invented cards: v0 wins match A by 5, wins B by 1 and loses C by 3. Without putting cards back you always draw all three, and the
total is always 3. With putting back you may get A, A, C (7) or C, C, B (-5). That movement shows how much the answer depends on which
matches we happened to have. If v0 sometimes loses, its win may be luck. The line is `rng.integers(0, n, n)` in
`src/shotlab/evaluation/bootstrap.py`.

**Why can a useless feature look useful?**
Check enough things and one will match by accident, like a website that checks 200 habits and reports only the red socks. Of our 100 random
columns, 7 looked significant and none did so again on new matches (run E012).

## Step 3

**Where do the 0.402 and the 0.0626 come from?**
They are the bottom of a bowl. Write the total squared miss as a formula in the two numbers and look for the place where its slope is
zero in both directions. That gives two equations with two unknowns. For three invented matches (5, 10 and 15 shots; 0, 2 and 1
goals) they are `3a + 30b = 3` and `30a + 350b = 35`, so `a = 0` and `b = 0.1`. Our data gives the same two equations with bigger totals.
The line is `np.linalg.solve` in `src/shotlab/scratch/linear.py`.

**Does a team with 0 shots really get 0.4 goals?**
No. We count only goals from shots, so it must be 0. Teams almost always shoot several times, and the line is only good there.
Stretching it to 0 shots is extrapolation.
