# Questions and answers

## Step 0

**Isn't ten chances a very small dataset?**
Yes, but it is not the dataset. No model learns from those ten. They are a quiz that people and models answer side by side. The
models learn from 48,326 real shots. Goals are rare, though, so that is 4,855 goals, and slicing the data makes it small quickly.

**Can't we just get more data from Kaggle?**
We could, but the useful part of our data is where the defenders and goalkeeper stood, and shot collections from elsewhere usually lack
it (from memory, not checked). More rows only help if they record the same things in the same way. Step 5 measures whether more data would still help.
