// The same sums as the Python code, so the browser needs no server.
// x runs towards the goal (120), y runs from the left wing (0) to the right wing (80).

const METRES = 0.9144;
const HALF_GOAL = 4;
const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

// ZoneModel.predict in src/shotlab/models/zones.py.
export function square(model, x, y) {
  const row = clamp(Math.trunc((120 - x) / model.square), 0, model.rates.length - 1);
  const column = clamp(Math.trunc(Math.abs(y - 40) / model.square), 0, model.rates[0].length - 1);
  return { rate: model.rates[row][column], shots: model.shots[row][column] };
}

export function metresToGoal(x, y) {
  return Math.hypot(120 - x, 40 - y) * METRES;
}

// How wide the goal looks, in degrees.
export function goalAngle(x, y) {
  const back = Math.max(120 - x, 0);
  const side = Math.abs(y - 40);
  return (Math.atan2(side + HALF_GOAL, back) - Math.atan2(side - HALF_GOAL, back)) * 180 / Math.PI;
}

// FEATURES in src/shotlab/features/shot.py. The last five are 1 or 0, chosen by the visitor.
export function features(shot) {
  return {
    distance: metresToGoal(shot.x, shot.y),
    angle: goalAngle(shot.x, shot.y),
    header: shot.header ? 1 : 0,
    free_kick: shot.free_kick ? 1 : 0,
    first_time: shot.first_time ? 1 : 0,
    counter: shot.counter ? 1 : 0,
    aerial_won: shot.aerial_won ? 1 : 0,
  };
}

// One published tree: from the top, go left if the clue is at or below the threshold, until a leaf.
// The clue is rounded to float32 first, as scikit-learn does (forest_chances in src/shotlab/models/v3.py).
function leaf(tree, clues) {
  let node = 0;
  while (tree.feature[node] >= 0) {
    const left = Math.fround(clues[tree.feature[node]]) <= Math.fround(tree.threshold[node]);
    node = left ? node + 1 : tree.right[node];
  }
  return tree.value[node];
}

// A forest's chance is the average of its trees' leaves.
function forestChance(model, shot) {
  const known = features(shot);
  const clues = model.features.map((name) => known[name]);
  return model.trees.reduce((sum, tree) => sum + leaf(tree, clues), 0) / model.trees.length;
}

// A straight line in log-odds, bent by the sigmoid (Curve.predict in src/shotlab/scratch/logistic.py).
export function chance(model, shot) {
  if (model.rates) return square(model, shot.x, shot.y).rate;
  if (model.kind === "forest") return forestChance(model, shot);
  const known = features(shot);
  const logOdds = Object.entries(model.weights).reduce((sum, [name, weight]) => sum + weight * known[name], model.start);
  return 1 / (1 + Math.exp(-logOdds));
}
