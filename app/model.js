// The same lookup as ZoneModel.predict in src/shotlab/models/zones.py.
// x runs towards the goal (120), y runs from the left wing (0) to the right wing (80).

const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

export function square(model, x, y) {
  const row = clamp(Math.trunc((120 - x) / model.square), 0, model.rates.length - 1);
  const column = clamp(Math.trunc(Math.abs(y - 40) / model.square), 0, model.rates[0].length - 1);
  return { rate: model.rates[row][column], shots: model.shots[row][column] };
}

export function metresToGoal(x, y) {
  return Math.hypot(120 - x, 40 - y) * 0.9144;
}
