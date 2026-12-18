const STATUS = { reference: "Starting point", promoted: "Passed the test", rejected: "Rejected", provisional: "Provisional" };
const body = document.getElementById("versions");

const range = (interval) => (interval ? interval.map((v) => v.toFixed(3)).join(" to ") : "not measured");

const FIGURES = [2, 3, 4];

// 0% is the distance-only model v1, 100% is StatsBomb.
const gap = (v) => `${(v.gap_closed * 100).toFixed(0)}%` +
  (v.gap_interval ? ` (${v.gap_interval.map((x) => (x * 100).toFixed(0)).join(" to ")})` : "");

function row(cells, className = "") {
  const line = document.createElement("tr");
  line.className = className;
  cells.forEach((text, i) => {
    const cell = document.createElement("td");
    cell.textContent = text;
    if (FIGURES.includes(i)) cell.className = "figure";
    line.append(cell);
  });
  return line;
}

try {
  const response = await fetch("data/versions.json");
  if (!response.ok) throw new Error(response.status);
  const board = await response.json();
  const { matches, shots } = board.validation;
  document.getElementById("lead").textContent =
    `Every version is scored on the same ${matches} matches and ${shots.toLocaleString("en")} shots, ` +
    "which it never learned from.";
  body.replaceChildren(
    ...board.versions.map((v) => row([v.id, v.name, v.log_loss.toFixed(4), range(v.interval), gap(v), STATUS[v.status]])),
    row(["StatsBomb", "Professional model, far more detail", board.statsbomb.log_loss.toFixed(4), range(board.statsbomb.interval), "100%", "Target"], "target"),
  );
} catch {
  body.replaceChildren(row(["The results could not be loaded. Please reload the page.", "", "", "", "", ""]));
}
