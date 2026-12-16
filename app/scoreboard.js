const STATUS = { reference: "Starting point", promoted: "Live", rejected: "Rejected", provisional: "Provisional" };
const body = document.getElementById("versions");

const range = (interval) => (interval ? interval.map((v) => v.toFixed(3)).join(" to ") : "not measured");

function row(cells, className = "") {
  const line = document.createElement("tr");
  line.className = className;
  cells.forEach((text, i) => {
    const cell = document.createElement("td");
    cell.textContent = text;
    if (i === 2 || i === 3) cell.className = "figure";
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
    ...board.versions.map((v) => row([v.id, v.name, v.log_loss.toFixed(4), range(v.interval), STATUS[v.status]])),
    row(["StatsBomb", "Professional model, far more detail", board.statsbomb.log_loss.toFixed(4), range(board.statsbomb.interval), "Target"], "target"),
  );
} catch {
  body.replaceChildren(row(["The results could not be loaded. Please reload the page.", "", "", "", ""]));
}
