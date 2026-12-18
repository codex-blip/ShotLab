import { draw } from "./draw.js";

const byId = (id) => document.getElementById(id);
const signed = (value) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toFixed(1)}`;
const state = { league: "All", team: null };
let data;

const shown = (team) => state.league === "All" || team.league === state.league;
const difference = (team) => team.goals - team.chances;
// Luck alone leaves about 95% of teams inside this many goals, if the chances were right.
const luck = (chances) => 1.96 * Math.sqrt(data.noise_per_chance * chances);

function describeModel() {
  const extra = ((data.expected / data.goals - 1) * 100).toFixed(0);
  byId("model").textContent = `The chances come from our live model, ${data.version}. It knows where each shot was taken and how ` +
    `the ball was struck, but it sees no defenders and no goalkeeper yet. In these leagues it expects ${extra}% more goals than ` +
    "were scored, so more teams sit below the line than above it.";
}

function describe(team) {
  const low = Math.round(team.chances - luck(team.chances));
  const high = Math.round(team.chances + luck(team.chances));
  const where = team.goals < low || team.goals > high ? "That is outside what luck usually explains." : "That could easily be luck.";
  return `${team.team} scored ${team.goals} goals from chances worth ${team.chances.toFixed(1)}. ` +
    `Luck alone would usually give ${low} to ${high}. ${where}`;
}

// Name the chosen team and the few that are furthest from the line.
function labelled() {
  const visible = data.teams.filter(shown).sort((a, b) => difference(b) - difference(a));
  const each = state.league === "All" ? 3 : 2;
  const names = new Set([...visible.slice(0, each), ...visible.slice(-each)]);
  if (state.team && shown(state.team)) names.add(state.team);
  return names;
}

function drawChart() {
  const place = byId("chart");
  const width = place.clientWidth;
  const height = Math.min(560, Math.max(380, width * 0.62));
  const pad = { left: 40, right: 14, top: 12, bottom: 42 };
  const [left, right, bottom, top] = [25, 80, 15, 105];
  const x = (chances) => pad.left + ((chances - left) / (right - left)) * (width - pad.left - pad.right);
  const y = (goals) => height - pad.bottom - ((goals - bottom) / (top - bottom)) * (height - pad.top - pad.bottom);
  const svg = draw(place, "svg", { viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "Goals against expected goals per team" });
  place.replaceChildren(svg);

  for (const goals of [20, 40, 60, 80, 100]) {
    draw(svg, "line", { class: "grid", x1: pad.left, x2: width - pad.right, y1: y(goals), y2: y(goals) });
    draw(svg, "text", { x: pad.left - 8, y: y(goals) + 4, "text-anchor": "end" }, goals);
  }
  for (const chances of [30, 40, 50, 60, 70, 80]) {
    draw(svg, "text", { x: x(chances), y: height - pad.bottom + 18, "text-anchor": "middle" }, chances);
  }
  draw(svg, "text", { x: width - pad.right, y: height - 6, "text-anchor": "end" }, "Goals our model expected");
  draw(svg, "text", { x: pad.left + 6, y: pad.top + 8 }, "Goals scored");

  const steps = Array.from({ length: right - left + 1 }, (_, i) => left + i);
  const edge = (sign) => steps.map((c) => `${x(c)},${y(c + sign * luck(c))}`);
  draw(svg, "polygon", { class: "band", points: [...edge(1), ...edge(-1).reverse()].join(" ") });
  draw(svg, "line", { class: "even", x1: x(left), x2: x(right), y1: y(left), y2: y(right) });

  const names = labelled();
  const placed = [];
  // The quiet leagues first, so that the chosen one is on top.
  for (const team of [...data.teams].sort((a, b) => shown(a) - shown(b))) {
    const at = { x: x(team.chances), y: y(team.goals) };
    draw(svg, "circle", {
      class: `team${shown(team) ? "" : " quiet"}${team === state.team ? " picked" : ""}`, cx: at.x, cy: at.y, r: 5.5,
    });
    if (!shown(team)) continue;
    const target = draw(svg, "circle", {
      class: "target", cx: at.x, cy: at.y, r: 12, tabindex: 0, role: "button", "aria-label": describe(team),
    });
    draw(target, "title", {}, team.team);
    const pick = () => { state.team = team; update(); };
    target.addEventListener("click", pick);
    target.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      pick();
    });
  }
  for (const team of [...names].sort((a, b) => b.goals - a.goals)) {
    const at = { x: x(team.chances), y: y(team.goals) };
    const toLeft = at.x > width * 0.72;
    let line = at.y + 4;
    while (placed.some((other) => Math.abs(other.y - line) < 15 && Math.abs(other.x - at.x) < 130)) line += 15;
    placed.push({ x: at.x, y: line });
    draw(svg, "text", { class: "name", x: at.x + (toLeft ? -10 : 10), y: line, "text-anchor": toLeft ? "end" : "start" }, team.team);
  }
}

function fillTable() {
  const rows = data.teams.filter(shown).sort((a, b) => difference(b) - difference(a));
  byId("table").replaceChildren(...rows.map((team) => {
    const line = document.createElement("tr");
    [team.team, team.league, team.shots, team.goals, team.chances.toFixed(1), signed(difference(team))].forEach((text, i) => {
      const cell = line.insertCell();
      cell.textContent = text;
      if (i > 1) cell.className = "figure";
    });
    return line;
  }));
}

function update() {
  for (const button of byId("leagues").children) {
    button.setAttribute("aria-pressed", button.textContent === state.league);
  }
  if (state.team && !shown(state.team)) state.team = null;
  byId("team").textContent = state.team ? describe(state.team) : "Tap a dot to see the team.";
  drawChart();
  fillTable();
}

try {
  const response = await fetch("data/teams.json");
  if (!response.ok) throw new Error(response.status);
  data = await response.json();
  describeModel();
  for (const league of ["All", ...data.leagues]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = league;
    button.addEventListener("click", () => { state.league = league; update(); });
    byId("leagues").append(button);
  }
  update();
  new ResizeObserver(() => {
    if (byId("chart").clientWidth !== byId("chart").firstChild.viewBox.baseVal.width) drawChart();
  }).observe(byId("chart"));
} catch {
  byId("team").textContent = "The numbers could not be loaded. Please reload the page.";
}
