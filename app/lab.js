import { FEW_SHOTS, RAMP_CSS, UNKNOWN, colour, draw, drawLines } from "./draw.js";
import { chance, metresToGoal, square } from "./model.js";

const pitch = document.getElementById("pitch");
const byId = (id) => document.getElementById(id);

const VERSIONS = ["v0", "v1", "v2", "v3"];
const ABOUT = {
  v0: "The average goal rate of shots from this spot. It knows only the position.",
  v1: "A curve that knows only the distance to the goal. It is our 0% mark, and a little worse than v0.",
  v2: "A curve that also knows the angle to the goal and how the ball is struck.",
  v3: "200 decision trees that see the same clues as v2. Each asks yes/no questions; the chance is their average.",
};
const STATUS = {
  promoted: "It passed our promotion test against the version before it.",
  reference: "A fixed reference point, never live on its own.",
  rejected: "It failed our promotion test.",
};
const STRUCK = {
  control: { label: "Foot, after a touch" },
  first: { label: "Foot, first time", first_time: true },
  header: { label: "Header", header: true },
  duel: { label: "Header won in a duel", header: true, aerial_won: true },
  kick: { label: "Direct free kick", free_kick: true },
};

const shooter = { x: 108, y: 40 };
const state = { version: "v0", struck: "control", counter: false };
let models;
let status = {};
let weaker = {}; // kinds of shot where a version is clearly worse than the one before (E038)
let highest;
const squares = [];

const GROUP = { kick: "direct free kicks", header: "headers", duel: "headers" };

function caveat() {
  const found = (weaker[state.version] ?? []).find((w) => w.group === GROUP[state.struck]);
  if (!found) return "";
  return `Careful: ${state.version} is worse than v2 at ${found.group}. On matches it never saw, it expected ` +
    `${Math.round(found.expected)} goals from ${found.shots} of them; ${found.scored} went in, and v2 expected ${Math.round(found.expected_by_v2)}.`;
}

const knowsTheStrike = () => state.version !== "v0" && state.version !== "v1";
const inTheBox = (x, y) => x > 102 && y > 18 && y < 62;

function shotFrom(x, y) {
  const counter = state.counter && state.struck !== "kick";
  return { x, y, ...STRUCK[state.struck], counter };
}

// Why a number should not be trusted, or nothing.
function doubt(x, y) {
  const { shots } = square(models.v0, x, y);
  if (knowsTheStrike() && state.struck === "kick" && inTheBox(x, y)) {
    return "A foul in here gives a penalty, so direct free kicks are almost never taken from this spot.";
  }
  if (knowsTheStrike() && STRUCK[state.struck].header && metresToGoal(x, y) > models.v2.headers_within) {
    return `99 of 100 headers in our training matches came from closer than ${Math.round(models.v2.headers_within)} metres.`;
  }
  if (shots < FEW_SHOTS) {
    return `Our training matches have ${shots === 0 ? "no shots" : `only ${shots} shot${shots === 1 ? "" : "s"}`} from this square.`;
  }
  return "";
}

function drawPitch() {
  const size = models.v0.square;
  highest = Math.max(...models.v0.rates.flat());
  for (let back = 0; back < 60; back += size) {
    for (let left = 0; left < 80; left += size) {
      const rect = draw(pitch, "rect", { x: left, y: back, width: size + 0.05, height: size + 0.05 });
      squares.push({ rect, x: 120 - back - size / 2, y: left + size / 2 });
    }
  }
  drawLines(pitch);
  draw(pitch, "circle", { cx: 40, cy: 12, r: 0.4, fill: "#ffffff" });

  const group = draw(pitch, "g", {
    id: "shooter", tabindex: 0, role: "slider", "aria-label": "Shooter. Use the arrow keys to move.",
  });
  draw(group, "circle", { class: "halo", r: 3.4 });
  draw(group, "circle", { class: "ball", r: 1.7 });
  byId("ramp").style.background = RAMP_CSS;
}

function paint() {
  for (const { rect, x, y } of squares) {
    rect.setAttribute("fill", doubt(x, y) ? UNKNOWN : colour(Math.min(chance(models[state.version], shotFrom(x, y)), highest), highest));
  }
}

const percent = (p) => `${(p * 100).toFixed(p < 0.0995 ? 1 : 0)}%`;

function evidence(x, y) {
  if (state.version === "v3") {
    return `${models.v3.shots.toLocaleString("en")} shots from our training matches. Each tree learns from a random redraw of them, ` +
      "and every leaf holds at least 100 shots, so no single shot can set a number.";
  }
  if (state.version !== "v0") {
    return `${models[state.version].shots.toLocaleString("en")} shots from our training matches. One curve learns from all of them, ` +
      "so nearby spots always get similar chances.";
  }
  const { shots } = square(models.v0, x, y);
  return `${shots.toLocaleString("en")} shots from this square and its mirror image, blended with the area around it.`;
}

function update() {
  const { x, y } = shooter;
  const p = chance(models[state.version], shotFrom(x, y));
  const warning = doubt(x, y);
  const goals = Math.round(p * 100);
  const group = byId("shooter");
  group.setAttribute("transform", `translate(${y} ${120 - x})`);
  group.setAttribute("aria-valuemin", 0);
  group.setAttribute("aria-valuemax", 100);
  group.setAttribute("aria-valuenow", (p * 100).toFixed(1));
  group.setAttribute("aria-valuetext", `${percent(p)} chance of a goal`);
  byId("chance").textContent = percent(p);
  byId("chance").classList.toggle("weak", Boolean(warning));
  byId("plain").textContent = warning ? "A weak guess: hardly anyone shoots like this from here." :
    `From ${Math.round(metresToGoal(x, y))} metres, ` +
    (goals < 1 ? "fewer than 1 in 100 shots go in." : `about ${goals} in 100 shots go in.`);
  byId("evidence").textContent = warning ? `${warning} Do not trust this number.` : evidence(x, y);

  byId("stops").replaceChildren(...VERSIONS.map((name) => {
    const stop = document.createElement("span");
    stop.textContent = `${name}: ${percent(chance(models[name], shotFrom(x, y)))}`;
    stop.className = name === state.version ? "chosen" : "";
    return stop;
  }));
}

function choose() {
  const knows = knowsTheStrike();
  for (const button of byId("struck").children) {
    button.disabled = !knows;
    button.setAttribute("aria-pressed", knows && button.dataset.struck === state.struck);
  }
  byId("counter").disabled = !knows || state.struck === "kick";
  byId("about").textContent = `${ABOUT[state.version]} ${STATUS[status[state.version]] ?? ""}`;
  byId("version").setAttribute("aria-valuetext", state.version);
  byId("ignored").textContent = knows ? caveat() : `${state.version} cannot see this. Slide to v2 or v3 to use it.`;
  paint();
  update();
}

function moveTo(x, y) {
  shooter.x = Math.min(Math.max(x, 60.5), 119.5);
  shooter.y = Math.min(Math.max(y, 0.5), 79.5);
  update();
}

function follow(event) {
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(pitch.getScreenCTM().inverse());
  moveTo(120 - point.y, point.x);
}

pitch.addEventListener("pointerdown", (event) => {
  if (!models) return;
  pitch.setPointerCapture(event.pointerId);
  follow(event);
});
pitch.addEventListener("pointermove", (event) => {
  if (pitch.hasPointerCapture(event.pointerId)) follow(event);
});
pitch.addEventListener("keydown", (event) => {
  const step = { ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[event.key];
  if (!step) return;
  event.preventDefault();
  moveTo(shooter.x + step[0], shooter.y + step[1]);
});

async function load(name) {
  const response = await fetch(`data/${name}.json`);
  if (!response.ok) throw new Error(response.status);
  return response.json();
}

try {
  const [board, ...loaded] = await Promise.all([load("versions"), ...VERSIONS.map(load)]);
  models = Object.fromEntries(VERSIONS.map((name, i) => [name, loaded[i]]));
  status = Object.fromEntries(board.versions.map((v) => [v.id, v.status]));
  weaker = Object.fromEntries(board.versions.map((v) => [v.id, v.worse_than_v2 ?? []]));
  // Open on the newest version that passed the promotion test (D-030, D-036).
  state.version = VERSIONS.filter((name) => status[name] === "promoted").at(-1) ?? "v0";
  for (const [name, { label }] of Object.entries(STRUCK)) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.dataset.struck = name;
    button.addEventListener("click", () => { state.struck = name; choose(); });
    byId("struck").append(button);
  }
  byId("version").max = VERSIONS.length - 1;
  byId("version").value = VERSIONS.indexOf(state.version); // browsers remember the old position
  byId("counter").checked = false;
  byId("version").addEventListener("input", (event) => { state.version = VERSIONS[event.target.value]; choose(); });
  byId("counter").addEventListener("change", (event) => { state.counter = event.target.checked; choose(); });
  drawPitch();
  choose();
} catch {
  byId("plain").textContent = "The model could not be loaded. Please reload the page.";
}
