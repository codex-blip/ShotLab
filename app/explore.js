import { FEW_SHOTS, RAMP_CSS, UNKNOWN, colour, draw, drawLines, inkOn } from "./draw.js";

const CHART_SHOTS = 100;
const KINDS = { all: "All shots", foot: "Feet", head: "Headers" };
const byId = (id) => document.getElementById(id);
const count = (n) => n.toLocaleString("en");
const percent = (rate) => `${(rate * 100).toFixed(rate < 0.1 ? 1 : 0)}%`;
const shots = (n) => `${count(n)} shot${n === 1 ? "" : "s"}`;
const enough = (group) => group.shots >= FEW_SHOTS;

const state = { kind: "all", zone: 1 };
let data;
let highest;

// A zone is a rectangle and its mirror image, or one wide rectangle if it crosses the middle.
function rectangles({ back, side }) {
  const y = back[0];
  const height = Math.min(back[1], 60) - y;
  const width = side[1] - side[0];
  if (side[0] === 0) return [{ x: 40 - side[1], y, width: 2 * side[1], height }];
  return [{ x: 40 - side[1], y, width, height }, { x: 40 + side[0], y, width, height }];
}

function drawZones(focus = false) {
  const pitch = byId("zones");
  pitch.replaceChildren();
  data.zones.forEach((zone, i) => {
    const group = zone[state.kind];
    const known = enough(group);
    const button = draw(pitch, "g", {
      class: "zone", tabindex: 0, role: "button", "aria-pressed": i === state.zone,
      "aria-label": `${zone.name}: ${known ? percent(group.value) : "too few shots to say"}`,
    });
    for (const box of rectangles(zone)) {
      draw(button, "rect", { ...box, fill: known ? colour(group.value, highest) : UNKNOWN });
      draw(button, "text", {
        x: box.x + box.width / 2, y: box.y + box.height / 2 + 1.1,
        fill: known ? inkOn(group.value, highest) : "#666666",
      }, known ? percent(group.value) : "?");
    }
    const choose = () => { state.zone = i; update(true); };
    button.addEventListener("click", choose);
    button.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      choose();
    });
    if (focus && i === state.zone) button.focus({ preventScroll: true });
  });
  drawLines(pitch, false); // the arc would run through a label
  for (const box of rectangles(data.zones[state.zone])) draw(pitch, "rect", { class: "chosen", ...box });
}

function compare({ foot, head }) {
  if (!enough(foot) || !enough(head)) {
    const few = enough(foot) ? head : foot;
    return `We have ${few.shots === 0 ? "nothing" : `only ${shots(few.shots)}`} with the ${few === head ? "head" : "foot"} from here, so there is nothing fair to compare.`;
  }
  const apart = foot.low > head.high || head.low > foot.high;
  return `${percent(foot.value)} of shots with the foot went in, against ${percent(head.value)} of headers. ` +
    (apart ? "The gap is bigger than luck explains." : "That gap could be luck.");
}

function update(focus = false) {
  const zone = data.zones[state.zone];
  const group = zone[state.kind];
  drawZones(focus);
  for (const button of document.querySelectorAll(".choices button")) {
    button.setAttribute("aria-pressed", button.dataset.kind === state.kind);
  }
  byId("zone").textContent = `${zone.name}, ${KINDS[state.kind].toLowerCase()}`;
  const known = enough(group);
  byId("rate").textContent = known ? percent(group.value) : "?";
  byId("rate").classList.toggle("weak", !known);
  byId("plain").textContent = group.shots === 0 ? "No shots from here." :
    `${count(group.goals)} goal${group.goals === 1 ? "" : "s"} from ${shots(group.shots)}.`;
  byId("sure").textContent = known
    ? `If we had seen a different set of matches, the rate would most likely land between ${percent(group.low)} and ${percent(group.high)}.`
    : `With fewer than ${FEW_SHOTS} shots, any rate we gave you would mostly be luck.`;
  byId("versus").textContent = compare(zone);
}

const bands = (kind) => data.by_distance[kind].filter((band) => band.shots >= CHART_SHOTS);

function drawChart() {
  const place = byId("chart");
  const width = place.clientWidth;
  const height = 300;
  const pad = { left: 44, right: 12, top: 10, bottom: 40 };
  const x = (metres) => pad.left + (metres / 35) * (width - pad.left - pad.right);
  const y = (rate) => height - pad.bottom - (rate / 0.7) * (height - pad.top - pad.bottom);
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Goal rate by distance. Headers are below feet at every distance.");
  place.replaceChildren(svg, tip);

  for (const rate of [0, 0.2, 0.4, 0.6]) {
    draw(svg, "line", { class: "grid", x1: pad.left, x2: width - pad.right, y1: y(rate), y2: y(rate) });
    draw(svg, "text", { x: pad.left - 8, y: y(rate) + 4, "text-anchor": "end" }, `${rate * 100}%`);
  }
  for (const metres of [0, 10, 20, 30]) {
    draw(svg, "text", { x: x(metres), y: height - pad.bottom + 18, "text-anchor": "middle" }, metres);
  }
  draw(svg, "text", { x: pad.left, y: height - 4 }, "Metres from the goal");

  for (const [key, className, name] of [["feet", "foot", "Feet"], ["headers", "head", "Headers"]]) {
    const points = bands(key);
    draw(svg, "polyline", {
      class: `line ${className}`, points: points.map((p) => `${x(p.middle)},${y(p.value)}`).join(" "),
    });
    for (const p of points) {
      const at = { x: x(p.middle), y: y(p.value) };
      draw(svg, "line", { class: `range ${className}`, x1: at.x, x2: at.x, y1: y(p.low), y2: y(p.high) });
      draw(svg, "circle", { class: `dot ${className}`, cx: at.x, cy: at.y, r: 4.5 });
      const target = draw(svg, "circle", { class: "target", cx: at.x, cy: at.y, r: 13 });
      const show = () => {
        tip.textContent = `${name}, ${distance(p)}: ${percent(p.value)} (${percent(p.low)} to ${percent(p.high)}), ${shots(p.shots)}`;
        tip.hidden = false;
        tip.style.left = `${Math.min(Math.max(at.x - tip.offsetWidth / 2, 0), width - tip.offsetWidth)}px`;
        tip.style.top = `${Math.max(y(p.high) - tip.offsetHeight - 8, 0)}px`;
      };
      target.addEventListener("pointerenter", show);
      target.addEventListener("pointerdown", show);
      target.addEventListener("pointerleave", () => { tip.hidden = true; });
    }
  }
}

const distance = (band) => (band.to === null ? `over ${band.from} m` : `${band.from} to ${band.to} m`);

function fillTables() {
  const cell = (group) => !group || group.shots === 0 ? "no shots" : !enough(group) ? `${shots(group.shots)}, too few` :
    `${percent(group.value)} (${percent(group.low)} to ${percent(group.high)}), ${shots(group.shots)}`;
  const fill = (id, rows) => byId(id).replaceChildren(...rows.map((cells) => {
    const line = document.createElement("tr");
    cells.forEach((text, i) => {
      const item = line.insertCell();
      item.textContent = text;
      if (i > 0) item.className = "figure";
    });
    return line;
  }));
  fill("zone-table", data.zones.map((zone) => [zone.name, cell(zone.all), cell(zone.foot), cell(zone.head)]));
  fill("distance-table", data.by_distance.feet.map((band) => {
    const header = data.by_distance.headers.find((other) => other.from === band.from);
    return [distance(band), cell(band), header ? cell(header) : "too few shots"];
  }));
}

for (const button of document.querySelectorAll(".choices button")) {
  button.addEventListener("click", () => { state.kind = button.dataset.kind; update(); });
}

try {
  const response = await fetch("data/explore.json");
  if (!response.ok) throw new Error(response.status);
  data = await response.json();
  highest = Math.max(...data.zones.flatMap((z) => Object.keys(KINDS).map((k) => (enough(z[k]) ? z[k].value : 0))));
  byId("ramp").style.background = RAMP_CSS;
  byId("lead").textContent = `${count(data.total.all.shots)} real shots from ${count(data.matches)} matches, counted zone by zone. ` +
    "Pick a zone, then switch between feet and headers. Penalties are left out.";
  const { feet, headers, same_place: same } = data.open_play;
  byId("paradox").textContent = `Overall, ${percent(headers.value)} of headers and ${percent(feet.value)} of shots with the foot go in. ` +
    `But headers are taken from ${data.open_play.metres.headers.toFixed(0)} metres on average, and feet from ${data.open_play.metres.feet.toFixed(0)}. ` +
    `From the spots where headers are taken, feet would score ${percent(same.value)}.`;
  update();
  fillTables();
  drawChart();
  new ResizeObserver(() => {
    if (byId("chart").clientWidth !== byId("chart").firstChild.viewBox.baseVal.width) drawChart();
  }).observe(byId("chart"));
} catch {
  byId("plain").textContent = "The numbers could not be loaded. Please reload the page.";
}
