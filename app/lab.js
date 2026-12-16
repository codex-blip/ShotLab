import { metresToGoal, square } from "./model.js";

const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const UNKNOWN = "#e7e7e7";
const FEW_SHOTS = 30;
const SVG = "http://www.w3.org/2000/svg";
const pitch = document.getElementById("pitch");
const byId = (id) => document.getElementById(id);

// On screen: left to right is y, top to bottom is the distance from the goal line.
const shooter = { x: 108, y: 40 };
let model;

function draw(name, attributes, parent = pitch) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  parent.append(element);
  return element;
}

// Goal rates bunch up near zero, so the colour follows their square root.
function colour(rate, highest) {
  const step = Math.floor(Math.sqrt(rate / highest) * RAMP.length);
  return RAMP[Math.min(step, RAMP.length - 1)];
}

function drawPitch() {
  const size = model.square;
  const highest = Math.max(...model.rates.flat());
  for (let back = 0; back < 60; back += size) {
    for (let left = 0; left < 80; left += size) {
      const { rate, shots } = square(model, 120 - back - size / 2, left + size / 2);
      draw("rect", {
        x: left, y: back, width: size + 0.05, height: size + 0.05,
        fill: shots < FEW_SHOTS ? UNKNOWN : colour(rate, highest),
      });
    }
  }
  draw("rect", { class: "edge", x: 0, y: 0, width: 80, height: 60 });
  draw("path", { class: "mark", d: "M18 0V18H62V0M30 0V6H50V0M32 18A10 10 0 0 0 48 18M30 60A10 10 0 0 1 50 60" });
  draw("circle", { cx: 40, cy: 12, r: 0.4, fill: "#ffffff" });
  draw("line", { class: "goal", x1: 36, x2: 44, y1: -0.6, y2: -0.6 });

  const group = draw("g", {
    id: "shooter", tabindex: 0, role: "slider", "aria-label": "Shooter. Use the arrow keys to move.",
  });
  draw("circle", { class: "halo", r: 3.4 }, group);
  draw("circle", { class: "ball", r: 1.7 }, group);
  byId("ramp").style.background = `linear-gradient(90deg, ${RAMP.join(",")})`;
}

function evidence(shots) {
  const count = `${shots.toLocaleString("en")} shot${shots === 1 ? "" : "s"}`;
  if (shots < FEW_SHOTS) {
    return `${shots === 0 ? "No shots" : `Only ${count}`} from this square in our training matches. ` +
      "The number mostly repeats the average of a much bigger area, so do not trust it.";
  }
  return `${count} from this square and its mirror image, blended with the area around it.`;
}

function update() {
  const { rate, shots } = square(model, shooter.x, shooter.y);
  const percent = rate * 100;
  const shown = percent < 10 ? percent.toFixed(1) : percent.toFixed(0);
  const goals = Math.round(percent);
  const group = byId("shooter");
  group.setAttribute("transform", `translate(${shooter.y} ${120 - shooter.x})`);
  group.setAttribute("aria-valuemin", 0);
  group.setAttribute("aria-valuemax", 100);
  group.setAttribute("aria-valuenow", shown);
  group.setAttribute("aria-valuetext", `${shown} percent chance of a goal`);
  byId("chance").textContent = `${shown}%`;
  const weak = shots < FEW_SHOTS;
  byId("chance").classList.toggle("weak", weak);
  byId("plain").textContent = weak ? "A weak guess: hardly anyone shoots from here." :
    `From ${Math.round(metresToGoal(shooter.x, shooter.y))} metres, ` +
    (goals < 1 ? "fewer than 1 in 100 shots go in." : `about ${goals} in 100 shots go in.`);
  byId("evidence").textContent = evidence(shots);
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

try {
  const response = await fetch("data/v0.json");
  if (!response.ok) throw new Error(response.status);
  model = await response.json();
  drawPitch();
  update();
} catch {
  byId("plain").textContent = "The model could not be loaded. Please reload the page.";
}
