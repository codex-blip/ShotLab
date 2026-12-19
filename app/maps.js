// Step 6: the same pitch as three models see it. app/data/maps.json holds each model's chance on a
// 1-metre grid (rows: metres from the goal line, columns: metres from the left touchline), for a shot
// with the foot after a touch, in open play. Written by src/shotlab/models/forest.py.
import { RAMP_CSS, colour, draw, drawLines } from "./draw.js";

const NAMES = { v2: "Logistic regression (v2)", tree: "One decision tree", forest: "Random forest" };
const byId = (id) => document.getElementById(id);
const percent = (p) => `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;

// Neighbouring cells of the same colour become one rectangle, so a tree's blocks stay blocks.
function drawMap(svg, grid, highest) {
  grid.forEach((row, back) => {
    let start = 0;
    for (let side = 1; side <= row.length; side += 1) {
      const same = side < row.length && colour(row[side], highest) === colour(row[start], highest);
      if (same) continue;
      draw(svg, "rect", {
        x: start, y: back, width: side - start, height: 1, fill: colour(row[start], highest),
      });
      start = side;
    }
  });
  drawLines(svg);
}

function readout(svg, grid, name, out) {
  const show = (event) => {
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const spot = point.matrixTransform(svg.getScreenCTM().inverse());
    const back = Math.floor(spot.y);
    const side = Math.floor(spot.x);
    if (back < 0 || back >= grid.length || side < 0 || side >= grid[0].length) return;
    const across = Math.abs(side + 0.5 - 40);
    out.textContent = `${NAMES[name]}: ${percent(grid[back][side])} from ${back + 0.5} m out, ` +
      `${across < 1 ? "in the middle" : `${across.toFixed(0)} m from the middle`}.`;
  };
  svg.addEventListener("pointermove", show);
  svg.addEventListener("pointerdown", show);
}

async function main() {
  const response = await fetch("data/maps.json");
  if (!response.ok) throw new Error(`data/maps.json: ${response.status}`);
  const data = await response.json();
  const highest = Math.max(...Object.values(data.maps).flat(2));
  const out = byId("map-readout");
  byId("map-ramp").style.background = RAMP_CSS;
  for (const [name, grid] of Object.entries(data.maps)) {
    const holder = document.createElement("figure");
    const svg = draw(holder, "svg", {
      viewBox: `-1 -2 ${data.columns + 2} ${data.rows + 2.5}`, role: "img",
      "aria-label": `${NAMES[name]}: chance of a goal across the attacking half, ` +
        `${percent(grid[5][39])} at 5 metres in front of goal`,
    });
    drawMap(svg, grid, highest);
    readout(svg, grid, name, out);
    const caption = document.createElement("figcaption");
    caption.textContent = NAMES[name];
    holder.append(caption);
    byId("maps").append(holder);
  }
}

main().catch((error) => {
  byId("map-readout").textContent = "The maps could not be loaded.";
  console.error(error);
});
