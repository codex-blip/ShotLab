// Shared by the pages that draw a pitch. On screen: left to right is y, top to bottom is the
// distance from the goal line, so a spot (x, y) sits at (y, 120 - x).

const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const SVG = "http://www.w3.org/2000/svg";
export const UNKNOWN = "#e7e7e7";
export const FEW_SHOTS = 30;
export const RAMP_CSS = `linear-gradient(90deg, ${RAMP.join(",")})`;

export function draw(parent, name, attributes, text) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  parent.append(element);
  return element;
}

const step = (rate, highest) =>
  Math.min(Math.floor(Math.sqrt(rate / highest) * RAMP.length), RAMP.length - 1);

// Goal rates bunch up near zero, so the colour follows their square root.
export const colour = (rate, highest) => RAMP[step(rate, highest)];
export const inkOn = (rate, highest) => (step(rate, highest) >= 4 ? "#ffffff" : "#191919");

export function drawLines(pitch, arc = true) {
  draw(pitch, "rect", { class: "edge", x: 0, y: 0, width: 80, height: 60 });
  draw(pitch, "path", {
    class: "mark",
    d: `M18 0V18H62V0M30 0V6H50V0M30 60A10 10 0 0 1 50 60${arc ? "M32 18A10 10 0 0 0 48 18" : ""}`,
  });
  draw(pitch, "line", { class: "goal", x1: 36, x2: 44, y1: -0.6, y2: -0.6 });
}
