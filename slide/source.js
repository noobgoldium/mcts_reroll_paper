const slides = [...document.querySelectorAll(".slide")];
const dots = document.getElementById("dots");
const counter = document.getElementById("counter");
let current = 0;
let wheelLocked = false;
let touchStartX = 0;

slides.forEach((slide, index) => {
  const dot = document.createElement("button");
  dot.setAttribute("aria-label", `${index + 1}: ${slide.dataset.title}`);
  dot.addEventListener("click", () => go(index));
  dots.appendChild(dot);
});

function go(next, direction = 1) {
  if (next < 0 || next >= slides.length || next === current) return;
  const previous = slides[current];
  const majorChange = previous.dataset.topic !== slides[next].dataset.topic;
  const transition = majorChange ? "roll" : "pitch";
  const directionName = direction > 0 ? "forward" : "backward";
  previous.classList.remove("active");
  previous.classList.add(`exit-${transition}-${directionName}`);
  setTimeout(() => previous.classList.remove(
    "exit-roll-forward", "exit-roll-backward", "exit-pitch-forward", "exit-pitch-backward"
  ), 720);
  current = next;
  const entering = slides[current];
  entering.classList.add(`enter-${transition}-${directionName}`);
  entering.classList.add("active");
  setTimeout(() => entering.classList.remove(
    "enter-roll-forward", "enter-roll-backward", "enter-pitch-forward", "enter-pitch-backward"
  ), 720);
  update();
}

function update() {
  counter.textContent = `${String(current + 1).padStart(2, "0")} / ${String(slides.length).padStart(2, "0")}`;
  [...dots.children].forEach((dot, index) => dot.classList.toggle("active", index === current));
  document.title = `${slides[current].dataset.title} · 쿠키런 비스킷 MCTS`;
}

document.getElementById("prevBtn").addEventListener("click", () => go(current - 1, -1));
document.getElementById("nextBtn").addEventListener("click", () => go(current + 1, 1));

document.addEventListener("keydown", event => {
  if (event.key === "ArrowRight" || event.key === "PageDown" || event.key === " ") go(current + 1, 1);
  if (event.key === "ArrowLeft" || event.key === "PageUp") go(current - 1, -1);
  if (event.key === "Home") go(0, -1);
  if (event.key === "End") go(slides.length - 1, 1);
  if (event.key.toLowerCase() === "f") toggleFullscreen();
});

window.addEventListener("wheel", event => {
  if (wheelLocked || Math.abs(event.deltaY) < 20) return;
  wheelLocked = true;
  go(current + (event.deltaY > 0 ? 1 : -1), event.deltaY > 0 ? 1 : -1);
  setTimeout(() => wheelLocked = false, 650);
}, { passive: true });

document.addEventListener("touchstart", event => {
  touchStartX = event.changedTouches[0].screenX;
}, { passive: true });

document.addEventListener("touchend", event => {
  const delta = event.changedTouches[0].screenX - touchStartX;
  if (Math.abs(delta) > 50) go(current + (delta < 0 ? 1 : -1), delta < 0 ? 1 : -1);
}, { passive: true });

function toggleFullscreen() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
}

const matrixGrid = document.getElementById("matrixGrid");
if (matrixGrid) {
  for (let i = 0; i < 50; i++) {
    const cell = document.createElement("i");
    matrixGrid.appendChild(cell);
  }
}

const ucbFormula = document.getElementById("ucbFormula");
if (ucbFormula) {
  if (!window.katex) throw new Error("KaTeX failed to load; cannot render the UCB1 formula.");
  window.katex.render(
    String.raw`\text{UCB1}_i = \frac{Q_i}{N_i} + C\sqrt{\frac{\ln N_p}{N_i}}`,
    ucbFormula,
    { displayMode: true, throwOnError: true }
  );
}

update();
