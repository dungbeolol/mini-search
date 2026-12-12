/* Hình nền minh họa cho từng chế độ: basic (kính lúp), adv (không gian vector), rag (tài liệu→DB→tìm→LLM), agent (bộ não + công cụ) */
(function () {
  const doc = (x, y, c, d) => `<g class="fl" style="animation-delay:${d}s"><rect class="${c}" x="${x}" y="${y}" width="130" height="170" rx="14"/><path class="ln ${c}" d="M${x + 25} ${y + 42}h80M${x + 25} ${y + 72}h80M${x + 25} ${y + 102}h52"/></g>`;
  const mag = (cx, cy, r, c, w = 16) => `<g class="fl"><circle class="${c}" cx="${cx}" cy="${cy}" r="${r}"/><path class="ln ${c}" style="stroke-width:${w}" d="M${cx + r * .72} ${cy + r * .72}l${r * .9} ${r * .9}"/></g>`;
  const db = (x, y, c) => `<g class="fl" style="animation-delay:-3s"><ellipse class="${c}" cx="${x}" cy="${y}" rx="70" ry="24"/><path class="ln ${c}" d="M${x - 70} ${y}v100c0 13 31 24 70 24s70-11 70-24V${y}M${x - 70} ${y + 50}c0 13 31 24 70 24s70-11 70-24"/></g>`;
  const dot = (x, y, r, c) => `<circle class="${c}" cx="${x}" cy="${y}" r="${r}"/>`;
  const flow = (d, c) => `<path class="ln fw ${c}" d="${d}"/>`;
  const SC = {
    basic: mag(730, 390, 120, "k1") + `<circle class="ln k1" cx="730" cy="390" r="88" style="opacity:.45"/>` + doc(90, 110, "k2", 0) + doc(250, 380, "k3", -2) + doc(80, 440, "k4", -4)
      + dot(560, 140, 16, "k5") + dot(640, 220, 9, "k3") + dot(900, 200, 14, "k2") + dot(470, 560, 12, "k1"),
    adv: [[200, 160, 20, "k1"], [340, 250, 14, "k2"], [280, 400, 22, "k3"], [470, 170, 16, "k4"], [560, 330, 24, "k5"], [700, 200, 14, "k1"], [820, 330, 20, "k2"], [760, 500, 16, "k3"], [420, 520, 14, "k4"]]
      .map(([x, y, r, c]) => dot(x, y, r, c)).join("")
      + `<path class="ln k1" style="opacity:.5" d="M200 160L340 250L280 400L560 330L470 170L340 250M560 330L700 200L820 330L760 500L560 330L420 520L280 400M470 170L700 200"/>`
      + `<circle class="ln fw k3" cx="560" cy="330" r="110"/>` + mag(190, 540, 70, "k2", 12),
    rag: doc(90, 380, "k2", 0) + doc(130, 350, "k3", -1.5) + db(360, 300, "k4") + mag(600, 430, 62, "k1", 14)
      + `<g class="fl" style="animation-delay:-2s"><rect class="k5" x="760" y="190" width="130" height="130" rx="26"/><path class="k3" d="M825 215l9 26 26 9-26 9-9 26-9-26-26-9 26-9z"/></g>`
      + `<g class="fl" style="animation-delay:-4s"><rect class="k2" x="740" y="500" width="190" height="84" rx="28"/><path class="ln k2" d="M780 535h110M780 560h70"/></g>`
      + flow("M215 420L290 360", "k3") + flow("M430 380L540 420", "k3") + flow("M660 400L760 300", "k3") + flow("M825 325L835 495", "k3"),
    agent: `<g class="fl" style="animation-delay:-1s"><path class="k2" d="M430 400c-48 2-78-36-60-72-26-26-8-72 30-76 6-34 52-50 80-26 28-24 76-8 82 28 36 6 52 52 26 78 18 34-12 74-50 68-14 26-52 30-72 8-10 8-26 12-36-8z"/><path class="ln k2" d="M500 262c-8 40 8 60 0 130M432 300c24 2 38 16 56 6M568 300c-24 2-38 16-56 6M424 356c28-6 42 10 68 4M576 356c-28-6-42 10-68 4"/>`
      + [[455, 330], [545, 330], [500, 300], [470, 385], [530, 385]].map(([x, y]) => dot(x, y, 7, "k3")).join("") + `</g>`
      + flow("M440 300L330 200", "k1") + flow("M560 300L690 190", "k4") + flow("M450 390L300 500", "k5") + flow("M550 390L710 500", "k3")
      + `<g class="fl"><rect class="k1" x="120" y="100" width="210" height="150" rx="16"/><path class="ln k1" d="M120 142h210"/><circle class="k1" cx="225" cy="196" r="30"/><ellipse class="ln k1" cx="225" cy="196" rx="12" ry="30"/></g>`
      + `<g class="fl" style="animation-delay:-3s"><ellipse class="k4" cx="790" cy="120" rx="70" ry="24"/><path class="ln k4" d="M720 120v100c0 13 31 24 70 24s70-11 70-24V120M720 170c0 13 31 24 70 24s70-11 70-24"/></g>`
      + `<g class="fl" style="animation-delay:-2s"><rect class="k5" x="110" y="440" width="200" height="130" rx="12"/><path class="ln k5" d="M138 475h90M138 505h140M138 535h60"/><path class="ln k5" d="M210 570v35M160 608h100"/></g>`
      + `<g class="fl" style="animation-delay:-4s"><rect class="k3" x="710" y="450" width="200" height="130" rx="22"/><text class="tx" x="810" y="535" text-anchor="middle">&lt;/&gt;</text></g>`
  };
  const box = document.createElement("div");
  box.id = "scene"; box.setAttribute("aria-hidden", "true");
  for (const k in SC) {
    const d = document.createElement("div");
    d.className = "sc"; d.dataset.k = k;
    d.innerHTML = `<svg viewBox="0 0 1000 700" preserveAspectRatio="xMidYMid slice">${SC[k]}</svg>`;
    box.appendChild(d);
  }
  document.body.prepend(box);
  window.setScene = k => box.querySelectorAll(".sc").forEach(d => d.classList.toggle("on", d.dataset.k === k));
  setScene(document.body.dataset.scene || "basic");
})();
