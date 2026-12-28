// Menu, formulas, copy buttons and search. All pages work without this file, except for the formulas.
"use strict";
const root = document.body.dataset.root;

// Menu on small screens
const header = document.querySelector("header");
document.querySelector(".menu").addEventListener("click", event => {
  event.preventDefault();
  const open = header.classList.toggle("open");
  event.target.setAttribute("aria-expanded", String(open));
  event.target.textContent = open ? "Close" : "Menu";
});

// Scroll the long list of guides to the group of the current page
const current = document.querySelector(".tree [aria-current]"), tree = current?.closest(".tree");
if (tree && current.offsetTop > .8 * tree.clientHeight) {
  tree.scrollTop = current.closest("ul").previousElementSibling.offsetTop - 18;
}

// Formulas. If a row of equations is too wide for the screen, it becomes several rows. A formula
// that is still too wide becomes smaller, down to 80 %. The widest ones scroll.
function typeset(node) {
  const tex = node.dataset.tex, displayMode = node.tagName === "DIV";
  const draw = text => katex.render(text, node, {displayMode});
  const tooWide = () => node.scrollWidth > node.clientWidth;
  node.style.fontSize = "";
  draw(tex);
  if (!displayMode || !tooWide()) return;
  try {
    const rows = [];
    for (const equation of tex.split(/\s*\\q?quad\s*/)) {
      const longer = rows.at(-1) + "\\qquad " + equation;
      if (rows.length) draw(longer);
      if (rows.length && !tooWide()) rows.splice(-1, 1, longer);
      else rows.push(equation);
    }
    draw("\\begin{gathered}" + rows.join("\\\\[.6em]") + "\\end{gathered}");
  } catch { // the space was inside an equation
    draw(tex);
  }
  if (tooWide()) node.style.fontSize = Math.max(.8, .99 * node.clientWidth / node.scrollWidth) + "em";
}
if (window.katex) {
  const formulas = document.querySelectorAll(".math");
  for (const node of formulas) node.dataset.tex = node.textContent;
  const all = () => formulas.forEach(typeset);
  all();
  // Their width is right only with the fonts of KaTeX, which load when a formula needs them
  requestAnimationFrame(() => document.fonts.ready.then(all));
  let width = innerWidth;
  addEventListener("resize", () => {
    if (innerWidth !== width) all();
    width = innerWidth;
  });
}

// If the site is read from a folder, files of the repository come from its copy in files/
if (location.protocol === "file:") {
  for (const link of document.querySelectorAll("a[data-file]")) link.href = link.dataset.file;
}

// Copy buttons
for (const block of document.querySelectorAll(".code:not(.output)")) {
  const button = document.createElement("button");
  button.className = "copy";
  button.type = "button";
  button.textContent = "Copy";
  button.addEventListener("click", async () => {
    const code = block.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      getSelection().selectAllChildren(code);
      button.textContent = "Selected";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 2000);
  });
  block.append(button);
}

// Search in the headings and texts of all pages. The data loads when it is needed first.
const field = document.querySelector(".search input");
const list = document.querySelector(".search ol");
let loading;

function load() {
  loading ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = root + "search.js";
    script.onload = resolve;
    script.onerror = reject;
    document.head.append(script);
  });
  return loading;
}

function rank(entry, words) {
  const [, page, heading, text] = entry;
  const title = page.toLowerCase(), head = heading.toLowerCase(), body = text.toLowerCase();
  let points = 0;
  for (const word of words) {
    const inTitle = title.includes(word), inHead = head.includes(word);
    if (!inTitle && !inHead && !body.includes(word)) return 0;
    points += (inHead ? 6 : 0) + (inTitle ? (heading ? 2 : 9) : 0) + (body.includes(word) ? 1 : 0);
  }
  return points;
}

function excerpt(text, words) {
  const found = words.map(w => text.toLowerCase().indexOf(w)).filter(k => k >= 0);
  const at = found.length ? Math.max(0, Math.min(...found) - 50) : 0;
  const from = at ? text.indexOf(" ", at) + 1 : 0, part = text.slice(from, from + 150);
  return (from ? "… " : "") + (from + 150 < text.length ? part.slice(0, part.lastIndexOf(" ")) + " …" : part);
}

function marked(text, words) {
  const node = document.createElement("span");
  const pattern = new RegExp("(" + words.map(w => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "i");
  text.split(pattern).forEach((part, k) => {
    if (!part) return;
    const piece = document.createElement(k % 2 ? "mark" : "span");
    piece.textContent = part;
    node.append(piece);
  });
  return node;
}

async function find() {
  const words = field.value.toLowerCase().split(/\s+/).filter(Boolean);
  if (field.value.trim().length < 2) {
    list.hidden = true;
    return;
  }
  try {
    await load();
  } catch {
    return;
  }
  const hits = SEARCH.map(entry => [rank(entry, words), entry]).filter(([points]) => points)
    .sort((a, b) => b[0] - a[0]).slice(0, 12);
  list.replaceChildren(...hits.map(([, [url, page, heading, text]]) => {
    const item = document.createElement("li"), link = document.createElement("a");
    const name = document.createElement("b"), line = document.createElement("p");
    link.href = root + url;
    name.append(marked(heading ? page + ", " + heading : page, words));
    line.append(marked(excerpt(text, words), words));
    link.append(name, line);
    item.append(link);
    return item;
  }));
  if (!hits.length) {
    const item = document.createElement("li");
    item.style.padding = "8px 13px";
    item.textContent = "No page has all these words.";
    list.append(item);
  }
  list.hidden = false;
}

field.addEventListener("focus", () => load().catch(() => {}));
field.addEventListener("input", find);
field.form.addEventListener("submit", event => {
  event.preventDefault();
  list.querySelector("a")?.click();
});
field.form.addEventListener("keydown", event => {
  const links = [...list.querySelectorAll("a")], now = links.indexOf(document.activeElement);
  if (event.key === "Escape") {
    list.hidden = true;
    field.focus();
  } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    const next = now + (event.key === "ArrowDown" ? 1 : -1);
    (links[next] ?? field).focus();
  }
});
document.addEventListener("click", event => {
  if (!field.form.contains(event.target)) list.hidden = true;
});
document.addEventListener("keydown", event => {
  if (event.key === "/" && !/^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName)) {
    event.preventDefault();
    if (getComputedStyle(field).display !== "none") field.focus();
  }
});
