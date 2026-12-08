// Makes the screenshots of the status page's Walkthrough tab: pipeline_guide/<shot>.webp for every
// figure.shot[data-shot] of pipeline_guide.html, with a numbered marker on the element of each li[data-target]
// of the ol.callouts after it, and sets the width and height of its img there. Run it with
// pipeline_guide_shots.sh, which serves a throwaway copy of the pipeline: this script saves a filter and a
// search in the page it shoots, and the "failed" shot needs a failed upload.
//   node pipeline_guide_shots.mjs <page URL> <folder of pipeline_guide.html>
import { chromium } from "playwright";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [base = "http://localhost:8024/", repo = "."] = process.argv.slice(2);
const GUIDE = join(repo, "pipeline_guide.html"), OUT = join(repo, "pipeline_guide");
const WIDTH = 1280, SCALE = 2, QUALITY = 0.9;
const MARK = "#e8590c";  // the markers; the guide's numbers have the same colour (--callout in pipeline_web.html)

// --- what each shot shows ------------------------------------------------------------------------------------
// height: of the window ("fit": the whole tab); dialog: the open dialog only; element: that element only.
const SHOTS = {
  overview: {height: "fit", go: async page => { await at(page, "overview"); await statusReady(page); }},
  steps: {height: 1000, go: async page => { await at(page, "steps/04_classify"); await statusReady(page); }},
  file: {height: 1000, dialog: true, go: async page => {
    await at(page, "steps/04_classify");
    await statusReady(page);
    await openFirst(page, "#tab-steps .grid3 > .card:nth-child(3) .list button.link");
  }},
  failed: {height: 820, dialog: true, go: async page => {
    await at(page, "steps/01_split");
    await statusReady(page);
    await openFirst(page, "#tab-steps > .card table button.link");
  }},
  search: {height: 1040, go: fileSearch},
  "saved-filter": {height: 1900, element: "#saved-filters", go: async page => {
    await at(page, "search");
    await page.waitForFunction(() => S.filters.length && S.result);
  }},
  "saved-search": {height: 900, element: "#saved-searches", go: async page => {
    await at(page, "search");
    await page.waitForFunction(() => S.searches.length && S.result);
  }},
  sources: {height: 900, go: sourceSearch},
  source: {height: 1000, dialog: true, go: async page => {
    await sourceSearch(page);
    await openFirst(page, "#src-results tbody tr:first-child td:nth-child(2) button");
  }},
  viewer: {height: 960, dialog: true, go: async page => {
    await sourceSearch(page);
    await page.locator("#src-results tbody tr:first-child .view").click();
    await page.waitForFunction(() => VIEW.data && !VIEW.busy && $("#v-img").complete);
  }},
  exposure: {height: 900, dialog: true, go: async page => {
    await at(page, "overview");
    await statusReady(page);
    await openFirst(page, "#tab-overview .grid3 > .card:nth-child(3) .list button.link");
  }},
  help: {height: 800, go: async page => {
    await at(page, "help");
    await page.waitForFunction(() => HELP.ready);
    await page.fill("#help-q", "threshold");
  }},
};

/** Saved once before the shots: a filter and a search, for the Save step. */
async function setup(page) {
  await fileSearch(page);
  await page.fill("#saved-filters input", "First five CCDs");
  await Promise.all([posted(page, "/api/filters"), page.click("#saved-filters button[type=submit]")]);
  await page.fill("#results .inline-save input", "CCDs 0-4, completed");
  await Promise.all([posted(page, "/api/searches"), page.click("#results .inline-save button[type=submit]")]);
}

/** Search files: CCDs 0 to 4. */
async function fileSearch(page) {
  await at(page, "search");
  await page.waitForFunction(() => S.result);
  const ccd = "#filter-form input[placeholder='0-3,7']";
  await page.fill(ccd, "0-4");
  await Promise.all([posted(page, "/api/search"), page.press(ccd, "Enter")]);
}

/** Search sources: point sources of magnitude 20 to 22. */
async function sourceSearch(page) {
  await at(page, "sources");
  await page.waitForFunction(() => SRC.result && !SRC.busy);
  await page.click("#src-form summary:has-text('Classification')");
  await page.click("#src-form button:has-text('Point source (star)')");
  await page.click("#src-form summary:has-text('Photometry')");
  await page.fill("#src-form input[aria-label='mag min']", "20");
  await page.fill("#src-form input[aria-label='mag max']", "22");
  await Promise.all([posted(page, "/api/sources/search"), page.press("#src-form input[aria-label='mag max']", "Enter")]);
  await page.waitForFunction(() => SRC.result && !SRC.busy);
}

const at = (page, hash) => page.goto(new URL(`#${hash}`, base).href);
const statusReady = page => page.waitForFunction(() => S.status && !S.loading);
const posted = (page, path) => page.waitForResponse(r => new URL(r.url()).pathname === path && r.request().method() === "POST");
async function openFirst(page, selector) {
  await page.locator(selector).first().click();
  await page.waitForFunction(() => $("#detail").open && $("#detail .dlg-body"));
}

// --- in the page: the markers ----------------------------------------------------------------------------------
/** Draws the markers; returns the area of the shot (in the window) and the callouts it couldn't place. */
function mark({targets, color, dialog, element, fit}) {
  const scope = dialog ? document.querySelector("dialog[open]") : element ? document.querySelector(element) : null;
  const r = scope?.getBoundingClientRect();
  const pad = dialog ? 16 : element ? 12 : 0;  // a margin of the page around it
  const area = r ? {left: Math.max(0, r.left - pad), top: Math.max(0, r.top - pad),
                    right: Math.min(innerWidth, r.right + pad), bottom: Math.min(innerHeight, r.bottom + pad)}
                 : {left: 0, top: 0, right: innerWidth, bottom: innerHeight};
  const inner = r ? {left: r.left, top: r.top, right: r.right, bottom: r.bottom} : area;
  const layer = document.createElement("div");
  layer.id = "guide-marks";
  layer.style.cssText = "position: fixed; inset: 0; pointer-events: none; z-index: 2147483647";
  (document.querySelector("dialog[open]") || document.body).append(layer);
  const find = spec => {
    const [css, text] = spec.split(" | ");
    let els = [...document.querySelectorAll(css)];
    if (text) els = els.filter(e => e.textContent.includes(text.trim()));
    return els.map(e => e.getBoundingClientRect()).filter(b => b.width && b.height);
  };
  const badges = [], missing = [], rings = [];
  for (const {n, target} of targets) {
    const boxes = find(target);
    if (!boxes.length) { missing.push(`${n}: ${target}: no such element`); continue; }
    const L = Math.max(Math.min(...boxes.map(b => b.left)) - 4, inner.left + 2);
    const T = Math.max(Math.min(...boxes.map(b => b.top)) - 4, inner.top + 2);
    const R = Math.min(Math.max(...boxes.map(b => b.right)) + 4, inner.right - 2);
    const B = Math.min(Math.max(...boxes.map(b => b.bottom)) + 4, inner.bottom - 2);
    if (R - L < 6 || B - T < 6) { missing.push(`${n}: ${target}: outside the shot`); continue; }
    rings.push({n, L, T, R, B});
  }
  for (const {L, T, R, B} of rings) {
    const ring = document.createElement("div");
    ring.style.cssText = `position: fixed; left: ${L}px; top: ${T}px; width: ${R - L}px; height: ${B - T}px;
      border: 2.5px solid ${color}; border-radius: 8px; background: ${color}12; box-sizing: border-box;
      box-shadow: 0 0 0 1.5px rgba(255, 255, 255, .85)`;
    layer.append(ring);
  }
  // the number left of its ring if there is room (it hides nothing there: inside the shot, on no other ring,
  // no text and no control), else on a corner of its ring; away from the numbers already placed
  const size = 26;
  const shown = [...(document.querySelector("dialog[open]") || document.body).querySelectorAll("*")]  // what is seen
    .filter(e => !layer.contains(e)
      && (e.matches("input, select, textarea, button, img, svg, .chip")
          || [...e.childNodes].some(c => c.nodeType === Node.TEXT_NODE && c.textContent.trim())))
    .map(e => e.getBoundingClientRect()).filter(b => b.width && b.height);
  const hidesNothing = ([x, y]) => shown.every(b => x + size + 2 < b.left || x - 2 > b.right
                                                    || y + size + 2 < b.top || y - 2 > b.bottom);
  const free = ([x, y]) => badges.every(([u, v]) => Math.hypot(x - u, y - v) > size + 4);
  const fits = ([x, y]) => x >= inner.left + 3 && y >= inner.top + 3 && x + size <= inner.right - 3
                           && y + size <= inner.bottom - 3;
  const inArea = ([x, y]) => x >= area.left + 3 && y >= area.top + 3 && x + size <= area.right - 3
                             && y + size <= area.bottom - 3;
  const clamp = ([x, y]) => [Math.min(Math.max(x, area.left + 3), area.right - size - 3),
                             Math.min(Math.max(y, area.top + 3), area.bottom - size - 3)];
  for (const {n, L, T, R, B} of rings) {
    const clear = ([x, y]) => rings.every(o => o.n === n || x + size < o.L || x > o.R || y + size < o.T || y > o.B);
    const corners = [[L - 13, T - 13], [R - 13, T - 13], [L - 13, B - 13], [R - 13, B - 13]];
    const [x, y] = [[L - size - 5, T]].filter(s => fits(s) && clear(s) && hidesNothing(s)).find(free)
      || corners.filter(inArea).find(free) || corners.map(clamp).find(free) || clamp([L + 4, T + 4]);
    badges.push([x, y]);
    const badge = document.createElement("div");
    badge.textContent = n;
    badge.style.cssText = `position: fixed; left: ${x}px; top: ${y}px; width: ${size}px; height: ${size}px;
      border-radius: 50%; background: ${color}; color: #fff; border: 2px solid #fff; box-sizing: border-box;
      font: 700 13px/22px system-ui, sans-serif; text-align: center; box-shadow: 0 1px 4px rgba(0, 0, 0, .4)`;
    layer.append(badge);
  }
  return {clip: {x: area.left, y: area.top, width: area.right - area.left, height: area.bottom - area.top}, missing};
}

// --- main ------------------------------------------------------------------------------------------------------
const browser = await chromium.launch();
const context = await browser.newContext({viewport: {width: WIDTH, height: 800}, deviceScaleFactor: SCALE,
                                          colorScheme: "light", locale: "en-US", timezoneId: "UTC"});
const tool = await context.newPage();  // reads the guide and encodes the WebP files
const html = readFileSync(GUIDE, "utf8");
const figures = await tool.evaluate(html => {
  const doc = new DOMParser().parseFromString(html, "text/html");
  return [...doc.querySelectorAll("figure.shot[data-shot]")].map(f => {
    const ol = f.nextElementSibling?.matches("ol.callouts") ? f.nextElementSibling : null;
    const start = Number(ol?.getAttribute("start") || 1);
    return {shot: f.dataset.shot, targets: [...(ol?.children || [])].map((li, i) =>
      ({n: start + i, target: (li.dataset.target || "").trim().replace(/\s+/g, " ")})).filter(t => t.target)};
  });
}, html);

const problems = [], sizes = {};
const setupPage = await context.newPage();
await setup(setupPage);
await setupPage.close();
mkdirSync(OUT, {recursive: true});

for (const {shot, targets} of figures) {
  const def = SHOTS[shot];
  if (!def) { problems.push(`${shot}: no such shot in pipeline_guide_shots.mjs`); continue; }
  const page = await context.newPage();
  page.on("pageerror", e => problems.push(`${shot}: page error: ${e.message}`));
  await page.setViewportSize({width: WIDTH, height: def.height === "fit" ? 800 : def.height});
  await def.go(page);
  await page.evaluate(() => { S.loading = true; });  // no refresh while it is shot
  if (def.height === "fit") {
    const height = await page.evaluate(() => Math.ceil(document.querySelector("main").getBoundingClientRect().bottom));
    await page.setViewportSize({width: WIDTH, height: Math.min(height, 1400)});
  }
  await page.mouse.move(0, 0);
  await page.evaluate(async () => {
    if (!document.querySelector("dialog[open]")) scrollTo(0, 0);  // typing in a form scrolls the page
    document.activeElement?.blur();
    await document.fonts.ready;
    await Promise.all([...document.images].filter(i => !i.complete).map(i => i.decode().catch(() => {})));
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  });
  await page.waitForTimeout(250);
  const {clip, missing} = await page.evaluate(mark, {targets, color: MARK, dialog: !!def.dialog, element: def.element});
  problems.push(...missing.map(m => `${shot}: callout ${m}`));
  const png = await page.screenshot({clip, animations: "disabled", caret: "hide"});
  const webp = Buffer.from(await tool.evaluate(async ([b64, quality]) => {
    const img = new Image();
    img.src = `data:image/png;base64,${b64}`;
    await img.decode();
    const canvas = Object.assign(document.createElement("canvas"), {width: img.naturalWidth, height: img.naturalHeight});
    canvas.getContext("2d").drawImage(img, 0, 0);
    const url = canvas.toDataURL("image/webp", quality);
    if (!url.startsWith("data:image/webp")) throw new Error("this browser can't encode WebP");
    return url.slice(url.indexOf(",") + 1);
  }, [png.toString("base64"), QUALITY]), "base64");
  writeFileSync(join(OUT, `${shot}.webp`), webp);
  sizes[shot] = [Math.round(clip.width), Math.round(clip.height)];
  console.log(`${shot}.webp  ${sizes[shot].join(" × ")} px  ${Math.round(webp.length / 1024)} KB`);
  await page.close();
}
await browser.close();

// the size of each screenshot in its img, so the page keeps its place while they load
const updated = html.replace(/<img\b[^>]*>/g, tag => {
  const shot = tag.match(/\bsrc="\/guide\/([\w-]+)\.webp"/)?.[1];
  if (!sizes[shot]) return tag;
  const [w, h] = sizes[shot];
  return tag.replace(/\bwidth="\d+"/, `width="${w}"`).replace(/\bheight="\d+"/, `height="${h}"`);
});
if (updated !== html) { writeFileSync(GUIDE, updated); console.log("updated the screenshots' sizes in pipeline_guide.html"); }
for (const p of problems) console.error(`PROBLEM ${p}`);
process.exit(problems.length ? 1 : 0);
