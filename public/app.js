"use strict";

const $ = (id) => document.getElementById(id);
const form = $("form");
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const dollars = (n) => `$${Math.round(n).toLocaleString("en-US")}`;
const percent = (n, digits = 0) => `${(n * 100).toFixed(digits)}%`;

const SCALES = {
  grade: ["", "Cabin", "Substandard", "Poor", "Low", "Fair", "Low average", "Average", "Good", "Better", "Very good", "Excellent", "Luxury", "Mansion"],
  condition: ["", "Poor", "Fair", "Average", "Good", "Very good"],
  view: ["None", "Fair", "Average", "Good", "Excellent"],
};
const SEASONS = ["Winter", "Spring", "Summer", "Autumn"];

let model = null;
let nextExample = 0;
let request = null;
let summary = "";
let step = 0;
const steps = [...form.querySelectorAll(".step")];
// Under this width the panels sit below the model instead of floating over it.
const stacked = matchMedia("(max-width: 760px)");
// Between these widths the explanation covers the form instead of sitting beside it.
const covering = matchMedia("(min-width: 761px) and (max-width: 1179px)");

/** Shows one step of the form. */
function goTo(index, focus = false) {
  step = Math.min(Math.max(index, 0), steps.length - 1);
  steps.forEach((part, i) => part.classList.toggle("is-active", i === step));
  document.querySelectorAll("[data-go]").forEach((button, i) => {
    button.classList.toggle("is-done", i < step);
    if (i === step) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  $("back").disabled = step === 0;
  $("next").hidden = step === steps.length - 1;
  if (focus) steps[step].querySelector("input, select")?.focus();
}

function showWhy(open, focus = false) {
  $("why").hidden = !open;
  $("why-toggle").setAttribute("aria-expanded", String(open));
  $("builder").inert = open && covering.matches; // no focus behind the drawer
  if (open && focus) $("why").focus({ preventScroll: !stacked.matches });
}

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * Counts up to `target`. Screen readers get the final text at once, and a timer
 * finishes the job where animation frames are paused (background tabs).
 */
const counting = new WeakMap();
function countTo(node, target, format, duration = 900) {
  const token = {};
  counting.set(node, token);
  const shown = make("span", "", format(calm.matches ? target : 0));
  shown.setAttribute("aria-hidden", "true");
  node.replaceChildren(make("span", "visually-hidden", format(target)), shown);
  if (calm.matches) return;
  const began = performance.now();
  const finish = () => {
    if (counting.get(node) !== token) return;
    counting.delete(node);
    shown.textContent = format(target);
  };
  const tick = (now) => {
    if (counting.get(node) !== token) return;
    const progress = Math.min((now - began) / duration, 1);
    shown.textContent = format(target * (1 - (1 - progress) ** 4));
    if (progress < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  setTimeout(finish, duration + 150);
}

function say(text, type = "info") {
  $("message").textContent = text;
  if (text) $("message").dataset.type = type;
  else delete $("message").dataset.type;
}

function setError(name, text) {
  // A problem with the derived area belongs next to the input it came from.
  const shown = { sqft_above: "sqft_basement", sale_year: "period", sale_quarter: "period" };
  const input = form.elements[shown[name] || name];
  if (!input) return null;
  const id = `error-${input.name}`;
  let note = $(id);
  if (!note) {
    note = make("span", "field-error");
    note.id = id;
    input.closest(".field").append(note);
  }
  note.textContent = text;
  input.classList.toggle("is-invalid", Boolean(text));
  input.setAttribute("aria-invalid", String(Boolean(text)));
  if (text) input.setAttribute("aria-describedby", id);
  else input.removeAttribute("aria-describedby");
  return input;
}

function clearErrors() {
  for (const input of form.querySelectorAll(".is-invalid")) setError(input.name, "");
}

function showErrors(details) {
  let first = null;
  for (const { field, message } of details) {
    const input = setError(field, message);
    first ??= input;
  }
  if (!first) return false;
  goTo(steps.findIndex((part) => part.contains(first)));
  first.focus();
  return true;
}

/** The form as an API request; empty optional fields are left out. */
function readForm() {
  const payload = {};
  for (const [name, value] of new FormData(form)) {
    if (value.trim() === "") continue;
    if (name === "period") [payload.sale_year, payload.sale_quarter] = value.split("-").map(Number);
    else payload[name] = Number(value);
  }
  return payload;
}

/** Range checks only, for quick feedback. The API checks everything again. */
function rangeErrors(payload) {
  const errors = [];
  for (const [name, rule] of Object.entries(model.fields)) {
    const value = payload[name];
    const input = form.elements[name];
    if (value === undefined) {
      // A browser reports text such as "12e" in a number field as empty.
      if (input?.validity.badInput) errors.push({ field: name, message: `${rule.label} must be a number.` });
      else if (rule.required) errors.push({ field: name, message: `${rule.label} is required.` });
    } else if (rule.type === "integer" && !Number.isInteger(value)) {
      errors.push({ field: name, message: `${rule.label} must be a whole number.` });
    } else if (value < rule.min || value > rule.max) {
      errors.push({ field: name, message: `${rule.label} must be between ${rule.min} and ${rule.max}.` });
    }
  }
  return errors;
}

/** Slider captions, the chips on the 3D stage, and a nudge for the 3D model. */
function refreshLabels() {
  for (const [name, words] of Object.entries(SCALES)) {
    const input = form.elements[name];
    const word = words[Number(input.value)] || "";
    const text = name === "view" ? word : `${input.value} · ${word}`;
    $(`${name}-text`).textContent = text;
    input.setAttribute("aria-valuetext", text);
  }
  const home = readForm();
  const parts = [];
  if (Number.isFinite(home.bedrooms)) parts.push(`${home.bedrooms} bed`);
  if (Number.isFinite(home.bathrooms)) parts.push(`${home.bathrooms} bath`);
  if (Number.isFinite(home.sqft_living)) parts.push(`${home.sqft_living.toLocaleString("en-US")} sq ft`);
  if (home.zipcode) parts.push(`ZIP ${home.zipcode}`);
  $("summary").textContent = parts.join(" · ");
  const season = home.sale_quarter ? `${SEASONS[home.sale_quarter - 1]} ${home.sale_year}` : "";
  $("season").textContent = season;
  $("scene").setAttribute("aria-label", `3D model of the home in the form: ${parts.join(", ")}${season ? `, sold in ${season}` : ""}`);
  form.dispatchEvent(new CustomEvent("home:change"));
}

function hideResult() {
  $("result").hidden = true;
  showWhy(false);
  $("empty").hidden = false;
  $("spoken").textContent = "";
}

/** Drop any running request and its result: they belong to older inputs. */
function discard() {
  request?.abort();
  request = null;
  $("submit").disabled = false;
  $("submit").textContent = "Estimate price";
  hideResult();
  say("");
}

function fillExample() {
  const home = model.examples[nextExample % model.examples.length];
  nextExample += 1;
  discard();
  clearErrors();
  for (const [name, value] of Object.entries(home)) {
    const input = form.elements[name];
    if (!input) continue;
    // Optional location details stay empty. They sit in a closed section, so the
    // example's values would silently carry over to the home typed in next.
    if (input.type === "checkbox") input.checked = Boolean(value);
    else input.value = "derived" in model.fields[name] ? "" : value;
  }
  form.elements.period.value = `${home.sale_year}-${home.sale_quarter}`;
  if (!home.yr_renovated) form.elements.yr_renovated.value = "";
  refreshLabels();
}

function effectGroup(title, items, className, largest) {
  if (!items.length) return [];
  const list = make("ul", "effect-list");
  items.forEach(({ label, effect }, i) => {
    const row = make("li", "effect");
    row.style.animationDelay = `${i * 70}ms`;
    const track = make("span", "effect-track");
    const bar = make("span", `effect-bar ${className}`);
    bar.style.width = `${Math.max((Math.abs(effect) / largest) * 100, 2)}%`;
    bar.style.animationDelay = `${150 + i * 70}ms`;
    track.setAttribute("aria-hidden", "true");
    track.append(bar);
    const value = `${effect > 0 ? "+" : "−"}${percent(Math.abs(effect), 1)}`;
    row.append(make("span", "effect-name", label), track, make("span", "effect-value", value));
    list.append(row);
  });
  const group = make("div", "effect-group");
  group.append(make("h3", "", title), list);
  return [group];
}

function showResult(result) {
  const { interval, explanation } = result;
  const range = `${dollars(interval.low)} to ${dollars(interval.high)}`;
  const chance = Math.round(interval.coverage * 10);
  $("empty").hidden = true;
  $("result").hidden = false;
  // Open beside the model when there is room; on small screens it follows below.
  showWhy(stacked.matches || window.innerWidth >= 1180);
  countTo($("price"), result.predicted_price, dollars, 1100);
  $("range-low").textContent = dollars(interval.low);
  $("range-high").textContent = dollars(interval.high);
  const position = (result.predicted_price - interval.low) / (interval.high - interval.low);
  $("range-dot").style.left = `${Math.min(Math.max(position, 0.04), 0.96) * 100}%`;
  $("as-of").textContent =
    `In ${result.valued_as_of} prices. About ${chance} in 10 similar homes sold inside a range like this.` +
    (result.notes.length ? " The range is wider because location details came from the ZIP code." : "");

  $("baseline").textContent = `Starting from the model's baseline of ${dollars(explanation.baseline_price)}:`;
  const all = [...explanation.raises, ...explanation.lowers];
  const largest = Math.max(...all.map((e) => Math.abs(e.effect)), 0.001);
  $("effects").replaceChildren(
    ...effectGroup("Raises the estimate", explanation.raises, "up", largest),
    ...effectGroup("Lowers the estimate", explanation.lowers, "down", largest),
  );
  $("notes").replaceChildren(...result.notes.map((note) => make("li", "", note)));

  if (stacked.matches) $("stage").scrollIntoView({ block: "start" });
  $("result-heading").focus({ preventScroll: true });
  $("spoken").textContent = `Estimated sale price ${dollars(result.predicted_price)}, likely range ${range}.`;
  form.dispatchEvent(new CustomEvent("home:estimate"));
  summary = [
    `Estimated sale price: ${dollars(result.predicted_price)} (${result.valued_as_of} prices)`,
    `Likely range: ${range}`,
    `Model ${result.model_version}. Not an appraisal.`,
  ].join("\n");
}

async function callApi(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  const body = await response.json().catch(() => null);
  if (response.ok && body) return body;
  const error = new Error(body?.error || "Something went wrong. Please try again.");
  error.details = body?.details;
  throw error;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearErrors();
  say("");
  const payload = readForm();
  if (showErrors(rangeErrors(payload))) {
    say("Please check the highlighted fields.", "error");
    return;
  }
  request?.abort();
  const current = new AbortController();
  request = current;
  $("submit").disabled = true;
  $("submit").textContent = "Estimating…";
  try {
    showResult(
      await callApi("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: current.signal,
      }),
    );
  } catch (error) {
    if (current.signal.aborted) return;
    hideResult();
    const placed = error.details && showErrors(error.details);
    say(placed ? "Please check the highlighted fields." : error.message, "error");
  } finally {
    if (request === current) {
      $("submit").disabled = false;
      $("submit").textContent = "Estimate price";
    }
  }
});

// An estimate must never sit next to inputs it was not calculated from.
form.addEventListener("input", (event) => {
  if (event.target.name) setError(event.target.name, "");
  discard();
  refreshLabels();
});

// Plus and minus buttons beside a number field.
form.addEventListener("click", (event) => {
  const button = event.target.closest("[data-step]");
  if (!button) return;
  const input = form.elements[button.dataset.for];
  const rule = model?.fields[input.name];
  const now = Number(input.value);
  const from = input.value !== "" && Number.isFinite(now) ? now : (rule?.min ?? 0);
  let next = from + Number(button.dataset.step) * (Number(input.step) || 1);
  if (rule) next = Math.min(Math.max(next, rule.min), rule.max);
  input.value = String(Math.round(next * 100) / 100);
  input.dispatchEvent(new Event("input", { bubbles: true }));
});

$("example").addEventListener("click", fillExample);

$("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(summary);
    $("copy").textContent = "Copied";
  } catch {
    $("copy").textContent = "Copy failed";
  }
  setTimeout(() => ($("copy").textContent = "Copy summary"), 2000);
});

// --- steps, explanation drawer, about dialog -------------------------------------

$("back").addEventListener("click", () => goTo(step - 1, true));
$("next").addEventListener("click", () => goTo(step + 1, true));
for (const button of document.querySelectorAll("[data-go]")) {
  button.addEventListener("click", () => goTo(Number(button.dataset.go)));
}
goTo(0);

$("why-toggle").addEventListener("click", () => showWhy($("why").hidden, true));
const closeWhy = () => {
  showWhy(false);
  $("why-toggle").focus();
};
$("why-close").addEventListener("click", closeWhy);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("why").hidden && !$("about-dialog").open) closeWhy();
});
covering.addEventListener("change", () => showWhy(!$("why").hidden && !covering.matches));
$("about-open").addEventListener("click", () => $("about-dialog").showModal());
$("about-close").addEventListener("click", () => $("about-dialog").close());

async function start() {
  try {
    model = await callApi("/api/metadata");
  } catch (error) {
    say(`${error.message} Reload the page to try again.`, "error");
    return;
  }
  form.elements.zipcode.replaceChildren(...model.zip_codes.map((zip) => new Option(zip, zip)));
  form.elements.period.replaceChildren(
    ...model.sale_periods.map(([year, quarter]) => new Option(`${year} Q${quarter}`, `${year}-${quarter}`)),
  );
  for (const [name, rule] of Object.entries(model.fields)) {
    const input = form.elements[name];
    if (input?.type === "number") {
      if (name !== "yr_renovated") input.min = rule.min;
      input.max = rule.max;
    }
  }
  const { holdout, zip_held_out: unseen } = model.metrics;
  countTo($("fact-error"), holdout.median_ape, (n) => percent(n, 1));
  countTo($("fact-zip"), unseen.median_ape, (n) => percent(n, 1));
  countTo($("fact-within"), holdout.within_20pct, (n) => percent(n));
  countTo($("fact-r2"), holdout.r2, (n) => n.toFixed(2));
  $("about").textContent =
    `Model ${model.model_version}, trained on ${model.training_rows.toLocaleString("en-US")} sales. ` +
    "Not for lending, insurance, tax or purchase decisions.";
  fillExample();
  $("submit").disabled = false;
  $("example").disabled = false;
}

start();
