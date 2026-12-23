"use strict";

const $ = (id) => document.getElementById(id);
const form = $("form");
const dollars = (n) => `$${Math.round(n).toLocaleString("en-US")}`;
const percent = (n, digits = 0) => `${(n * 100).toFixed(digits)}%`;

let model = null;
let nextExample = 0;
let request = null;
let summary = "";

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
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
  if ($("more").contains(first)) $("more").open = true;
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

function hideResult() {
  $("result").hidden = true;
  $("empty").hidden = false;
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
    // Optional location details stay empty. They sit in a closed section, so the
    // example's values would silently carry over to the home typed in next.
    if (form.elements[name]) form.elements[name].value = "derived" in model.fields[name] ? "" : value;
  }
  form.elements.period.value = `${home.sale_year}-${home.sale_quarter}`;
  if (!home.yr_renovated) form.elements.yr_renovated.value = "";
}

function effectGroup(title, items, className, largest) {
  if (!items.length) return [];
  const rows = items.map(({ label, effect }) => {
    const row = make("li", "shap-item");
    const track = make("span", "shap-track");
    const bar = make("span", `shap-bar ${className}`);
    bar.style.width = `${(Math.abs(effect) / largest) * 100}%`;
    track.setAttribute("aria-hidden", "true");
    track.append(bar);
    const value = `${effect > 0 ? "+" : "−"}${percent(Math.abs(effect), 1)}`;
    row.append(make("span", "shap-name", label), track, make("span", `shap-val ${className}`, value));
    return row;
  });
  const list = make("ul", "shap-list");
  list.append(...rows);
  return [make("h4", "shap-group-title", title), list];
}

function showResult(result) {
  const { interval, explanation } = result;
  const range = `${dollars(interval.low)} to ${dollars(interval.high)}`;
  const chance = Math.round(interval.coverage * 10);
  $("price").textContent = dollars(result.predicted_price);
  $("range").replaceChildren("Likely range: ", make("strong", "", range));
  $("as-of").textContent =
    `In ${result.valued_as_of} prices. About ${chance} in 10 similar homes sold inside a range like this.`;
  $("notes").replaceChildren(...result.notes.map((note) => make("li", "", note)));
  $("baseline").textContent = `Starting from the model's baseline of ${dollars(explanation.baseline_price)}:`;
  const all = [...explanation.raises, ...explanation.lowers];
  const largest = Math.max(...all.map((e) => Math.abs(e.effect)), 0.001);
  $("effects").replaceChildren(
    ...effectGroup("Raises the estimate", explanation.raises, "up", largest),
    ...effectGroup("Lowers the estimate", explanation.lowers, "down", largest),
  );
  $("empty").hidden = true;
  $("result").hidden = false;
  $("result-heading").focus({ preventScroll: window.innerWidth > 860 });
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
    if (error.name === "AbortError") return;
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
  $("fact-error").textContent = percent(holdout.median_ape, 1);
  $("fact-zip").textContent = percent(unseen.median_ape, 1);
  $("fact-within").textContent = percent(holdout.within_20pct);
  $("fact-r2").textContent = holdout.r2.toFixed(2);
  $("about").textContent =
    `Model ${model.model_version}, trained on ${model.training_rows.toLocaleString("en-US")} sales. ` +
    "Not for lending, insurance, tax or purchase decisions.";
  fillExample();
  $("example").disabled = false;
}

start();
