"use strict";
/**
 * Request validation driven by shared/schema.json.
 * Same logic as valuation/schema.py; both run tests/fixtures/validation_cases.json.
 */
const SCHEMA = require("../shared/schema.json");
const { haversineKm } = require("./geo.js");

const FIELDS = SCHEMA.fields;
const SALE_PERIODS = new Set(SCHEMA.sale_periods.map((p) => p.join("-")));

class ValidationError extends Error {
  constructor(details) {
    super(details[0].message);
    this.name = "ValidationError";
    this.details = details;
  }
}

const has = (object, key) => Object.prototype.hasOwnProperty.call(object, key);

/** Returns { home, notes }: a complete property and notes on filled-in values. */
function validate(payload, zipTable) {
  if (typeof payload !== "object" || payload === null || Array.isArray(payload)) {
    throw new ValidationError([{ field: null, message: "Request body must be a JSON object." }]);
  }
  const errors = [];
  const fail = (field, message) => errors.push({ field, message });
  const home = {};

  for (const name of Object.keys(payload)) {
    if (!has(FIELDS, name)) fail(name.slice(0, 64), "Unknown field.");
  }
  for (const [name, rule] of Object.entries(FIELDS)) {
    const value = has(payload, name) ? payload[name] : undefined;
    if (value === undefined || value === null) {
      if (rule.required) fail(name, `${rule.label} is required.`);
      else if (has(rule, "default")) home[name] = rule.default;
      continue;
    }
    if (typeof value !== "number" || !Number.isFinite(value)) {
      fail(name, `${rule.label} must be a number.`);
    } else if (rule.type === "integer" && !Number.isInteger(value)) {
      fail(name, `${rule.label} must be a whole number.`);
    } else if (value < rule.min || value > rule.max) {
      fail(name, `${rule.label} must be between ${rule.min} and ${rule.max}.`);
    } else {
      home[name] = value;
    }
  }
  if (errors.length) throw new ValidationError(errors);

  const notes = [];
  const zone = has(zipTable, String(home.zipcode)) ? zipTable[String(home.zipcode)] : null;
  if (!zone) {
    throw new ValidationError([
      { field: "zipcode", message: "ZIP code is not a King County ZIP the model covers." },
    ]);
  }

  const above = home.sqft_living - home.sqft_basement;
  if (above < FIELDS.sqft_above.min) {
    fail("sqft_basement", "Basement area must be smaller than the living area.");
  } else if (home.sqft_above === undefined) {
    home.sqft_above = above;
  } else if (home.sqft_above !== above) {
    fail("sqft_above", "Above-ground and basement area must add up to the living area.");
  }

  if (!SALE_PERIODS.has(`${home.sale_year}-${home.sale_quarter}`)) {
    fail("sale_quarter", "Sale date must be between 2014 Q2 and 2015 Q2.");
  }
  if (home.yr_built > home.sale_year + 1) fail("yr_built", "Year built cannot be after the sale.");
  if (home.yr_renovated) {
    if (home.yr_renovated < home.yr_built) {
      fail("yr_renovated", "Year renovated cannot be before the year built.");
    } else if (home.yr_renovated > home.sale_year + 1) {
      fail("yr_renovated", "Year renovated cannot be after the sale.");
    }
  }

  const hasLat = home.lat !== undefined;
  const hasLong = home.long !== undefined;
  if (hasLat !== hasLong) {
    fail(hasLong ? "lat" : "long", "Give both latitude and longitude, or neither.");
  } else if (!hasLat) {
    home.lat = zone.lat;
    home.long = zone.long;
    notes.push("Location not given: used the centre of the ZIP code.");
  } else if (
    haversineKm(home.lat, home.long, zone.lat, zone.long) >
    zone.radius_km + SCHEMA.zip_margin_km
  ) {
    fail("lat", `These coordinates are not in ZIP code ${home.zipcode}.`);
  }

  for (const [name, text] of [["sqft_living15", "living area"], ["sqft_lot15", "lot size"]]) {
    if (home[name] === undefined) {
      home[name] = zone[name];
      notes.push(`Nearby homes' ${text} not given: used the ZIP code median.`);
    }
  }
  if (errors.length) throw new ValidationError(errors);
  return { home, notes };
}

module.exports = { SCHEMA, ValidationError, validate };
