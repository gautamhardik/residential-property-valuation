"use strict";
const EARTH_RADIUS_KM = 6371.0;
const radians = (degrees) => (degrees * Math.PI) / 180;

function haversineKm(latA, longA, latB, longB) {
  const [a, b, c, d] = [latA, longA, latB, longB].map(radians);
  const h = Math.sin((c - a) / 2) ** 2 + Math.cos(a) * Math.cos(c) * Math.sin((d - b) / 2) ** 2;
  return EARTH_RADIUS_KM * 2 * Math.asin(Math.sqrt(h));
}

module.exports = { haversineKm };
