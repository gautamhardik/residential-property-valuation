/**
 * Live 3D model of the home described in the form, drawn like an architect's
 * scale model on a plinth.
 *
 * Decoration only: the page works the same without it (no WebGL, script
 * blocked, slow connection). The model follows the form:
 *   floors -> storeys          living area -> footprint      lot size -> ground
 *   basement -> outline below  bedrooms -> lit windows       view -> hills
 *   waterfront -> water, boat  sale date -> season           grade, condition,
 *   year built -> materials and roof style
 *
 * three.js r184 is vendored unmodified in ./vendor (MIT licence).
 */
import * as THREE from "./vendor/three.module.min.js";

const stage = document.getElementById("stage");
const canvas = document.getElementById("scene");
const form = document.getElementById("form");
const still = matchMedia("(prefers-reduced-motion: reduce)");

const FT = 0.1; // one scene unit is 10 feet
const STOREY = 1;
const BASE = 0.6; // thickness of the plinth under the lawn
const TAU = Math.PI * 2;
const ACCENT = 0xc8552b;

const SEASONS = {
  1: { lawn: 0xf1f2f0, leaves: [0xf6f6f3], conifer: 0x8fa79a, snow: 0.85 },
  2: { lawn: 0xc3d1ad, leaves: [0xc9d8b4, 0xefcfd6, 0xdbe6c8], conifer: 0x7c9a80, snow: 0 },
  3: { lawn: 0xb1c49c, leaves: [0x9db48c, 0x8aa67c], conifer: 0x6f8f78, snow: 0 },
  4: { lawn: 0xc9c198, leaves: [0xd39a4e, 0xb9603d, 0xd9b660], conifer: 0x758f78, snow: 0 },
};
const FALLBACK = {
  bedrooms: 3, bathrooms: 2, sqft_living: 1800, sqft_basement: 0, sqft_lot: 7000, floors: 1,
  yr_built: 1975, yr_renovated: 0, grade: 7, condition: 3, view: 0, zipcode: 98001,
};
const LIMITS = {
  bedrooms: [0, 11], sqft_living: [290, 12050], sqft_basement: [0, 4820], sqft_lot: [520, 1200000],
  floors: [1, 3.5], yr_built: [1900, 2015], yr_renovated: [0, 2015], grade: [1, 13],
  condition: [1, 5], view: [0, 4], zipcode: [98001, 98199],
};

/** The form as a home the scene can draw. Blank or odd values fall back to defaults. */
function readHome() {
  const data = new FormData(form);
  const home = {};
  for (const [name, [low, high]] of Object.entries(LIMITS)) {
    const text = data.get(name);
    const value = Number(text);
    const usable = typeof text === "string" && text.trim() !== "" && Number.isFinite(value);
    home[name] = usable ? Math.min(Math.max(value, low), high) : FALLBACK[name];
  }
  home.sqft_basement = Math.min(home.sqft_basement, home.sqft_living - 290);
  home.waterfront = data.get("waterfront") === "1";
  home.quarter = Number(String(data.get("period") || "2015-2").split("-")[1]) || 2;
  return home;
}

function seeded(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// --- shared geometry (never disposed) ------------------------------------
const BOX = new THREE.BoxGeometry(1, 1, 1);
const BOX_EDGES = new THREE.EdgesGeometry(BOX);
const POST = new THREE.CylinderGeometry(1, 1, 1, 20);
const DISC = new THREE.CylinderGeometry(1, 1, 1, 56);
const CONE = new THREE.ConeGeometry(1, 1, 28);
const BALL = new THREE.IcosahedronGeometry(1, 3);
const PLATE = new THREE.PlaneGeometry(1, 1 / 8);

function gablePrism(width, rise, depth) {
  const shape = new THREE.Shape();
  shape.moveTo(-width / 2, 0);
  shape.lineTo(width / 2, 0);
  shape.lineTo(0, rise);
  shape.closePath();
  const geometry = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false });
  geometry.translate(0, 0, -depth / 2);
  return geometry;
}

/** The name on the plinth, drawn once and redrawn when the web font arrives. */
const plate = document.createElement("canvas");
plate.width = 1024;
plate.height = 128;
const plateTexture = new THREE.CanvasTexture(plate);
plateTexture.colorSpace = THREE.SRGBColorSpace;
plateTexture.anisotropy = 8;
function drawPlate() {
  const pen = plate.getContext("2d");
  pen.clearRect(0, 0, plate.width, plate.height);
  pen.font = '600 84px Fraunces, Georgia, serif';
  pen.letterSpacing = "26px";
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  pen.fillStyle = "#4a4338";
  pen.fillText("MAQUETTE", plate.width / 2 + 13, plate.height / 2 + 6);
  plateTexture.needsUpdate = true;
}

/** Builds the lot for one home. Returns the group and what the animation needs. */
function buildLot(home) {
  const random = seeded(home.zipcode * 31 + home.yr_built);
  const season = SEASONS[home.quarter] || SEASONS[2];
  const lot = new THREE.Group();
  const owned = []; // geometries and materials to dispose with this lot
  const own = (item) => (owned.push(item), item);
  const moving = { trees: [], smoke: [], water: null, boat: null };

  const paint = (color, options = {}) => own(new THREE.MeshStandardMaterial({ color, roughness: 0.9, ...options }));
  const add = (parent, geometry, material, shadow = true) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = shadow;
    mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  };
  const block = (parent, material, w, h, d, x, y, z, shadow = true) => {
    const mesh = add(parent, BOX, material, shadow);
    mesh.scale.set(w, h, d);
    mesh.position.set(x, y, z);
    return mesh;
  };

  // --- sizes --------------------------------------------------------------
  const storeys = Math.max(1, Math.floor(home.floors));
  const half = home.floors - Math.floor(home.floors) >= 0.5;
  const above = Math.max(home.sqft_living - home.sqft_basement, 290);
  const perFloor = above / (storeys + (half ? 0.5 : 0));
  const w = Math.sqrt(perFloor * 1.45) * FT;
  const d = (perFloor * FT * FT) / w;
  const side = Math.max(Math.min(Math.max(Math.sqrt(home.sqft_lot) * FT, 7), 15), w + 3.4, d + 3.8);
  const style = home.yr_built >= 1995 && home.grade >= 9 ? "modern" : home.yr_built < 1945 ? "steep" : "gable";
  const houseZ = -side * 0.06;
  const water = home.waterfront ? side * 0.55 : 0;
  const width = side + water;
  const offset = -water / 2; // centre of the whole plinth, lot plus water

  // --- plinth, lawn ---------------------------------------------------------
  const plaster = paint(0xe6dfd2, { roughness: 1 });
  block(lot, plaster, width + 0.5, BASE, side + 0.5, offset, -0.12 - BASE / 2, 0);
  const name = own(new THREE.MeshStandardMaterial({ map: plateTexture, transparent: true, roughness: 1, depthWrite: false }));
  for (const turn of [0, 1, 2, 3]) {
    const across = turn % 2 ? side : width;
    const label = add(lot, PLATE, name, false);
    label.scale.setScalar(Math.min(across * 0.45, 3.6));
    const out = (turn % 2 ? width : side) / 2 + 0.253;
    label.rotation.y = (turn * Math.PI) / 2;
    label.position.set(offset + Math.sin(label.rotation.y) * out, -0.12 - BASE / 2, Math.cos(label.rotation.y) * out);
  }
  block(lot, paint(season.lawn, { roughness: 1 }), side, 0.12, side, 0, -0.06, 0, false);

  // --- house --------------------------------------------------------------
  const house = new THREE.Group();
  house.position.z = houseZ;
  lot.add(house);

  const wear = ((5 - home.condition) / 4) * 0.35;
  const base = home.grade <= 5 ? 0xcbb292 : home.grade <= 8 ? (home.zipcode % 2 ? 0xf3eee4 : 0xe4e7e6) : 0xfbf9f5;
  const wall = paint(new THREE.Color(base).lerp(new THREE.Color(0xa39d94), wear));
  const roofBase = { modern: 0x2f3236, steep: 0x8d5a48, gable: 0x4a4f57 }[style];
  const roofColor = new THREE.Color(roofBase)
    .lerp(new THREE.Color(0xffffff), home.yr_renovated ? 0.08 : 0)
    .lerp(new THREE.Color(0xf7f8f8), season.snow);
  const roof = paint(roofColor, { roughness: 0.75 });
  const trim = paint(0xffffff, { roughness: 0.8 });
  const stone = paint(0xaaa59b, { roughness: 1 });
  const glow = paint(0xffe2b0, { emissive: 0xffb65c, emissiveIntensity: 1.5, roughness: 0.4 });
  const glass = paint(0x39424d, { roughness: 0.15, metalness: 0.3 });

  const gabled = style !== "modern";
  const body = storeys * STOREY + (half && gabled ? 0.45 : 0);
  block(house, wall, w, body, d, 0, body / 2, 0);
  block(house, home.grade >= 9 ? stone : trim, w + 0.07, home.grade >= 9 ? 0.3 : 0.1, d + 0.07, 0, home.grade >= 9 ? 0.15 : 0.05, 0);
  for (let s = 1; s < storeys; s++) block(house, trim, w + 0.04, 0.05, d + 0.04, 0, s * STOREY, 0, false);

  let top = body;
  if (gabled) {
    const rise = w * (style === "steep" ? 0.45 : 0.3) * (half ? 1.2 : 1);
    const angle = Math.atan2(rise, w / 2);
    const length = Math.hypot(w / 2, rise) + 0.3;
    for (const direction of [-1, 1]) {
      const plane = block(house, roof, length, 0.09, d + 0.45, 0, 0, 0);
      plane.rotation.z = -direction * angle;
      plane.position.set(
        direction * Math.cos(angle) * (length / 2 - 0.02),
        body + rise - Math.sin(angle) * (length / 2 - 0.02) + 0.05,
        0,
      );
    }
    add(house, own(gablePrism(w, rise, d)), wall).position.y = body;
    const stack = home.grade <= 5 ? stone : paint(0x9a6a57);
    block(house, stack, 0.34, rise + 0.7, 0.34, w * 0.27, body + (rise + 0.7) / 2 - 0.2, -d * 0.15);
    block(house, trim, 0.42, 0.06, 0.42, w * 0.27, body + rise + 0.52, -d * 0.15);
    moving.smokeFrom = new THREE.Vector3(w * 0.27, body + rise + 0.62, houseZ - d * 0.15);
    for (let i = 0; i < 4; i++) {
      const puff = add(lot, BALL, paint(0xffffff, { transparent: true, opacity: 0, depthWrite: false }), false);
      puff.receiveShadow = false;
      moving.smoke.push(puff);
    }
    if (half) {
      block(house, wall, 0.7, 0.55, 0.9, w * 0.24, body + rise * 0.5 + 0.12, d * 0.12);
      block(house, glow, 0.04, 0.3, 0.5, w * 0.24 + 0.36, body + rise * 0.5 + 0.14, d * 0.12, false);
      block(house, glow, 0.36, 0.4, 0.04, 0, body + rise * 0.34, d / 2 + 0.02, false);
    }
    top = body + rise;
  } else {
    block(house, roof, w + 0.4, 0.12, d + 0.4, 0, body + 0.06, 0);
    top = body + 0.12;
    if (half) {
      block(house, wall, w * 0.55, 0.6, d * 0.7, -w * 0.12, top + 0.3, 0);
      block(house, glow, w * 0.4, 0.34, 0.04, -w * 0.12, top + 0.32, d * 0.35 + 0.02, false);
      block(house, roof, w * 0.55 + 0.3, 0.1, d * 0.7 + 0.3, -w * 0.12, top + 0.65, 0);
      top += 0.7;
    }
  }

  // Windows on every wall, each with a frame. Each bedroom switches lights on.
  const windowW = style === "modern" ? 0.82 : home.grade >= 9 ? 0.52 : 0.44;
  const windowH = style === "modern" ? 0.66 : home.grade >= 9 ? 0.62 : 0.52;
  const slots = [];
  for (let s = 0; s < storeys; s++) {
    const y = s * STOREY + 0.56;
    const across = Math.max(1, Math.min(6, Math.round(w / (windowW + 0.55))));
    for (let i = 0; i < across; i++) {
      const x = (i - (across - 1) / 2) * (w / across);
      if (s > 0 || Math.abs(x) > 0.55) slots.push([x, y, d / 2, 0]);
      slots.push([x, y, -d / 2, Math.PI]);
    }
    const along = Math.max(1, Math.min(3, Math.round(d / 1.3)));
    for (let i = 0; i < along; i++) {
      const z = (i - (along - 1) / 2) * (d / along);
      slots.push([w / 2, y, z, Math.PI / 2], [-w / 2, y, z, -Math.PI / 2]);
    }
  }
  const order = slots.map((_, i) => i).sort(() => random() - 0.5);
  const lit = new Set(order.slice(0, home.bedrooms * 2 + 1));
  slots.forEach(([x, y, z, turn], i) => {
    const pane = new THREE.Group();
    pane.position.set(x, y, z);
    pane.rotation.y = turn;
    block(pane, trim, windowW + 0.1, windowH + 0.1, 0.05, 0, 0, 0.01, false);
    block(pane, lit.has(i) ? glow : glass, windowW, windowH, 0.05, 0, 0, 0.025, false);
    if (style !== "modern") {
      block(pane, trim, 0.03, windowH, 0.06, 0, 0, 0.03, false);
      block(pane, trim, windowW, 0.03, 0.06, 0, 0, 0.03, false);
    }
    block(pane, trim, windowW + 0.16, 0.04, 0.1, 0, -windowH / 2 - 0.05, 0.04, false);
    house.add(pane);
  });

  // Door, step and path to the front edge. A renovated home gets a fresh door.
  block(house, trim, 0.6, 0.92, 0.05, 0, 0.46, d / 2 + 0.01, false);
  block(house, paint(home.yr_renovated ? 0x1f4d3a : 0x7a5a44), 0.46, 0.82, 0.06, 0, 0.42, d / 2 + 0.02, false);
  block(house, stone, 0.95, 0.07, 0.36, 0, 0.035, d / 2 + 0.2);
  const frontYard = side / 2 - (houseZ + d / 2);
  block(lot, paint(0xe9e4da, { roughness: 1 }), 0.5, 0.02, frontYard - 0.3, 0, 0.011, houseZ + d / 2 + frontYard / 2 + 0.1, false);

  if (home.grade >= 11) {
    const porch = Math.min(w * 0.7, 2.8);
    for (const x of [-porch / 2 + 0.15, -0.45, 0.45, porch / 2 - 0.15]) {
      const column = add(house, POST, trim);
      column.scale.set(0.06, STOREY, 0.06);
      column.position.set(x, STOREY / 2, d / 2 + 0.6);
    }
    block(house, roof, porch, 0.08, 0.9, 0, STOREY + 0.04, d / 2 + 0.42);
  }

  if (home.sqft_basement > 0) {
    // The basement is under the lawn, so it is drawn as an outline on top of
    // everything, like a dashed line on a plan.
    const share = Math.sqrt(Math.min(home.sqft_basement, perFloor) / perFloor);
    const xray = { transparent: true, depthTest: false, depthWrite: false };
    const room = own(new THREE.MeshBasicMaterial({ color: ACCENT, ...xray, opacity: 0.1 }));
    const fill = new THREE.Mesh(BOX, room);
    fill.scale.set(w * share, 0.5, d * share);
    fill.position.set(0, -0.12 - 0.27, 0);
    fill.renderOrder = 5;
    const lines = new THREE.LineSegments(BOX_EDGES, own(new THREE.LineBasicMaterial({ color: ACCENT, ...xray, opacity: 0.9 })));
    lines.scale.copy(fill.scale);
    lines.position.copy(fill.position);
    lines.renderOrder = 6;
    house.add(fill, lines);
  }

  // --- garden -------------------------------------------------------------
  const hedge = paint(season.snow ? 0xdfe5df : season.conifer, { roughness: 1 });
  for (const direction of [-1, 1]) {
    const length = side / 2 - 0.9;
    if (length > 0.8) block(lot, hedge, length, 0.22, 0.22, direction * (0.45 + length / 2), 0.11, side / 2 - 0.3);
  }
  const keepOut = [[0, houseZ, w / 2 + 0.8, d / 2 + 0.8], [0, side / 2 - 0.3, side, 0.5]];
  if (home.grade >= 11 && side / 2 - w / 2 > 2.7) {
    const x = w / 2 + 1.4;
    block(lot, trim, 1.9, 0.04, 1.2, x, 0.02, houseZ, false);
    block(lot, paint(0x8fc4d4, { roughness: 0.1, metalness: 0.2 }), 1.7, 0.04, 1, x, 0.03, houseZ, false);
    keepOut.push([x, houseZ, 1.2, 0.9]);
  }
  const blocked = (x, z) =>
    (Math.abs(x) < 0.7 && z > houseZ) ||
    keepOut.some(([cx, cz, hx, hz]) => Math.abs(x - cx) < hx && Math.abs(z - cz) < hz);
  const trunkColor = paint(0x8a7460);
  const spots = [];
  const wanted = Math.round(Math.min(12, 2 + side * 0.7));
  for (let tries = 0; tries < 240 && spots.length < wanted; tries++) {
    const x = (random() - 0.5) * (side - 1.2);
    const z = (random() - 0.5) * (side - 1.2);
    if (blocked(x, z) || spots.some(([sx, sz]) => Math.hypot(x - sx, z - sz) < 1.15)) continue;
    spots.push([x, z]);
    const tree = new THREE.Group();
    const size = 0.8 + random() * 0.55;
    tree.position.set(x, 0, z);
    tree.scale.setScalar(size);
    const trunk = add(tree, POST, trunkColor);
    if (random() < 0.45) {
      trunk.scale.set(0.035, 0.4, 0.035);
      trunk.position.y = 0.2;
      const fir = add(tree, CONE, paint(season.conifer, { roughness: 1 }));
      fir.scale.set(0.36, 1.5, 0.36);
      fir.position.y = 1.05;
      if (season.snow) {
        const cap = add(tree, CONE, trim);
        cap.scale.set(0.2, 0.82, 0.2);
        cap.position.y = 1.4;
      }
    } else {
      trunk.scale.set(0.03, 0.75, 0.03);
      trunk.position.y = 0.375;
      const crown = add(tree, BALL, paint(season.leaves[Math.floor(random() * season.leaves.length)], { roughness: 1 }));
      crown.scale.setScalar(season.snow ? 0.4 : 0.5);
      crown.position.y = 1.05;
    }
    lot.add(tree);
    moving.trees.push([tree, random() * TAU]);
  }

  // --- waterfront: water beside the lot, a dock and a small boat ------------
  if (home.waterfront) {
    const x = -(side + water) / 2;
    block(lot, paint(0x7fa3b1, { roughness: 0.3 }), water, 0.1, side, x, -0.11, 0, false);
    const surface = own(new THREE.PlaneGeometry(water, side, 12, 16));
    surface.rotateX(-Math.PI / 2);
    const sheet = add(lot, surface, paint(0xa9cbd6, { roughness: 0.08, metalness: 0.25, transparent: true, opacity: 0.85 }), false);
    sheet.position.set(x, -0.04, 0);
    moving.water = { attribute: surface.attributes.position, rest: Float32Array.from(surface.attributes.position.array) };

    const wood = paint(0xb89b78);
    block(lot, wood, 1.9, 0.06, 0.45, -(side / 2 + 0.8), 0.03, side * 0.18);
    for (const px of [0.3, 1.6]) block(lot, wood, 0.07, 0.3, 0.07, -(side / 2 + px), -0.06, side * 0.18 + 0.2);

    const boat = new THREE.Group();
    block(boat, trim, 0.9, 0.14, 0.32, 0, 0.06, 0);
    block(boat, wood, 0.025, 0.9, 0.025, 0.05, 0.55, 0);
    const sailShape = new THREE.Shape();
    sailShape.moveTo(0, 0);
    sailShape.lineTo(0.5, 0);
    sailShape.lineTo(0, 0.75);
    const sail = add(boat, own(new THREE.ShapeGeometry(sailShape)), paint(0xffffff, { side: THREE.DoubleSide }));
    sail.position.set(0.08, 0.2, 0);
    boat.position.set(x - water * 0.1, -0.02, -side * 0.18);
    boat.rotation.y = 0.5;
    lot.add(boat);
    moving.boat = boat;
  }

  // --- view: hills behind, built from stacked layers like a contour model ----
  if (home.view > 0) {
    const low = new THREE.Color(0xdcd5c8);
    const high = new THREE.Color(0xffffff);
    const count = home.view + 1;
    const floor = -0.12 - BASE;
    for (let i = 0; i < count; i++) {
      const layers = 4 + home.view + Math.floor(random() * 3);
      const radius = 1.6 + home.view * 0.45 + random() * 0.8;
      let x = ((i + 0.5) / count - 0.5) * width * 1.15 + offset + (random() - 0.5);
      let z = -(side / 2 + 1.2 + radius + random() * 1.2);
      const stretch = 0.75 + random() * 0.5;
      for (let k = 0; k < layers; k++) {
        const t = k / layers;
        const layer = add(lot, DISC, paint(low.clone().lerp(high, t), { roughness: 1 }));
        const r = radius * (1 - t) ** 0.85;
        layer.scale.set(r, 0.24, r * stretch);
        layer.position.set(x, floor + 0.24 * (k + 0.5), z);
        x += (random() - 0.5) * radius * 0.16;
        z += (random() - 0.5) * radius * 0.16;
      }
    }
  }

  lot.position.x = -offset;
  return {
    group: lot,
    moving,
    radius: Math.hypot(width + 0.5, side + 0.5) / 2,
    top,
    centre: new THREE.Vector3(-offset, 0, houseZ),
    dispose: () => owned.forEach((item) => item.dispose()),
  };
}

function start() {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 300);
  const world = new THREE.Group();
  scene.add(world);

  scene.add(new THREE.HemisphereLight(0xffffff, 0xd9cfbf, 1.5));
  const key = new THREE.DirectionalLight(0xfff0dc, 2.7);
  key.position.set(8, 13, 9);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.bias = -0.0003;
  key.shadow.normalBias = 0.03;
  key.shadow.radius = 5;
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xdfe8f2, 0.6);
  fill.position.set(-9, 6, -6);
  scene.add(fill);

  // The table under the plinth only shows the shadow that falls on it.
  const table = new THREE.Mesh(new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2), new THREE.ShadowMaterial({ opacity: 0.2 }));
  table.position.y = -0.12 - BASE;
  table.receiveShadow = true;
  scene.add(table);

  // A thin ring spreads over the lawn when an estimate arrives.
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.975, 1, 128).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: 0x1f4d3a, transparent: true, opacity: 0, depthWrite: false }),
  );
  ring.position.y = 0.03;
  world.add(ring);

  // --- state ----------------------------------------------------------------
  let current = null;
  let signature = "";
  let turn = 0.6;
  let tilt = 0.4;
  let spin = 0;
  let distance = 30;
  let wantedDistance = 30;
  let touched = -10;
  let popped = 1;
  let cheered = 1;
  let previous = performance.now() / 1000;
  let frame = 0;
  let onScreen = true;
  // Parts of the canvas hidden behind page panels: [left, right, top, bottom] in pixels.
  const hidden = [0, 0, 0, 0];
  const wantedHidden = [0, 0, 0, 0];
  const PANELS = [["builder", 0], ["why", 1], ["masthead", 2], ["results", 3]];
  const panels = PANELS.map(([id]) => document.getElementById(id));

  function measure() {
    const box = canvas.getBoundingClientRect();
    wantedHidden.fill(0);
    panels.forEach((panel, i) => {
      if (!panel || panel.hidden || !["fixed", "absolute"].includes(getComputedStyle(panel).position)) return;
      const edge = panel.getBoundingClientRect();
      if (!edge.width || !edge.height) return;
      // A side panel counts for whichever side of the canvas it sits on.
      const centre = (edge.left + edge.right) / 2 < (box.left + box.right) / 2 ? 0 : 1;
      const side = PANELS[i][1] < 2 ? centre : PANELS[i][1];
      const cover = [edge.right - box.left, box.right - edge.left, edge.bottom - box.top, box.bottom - edge.top][side];
      const limit = (side < 2 ? box.width : box.height) * (side < 2 ? 0.45 : 0.4);
      wantedHidden[side] = Math.max(wantedHidden[side], Math.min(Math.max(cover, 0), limit));
    });
  }

  function fit() {
    if (!current) return;
    const { clientWidth: width, clientHeight: height } = canvas;
    const freeW = (width - wantedHidden[0] - wantedHidden[1]) / width;
    const freeH = (height - wantedHidden[2] - wantedHidden[3]) / height;
    const halfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
    wantedDistance = ((current.radius + 0.6) / halfFov / Math.min(freeH, freeW * camera.aspect)) * 1.04;
    const reach = current.radius + 6;
    Object.assign(key.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 1, far: 60 });
    key.shadow.camera.updateProjectionMatrix();
  }

  function resize() {
    const { clientWidth: width, clientHeight: height } = canvas;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    measure();
    fit();
    draw();
  }

  function rebuild() {
    const home = readHome();
    const next = JSON.stringify(home);
    if (next === signature) return;
    const first = !current;
    signature = next;
    const old = current;
    if (old) world.remove(old.group);
    current = buildLot(home);
    world.add(current.group);
    measure();
    fit();
    if (first) {
      distance = wantedDistance * 1.25;
      hidden.splice(0, 4, ...wantedHidden);
    } else if (!still.matches) popped = 0;
    draw();
    // Only now, so the new lot reuses the compiled shaders of the old one.
    old?.dispose();
  }

  /** Advances every animation to `time` (seconds) and renders one frame. */
  function draw(time = performance.now() / 1000) {
    const step = Math.min(Math.max(time - previous, 0), 0.05);
    previous = time;
    const calm = still.matches;
    const ease = calm ? 1 : 1 - Math.exp(-4.5 * step);

    if (!calm) {
      turn += spin * step;
      spin *= Math.exp(-2.6 * step);
      if (time - touched > 2.5) turn += 0.07 * step;
      popped = Math.min(popped + step / 0.6, 1);
      cheered = Math.min(cheered + step / 1.6, 1);
    } else {
      popped = cheered = 1;
    }
    distance += (wantedDistance - distance) * ease;
    for (let i = 0; i < 4; i++) hidden[i] += (wantedHidden[i] - hidden[i]) * ease;
    world.rotation.y = turn;

    if (current) {
      current.group.scale.setScalar(0.94 + 0.06 * (1 - (1 - popped) ** 3));
      const { trees, smoke, water, boat, smokeFrom } = current.moving;
      for (const [tree, phase] of trees) tree.rotation.z = calm ? 0 : Math.sin(time * 1.1 + phase) * 0.02;
      smoke.forEach((puff, i) => {
        const age = calm ? (i + 0.5) / smoke.length : (time * 0.16 + i / smoke.length) % 1;
        puff.position.set(smokeFrom.x + Math.sin(age * 4 + i) * 0.12 * age, smokeFrom.y + age * 1.3, smokeFrom.z);
        puff.scale.setScalar(0.05 + age * 0.16);
        puff.material.opacity = (1 - age) * 0.55;
      });
      if (water && !calm) {
        const { attribute, rest } = water;
        for (let i = 0; i < attribute.count; i++) {
          const x = rest[i * 3];
          const z = rest[i * 3 + 2];
          attribute.setY(i, Math.sin(x * 1.6 + time * 1.3) * 0.02 + Math.cos(z * 1.2 + time) * 0.016);
        }
        attribute.needsUpdate = true;
      }
      if (boat && !calm) {
        boat.position.y = -0.02 + Math.sin(time * 1.2) * 0.02;
        boat.rotation.z = Math.sin(time) * 0.05;
      }

      ring.position.x = current.centre.x;
      ring.position.z = current.centre.z;
      ring.scale.setScalar(0.5 + (1 - (1 - cheered) ** 3) * current.radius * 1.1);
      ring.material.opacity = cheered < 1 ? (1 - cheered) * 0.7 : 0;

      const lookAt = current.top * 0.3;
      camera.position.set(0, lookAt + distance * Math.sin(tilt), distance * Math.cos(tilt));
      camera.lookAt(0, lookAt, 0);
      // Shift the picture so the home sits in the part no panel covers.
      const { clientWidth: width, clientHeight: height } = canvas;
      camera.setViewOffset(width, height, -(hidden[0] - hidden[1]) / 2, (hidden[3] - hidden[2]) / 2, width, height);
    }
    renderer.render(scene, camera);
  }

  function loop() {
    cancelAnimationFrame(frame);
    if (onScreen && !document.hidden && !still.matches) {
      frame = requestAnimationFrame((now) => {
        draw(now / 1000);
        loop();
      });
    }
  }

  /** A slow turn and a ring on the lawn when an estimate arrives. */
  function cheer() {
    if (still.matches || !current) return;
    cheered = 0;
    spin = 2.4;
    touched = performance.now() / 1000;
  }

  // --- input ----------------------------------------------------------------
  let pending = 0;
  const refresh = () => {
    clearTimeout(pending);
    pending = setTimeout(rebuild, 70);
  };
  form.addEventListener("input", refresh);
  form.addEventListener("home:change", refresh);
  form.addEventListener("home:estimate", cheer);

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  canvas.addEventListener("pointerdown", (event) => {
    dragging = true;
    [lastX, lastY] = [event.clientX, event.clientY];
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!dragging) return;
    const dx = event.clientX - lastX;
    const dy = event.clientY - lastY;
    [lastX, lastY] = [event.clientX, event.clientY];
    turn += dx * 0.007;
    tilt = Math.min(Math.max(tilt + dy * 0.004, 0.16), 1.0);
    spin = dx * 0.35;
    touched = performance.now() / 1000;
    if (still.matches) draw();
  });
  const release = () => (dragging = false);
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("keydown", (event) => {
    const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!direction) return;
    event.preventDefault();
    turn += direction * 0.25;
    touched = performance.now() / 1000;
    draw();
  });

  const sizes = new ResizeObserver(resize);
  [canvas, ...panels].forEach((element) => element && sizes.observe(element));
  new IntersectionObserver(([entry]) => {
    onScreen = entry.isIntersecting;
    loop();
  }).observe(stage);
  document.addEventListener("visibilitychange", loop);
  still.addEventListener("change", () => {
    draw();
    loop();
  });
  canvas.addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    stage.classList.remove("has-scene");
  });
  canvas.addEventListener("webglcontextrestored", () => {
    stage.classList.add("has-scene");
    draw();
  });

  drawPlate();
  document.fonts?.load("600 84px Fraunces").then(() => {
    drawPlate();
    draw();
  });
  rebuild();
  resize();
  stage.classList.add("has-scene");
  canvas.tabIndex = 0; // reachable by keyboard only when there is something to turn
  loop();
}

try {
  start();
} catch (error) {
  // No WebGL: the page keeps its static illustration.
  console.warn("3D preview unavailable:", error);
}
