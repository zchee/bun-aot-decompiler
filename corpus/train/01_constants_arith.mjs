const seed = Number(process.env.AOT_SEED ?? "7") | 0;

export function arithAndBitwise(a, b, f) {
  const x = (a | 0) + (b | 0);
  const y = (a - b) * 3;
  const z = (x / (b || 1)) + (a % 5);
  const p = (a & 0xff) | ((b & 0x0f) << 4) ^ (a >>> 1);
  const s = (p >> 2) + (~b);
  const dbl = f * 2.5 - 1.25;
  const pw = (a & 3) ** 3;
  let acc = s;
  acc++;
  acc--;
  return -acc + y + z + dbl + pw;
}

export function comparisonsAndBooleans(u, v) {
  const lt = u < v;
  const le = u <= v;
  const gt = u > v;
  const ge = u >= v;
  const eq = u == v;
  const seq = u === v;
  const neq = u != v;
  const sneq = u !== v;
  const flag = Boolean(u) && !v;
  const empty = null;
  const missing = undefined;
  return {
    lt,
    le,
    gt,
    ge,
    eq,
    seq,
    neq,
    sneq,
    flag,
    isEmpty: empty === null,
    isMissing: missing === undefined,
  };
}

export function dynamicArithmetic(x, y) {
  return (x + y) * (x - y) + Number(x) - Number(y);
}

const r1 = arithAndBitwise(seed, seed + 5, 3.14159);
const r2 = comparisonsAndBooleans(seed, "7");
const r3 = dynamicArithmetic(process.argv.length > 10 ? "12" : seed, 4);
console.log(r1, JSON.stringify(r2), r3);
