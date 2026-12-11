export function objectOperations(input, dynamicKey) {
  const obj = {
    alpha: 10,
    beta: "hello",
    nested: { count: 1 },
  };
  obj.alpha = obj.alpha + 5;
  obj.gamma = input ?? "fallback";
  const hasBeta = "beta" in obj;
  const deleted = delete obj.nested;
  const dynVal = obj[dynamicKey];
  obj[dynamicKey] = (dynVal ?? 0) + 1;
  const hasDyn = dynamicKey in obj;
  const delDyn = delete obj[dynamicKey];
  return { obj, hasBeta, deleted, hasDyn, delDyn };
}

export function arrayAndTypedArrayOps(n) {
  const arr = [1, 2, 3, n];
  arr.push(n + 10);
  const first = arr[0];
  arr[2] = first * 4;
  const hasIdx = 1 in arr;
  delete arr[3];

  const i32 = new Int32Array(4);
  i32[0] = n;
  i32[1] = n * 2;
  const sumI32 = i32[0] + i32[1];

  const f64 = new Float64Array([1.5, 2.5]);
  f64[1] = f64[0] + 0.75;

  const u8 = new Uint8Array([10, 20, 30]);
  u8[2] = u8[0] + u8[1];

  return { len: arr.length, hasIdx, sumI32, f: f64[1], u: u8[2] };
}

export function dictionaryMode(entries) {
  const dict = {};
  for (let i = 0; i < entries.length; i++) {
    const k = "k_" + entries[i];
    dict[k] = i * 2;
  }
  return Object.keys(dict).length;
}

const seed = Number(process.env.AOT_SEED ?? "3");
console.log(
  JSON.stringify(objectOperations("val", process.argv[2] ?? "beta")),
  JSON.stringify(arrayAndTypedArrayOps(seed)),
  dictionaryMode(["a", "b", "c"])
);
