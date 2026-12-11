export function tryCatchRethrow(input) {
  let state = "init";
  try {
    if (input < 0) {
      throw new RangeError("negative input");
    }
    if (input === 0) {
      throw new TypeError("zero input");
    }
    state = "ok:" + input;
    return state;
  } catch (err) {
    if (err instanceof RangeError) {
      return "recovered:" + err.message;
    }
    throw err;
  } finally {
    state = state + ":done";
  }
}

export function loopsAndIterators(obj, list) {
  let keysOut = "";
  for (const k in obj) {
    keysOut += k + "=" + obj[k] + ";";
  }
  let sum = 0;
  for (const item of list) {
    sum += item;
  }
  const [head, ...tail] = list;
  const combined = [...tail, head ?? 0, 99];
  return { keysOut, sum, combined };
}

export function switchNumbers(code) {
  switch (code) {
    case 10:
      return "ten";
    case 20:
      return "twenty";
    case 30:
      return "thirty";
    default:
      return "other";
  }
}

export function sumVariadic() {
  let total = 0;
  for (let i = 0; i < arguments.length; i++) {
    total += arguments[i];
  }
  return total;
}

const seed = Number(process.env.AOT_SEED ?? "2");
let caught = "";
try {
  caught = tryCatchRethrow(-seed);
  tryCatchRethrow(0);
} catch (e) {
  caught += "|" + e.message;
}
console.log(
  caught,
  JSON.stringify(loopsAndIterators({ a: 1, b: 2, c: 3 }, [4, 5, 6])),
  switchNumbers(seed * 10),
  sumVariadic(1, 2, 3, seed)
);
