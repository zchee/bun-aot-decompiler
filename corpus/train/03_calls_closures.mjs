export function makeAccumulator(initial) {
  let total = initial;
  const step = (delta) => {
    total += delta;
    return total;
  };
  const reset = (nextVal) => {
    const prev = total;
    total = nextVal;
    return prev;
  };
  return { step, reset, current: () => total };
}

export function Box(label, weight) {
  this.label = label;
  this.weight = weight;
}
Box.prototype.describe = function () {
  return `${this.label}:${this.weight}`;
};

export function invokeDynamic(fn, ctx, args) {
  return fn.apply(ctx, args);
}

export function tailDispatch(n, fn) {
  if (n <= 0) {
    return fn(0);
  }
  return fn(n + 1);
}

export function builtinCalls(items) {
  const mapped = items.map((x) => x * 2);
  const sliced = mapped.slice(1, 3);
  const joined = sliced.join("-");
  const top = Math.max(items[0], items[1], 9);
  const merged = Object.assign({}, { a: 1 }, { b: joined });
  return JSON.stringify({ top, merged });
}

const acc = makeAccumulator(Number(process.env.AOT_SEED ?? "5"));
const s1 = acc.step(4);
const s2 = acc.reset(10);
const box = new Box("parcel", s1 + s2);
const applied = invokeDynamic(
  function (a, b) {
    return this.weight + a + b;
  },
  box,
  [2, 3]
);
const tailed = tailDispatch(s1, (v) => v * 10);
console.log(box.describe(), applied, tailed, acc.current(), builtinCalls([2, 7, 11, 4]));
