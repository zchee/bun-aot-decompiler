export function* numberGenerator(limit) {
  for (let i = 0; i < limit; i++) {
    yield i * 2;
  }
  return limit;
}

export async function* asyncTokenStream(items) {
  for (const item of items) {
    const resolved = await Promise.resolve(item);
    yield `tok:${resolved}`;
  }
}

export async function runAsyncWorkflow(items) {
  const out = [];
  for await (const tok of asyncTokenStream(items)) {
    out.push(tok);
  }
  const all = await Promise.all([Promise.resolve(10), Promise.resolve(20)]);
  const pattern = /^tok:([a-z0-9_]+)$/i;
  const matched = out.filter((s) => pattern.test(s));
  return { matched, total: all[0] + all[1] };
}

const syncVals = [...numberGenerator(Number(process.env.AOT_SEED ?? "4"))];
const res = await runAsyncWorkflow(["alpha", "beta_2", "gamma"]);
console.log(JSON.stringify({ syncVals, res }));
