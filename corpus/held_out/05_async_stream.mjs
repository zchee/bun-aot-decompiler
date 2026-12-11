export function* chunkIndices(total, step) {
  for (let i = 0; i < total; i += step) {
    yield i;
  }
}

export async function* fetchBatches(count) {
  for (const idx of chunkIndices(count, 2)) {
    const batch = await Promise.resolve([idx, idx + 1]);
    if (idx > 10) {
      throw new Error("batch limit exceeded");
    }
    yield batch;
  }
}

export async function drainStream(count) {
  const collected = [];
  try {
    for await (const pair of fetchBatches(count)) {
      collected.push(pair[0] + pair[1]);
    }
    return { status: "ok", collected };
  } catch (err) {
    return { status: "err", message: err instanceof Error ? err.message : String(err), collected };
  }
}

const limit = Number(process.env.STREAM_LIMIT ?? "6");
const out = await drainStream(limit);
console.log(JSON.stringify(out));
