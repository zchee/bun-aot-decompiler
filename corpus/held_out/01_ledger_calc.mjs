const baseScale = Number(process.env.LEDGER_SCALE ?? "100") | 0;

export function computeFee(amount, tier, rate) {
  const masked = (tier & 0x07) | ((amount >>> 3) & 0x38);
  const shifted = (masked << 1) ^ (tier >> 1);
  const adjusted = ((amount * rate) / 100.0) + (amount % 17);
  const flag = ~shifted;
  let delta = 0;
  delta++;
  if (amount > 500 && rate <= 12.5) {
    return adjusted - delta + (flag & 0xf);
  }
  return adjusted + (amount < 0 ? -amount : 0) + (2 ** 4);
}

export function normalizeSlot(val) {
  if (val === null || val === undefined) {
    return 0;
  }
  if (typeof val === "boolean") {
    return val ? 1 : 0;
  }
  if (typeof val === "number") {
    return val === val ? val : -1;
  }
  return Number(val) || 0;
}

export function packBuffer(samples) {
  const buf = new Float64Array(samples.length);
  const tags = new Int32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const v = normalizeSlot(samples[i]);
    buf[i] = v * 1.125;
    tags[i] = (v | 0) ^ 0x55;
  }
  return { first: buf[0], tagSum: tags[0] + tags[tags.length - 1] };
}

console.log(
  computeFee(baseScale * 7, 5, 4.5),
  normalizeSlot(null),
  normalizeSlot(true),
  JSON.stringify(packBuffer([10, "20", undefined, false]))
);
