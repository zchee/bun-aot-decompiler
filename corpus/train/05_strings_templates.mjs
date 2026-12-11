export function formatMessage(user, count, active) {
  const status = active ? "online" : "offline";
  return `user=${user} count=${count} status=${status}`;
}

export function inspectString(raw) {
  const trimmed = raw.trim();
  const hasPrefix = trimmed.startsWith("bun:");
  const hasSuffix = trimmed.endsWith(".mjs");
  const idx = trimmed.indexOf(":");
  const part = idx >= 0 ? trimmed.slice(idx + 1) : trimmed.substring(0, 4);
  const pieces = part.split("/");
  const code = trimmed.length > 0 ? trimmed.charCodeAt(0) : 0;
  const isExact = trimmed === "bun:main.mjs";
  return { hasPrefix, hasSuffix, idx, part, pieces, code, isExact };
}

export function routeCommand(cmd) {
  switch (cmd) {
    case "build":
      return 1;
    case "test":
      return 2;
    case "inspect":
      return 3;
    case "disasm":
      return 4;
    default:
      return -1;
  }
}

const arg = process.argv[2] ?? "  bun:app/entry.mjs  ";
const cmd = process.argv[3] ?? "disasm";
console.log(
  formatMessage("dev", Number(process.env.AOT_SEED ?? "9"), true),
  JSON.stringify(inspectString(arg)),
  routeCommand(cmd)
);
