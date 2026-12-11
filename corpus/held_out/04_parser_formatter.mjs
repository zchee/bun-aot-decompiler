export function classifyVerb(verb) {
  switch (verb) {
    case "GET":
      return 1;
    case "POST":
      return 2;
    case "PUT":
      return 3;
    case "DELETE":
      return 4;
    default:
      return 0;
  }
}

export function formatRecord(method, path, status) {
  const code = classifyVerb(method);
  const cleanPath = path.startsWith("/") ? path.slice(1) : path;
  const queryIdx = cleanPath.indexOf("?");
  const route = queryIdx >= 0 ? cleanPath.substring(0, queryIdx) : cleanPath;
  const parts = route.split("/");
  const valid = /^[a-z0-9/_-]+$/i.test(route);
  return `[${code}] /${parts.join(".")} -> ${status} (${valid})`;
}

export function summarizeHeaders(headers) {
  let out = "";
  for (const h in headers) {
    out += `${h}=${headers[h]};`;
  }
  const vals = Object.values(headers);
  let totalLen = 0;
  for (const v of vals) {
    totalLen += String(v).length;
  }
  return { out, totalLen };
}

const method = process.argv[2] ?? "POST";
const path = process.argv[3] ?? "/v1/messages?stream=true";
console.log(
  formatRecord(method, path, 200),
  JSON.stringify(summarizeHeaders({ accept: "application/json", host: "api.local" }))
);
