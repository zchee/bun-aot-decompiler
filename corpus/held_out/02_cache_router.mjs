export function createRouteTable() {
  const routes = {
    health: { handler: "ok", ttl: 30 },
    metrics: { handler: "prom", ttl: 60 },
  };
  return routes;
}

export function updateRoute(table, name, ttl, removeOld) {
  const exists = name in table;
  const prev = table[name];
  if (removeOld && exists) {
    delete table[name];
    return { removed: true, prev };
  }
  table[name] = { handler: "custom:" + name, ttl: ttl ?? 15 };
  return { removed: false, hadPrev: exists, current: table[name] };
}

export function indexQueue(items, slot) {
  const queue = ["boot", ...items];
  queue.push("tail");
  const picked = queue[slot] ?? queue[0];
  queue[1] = "patched";
  const hasSlot = slot in queue;
  const seen = new Set(queue);
  const map = new Map();
  map.set("count", seen.size);
  map.set("picked", picked);
  return { len: queue.length, hasSlot, count: map.get("count"), picked: map.get("picked") };
}

const tbl = createRouteTable();
const key = process.argv[2] ?? "status";
const r1 = updateRoute(tbl, key, 45, false);
const r2 = updateRoute(tbl, "health", 0, true);
console.log(JSON.stringify({ r1, r2, q: indexQueue(["a", "b"], 2) }));
