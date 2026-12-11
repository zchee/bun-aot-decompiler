let moduleCounter = 0;

export class BaseNode {
  constructor(id) {
    this.id = id;
    moduleCounter += 1;
  }

  label() {
    return `node#${this.id}`;
  }

  get kind() {
    return "base";
  }
}

export class NamedNode extends BaseNode {
  #tag;
  constructor(id, name, tag) {
    super(id);
    this.name = name;
    this.#tag = tag;
  }

  label() {
    return `${super.label()}:${this.name}:${this.#tag}`;
  }

  set tag(next) {
    this.#tag = String(next);
  }

  get tag() {
    return this.#tag;
  }
}

export function inspectTypes(val, ctor) {
  const t = typeof val;
  const isInst = val instanceof ctor;
  const isNullish = val === null || val === undefined;
  globalThis.__aotGlobalScratch = (globalThis.__aotGlobalScratch ?? 0) + 1;
  return `${t}:${isInst}:${isNullish}:${globalThis.__aotGlobalScratch}:${moduleCounter}`;
}

const n = new NamedNode(Number(process.env.AOT_SEED ?? "1"), "root", "v1");
n.tag = "v2";
console.log(n.label(), n.tag, inspectTypes(n, BaseNode), inspectTypes("abc", BaseNode));
