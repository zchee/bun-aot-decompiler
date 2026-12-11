let nextPipelineId = 100;

export class Stage {
  constructor(name) {
    this.id = nextPipelineId++;
    this.name = name;
  }

  run(payload) {
    return `${this.name}(${this.id}):${payload}`;
  }
}

export class TransformStage extends Stage {
  #factor;
  constructor(name, factor) {
    super(name);
    this.#factor = factor;
  }

  get factor() {
    return this.#factor;
  }

  set factor(v) {
    this.#factor = v > 0 ? v : 1;
  }

  run(payload) {
    const base = super.run(payload);
    return `${base}*${this.#factor}`;
  }
}

export function makeMultiplier(factor) {
  let calls = 0;
  return {
    applyValue(x) {
      calls += 1;
      return x * factor + calls;
    },
    stats() {
      return calls;
    },
  };
}

export function forwardCall(fn, thisArg, params) {
  return fn.apply(thisArg, params);
}

export function evaluatePipeline(stage, mult, input) {
  const isStage = stage instanceof Stage;
  const val = mult.applyValue(input);
  const formatted = forwardCall(
    function (extra) {
      return this.run(val + extra);
    },
    stage,
    [5]
  );
  return `${isStage}:${formatted}:${mult.stats()}`;
}

const st = new TransformStage("scale", 3);
st.factor = Number(process.env.PIPE_FACTOR ?? "4");
const m = makeMultiplier(st.factor);
console.log(evaluatePipeline(st, m, 9));
