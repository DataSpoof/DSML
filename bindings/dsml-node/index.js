'use strict';
// Loads the native addon: DSML_NODE_LIB, then ./dsml.node (napi build output).
const path = require('path');
const native = require(process.env.DSML_NODE_LIB || path.join(__dirname, 'dsml.node'));

/** Flatten an array of rows (or pass a Float64Array through) into [Float64Array, rows]. */
function rows(x, n) {
  if (x instanceof Float64Array) {
    if (n === undefined) throw new TypeError('pass the row count with a flat Float64Array');
    return [x, n];
  }
  const cols = x.length ? x[0].length : 0;
  const flat = new Float64Array(x.length * cols);
  x.forEach((r, i) => {
    if (r.length !== cols) throw new RangeError(`row ${i} has ${r.length} values, expected ${cols}`);
    flat.set(r, i * cols);
  });
  return [flat, x.length];
}

class Model {
  constructor(estimator, params = {}) {
    this._m = estimator instanceof native.Model ? estimator : new native.Model(estimator, JSON.stringify(params));
  }
  static load(file, key) { return new Model(native.Model.load(file, key)); }
  fit(x, y, n) { const [f, r] = rows(x, n); this._m.fit(f, r, Float64Array.from(y)); return this; }
  predict(x, n) { const [f, r] = rows(x, n); return this._m.predict(f, r); }
  predictProba(x, n) { const [f, r] = rows(x, n); return this._m.predictProba(f, r); }
  predictAsync(x, n) { const [f, r] = rows(x, n); return this._m.predictAsync(f, r); }
  predictProbaAsync(x, n) { const [f, r] = rows(x, n); return this._m.predictProbaAsync(f, r); }
  save(file, key) { this._m.save(file, key); }
  info() { return JSON.parse(this._m.info()); }
}

module.exports = { Model, estimators: native.estimators, version: native.version };
