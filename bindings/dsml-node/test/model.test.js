'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { Model, estimators, version } = require('..');

function data(n) {
  let s = 1;
  const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647 * 2 - 1; };
  const x = [], y = [];
  for (let i = 0; i < n; i++) { const r = [rnd(), rnd(), rnd()]; x.push(r); y.push(r[0] + 0.5 * r[1] > 0 ? 1 : 0); }
  return { x, y };
}

test('fit, predict, probabilities, async, signed save/load', async () => {
  assert.ok(estimators().includes('LogisticRegression'));
  assert.match(version(), /\d+\.\d+/);
  const { x, y } = data(400);
  const m = new Model('RandomForestClassifier', { n_estimators: 30, random_state: 0 }).fit(x, y);
  const p = m.predict(x);
  const acc = p.reduce((a, v, i) => a + (v === y[i] ? 1 : 0), 0) / y.length;
  assert.ok(acc > 0.9, `accuracy ${acc}`);
  const pr = m.predictProba(x);
  assert.strictEqual(pr.length, 800);
  assert.ok(Math.abs(pr[0] + pr[1] - 1) < 1e-9);
  assert.deepStrictEqual(await m.predictAsync(x), p);
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'dsml-')), 'm.dsmf');
  const key = Buffer.alloc(32, 7);
  m.save(file, key);
  assert.deepStrictEqual(Model.load(file, key).predict(x), p);
  assert.throws(() => Model.load(file, Buffer.alloc(32, 1)));
  assert.throws(() => new Model('NoSuchModel'));
  assert.throws(() => m.predict([[1, 2]]));
  assert.throws(() => m.predict([[1, 2, 3], [1]]), RangeError);
});
