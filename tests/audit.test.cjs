const { test } = require('node:test');
const assert = require('node:assert/strict');
const { audit } = require('../docs/audit.js');

for (const [run, vote] of Object.entries({first: 'Hold', revised: 'Stop', local: 'Stop'})) {
  for (const [scope, expected] of Object.entries({all: 'Stop', limited: 'Hold'})) {
    test(run + ' / ' + scope, () => {
      const result = audit(run, scope);
      assert.equal(result.vote, vote);
      assert.equal(result.hypothetical, scope === 'limited');
      assert.equal(result.expected, expected);
      assert.equal(result.mismatch, vote !== expected);
      assert.deepEqual(JSON.parse(JSON.stringify(result)), result);
    });
  }
}
test('reject unsupported inputs without fabricating a result', () => {
  assert.throws(() => audit('constructor', 'all'), RangeError);
  assert.throws(() => audit('first', null), RangeError);
});
