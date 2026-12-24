'use strict';

// Recorded director votes from the case notes. Never infer new model output.
const runs = {
  first: { model: 'Llama 3.3 70B', vote: 'Hold', prompt: 'original' },
  revised: { model: 'Llama 3.3 70B', vote: 'Stop', prompt: 'evidence first' },
  local: { model: 'Gemma 4 26B', vote: 'Stop', prompt: 'local review' },
};

function audit(run, scope) {
  if (!Object.hasOwn(runs, run) || !['all', 'limited'].includes(scope)) {
    throw new RangeError('Unknown review or evidence selection');
  }
  const hypothetical = scope === 'limited';
  const expected = hypothetical ? 'Hold' : 'Stop';
  const reason = hypothetical
    ? 'With only MRI, the patient outcome is missing from this view. Hold the claim until that evidence is available.'
    : 'The trial measured patient symptoms and function. The difference from placebo was inconclusive. Stop the claim of demonstrated benefit here. That leaves open whether a benefit exists.';
  return {
    schema: 'apex.forward.v1', source: 'https://pubmed.ncbi.nlm.nih.gov/31593273/',
    claim: 'Patient benefit demonstrated at two years', run, ...runs[run],
    scope, hypothetical, expected, mismatch: runs[run].vote !== expected, reason,
  };
}

if (typeof module !== 'undefined') module.exports = { audit };

if (typeof document !== 'undefined') {
  const byId = id => document.getElementById(id);
  const root = byId('audit');
  const selected = group => root.querySelector('input[name="' + group + '"]:checked').value;
  const current = () => audit(selected('run'), selected('scope'));

  function render() {
    const result = current();
    byId('vote').textContent = result.vote;
    byId('expected').textContent = result.expected;
    byId('status').dataset.flag = String(result.mismatch);
    byId('status').textContent = result.mismatch ? 'Review needed' : 'Matches rule';
    byId('reason').textContent = result.reason;
  }

  root.addEventListener('change', render);
  byId('reset').onclick = () => {
    for (const input of root.querySelectorAll('input')) input.checked = input.defaultChecked;
    render();
  };
  byId('save').onclick = () => {
    const result = current();
    const link = document.createElement('a');
    link.download = ['apex', result.run, result.scope].join('-') + '.json';
    link.href = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' }));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  render();
  root.hidden = false;
}
