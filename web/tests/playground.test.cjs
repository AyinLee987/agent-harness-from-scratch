// Exercise the served playground without a browser or a model connection.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const playgroundPath = path.join(__dirname, '..', 'playground.html');
const html = readFileSync(playgroundPath, 'utf8');
const inlineScripts = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)];
assert.ok(inlineScripts.length, 'playground.html must contain its runtime script');
const source = process.env.PLAYGROUND_SCRIPT_PATH
  ? readFileSync(process.env.PLAYGROUND_SCRIPT_PATH, 'utf8')
  : inlineScripts.at(-1)[1];

function feedbackRecord(extra = {}) {
  return { feedback_id: 'feedback-1', revision: 1, vote: 'down', reason: 'Wrong format', correction: 'Return JSON only', conversation_id: 'current', assistant_message_id: 'answer-1', user_message_id: 'question-1', task: 'Return JSON', answer: 'Not JSON', source_complete: true, ...extra };
}
function lessonRecord(extra = {}) {
  return { lesson_id: 'lesson-1', version: 1, status: 'draft', content: 'Return JSON without fences.', conditions: 'Only when the task requires parseable JSON.', scenario: 'json_output', feedback_id: 'feedback-1', feedback_revision: 1, verification: { verdict: 'UNVERIFIED' }, ...extra };
}
function experienceButton(harness, label) {
  return harness.document.getElementById('experience-body').querySelectorAll('button').find(button => button.textContent === label);
}
function experienceInput(harness, label) {
  const field = harness.document.getElementById('experience-body').querySelectorAll('label').find(item => item.textContent.startsWith(label));
  return field?.querySelector('input,textarea');
}
function seedExperience(harness, lessons = [lessonRecord()], feedback = [feedbackRecord()]) {
  harness.context.cacheFeedback(feedback);
  harness.evaluate('experienceOpen = true');
  harness.context.experienceLessonsForTest = lessons;
  harness.evaluate('experienceLessons = experienceLessonsForTest; renderExperience()');
}

test('feedback and lesson deletion require explicit permanent-delete confirmation and cancel sends nothing', async () => {
  const calls = [];
  const confirmations = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return jsonResponse({}); });
  harness.context.window.confirm = message => { confirmations.push(message); return false; };
  seedExperience(harness, [lessonRecord({ status: 'retired' })]);
  const deleteFeedback = experienceButton(harness, 'Delete feedback');
  const deleteLesson = experienceButton(harness, 'Delete lesson');
  assert.ok(deleteFeedback);
  assert.ok(deleteLesson);
  deleteFeedback.dispatchEvent({ type: 'click' });
  deleteLesson.dispatchEvent({ type: 'click' });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(calls.length, 0);
  assert.equal(harness.evaluate('experienceFeedback.size'), 1);
  assert.equal(harness.evaluate('experienceLessons.length'), 1);
  assert.match(confirmations[0], /permanently/i);
  assert.match(confirmations[0], /all linked lessons/i);
  assert.match(confirmations[0], /chat.*kept/i);
  assert.match(confirmations[1], /permanently/i);
  assert.match(confirmations[1], /feedback.*kept/i);
  assert.match(confirmations[1], /reflect.*again/i);
  assert.equal(harness.evaluate('experienceBusy'), false);
});

test('confirmed feedback deletion cascades lesson and selection state only after the server acknowledges', async () => {
  const pending = deferred();
  const calls = [];
  const feedback = feedbackRecord({ revision: 4 });
  const otherFeedback = feedbackRecord({ feedback_id: 'feedback-2', assistant_message_id: 'answer-2' });
  const linked = lessonRecord({ status: 'published', feedback_revision: 4 });
  const retired = lessonRecord({ lesson_id: 'retired-lesson', status: 'retired', feedback_revision: 4 });
  const unrelated = lessonRecord({ lesson_id: 'unrelated-lesson', feedback_id: 'feedback-2', status: 'published' });
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    if (options.method === 'DELETE') return pending.promise;
    return jsonResponse(url.includes('/feedback?') ? { feedback: [otherFeedback] } : { lessons: [unrelated] });
  });
  harness.context.window.confirm = () => true;
  harness.evaluate("authUser = {user_id:'alice'}");
  seedExperience(harness, [linked, retired, unrelated], [feedback, otherFeedback]);
  const answer = harness.context.addMessage('assistant', 'Keep the original chat answer', { id: 'answer-1', completed: true, in_reply_to: 'question-1' });
  harness.context.selectExperienceLesson(linked, true);
  harness.context.selectExperienceLesson(unrelated, true);
  const deleting = harness.context.deleteExperience('feedback', feedback);
  await harness.context.deleteExperience('feedback', feedback);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].options.method, 'DELETE');
  assert.match(calls[0].url, /\/api\/experience\/feedback\/feedback-1$/);
  assert.deepEqual(JSON.parse(calls[0].options.body), { expected_revision: 4 });
  assert.equal(calls[0].options.headers['X-Account-ID'], 'alice');
  assert.equal(harness.evaluate('experienceFeedback.size'), 2);
  assert.equal(harness.evaluate('experienceLessons.length'), 3);
  assert.equal(harness.evaluate('selectedLessons.size'), 2);
  assert.ok(harness.document.getElementById('experience-body').querySelectorAll('button').every(button => button.disabled));
  pending.resolve(jsonResponse({ deleted: true, feedback_id: 'feedback-1', deleted_lesson_ids: ['lesson-1', 'retired-lesson'] }));
  await deleting;
  assert.equal(calls.length, 3);
  assert.equal(harness.evaluate("experienceFeedback.has('answer-1')"), false);
  assert.equal(harness.evaluate("experienceFeedback.has('answer-2')"), true);
  assert.equal(harness.evaluate('experienceLessons.length'), 1);
  assert.equal(harness.evaluate('selectedLessons.size'), 1);
  assert.equal(harness.evaluate("selectedLessons.has('unrelated-lesson')"), true);
  assert.equal(answer.querySelectorAll('button').find(button => button.textContent === 'Withdraw').disabled, true);
  assert.equal(answer.querySelectorAll('button').find(button => button.textContent === '👎 Not helpful').getAttribute('aria-pressed'), 'false');
  assert.equal(harness.evaluate("visibleMessages.find(message => message.message_id === 'answer-1').content"), 'Keep the original chat answer');
  assert.equal(answer.parentNode, harness.document.getElementById('trace'));
  assert.match(harness.document.getElementById('experience-status').textContent, /deleted/i);
  assert.equal(harness.evaluate('experienceBusy'), false);
});

test('draft published and retired lessons can be deleted without deleting their source feedback', async () => {
  for (const status of ['draft', 'published', 'retired']) {
    const lesson = lessonRecord({ status, version: 6 });
    const calls = [];
    const harness = createHarness(async (url, options) => {
      calls.push({ url, options });
      if (options.method === 'DELETE') return jsonResponse({ deleted: true, lesson_id: lesson.lesson_id });
      return jsonResponse(url.includes('/feedback?') ? { feedback: [feedbackRecord()] } : { lessons: [] });
    });
    harness.context.window.confirm = () => true;
    seedExperience(harness, [lesson]);
    if (status === 'published') harness.context.selectExperienceLesson(lesson, true);
    const button = experienceButton(harness, 'Delete lesson');
    assert.ok(button, status);
    assert.equal(button.disabled, false);
    button.dispatchEvent({ type: 'click' });
    await new Promise(resolve => setImmediate(resolve));
    assert.match(calls[0].url, /\/api\/experience\/lessons\/lesson-1$/);
    assert.deepEqual(JSON.parse(calls[0].options.body), { expected_version: 6 });
    assert.equal(harness.evaluate('experienceLessons.length'), 0);
    assert.equal(harness.evaluate('experienceFeedback.size'), 1);
    assert.equal(harness.evaluate('selectedLessons.size'), 0);
    assert.equal(experienceButton(harness, 'Reflect into draft').disabled, false);
    assert.match(harness.document.getElementById('experience-status').textContent, /feedback.*kept/i);
  }
});

test('failed or unconfirmed deletes retain records and selected lessons without reporting success', async () => {
  const failures = [
    { ok: false, status: 409, json: async () => ({ detail: 'Feedback changed; review the new revision.' }) },
    jsonResponse({ deleted: false, feedback_id: 'feedback-1', deleted_lesson_ids: [] }),
    jsonResponse({ deleted: true, feedback_id: 'wrong-feedback', deleted_lesson_ids: ['lesson-1'] }),
    jsonResponse({ deleted: true, feedback_id: 'feedback-1', deleted_lesson_ids: [null] }),
  ];
  for (const response of failures) {
    const calls = [];
    const harness = createHarness(async (url, options) => { calls.push({ url, options }); return response; });
    harness.context.window.confirm = () => true;
    seedExperience(harness, [lessonRecord({ status: 'published' })]);
    harness.context.selectExperienceLesson(lessonRecord({ status: 'published' }), true);
    await harness.context.deleteExperience('feedback', feedbackRecord());
    assert.equal(calls.length, 1);
    assert.equal(harness.evaluate('experienceFeedback.size'), 1);
    assert.equal(harness.evaluate('experienceLessons.length'), 1);
    assert.equal(harness.evaluate('selectedLessons.size'), 1);
    assert.match(harness.document.getElementById('experience-status').textContent, /changed|confirm/i);
    assert.equal(harness.evaluate('experienceBusy'), false);
  }
});

test('a mismatched lesson-delete acknowledgement cannot remove another lesson', async () => {
  const harness = createHarness(async () => jsonResponse({ deleted: true, lesson_id: 'different-lesson' }));
  harness.context.window.confirm = () => true;
  seedExperience(harness);
  await harness.context.deleteExperience('lesson', lessonRecord());
  assert.equal(harness.evaluate('experienceLessons.length'), 1);
  assert.equal(harness.evaluate('experienceLessons[0].lesson_id'), 'lesson-1');
  assert.match(harness.document.getElementById('experience-status').textContent, /confirm/i);
});

test('late confirmed deletions cannot remove records from a new account or conversation', async () => {
  for (const changeAccount of [true, false]) {
    const pending = deferred();
    let signal;
    const harness = createHarness(async (_url, options) => {
      if (options.method === 'DELETE') { signal = options.signal; return pending.promise; }
      return jsonResponse({ messages: [] });
    });
    harness.context.window.confirm = () => true;
    seedExperience(harness);
    const deleting = harness.context.deleteExperience('feedback', feedbackRecord());
    if (changeAccount) {
      harness.context.showLogin();
      harness.evaluate("currentConversationId = 'new-account-conversation'");
    } else await harness.context.selectConversation('other-conversation');
    seedExperience(harness, [lessonRecord({ content: 'Keep the new view lesson' })]);
    pending.resolve(jsonResponse({ deleted: true, feedback_id: 'feedback-1', deleted_lesson_ids: ['lesson-1'] }));
    await deleting;
    assert.equal(signal.aborted, true);
    assert.equal(harness.evaluate('experienceFeedback.size'), 1);
    assert.equal(harness.evaluate('experienceLessons[0].content'), 'Keep the new view lesson');
    assert.equal(harness.evaluate('experienceBusy'), false);
  }
});

test('old delete controls and account changes during confirmation cannot send a deletion', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return jsonResponse({}); });
  let confirmations = 0;
  harness.context.window.confirm = () => { confirmations++; return true; };
  seedExperience(harness);
  const oldButton = experienceButton(harness, 'Delete feedback');
  harness.context.showLogin();
  oldButton.dispatchEvent({ type: 'click' });
  assert.equal(confirmations, 0);
  seedExperience(harness);
  harness.context.window.confirm = () => { harness.context.showLogin(); return true; };
  await harness.context.deleteExperience('feedback', feedbackRecord());
  assert.equal(calls.length, 0);
});

test('a confirmed deletion remains removed when the follow-up refresh fails', async () => {
  const harness = createHarness(async (_url, options) => options.method === 'DELETE'
    ? jsonResponse({ deleted: true, lesson_id: 'lesson-1' })
    : { ok: false, status: 503, json: async () => ({ detail: 'Refresh unavailable' }) });
  harness.context.window.confirm = () => true;
  seedExperience(harness, [lessonRecord({ status: 'published' })]);
  harness.context.selectExperienceLesson(lessonRecord({ status: 'published' }), true);
  await harness.context.deleteExperience('lesson', lessonRecord({ status: 'published' }));
  assert.equal(harness.evaluate('experienceLessons.length'), 0);
  assert.equal(harness.evaluate('selectedLessons.size'), 0);
  assert.match(harness.document.getElementById('experience-status').textContent, /deleted/i);
  assert.match(harness.document.getElementById('experience-status').textContent, /refresh/i);
  assert.equal(harness.evaluate('experienceBusy'), false);
});

test('deletion keeps mutation controls disabled until its authoritative refresh completes', async () => {
  const refresh = deferred();
  const calls = [];
  const lesson = lessonRecord();
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    if (options.method === 'DELETE') return jsonResponse({ deleted: true, lesson_id: 'lesson-1' });
    return refresh.promise;
  });
  harness.context.window.confirm = () => true;
  seedExperience(harness);
  const deleting = harness.context.deleteExperience('lesson', lesson);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(harness.evaluate('experienceBusy'), true);
  assert.equal(harness.evaluate('experienceLessons.length'), 0);
  await harness.context.deleteExperience('feedback', feedbackRecord());
  await harness.context.experienceMutation('/api/experience/feedback/feedback-1/reflect', 'POST', {}, 'Reflected');
  assert.equal(calls.filter(call => call.options.method).length, 1);
  refresh.resolve(jsonResponse({ feedback: [feedbackRecord()], lessons: [] }));
  await deleting;
  assert.equal(harness.evaluate('experienceBusy'), false);
});

test('deletion invalidates earlier list requests so stale results cannot restore removed data', async () => {
  const earlier = deferred();
  let gets = 0;
  const harness = createHarness(async (_url, options) => {
    if (options.method === 'DELETE') return jsonResponse({ deleted: true, feedback_id: 'feedback-1', deleted_lesson_ids: ['lesson-1'] });
    gets++;
    return gets <= 2 ? earlier.promise : jsonResponse({ feedback: [], lessons: [] });
  });
  harness.context.window.confirm = () => true;
  seedExperience(harness);
  const loading = harness.context.refreshExperience();
  await harness.context.deleteExperience('feedback', feedbackRecord());
  earlier.resolve(jsonResponse({ feedback: [feedbackRecord()], lessons: [lessonRecord()] }));
  await loading;
  assert.equal(harness.evaluate('experienceFeedback.size'), 0);
  assert.equal(harness.evaluate('experienceLessons.length'), 0);
  assert.match(harness.document.getElementById('experience-status').textContent, /deleted/i);
});

test('limit done without an answer exposes saved outcome feedback while retaining its failure status', async () => {
  for (const reason of ['budget', 'budget: completion reserve', 'max_steps', 'max_tokens', 'llm_output_truncated']) {
    const diagnostic = 'The run stopped before completing the task: ' + reason;
    const harness = createHarness(async () => doneStream({
      success: false, stop_reason: reason, steps: 5, tokens: 40,
      assistant_message_id: 'outcome-1', feedback_message: diagnostic,
    }));
    await harness.context.run('Long task');
    const messages = harness.evaluate("visibleMessages.filter(item => item.role === 'assistant')");
    assert.equal(messages.length, 1);
    assert.equal(messages[0].content, diagnostic);
    const widgets = harness.evaluate('[...feedbackWidgets]');
    assert.equal(widgets.length, 1);
    assert.equal(widgets[0].messageId, 'outcome-1');
    assert.equal(widgets[0].root.querySelectorAll('button')[0].disabled, false);
    assert.ok(widgets[0].answer.classList.contains('run-outcome'));
    assert.match(widgets[0].answer.querySelector('.label').textContent, /Incomplete/);
    assert.equal(harness.document.getElementById('metric-status').textContent, 'Run limit reached');
    assert.equal(harness.document.getElementById('metric-status').getAttribute('data-state'), 'waiting');
    assert.match(harness.document.getElementById('trace').textContent, /Run limit reached/);
  }
});

test('limit eligibility recognizes only exact supported reasons and the budget colon prefix', () => {
  const harness = createHarness();
  for (const reason of ['budget', 'budget:', 'budget: reserve exhausted', 'max_steps', 'max_tokens', 'llm_output_truncated']) {
    assert.equal(harness.context.isLimitStopReason(reason), true, reason);
  }
  for (const reason of ['budgeted_limit', 'budget_exceeded', 'budget-limit', 'max_steps_extra', 'other max_steps', 'cancelled', '', null, 123]) {
    assert.equal(harness.context.isLimitStopReason(reason), false, String(reason));
  }
});

test('a limit diagnostic replaces an earlier answer card once without giving its ID to partial text', () => {
  const harness = createHarness();
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'answer', { text: 'Unverified partial content' });
  const outcome = { success: false, stop_reason: 'max_steps', assistant_message_id: 'outcome-1', feedback_message: 'Task incomplete: maximum steps reached.' };
  harness.context.handleStreamEvent(run, 'done', outcome);
  harness.context.handleStreamEvent(run, 'done', outcome);
  const messages = harness.evaluate("visibleMessages.filter(item => item.role === 'assistant')");
  assert.equal(messages.length, 1);
  assert.equal(messages[0].content, outcome.feedback_message);
  assert.equal(harness.evaluate('feedbackWidgets.size'), 1);
  assert.equal(harness.evaluate('[...feedbackWidgets][0].messageId'), 'outcome-1');
  assert.doesNotMatch(harness.document.getElementById('trace').textContent, /Unverified partial content/);
  assert.equal(run.summary.success, false);
  harness.context.stop();
});

test('HTTP resume limits render the saved diagnostic instead of an answer fallback or thought', async () => {
  const diagnostic = 'Execution incomplete: the budget was exhausted.';
  const harness = createHarness(async url => jsonResponse(url.includes('/api/conversations/') ? { messages: [] } : {
    success: false, stop_reason: 'budget', answer: 'Private intermediate reasoning fallback',
    feedback_message: diagnostic, assistant_message_id: 'resumed-outcome', conversation_id: 'saved-conversation',
  }));
  seedUnfinished(harness);
  await harness.context.recoverUnfinished('saved-run');
  const messages = harness.evaluate("visibleMessages.filter(item => item.role === 'assistant')");
  assert.equal(messages.length, 1);
  assert.equal(messages[0].content, diagnostic);
  assert.equal(harness.evaluate('[...feedbackWidgets][0].messageId'), 'resumed-outcome');
  assert.doesNotMatch(harness.document.getElementById('trace').textContent, /Private intermediate/);
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Run limit reached');
});

test('history enables only explicitly eligible linked limit outcomes and keeps them visually incomplete', async () => {
  const valid = { role: 'assistant', content: 'Saved incomplete result', id: 'outcome-1', completed: false, feedback_eligible: true, message_kind: 'run_outcome', stop_reason: 'max_steps', in_reply_to: 'question-1' };
  const history = [valid,
    { ...valid, id: 'arbitrary-partial', feedback_eligible: false },
    { ...valid, id: 'wrong-kind', message_kind: 'answer' },
    { ...valid, id: 'wrong-reason', stop_reason: 'cancelled' },
    { ...valid, id: 'no-link', in_reply_to: '' },
    { ...valid, id: 'missing-completion', completed: undefined },
    { ...valid, id: 'contradictory-completion', completed: true },
    { ...valid, id: 'truthy-instead-of-flag', feedback_eligible: 'true' },
    { ...valid, id: 'unknown-budget-prefix', stop_reason: 'budgeted_limit' },
  ];
  const harness = createHarness(async () => jsonResponse({ messages: history }));
  await harness.context.selectConversation('saved');
  const widgets = harness.evaluate('[...feedbackWidgets]');
  assert.equal(widgets[0].messageId, 'outcome-1');
  assert.ok(widgets[0].answer.classList.contains('run-outcome'));
  assert.match(widgets[0].answer.textContent, /max_steps/);
  assert.equal(widgets[0].root.querySelectorAll('button')[0].disabled, false);
  for (const widget of widgets.slice(1)) {
    assert.equal(widget.messageId, null);
    assert.ok(widget.root.querySelectorAll('button').every(button => button.disabled));
  }
});

test('completed history feedback requires a finished stop reason or a truly absent legacy reason', async () => {
  const base = { role: 'assistant', content: 'Saved answer', completed: true, in_reply_to: 'question-1' };
  const messages = [
    { ...base, id: 'legacy-completed' },
    { ...base, id: 'finished', stop_reason: 'finished' },
    ...['cancelled', 'budget', 'budget: reserve', 'max_steps', 'max_tokens', 'llm_output_truncated', '', null].map((reason, index) => ({ ...base, id: 'conflict-' + index, stop_reason: reason })),
  ];
  const harness = createHarness(async () => jsonResponse({ messages }));
  await harness.context.selectConversation('saved');
  const widgets = harness.evaluate('[...feedbackWidgets]');
  assert.equal(widgets[0].messageId, 'legacy-completed');
  assert.equal(widgets[1].messageId, 'finished');
  for (const widget of widgets.slice(2)) {
    assert.equal(widget.messageId, null);
    assert.ok(widget.root.querySelectorAll('button').every(button => button.disabled));
  }
});

test('an incomplete done cannot authorize partial feedback without both a saved ID and limit diagnostic', () => {
  for (const extra of [
    { assistant_message_id: 'partial-id' },
    { feedback_message: 'Missing persistence' },
    { assistant_message_id: 'partial-id', feedback_message: '' },
    { assistant_message_id: 'partial-id', feedback_message: 'Not a limit', stop_reason: 'cancelled' },
    { assistant_message_id: 'partial-id', feedback_message: 'Unrecognized limit label', stop_reason: 'budgeted_limit' },
  ]) {
    const harness = createHarness();
    const run = harness.context.beginRunContext();
    harness.context.handleStreamEvent(run, 'answer', { text: 'Partial content' });
    harness.context.handleStreamEvent(run, 'done', { success: false, stop_reason: 'max_steps', ...extra });
    const widgets = harness.evaluate('[...feedbackWidgets]');
    assert.ok(widgets.every(widget => widget.messageId === null));
    assert.ok(widgets.every(widget => widget.root.querySelectorAll('button')[0].disabled));
    harness.context.stop();
  }
});

test('limit feedback shows its stop reason and cannot be reviewed as a successful published lesson', () => {
  const harness = createHarness();
  seedExperience(harness, [lessonRecord({ verification: { verdict: 'PASS' } })], [feedbackRecord({ stop_reason: 'llm_output_truncated', source_complete: false })]);
  const body = harness.document.getElementById('experience-body');
  assert.match(body.textContent, /llm_output_truncated/);
  assert.match(body.textContent, /Incomplete execution/);
  assert.match(body.textContent, /unverified draft/);
  assert.equal(experienceButton(harness, 'Record PASS').disabled, true);
  assert.equal(experienceButton(harness, 'Publish reviewed lesson').disabled, true);
  assert.equal(experienceButton(harness, 'Reflect into draft').disabled, false);
});

test('late limit outcomes cannot appear after disconnection or in another account', () => {
  for (const changeAccount of [false, true]) {
    const harness = createHarness();
    const old = harness.context.beginRunContext();
    if (changeAccount) harness.context.showLogin();
    else harness.context.stop();
    harness.context.handleStreamEvent(old, 'done', { success: false, stop_reason: 'max_steps', assistant_message_id: 'old-outcome', feedback_message: 'Private old result' });
    assert.equal(harness.evaluate('feedbackWidgets.size'), 0);
    assert.doesNotMatch(harness.document.getElementById('trace').textContent, /Private old result/);
  }
});

test('persisted limit diagnostics stay literal and their votes use only the diagnostic ID', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    const payload = JSON.parse(options.body);
    return jsonResponse({ feedback: feedbackRecord({ ...payload, assistant_message_id: 'limit-id', revision: calls.length, stop_reason: 'max_steps', source_complete: false }) });
  });
  harness.context.cacheFeedback([]);
  const run = harness.context.beginRunContext();
  const diagnostic = '<img src=x onerror=alert(1)> execution incomplete';
  harness.context.handleStreamEvent(run, 'done', { success: false, stop_reason: 'max_steps', assistant_message_id: 'limit-id', feedback_message: diagnostic });
  const widget = harness.evaluate('[...feedbackWidgets][0]');
  assert.equal(widget.answer.querySelector('.answer-body').textContent, diagnostic);
  assert.equal(widget.answer.querySelectorAll('img').length, 0);
  assert.match(widget.answer.querySelector('.answer-body').innerHTML, /&lt;img/);
  await harness.context.saveFeedback(widget, 'down');
  await harness.context.saveFeedback(widget, 'up');
  await harness.context.saveFeedback(widget, 'withdrawn');
  assert.equal(calls.length, 3);
  assert.ok(calls.every(call => call.url.endsWith('/messages/limit-id/feedback') && call.options.method === 'PUT'));
  assert.deepEqual(calls.map(call => JSON.parse(call.options.body).expected_revision), [0, 1, 2]);
  assert.equal(widget.root.querySelectorAll('button').find(button => button.textContent === 'Withdraw').disabled, true);
  assert.equal(run.summary.success, false);
  harness.context.stop();
});

test('a limit HTTP fallback is not displayed when no saved diagnostic was returned', async () => {
  const harness = createHarness(async url => jsonResponse(url.includes('/api/conversations/') ? { messages: [] } : {
    success: false, stop_reason: 'llm_output_truncated', answer: 'Intermediate reasoning, not a final answer',
    conversation_id: 'saved-conversation', assistant_message_id: null, feedback_message: '',
  }));
  seedUnfinished(harness);
  await harness.context.recoverUnfinished('saved-run');
  assert.equal(harness.evaluate('feedbackWidgets.size'), 0);
  assert.equal(harness.evaluate("visibleMessages.filter(message => message.role === 'assistant').length"), 0);
  assert.doesNotMatch(harness.document.getElementById('trace').textContent, /Intermediate reasoning/);
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Run limit reached');
});

test('feedback waits for a persisted assistant ID and never attaches to an unfinished answer', () => {
  const harness = createHarness();
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'answer', { text: 'Answer' });
  const before = run.answerElement.querySelector('.feedback-actions');
  assert.ok(before.querySelectorAll('button').every(button => button.disabled));
  harness.context.handleStreamEvent(run, 'done', { success: true, stop_reason: 'finished', assistant_message_id: 'persisted-1' });
  const widget = harness.evaluate('[...feedbackWidgets][0]');
  assert.equal(widget.messageId, 'persisted-1');
  assert.equal(widget.root.querySelectorAll('button')[0].disabled, false);
  harness.context.stop();
  const unfinished = harness.context.addMessage('assistant', 'Partial answer');
  assert.ok(unfinished.querySelector('.feedback-actions').querySelectorAll('button').every(button => button.disabled));
});

test('historical assistant IDs enable feedback while legacy unpersisted rows stay disabled', async () => {
  const harness = createHarness(async () => jsonResponse({ messages: [
    { role: 'user', content: 'Question', message_id: 'question-1' },
    { role: 'assistant', content: 'Saved answer', id: 'answer-1', completed: true, in_reply_to: 'question-1' },
    { role: 'assistant', content: 'Legacy answer without ID' },
  ] }));
  await harness.context.selectConversation('history');
  const widgets = harness.evaluate('[...feedbackWidgets]');
  assert.equal(widgets.length, 2);
  assert.equal(widgets[0].messageId, 'answer-1');
  assert.equal(widgets[0].root.querySelectorAll('button')[0].disabled, false);
  assert.equal(widgets[1].root.querySelectorAll('button')[0].disabled, true);
});

test('saved legacy or partial history IDs cannot enable feedback without completion and question linkage', async () => {
  const harness = createHarness(async () => jsonResponse({ messages: [
    { role: 'assistant', content: 'Legacy', id: 'legacy-id' },
    { role: 'assistant', content: 'Partial', id: 'partial-id', completed: false, in_reply_to: 'question-1' },
    { role: 'assistant', content: 'Unlinked', id: 'unlinked-id', completed: true },
    { role: 'assistant', content: 'Invalid link', id: 'invalid-id', completed: true, in_reply_to: 7 },
  ] }));
  await harness.context.selectConversation('legacy');
  const widgets = harness.evaluate('[...feedbackWidgets]');
  assert.equal(widgets.length, 4);
  for (const widget of widgets) {
    assert.equal(widget.messageId, null);
    assert.ok(widget.root.querySelectorAll('button').every(button => button.disabled));
    await harness.context.saveFeedback(widget, 'down');
  }
  assert.equal(harness.evaluate('experienceFeedback.size'), 0);
});

test('a vote loads its current revision and saves only once with account-bound headers', async () => {
  const saved = deferred();
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    return options.method === 'PUT' ? saved.promise : jsonResponse({ feedback: [feedbackRecord({ revision: 4 })] });
  });
  harness.evaluate("authUser = {user_id:'alice'}");
  harness.context.addMessage('assistant', 'Saved answer', { message_id: 'answer-1', completed: true, in_reply_to: 'question-1' });
  const widget = harness.evaluate('[...feedbackWidgets][0]');
  widget.reason.value = 'New reason';
  widget.correction.value = '{"ok":true}';
  const writing = harness.context.saveFeedback(widget, 'up');
  await new Promise(resolve => setImmediate(resolve));
  await harness.context.saveFeedback(widget, 'down');
  assert.equal(calls.length, 2);
  assert.match(calls[1].url, /\/api\/conversations\/current\/messages\/answer-1\/feedback$/);
  assert.deepEqual(JSON.parse(calls[1].options.body), { vote: 'up', reason: 'New reason', correction: '{"ok":true}', expected_revision: 4 });
  assert.equal(calls[1].options.headers['X-Account-ID'], 'alice');
  assert.ok(calls.every(call => !call.url.includes('/reflect')));
  saved.resolve(jsonResponse({ feedback: feedbackRecord({ vote: 'up', revision: 5 }) }));
  await writing;
  assert.equal(harness.evaluate("experienceFeedback.get('answer-1').revision"), 5);
  assert.equal(widget.root.querySelectorAll('button')[0].getAttribute('aria-pressed'), 'true');
});

test('withdrawal uses the known revision and clears next-task experience selection', async () => {
  let payload;
  const harness = createHarness(async (_url, options) => {
    payload = JSON.parse(options.body);
    return jsonResponse({ feedback: feedbackRecord({ vote: 'withdrawn', revision: 2 }) });
  });
  harness.context.cacheFeedback([feedbackRecord()]);
  harness.context.addMessage('assistant', 'Answer', { message_id: 'answer-1', completed: true, in_reply_to: 'question-1' });
  harness.context.selectExperienceLesson(lessonRecord({ status: 'published' }), true);
  const widget = harness.evaluate('[...feedbackWidgets][0]');
  await harness.context.saveFeedback(widget, 'withdrawn');
  assert.equal(payload.expected_revision, 1);
  assert.equal(payload.vote, 'withdrawn');
  assert.equal(harness.evaluate('selectedLessons.size'), 0);
  assert.equal(widget.root.querySelectorAll('button').find(button => button.textContent === 'Withdraw').disabled, true);
});

test('a delayed feedback write cannot populate another account or conversation', async () => {
  for (const changeAccount of [true, false]) {
    const pending = deferred();
    let writeSignal;
    const harness = createHarness(async (url, options) => {
      if (options.method === 'PUT') { writeSignal = options.signal; return pending.promise; }
      return jsonResponse({ messages: [] });
    });
    harness.context.cacheFeedback([]);
    harness.context.addMessage('assistant', 'Private answer', { message_id: 'answer-1', completed: true, in_reply_to: 'question-1' });
    const writing = harness.context.saveFeedback(harness.evaluate('[...feedbackWidgets][0]'), 'down');
    if (changeAccount) harness.context.showLogin();
    else await harness.context.selectConversation('other');
    pending.resolve(jsonResponse({ feedback: feedbackRecord({ correction: 'Private correction' }) }));
    await writing;
    assert.equal(writeSignal.aborted, true);
    assert.equal(harness.evaluate('experienceFeedback.size'), 0);
    assert.equal(harness.evaluate('experienceBusy'), false);
    assert.doesNotMatch(harness.document.getElementById('experience-body').textContent, /Private/);
  }
});

test('experience renders source evidence and lesson reports as literal text and only reflects on request', async () => {
  const calls = [];
  const attack = '<img src=x onerror=alert(1)>';
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    return jsonResponse({ lesson: lessonRecord() });
  });
  seedExperience(harness, [lessonRecord({ content: attack, verification: { verdict: 'UNVERIFIED', note: attack } })], [feedbackRecord({ answer: attack, source_complete: false })]);
  assert.equal(calls.length, 0);
  const body = harness.document.getElementById('experience-body');
  assert.equal(body.querySelectorAll('img').length, 0);
  assert.match(body.textContent, /incomplete or truncated/);
  assert.equal(experienceInput(harness, 'Lesson content').value, attack);
  assert.equal(experienceButton(harness, 'Publish reviewed lesson').disabled, true);
  experienceButton(harness, 'Reflect into draft').dispatchEvent({ type: 'click' });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /\/feedback\/feedback-1\/reflect$/);
  assert.equal(harness.evaluate('experienceLessons[0].status'), 'draft');
});

test('manual PASS needs explicit source and scope confirmations, then remains separate from publication', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    return jsonResponse({ lesson: lessonRecord({ version: 2, verification: { verdict: 'PASS' } }) });
  });
  seedExperience(harness);
  experienceButton(harness, 'Record PASS').dispatchEvent({ type: 'click' });
  assert.equal(calls.length, 0);
  experienceInput(harness, 'Verification evidence / note').value = 'Checked the original request and applicable scope.';
  experienceInput(harness, 'I checked the source').checked = true;
  experienceInput(harness, 'I checked that the conditions').checked = true;
  experienceButton(harness, 'Record PASS').dispatchEvent({ type: 'click' });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(calls.length, 1);
  const verification = JSON.parse(calls[0].options.body);
  assert.equal(verification.mode, 'manual');
  assert.equal(verification.verdict, 'PASS');
  assert.equal(verification.confirm_source, true);
  assert.equal(verification.confirm_scope, true);
  assert.equal(harness.evaluate('experienceLessons[0].status'), 'draft');
  experienceButton(harness, 'Publish reviewed lesson').dispatchEvent({ type: 'click' });
  assert.equal(calls.length, 1);
  experienceInput(harness, 'Publication review note').value = 'Approved for JSON-only requests.';
  experienceButton(harness, 'Publish reviewed lesson').dispatchEvent({ type: 'click' });
  await new Promise(resolve => setImmediate(resolve));
  assert.match(calls[1].url, /\/publish$/);
  assert.equal(JSON.parse(calls[1].options.body).expected_version, 2);
});

test('unsaved draft edits cannot be verified or published under an older version', () => {
  const harness = createHarness();
  seedExperience(harness, [lessonRecord({ verification: { verdict: 'PASS' } })]);
  experienceInput(harness, 'Lesson content').value = 'A different claim';
  experienceInput(harness, 'Publication review note').value = 'Approve';
  experienceButton(harness, 'Publish reviewed lesson').dispatchEvent({ type: 'click' });
  assert.match(harness.document.getElementById('experience-status').textContent, /Save the changed draft first/);
});

test('JSON verification stays UNVERIFIED and draft edits send versioned fields only', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    return jsonResponse({ lesson: lessonRecord({ version: 2 }) });
  });
  seedExperience(harness);
  experienceButton(harness, 'Check original JSON').dispatchEvent({ type: 'click' });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(JSON.parse(calls[0].options.body).mode, 'json');
  assert.equal(JSON.parse(calls[0].options.body).verdict, 'UNVERIFIED');
  assert.equal(experienceButton(harness, 'Publish reviewed lesson').disabled, true);
  experienceInput(harness, 'Lesson content').value = 'Revised lesson';
  experienceButton(harness, 'Save draft').dispatchEvent({ type: 'click' });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(calls[1].options.method, 'PATCH');
  assert.equal(JSON.parse(calls[1].options.body).expected_version, 2);
  assert.equal(JSON.parse(calls[1].options.body).content, 'Revised lesson');
});

test('selected published lessons are bounded, same-scenario, explicit and consumed by one stream', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return doneStream(); });
  harness.context.selectExperienceLesson(lessonRecord(), true);
  assert.equal(harness.evaluate('selectedLessons.size'), 0);
  for (let index = 1; index <= 4; index++) harness.context.selectExperienceLesson(lessonRecord({ lesson_id: 'lesson-' + index, status: 'published' }), true);
  harness.context.selectExperienceLesson(lessonRecord({ lesson_id: 'different', status: 'published', scenario: 'other' }), true);
  assert.equal(harness.evaluate('selectedLessons.size'), 3);
  await harness.context.run('Return JSON');
  const first = new URL(calls[0].url);
  assert.equal(first.searchParams.get('lesson_ids'), 'lesson-1,lesson-2,lesson-3');
  assert.equal(first.searchParams.get('lesson_scenario'), 'json_output');
  assert.deepEqual(JSON.parse(first.searchParams.get('lesson_versions')), { 'lesson-1': 1, 'lesson-2': 1, 'lesson-3': 1 });
  assert.equal(harness.evaluate('selectedLessons.size'), 0);
  await harness.context.run('Unrelated task');
  assert.equal(new URL(calls[1].url).searchParams.has('lesson_ids'), false);
});

test('closing the experience panel or switching accounts discards delayed private lists', async () => {
  for (const action of ['close', 'account']) {
    const pending = deferred();
    const harness = createHarness(() => pending.promise);
    harness.context.toggleExperience(true);
    if (action === 'close') harness.context.toggleExperience(false);
    else harness.context.showLogin();
    pending.resolve(jsonResponse({ feedback: [feedbackRecord({ reason: 'Private old feedback' })], lessons: [lessonRecord()] }));
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(harness.document.getElementById('experience-panel').hidden, true);
    assert.doesNotMatch(harness.document.getElementById('experience-body').textContent, /Private old feedback/);
  }
});

test('stale lesson updates show server errors without replacing the reviewed draft', async () => {
  const harness = createHarness(async () => ({ ok: false, status: 409, json: async () => ({ detail: 'Source feedback changed' }) }));
  seedExperience(harness);
  await harness.context.experienceMutation('/api/experience/lessons/lesson-1/publish', 'POST', { expected_version: 1 }, 'Published');
  assert.match(harness.document.getElementById('experience-status').textContent, /Source feedback changed/);
  assert.equal(harness.evaluate('experienceLessons[0].status'), 'draft');
  assert.equal(harness.evaluate('experienceBusy'), false);
});

test('detached lesson controls cannot mutate a different account after switching', () => {
  const harness = createHarness();
  seedExperience(harness);
  const oldReflect = experienceButton(harness, 'Reflect into draft');
  harness.context.showLogin();
  oldReflect.dispatchEvent({ type: 'click' });
  assert.equal(harness.evaluate('experienceBusy'), false);
});

test('changing a vote after reload preserves existing notes unless the user edits them', async () => {
  const writes = [];
  const harness = createHarness(async (_url, options) => {
    if (options.method === 'PUT') {
      const payload = JSON.parse(options.body);
      writes.push(payload);
      return jsonResponse({ feedback: feedbackRecord({ ...payload, revision: writes.length + 1 }) });
    }
    return jsonResponse({ feedback: [feedbackRecord()] });
  });
  harness.context.addMessage('assistant', 'Answer', { message_id: 'answer-1', completed: true, in_reply_to: 'question-1' });
  const widget = harness.evaluate('[...feedbackWidgets][0]');
  await harness.context.saveFeedback(widget, 'up');
  assert.equal(writes[0].reason, 'Wrong format');
  assert.equal(writes[0].correction, 'Return JSON only');
  widget.reason.value = '';
  widget.correction.value = '';
  await harness.context.saveFeedback(widget, 'up');
  assert.equal(writes[1].reason, '');
  assert.equal(writes[1].correction, '');
});

test('a draft without its current source cannot be verified or published from another conversation', () => {
  const harness = createHarness();
  seedExperience(harness, [lessonRecord({ verification: { verdict: 'PASS' } })], []);
  experienceInput(harness, 'Publication review note').value = 'Approve';
  assert.equal(experienceButton(harness, 'Publish reviewed lesson').disabled, true);
  assert.equal(experienceButton(harness, 'Check original JSON').disabled, true);
  experienceButton(harness, 'Publish reviewed lesson').dispatchEvent({ type: 'click' });
  assert.match(harness.document.getElementById('experience-body').textContent, /Source feedback is not current/);
  experienceButton(harness, 'Check original JSON').dispatchEvent({ type: 'click' });
  assert.equal(harness.evaluate('experienceBusy'), false);
});

test('a source feedback revision mismatch disables all draft review actions', () => {
  const harness = createHarness();
  seedExperience(harness, [lessonRecord({ verification: { verdict: 'PASS' } })], [feedbackRecord({ revision: 2 })]);
  for (const label of ['Check original JSON', 'Record PASS', 'Record FAIL', 'Record UNVERIFIED', 'Publish reviewed lesson']) {
    assert.equal(experienceButton(harness, label).disabled, true);
  }
});

test('a newer experience refresh wins and a changed published version clears selection', async () => {
  const oldFeedback = deferred();
  const oldLessons = deferred();
  let count = 0;
  const harness = createHarness(async () => {
    count++;
    if (count === 1) return oldFeedback.promise;
    if (count === 2) return oldLessons.promise;
    if (count === 3) return jsonResponse({ feedback: [feedbackRecord({ reason: 'Current evidence' })] });
    return jsonResponse({ lessons: [lessonRecord({ status: 'published', version: 2 })] });
  });
  harness.context.selectExperienceLesson(lessonRecord({ status: 'published' }), true);
  harness.context.toggleExperience(true);
  await harness.context.refreshExperience();
  oldFeedback.resolve(jsonResponse({ feedback: [feedbackRecord({ reason: 'Outdated private evidence' })] }));
  oldLessons.resolve(jsonResponse({ lessons: [lessonRecord({ status: 'published' })] }));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(harness.evaluate('selectedLessons.size'), 0);
  assert.match(harness.document.getElementById('experience-body').textContent, /Current evidence/);
  assert.doesNotMatch(harness.document.getElementById('experience-body').textContent, /Outdated/);
});

test('retiring a lesson removes its selection and late lesson mutations cannot cross accounts', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    return jsonResponse({ lesson: lessonRecord({ status: 'retired', version: 2 }) });
  });
  seedExperience(harness, [lessonRecord({ status: 'published' })]);
  harness.context.selectExperienceLesson(lessonRecord({ status: 'published' }), true);
  experienceButton(harness, 'Retire lesson').dispatchEvent({ type: 'click' });
  await new Promise(resolve => setImmediate(resolve));
  assert.match(calls[0].url, /\/retire$/);
  assert.equal(harness.evaluate('selectedLessons.size'), 0);
  assert.equal(harness.evaluate('experienceLessons[0].status'), 'retired');
  const pending = deferred();
  const other = createHarness(() => pending.promise);
  seedExperience(other);
  const mutation = other.context.experienceMutation('/api/experience/feedback/feedback-1/reflect', 'POST', {}, 'Done');
  other.context.showLogin();
  pending.resolve(jsonResponse({ lesson: lessonRecord({ content: 'Old account private lesson' }) }));
  await mutation;
  assert.equal(other.evaluate('experienceLessons.length'), 0);
  assert.doesNotMatch(other.document.getElementById('experience-body').textContent, /private lesson/);
});

test('HTTP resume results bind their persisted assistant ID to the rendered answer', async () => {
  const harness = createHarness(async url => jsonResponse(url.includes('/api/conversations/') ? { messages: [] } : {
    success: true, stop_reason: 'finished', answer: 'Recovered answer', conversation_id: 'saved-conversation', assistant_message_id: 'recovered-answer',
  }));
  seedUnfinished(harness);
  await harness.context.recoverUnfinished('saved-run');
  assert.equal(harness.evaluate('[...feedbackWidgets][0].messageId'), 'recovered-answer');
  assert.equal(harness.evaluate('[...feedbackWidgets][0].root.querySelectorAll("button")[0].disabled'), false);
});

test('account switch discards late private JSON and clears visible user data', async () => {
  const late = deferred();
  const harness = createHarness(async () => ({ ok: true, status: 200, json: () => late.promise }));
  harness.evaluate("authEnabled = true; authUser = {user_id: 'alice', username: 'alice'}");
  harness.document.getElementById('task').value = 'Alice private draft';
  queueFiles(harness, [attachmentFile('alice-private.pdf')]);
  const response = await harness.context.apiFetch('/api/memory');
  const reading = response.json();
  harness.context.showLogin('Account changed');
  late.resolve({ records: ['Alice private memory'] });
  await assert.rejects(reading, /Account changed/);
  assert.equal(harness.document.getElementById('task').value, '');
  assert.equal(harness.evaluate('pendingAttachments.length'), 0);
  assert.equal(harness.evaluate('conversations.length'), 0);
  assert.equal(harness.document.getElementById('auth-panel').hidden, false);
});

test('authenticated requests bind the expected account without exposing the session cookie to JavaScript', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push(options);
    return { ok: true, status: 200, json: async () => ({}) };
  });
  harness.evaluate("authEnabled = true; authUser = {user_id: 'alice', username: 'alice'}");
  await harness.context.apiFetch('/api/stream?task=test');
  assert.equal(calls[0].headers['X-Account-ID'], 'alice');
  assert.equal(calls[0].headers['X-Requested-With'], 'AgentPlayground');
  assert.equal(calls[0].credentials, 'same-origin');
  assert.equal(calls[0].headers.Authorization, undefined);
});

test('conversation metadata storage is scoped to each signed-in user', () => {
  const harness = createHarness();
  harness.evaluate("CONV_STORAGE_KEY = 'playground.conversations.alice'");
  harness.context.saveConversations();
  harness.evaluate("CONV_STORAGE_KEY = 'playground.conversations.bob'");
  assert.equal(harness.context.loadConversations().length, 0);
  harness.evaluate("CONV_STORAGE_KEY = 'playground.conversations.alice'");
  assert.equal(harness.context.loadConversations().length, 1);
});

function attachmentFile(name = 'report.pdf', type = 'application/pdf', content = 'document bytes') {
  return new (require('node:buffer').File)([content], name, { type });
}
function queueFiles(harness, files) {
  const input = { files, value: 'local-selection' };
  harness.context.queueAttachments(input);
  assert.equal(input.value, '');
}

test('PDF and image selections stay local until Send, and removal does not upload', async () => {
  const calls = [];
  const harness = createHarness(async (...args) => { calls.push(args); return doneStream(); });
  harness.document.getElementById('task').value = 'Review these';
  queueFiles(harness, [attachmentFile(), attachmentFile('scan.png', 'image/png')]);
  assert.equal(calls.length, 0);
  assert.equal(harness.evaluate('pendingAttachments.length'), 2);
  assert.match(harness.document.getElementById('pending-attachments').textContent, /report.pdf.*scan.png/);
  assert.equal(harness.document.getElementById('task').value, 'Review these');
  harness.document.getElementById('pending-attachments').querySelector('button').dispatchEvent({ type: 'click' });
  assert.equal(harness.evaluate('pendingAttachments.length'), 1);
  assert.equal(harness.evaluate('pendingAttachments[0].name'), 'scan.png');
  assert.equal(calls.length, 0);
  assert.equal(harness.storage.size, 0);
});

test('Send transmits message and PDF/image bytes in one multipart POST without setting its boundary', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return doneStream(); });
  queueFiles(harness, [attachmentFile(), attachmentFile('scan.jpg', 'image/jpeg', 'image bytes')]);
  harness.document.getElementById('task').value = 'Compare these files';
  await harness.context.run();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, 'http://playground.test/api/stream');
  const options = calls[0].options;
  assert.equal(options.method, 'POST');
  assert.equal(options.headers['Content-Type'], undefined);
  assert.equal(options.headers['X-Requested-With'], 'AgentPlayground');
  assert.equal(options.body.get('task'), 'Compare these files');
  assert.equal(options.body.get('conversation_id'), 'current');
  const files = options.body.getAll('files');
  assert.deepEqual(files.map(file => file.name), ['report.pdf', 'scan.jpg']);
  assert.equal(await files[0].text(), 'document bytes');
  assert.equal(await files[1].text(), 'image bytes');
  assert.equal(harness.evaluate('pendingAttachments.length'), 0);
});

test('attachments-only messages use the review prompt and preserve selected lessons in multipart fields', async () => {
  let options;
  const harness = createHarness(async (_url, value) => { options = value; return doneStream(); });
  harness.evaluate("lessonSelection = () => ({ lesson_ids: ['lesson-1'], lesson_scenario: 'review', lesson_versions: {'lesson-1': 2} })");
  queueFiles(harness, [attachmentFile()]);
  await harness.context.run();
  assert.equal(options.body.get('task'), 'Please review the attached files.');
  assert.equal(options.body.get('lesson_ids'), 'lesson-1');
  assert.equal(options.body.get('lesson_scenario'), 'review');
  assert.deepEqual(JSON.parse(options.body.get('lesson_versions')), { 'lesson-1': 2 });
});

test('file limits reject the whole new selection while keeping the existing queue', () => {
  const harness = createHarness();
  queueFiles(harness, [attachmentFile()]);
  for (const files of [
    [attachmentFile('unsafe.html', 'text/html')],
    [attachmentFile('wrong.pdf', 'image/png')],
    [{ name: 'empty.pdf', type: 'application/pdf', size: 0 }],
    [{ name: 'large.pdf', type: 'application/pdf', size: 20 * 1024 * 1024 + 1 }],
    Array.from({ length: 4 }, (_, index) => attachmentFile(`file-${index}.pdf`)),
    [{ name: 'a.pdf', type: 'application/pdf', size: 20 * 1024 * 1024 }, { name: 'b.pdf', type: 'application/pdf', size: 20 * 1024 * 1024 }],
  ]) {
    queueFiles(harness, files);
    assert.equal(harness.evaluate('pendingAttachments.length'), 1);
  }
  assert.match(harness.document.getElementById('attachment-status').textContent, /40 MiB/);
  queueFiles(harness, [attachmentFile('SCAN.PDF', '')]);
  assert.equal(harness.evaluate('pendingAttachments.length'), 2);
});

test('prototype property names cannot bypass the attachment extension allowlist', () => {
  const harness = createHarness();
  for (const name of ['report.__proto__', 'report.constructor']) {
    queueFiles(harness, [attachmentFile(name, '')]);
    assert.equal(harness.evaluate('pendingAttachments.length'), 0);
    assert.match(harness.document.getElementById('attachment-status').textContent, /Choose PDF/);
  }
});

test('unaccepted upload failure keeps files and the message for a retry', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    return calls.length === 1 ? { ok: false, status: 503, json: async () => ({ detail: 'Retry later' }) } : doneStream();
  });
  queueFiles(harness, [attachmentFile()]);
  harness.document.getElementById('task').value = 'Review the PDF';
  await harness.context.run();
  assert.equal(harness.evaluate('pendingAttachments.length'), 1);
  assert.equal(harness.document.getElementById('task').value, 'Review the PDF');
  assert.match(harness.document.getElementById('attachment-status').textContent, /still queued/);
  assert.equal(harness.document.getElementById('btn-attach').disabled, false);
  await harness.context.run();
  assert.equal(calls.length, 2);
  assert.equal(calls[1].options.body.get('task'), 'Review the PDF');
  assert.equal(calls[1].options.body.getAll('files')[0].name, 'report.pdf');
  assert.equal(harness.evaluate('pendingAttachments.length'), 0);
});

test('upload failure preserves new draft edits made while awaiting the server', async () => {
  const response = deferred();
  const harness = createHarness(() => response.promise);
  queueFiles(harness, [attachmentFile()]);
  const sending = harness.context.run('Original task');
  harness.document.getElementById('task').value = 'New draft';
  response.reject(new Error('Network unavailable'));
  await sending;
  assert.equal(harness.document.getElementById('task').value, 'New draft');
  assert.equal(harness.evaluate('pendingAttachments.length'), 1);
});

test('pending uploads are snapshotted and cannot trigger duplicate sends or additions', async () => {
  const response = deferred();
  const calls = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return response.promise; });
  queueFiles(harness, [attachmentFile()]);
  const sending = harness.context.run('Review');
  assert.equal(harness.document.getElementById('btn-attach').disabled, true);
  assert.equal(harness.document.getElementById('pending-attachments').querySelector('button').disabled, true);
  queueFiles(harness, [attachmentFile('late.png', 'image/png')]);
  harness.document.getElementById('pending-attachments').querySelector('button').dispatchEvent({ type: 'click' });
  await harness.context.run('Duplicate');
  assert.equal(calls.length, 1);
  assert.equal(harness.evaluate('pendingAttachments.length'), 1);
  assert.equal(calls[0].options.body.getAll('files').length, 1);
  response.resolve(doneStream());
  await sending;
});

test('switching or creating a conversation clears unsent attachments without uploading', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return jsonResponse({ messages: [] }); });
  queueFiles(harness, [attachmentFile()]);
  await harness.context.selectConversation('other');
  assert.equal(harness.evaluate('pendingAttachments.length'), 0);
  queueFiles(harness, [attachmentFile()]);
  harness.context.newConversation();
  assert.equal(harness.evaluate('pendingAttachments.length'), 0);
  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /\/api\/conversations\/other$/);
});

test('late upload failures cannot restore files after a conversation switch or logout', async () => {
  for (const transition of ['switch', 'logout']) {
    const pending = deferred();
    const harness = createHarness(url => url.endsWith('/api/stream') ? pending.promise : Promise.resolve(jsonResponse({ messages: [] })));
    queueFiles(harness, [attachmentFile('private.pdf')]);
    const sending = harness.context.run('Private task');
    if (transition === 'switch') await harness.context.selectConversation('other');
    else harness.context.showLogin();
    pending.reject(new Error('Late failure'));
    await sending;
    assert.equal(harness.evaluate('pendingAttachments.length'), 0);
    assert.equal(harness.document.getElementById('task').value, '');
    assert.doesNotMatch(harness.document.getElementById('pending-attachments').textContent, /private/);
  }
});

test('activating another account discards queued files even when the conversation ID matches', async () => {
  const harness = createHarness(async () => jsonResponse({ messages: [] }));
  harness.evaluate('checkHealth = async () => {}');
  queueFiles(harness, [attachmentFile('alice-private.pdf')]);
  harness.storage.set('playground.conversations.bob', JSON.stringify([{ id: 'current', title: 'Bob', updatedAt: 1 }]));
  harness.context.activateUser({ user_id: 'bob', username: 'Bob' });
  assert.equal(harness.evaluate('pendingAttachments.length'), 0);
});

test('attachment names and parsing warnings are literal text, without exposing server paths', async () => {
  const name = '<img src=x onerror=alert(1)>.png';
  const warning = '<script>alert(2)</script>';
  const harness = createHarness(async () => streamResponse(sseEvent('attachments', {
    conversation_id: 'current', files: [{ name, warnings: [warning], path: '/session/upload/file.png', text_path: '/private/host/file.txt' }],
  }) + sseEvent('done', { success: true, stop_reason: 'finished', steps: 1 })));
  queueFiles(harness, [attachmentFile(name, 'image/png')]);
  const label = harness.document.getElementById('pending-attachments').querySelector('.attachment-name');
  assert.equal(label.textContent, name);
  assert.match(label.innerHTML, /&lt;img/);
  assert.equal(label.querySelector('img'), null);
  await harness.context.run('Read this');
  const card = harness.events.find(event => event.args[1] === 'Attached files').element;
  assert.match(card.textContent, /<img/);
  assert.match(card.textContent, /<script/);
  assert.equal(card.querySelector('script'), null);
  assert.equal(card.querySelector('img'), null);
  assert.doesNotMatch(card.textContent, /private\/host|session\/upload/);
});

test('a confirmed upload is not queued again if the later execution stream fails', async () => {
  const harness = createHarness(async () => streamResponse(sseEvent('attachments', { files: [{ name: 'report.pdf', warnings: [] }] })));
  queueFiles(harness, [attachmentFile()]);
  await harness.context.run('Read');
  assert.equal(harness.evaluate('pendingAttachments.length'), 0);
  assert.match(harness.eventText(), /before run completion/);
});

function escapeHTML(value) {
  return String(value).replace(/[&<>"']/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[char]);
}

function createElement(tagName = 'div') {
  let htmlValue = '';
  let textValue = '';
  const attributes = new Map();
  const listeners = new Map();
  const element = {
    tagName: tagName.toUpperCase(), children: [], style: {}, dataset: {},
    className: '', value: '', hidden: false, disabled: false, scrollHeight: 100,
    scrollTop: 0, clientHeight: 100, parentNode: null,
    appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
    append(...children) { for (const child of children) this.appendChild(child); },
    prepend(child) { child.parentNode = this; this.children.unshift(child); },
    replaceChildren(...children) { this.children = []; this.append(...children); },
    remove() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(child => child !== this); },
    setAttribute(name, value) { attributes.set(name, String(value)); },
    getAttribute(name) { return attributes.get(name) ?? null; },
    removeAttribute(name) { attributes.delete(name); },
    addEventListener(name, handler) { listeners.set(name, handler); },
    removeEventListener(name) { listeners.delete(name); },
    dispatchEvent(event) { listeners.get(event.type)?.(event); },
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; },
    querySelectorAll(selector) {
      const choices = selector.split(',').map(value => value.trim());
      return this.children.flatMap(child => {
        const matches = choices.some(value => value.startsWith('.')
          ? child.classList.contains(value.slice(1)) : child.tagName.toLowerCase() === value);
        return [...(matches ? [child] : []), ...child.querySelectorAll(selector)];
      });
    },
    closest() { return null; },
    contains(target) { return target === this || this.children.includes(target); },
    focus() {}, scrollIntoView() {},
  };
  Object.defineProperties(element, {
    lastElementChild: { get() { return this.children.at(-1); } },
    innerHTML: {
      get() { return htmlValue; },
      set(value) { htmlValue = String(value); textValue = ''; this.children = []; },
    },
    textContent: {
      get() { return textValue + this.children.map(child => child.textContent || '').join(''); },
      set(value) { textValue = String(value ?? ''); htmlValue = escapeHTML(textValue); this.children = []; },
    },
  });
  element.classList = {
    contains(name) { return element.className.split(/\s+/).includes(name); },
    add(...names) { element.className = [...new Set([...element.className.split(/\s+/).filter(Boolean), ...names])].join(' '); },
    remove(...names) { element.className = element.className.split(/\s+/).filter(name => !names.includes(name)).join(' '); },
    toggle(name, force) {
      const enabled = force === undefined ? !this.contains(name) : force;
      if (enabled) this.add(name); else this.remove(name);
      return enabled;
    },
  };
  return element;
}

function createHarness(fetchImplementation = async () => { throw new Error('Unexpected fetch in test'); }) {
  const elements = new Map();
  const storage = new Map();
  const events = [];
  const document = {
    body: createElement('body'), documentElement: createElement('html'),
    activeElement: null,
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, createElement());
      return elements.get(id);
    },
    createElement,
    querySelector(selector) { return this.getElementById(selector); },
    querySelectorAll() { return []; },
    addEventListener() {},
  };
  const window = {
    __PLAYGROUND_TEST__: true,
    location: { protocol: 'http:', origin: 'http://playground.test', search: '' },
    innerWidth: 1280,
    crypto: { randomUUID: () => '12345678-1234-4321-8321-123456789abc' },
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    addEventListener() {},
  };
  const context = vm.createContext({
    window, document, location: window.location, crypto: window.crypto,
    localStorage: { getItem: key => storage.get(key) ?? null, setItem: (key, value) => storage.set(key, value) },
    fetch: fetchImplementation, AbortController, TextDecoder, TextEncoder, URLSearchParams, URL, FormData,
    setTimeout: (...args) => setTimeout(...args).unref(), clearTimeout,
    setInterval: (...args) => setInterval(...args).unref(), clearInterval,
    requestAnimationFrame: callback => callback(), console,
    __events: events, __createElement: createElement,
  });
  vm.runInContext(source, context, { filename: playgroundPath });
  vm.runInContext(`
    const originalAddMessage = addMessage;
    addMessage = (...args) => {
      const element = originalAddMessage(...args);
      __events.push({ args: args.slice(0, 2), element });
      return element;
    };
    const originalAddNotice = addNotice;
    addNotice = (...args) => {
      const element = originalAddNotice(...args);
      __events.push({ args: args.slice(0, 3), element });
      return element;
    };
    renderSidebar = () => {};
    closeSidebarOnMobile = () => {};
    fetchConversationTitle = async () => {};
    conversations = [{ id: 'current', title: 'Existing conversation', updatedAt: 1 }];
    currentConversationId = 'current';
  `, context);
  return {
    context, document, elements, events, storage,
    evaluate: expression => vm.runInContext(expression, context),
    eventText: () => events.map(event => event.args.join(' ') + ' ' + event.element.textContent + ' ' + event.element.innerHTML).join('\n'),
  };
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((done, fail) => { resolve = done; reject = fail; });
  return { promise, resolve, reject };
}

function streamResponse(text, chunkSize = Infinity) {
  const bytes = new TextEncoder().encode(text);
  let offset = 0;
  return {
    ok: true, status: 200,
    headers: { get: name => name.toLowerCase() === 'content-type' ? 'text/event-stream; charset=utf-8' : null },
    body: { getReader: () => ({
      async read() {
        if (offset === bytes.length) return { done: true };
        const end = Math.min(offset + chunkSize, bytes.length);
        const value = bytes.slice(offset, end);
        offset = end;
        return { done: false, value };
      },
      releaseLock() {}, cancel() {},
    }) },
  };
}

function doneStream(extra = {}) {
  return streamResponse(`event: done\ndata: ${JSON.stringify({ success: true, steps: 1, tokens: 7, stop_reason: 'finished', ...extra })}\n\n`);
}

function jsonResponse(value) {
  return { ok: true, status: 200, json: async () => value };
}

test('runtime Send queues requirements on the existing request without cancelling its stream or changing attachments', async () => {
  const calls = [];
  const receipt = deferred();
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return receipt.promise; });
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'request_started', { request_run_id: 'request-1' });
  harness.context.handleStreamEvent(run, 'think_start', { step: 4 });
  harness.context.handleStreamEvent(run, 'text', { token: 'Original model call in progress' });
  harness.evaluate("pendingAttachments = [{name:'original.pdf'}]");
  harness.document.getElementById('task').value = 'Also include a table';
  const sending = harness.context.run();
  assert.equal(harness.document.getElementById('btn-run').hidden, false);
  assert.equal(harness.document.getElementById('btn-run').disabled, false);
  assert.equal(harness.document.getElementById('btn-attach').disabled, true);
  assert.equal(run.controller.signal.aborted, false);
  assert.equal(run.steps, 5);
  assert.equal(run.streamingEl.querySelector('.event-content').textContent, 'Original model call in progress');
  assert.equal(harness.evaluate('pendingAttachments[0].name'), 'original.pdf');
  assert.equal(harness.evaluate('visibleMessages.length'), 0);
  assert.equal(harness.document.getElementById('task').value, '');
  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /\/api\/runs\/request-1\/steer$/);
  const body = JSON.parse(calls[0].options.body);
  assert.equal(body.text, 'Also include a table');
  assert.equal(calls[0].options.method, 'POST');
  assert.equal(calls[0].options.signal, undefined);
  receipt.resolve(jsonResponse({ ...body, sequence: 1, status: 'queued' }));
  await sending;
  assert.match(run.steerList.textContent, /Waiting/);
  assert.equal(harness.evaluate('activeRun'), run);
  harness.context.handleStreamEvent(run, 'done', { success: true, steering: { items: [{ ...body, sequence: 1, status: 'submitted' }], status: 'finished' } });
  harness.context.stop();
});

test('requirements typed before registration stay in the composer and create no new task', async () => {
  const harness = createHarness();
  const run = harness.context.beginRunContext();
  harness.document.getElementById('task').value = 'Keep this draft';
  await harness.context.run();
  assert.equal(harness.document.getElementById('btn-run').disabled, true);
  assert.equal(harness.document.getElementById('task').value, 'Keep this draft');
  assert.equal(run.steering.size, 0);
  assert.equal(run.controller.signal.aborted, false);
  harness.context.stop();
});

test('retrying an unconfirmed requirement reuses its submission ID and cannot double-send while pending', async () => {
  const calls = [];
  const receipt = deferred();
  const harness = createHarness(async (_url, options) => {
    calls.push(JSON.parse(options.body));
    if (calls.length === 1) throw new Error('Connection lost after sending');
    return receipt.promise;
  });
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'start', { request_run_id: 'request-1' });
  await harness.context.run('Keep the answer short');
  const entry = [...run.steering.values()][0];
  assert.equal(entry.status, 'unknown');
  assert.equal(entry.retryable, true);
  assert.match(entry.element.textContent, /Retry same submission/);
  const retrying = harness.context.sendSteering(run, entry);
  await harness.context.sendSteering(run, entry);
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[0], calls[1]);
  receipt.resolve(jsonResponse({ ...calls[1], sequence: 1, status: 'queued' }));
  await retrying;
  assert.equal(entry.status, 'queued');
  assert.equal(run.steering.size, 1);
  harness.context.handleStreamEvent(run, 'done', { success: true, steering: { items: [{ ...calls[1], status: 'submitted' }] } });
  harness.context.stop();
});

test('model submission events win over delayed queued receipts and preserve ordered requirements', async () => {
  const response = deferred();
  let body;
  const harness = createHarness(async (_url, options) => { body = JSON.parse(options.body); return response.promise; });
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'request_started', { request_run_id: 'request-1' });
  const sending = harness.context.run('Use metric units');
  harness.context.handleStreamEvent(run, 'steer_applied', { items: [{ ...body, sequence: 1, status: 'queued' }], instruction_version: 1 });
  assert.match(run.steerList.textContent, /Waiting/);
  harness.context.handleStreamEvent(run, 'steer_submitted', { items: [{ ...body, sequence: 1, status: 'submitted', instruction_version: 1 }], instruction_version: 1 });
  response.resolve(jsonResponse({ ...body, sequence: 1, status: 'queued' }));
  await sending;
  assert.equal([...run.steering.values()][0].status, 'submitted');
  assert.match(run.steerList.textContent, /Submitted to model/);
  assert.equal(run.instructionVersion, 1);
  assert.equal(run.steering.size, 1);
  harness.context.handleStreamEvent(run, 'done', { success: true, steering: { items: [], status: 'finished' } });
  harness.context.stop();
});

test('terminal and budget snapshots expose unprocessed requirements and HTTP rejection retains its reason', async () => {
  const harness = createHarness(async () => ({ ok: false, status: 409, json: async () => ({ detail: 'This task has already finished.' }) }));
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'request_started', { request_run_id: 'request-1' });
  await harness.context.run('A late requirement');
  const rejected = [...run.steering.values()][0];
  assert.equal(rejected.status, 'unprocessed');
  assert.equal(rejected.retryable, false);
  assert.match(rejected.element.textContent, /already finished/);
  harness.context.handleStreamEvent(run, 'steer_applied', { items: [{ submission_id: 'budget-item', text: 'More detail', sequence: 2, status: 'queued' }] });
  harness.context.handleStreamEvent(run, 'done', { success: false, stop_reason: 'max_steps', steering: { status: 'closed', instruction_version: 2, items: [{ submission_id: 'budget-item', text: 'More detail', sequence: 2, status: 'unprocessed', reason: 'max_steps' }] } });
  assert.match(run.steering.get('budget-item').element.textContent, /Unprocessed.*max_steps/);
  assert.equal(harness.document.getElementById('btn-run').disabled, true);
  assert.equal(run.summary.success, false);
  harness.context.stop();
});

test('superseded streamed and answer drafts are archived separately and only the new answer is exported', () => {
  const harness = createHarness();
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'text', { token: 'Old streaming draft' });
  harness.context.handleStreamEvent(run, 'answer', { text: 'Old answer [E1]' });
  harness.context.handleStreamEvent(run, 'answer_superseded', { step: 0, instruction_version: 1 });
  assert.equal(run.receivedAnswer, false);
  assert.equal(run.answerElement, null);
  assert.match(run.events.textContent, /Earlier draft · Superseded/);
  assert.match(run.events.textContent, /Old answer/);
  assert.equal(harness.evaluate('visibleMessages.length'), 0);
  harness.context.handleStreamEvent(run, 'think_start', { step: 1 });
  harness.context.handleStreamEvent(run, 'answer', { text: 'Revised answer' });
  harness.context.handleStreamEvent(run, 'done', { success: true, assistant_message_id: 'final-message', steering: { items: [], status: 'finished' } });
  assert.equal(harness.evaluate('visibleMessages.length'), 1);
  assert.equal(run.answerElement.messageRecord.content, 'Revised answer');
  assert.match(harness.context.conversationMarkdown(), /Revised answer/);
  assert.doesNotMatch(harness.context.conversationMarkdown(), /Old answer/);
  harness.context.stop();
});

test('disconnect reconciles pending requirements without claiming success or failure when status is unavailable', async () => {
  let failStatus = true;
  const harness = createHarness(async (_url, options) => {
    if (options.method === 'POST') return jsonResponse({ ...JSON.parse(options.body), sequence: 1, status: 'queued' });
    if (failStatus) throw new Error('Status temporarily unavailable');
    return jsonResponse({ status: 'closed', items: [{ submission_id: [...run.steering.keys()][0], text: 'Keep this requirement', sequence: 1, status: 'unprocessed', reason: 'cancelled' }] });
  });
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'request_started', { request_run_id: 'request-1' });
  await harness.context.run('Keep this requirement');
  harness.context.stop();
  await new Promise(resolve => setImmediate(resolve));
  const entry = [...run.steering.values()][0];
  assert.equal(entry.status, 'queued');
  assert.match(entry.element.textContent, /Status could not be checked/);
  assert.match(entry.element.textContent, /Check status/);
  failStatus = false;
  await harness.context.refreshSteering(run);
  assert.equal(entry.status, 'unprocessed');
  assert.match(entry.element.textContent, /cancelled/);
});

test('late requirement receipts and old retry controls cannot cross account boundaries', async () => {
  const pending = deferred();
  let calls = 0;
  const harness = createHarness(async () => { calls++; return pending.promise; });
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'request_started', { request_run_id: 'private-request' });
  const sending = harness.context.run('Private requirement');
  const entry = [...run.steering.values()][0];
  harness.context.showLogin();
  pending.resolve(jsonResponse({ submission_id: entry.submission_id, text: entry.text, sequence: 1, status: 'queued' }));
  await sending;
  await harness.context.sendSteering(run, entry);
  assert.equal(calls, 1);
  assert.equal(harness.document.getElementById('trace').children.length, 0);
  assert.equal(entry.confirmed, false);
});

test('a delayed queue acknowledgement cannot hide the terminal unprocessed receipt', async () => {
  const receipt = deferred();
  let body;
  const harness = createHarness(async (_url, options) => {
    if (options.method === 'POST') { body = JSON.parse(options.body); return receipt.promise; }
    return jsonResponse({ status: 'closed', items: [{ ...body, sequence: 1, status: 'unprocessed', reason: 'max_tokens' }] });
  });
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'request_started', { request_run_id: 'request-1' });
  const sending = harness.context.run('Also compare prices');
  harness.context.handleStreamEvent(run, 'done', { success: false, stop_reason: 'max_tokens', steering: { status: 'closed', items: [{ ...body, sequence: 1, status: 'unprocessed', reason: 'max_tokens' }] } });
  receipt.resolve(jsonResponse({ ...body, sequence: 1, status: 'queued' }));
  await sending;
  const entry = [...run.steering.values()][0];
  assert.equal(entry.status, 'unprocessed');
  assert.match(entry.element.textContent, /Unprocessed.*max_tokens/);
  harness.context.stop();
});

test('HTTP recovery accepts new requirements using the saved request ID while resume is running', async () => {
  const resumed = deferred();
  const calls = [];
  let body;
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    if (url.includes('/api/conversations/')) return jsonResponse({ messages: [] });
    if (url.endsWith('/resume')) return resumed.promise;
    body = JSON.parse(options.body);
    return jsonResponse({ ...body, sequence: 1, status: 'queued' });
  });
  seedUnfinished(harness);
  harness.evaluate("unfinishedItems[0].request_run_id = 'original-request'");
  const recovering = harness.context.recoverUnfinished('saved-run');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(harness.document.getElementById('btn-run').disabled, false);
  const run = harness.evaluate('activeRun');
  await harness.context.run('Include an executive summary');
  assert.match(calls.at(-1).url, /\/api\/runs\/original-request\/steer$/);
  assert.equal(run.controller.signal.aborted, false);
  resumed.resolve(jsonResponse({ success: true, stop_reason: 'finished', answer: 'Resumed answer', conversation_id: 'saved-conversation', request_run_id: 'original-request', steering: { status: 'finished', items: [{ ...body, sequence: 1, status: 'submitted' }] } }));
  await recovering;
  assert.match(run.steerList.textContent, /Submitted to model/);
  assert.equal(harness.evaluate('activeRun'), null);
});

test('worker results retain their instruction version when they return while steering is pending', () => {
  const harness = createHarness();
  const run = harness.context.beginRunContext();
  harness.context.upsertSubagent(run, { task_id: 'worker-1', status: 'running', instruction_version: 0 });
  assert.match(run.workers.get('worker-1').card.textContent, /Instruction version 0/);
  assert.equal(run.workers.get('worker-1').card.classList.contains('failed'), false);
  harness.context.upsertSubagent(run, { task_id: 'worker-1', status: 'succeeded', success: true, answer: 'Original result' });
  assert.match(run.workers.get('worker-1').card.textContent, /Instruction version 0/);
  assert.match(run.workers.get('worker-1').card.textContent, /Leader reviews/);
  harness.context.stop();
});

test('superseded spawn plans cannot supply stale arguments or versions to a later Worker', () => {
  const harness = createHarness();
  const run = harness.context.beginRunContext();
  harness.context.handleStreamEvent(run, 'think_start', { step: 0, instruction_version: 0 });
  const oldCalls = ['first-old', 'second-old'].map(id => ({ id, name: 'spawn_subagent', arguments: { task: 'Obsolete task ' + id } }));
  for (const tool of oldCalls) harness.context.handleStreamEvent(run, 'tool_call', { step: 0, tool });
  harness.context.handleStreamEvent(run, 'act_start', { step: 0, tools: ['spawn_subagent', 'spawn_subagent'] });
  harness.context.handleStreamEvent(run, 'answer_superseded', { step: 0, instruction_version: 2, tool_calls: oldCalls });
  assert.equal(run.pendingSpawnArgs.length, 0);
  assert.equal(run.workers.size, 0);
  for (const call of run.plannedCalls) {
    assert.equal(call.state, 'superseded');
    assert.match(call.detail.querySelector('.label').textContent, /Superseded · Not executed/);
  }
  harness.context.handleStreamEvent(run, 'think_start', { step: 1, instruction_version: 2 });
  harness.context.handleStreamEvent(run, 'tool_call', { step: 1, tool: { id: 'current-spawn', name: 'spawn_subagent', arguments: { task: 'Use the revised task' } } });
  harness.context.handleStreamEvent(run, 'tool_started', { step: 1, id: 'current-spawn', name: 'spawn_subagent' });
  harness.context.handleStreamEvent(run, 'tool_result', { step: 1, id: 'current-spawn', tool: 'spawn_subagent', result: JSON.stringify({ task_id: 'current-worker', status: 'running' }) });
  const worker = run.workers.get('current-worker');
  assert.equal(worker.data.instruction, 'Use the revised task');
  assert.equal(worker.data.instruction_version, 2);
  assert.doesNotMatch(worker.card.textContent, /Obsolete task/);
  assert.match(worker.card.textContent, /Instruction version 2/);
  assert.equal(run.pendingSpawnArgs.length, 0);
  assert.equal(run.plannedCalls.at(-1).state, 'completed');
  harness.context.stop();
});

test('superseding another draft never clears a started tool batch or its remaining spawn arguments', () => {
  const harness = createHarness();
  const run = harness.context.beginRunContext();
  const calls = ['started-spawn', 'remaining-spawn'].map(id => ({ id, name: 'spawn_subagent', arguments: { task: id } }));
  for (const tool of calls) harness.context.handleStreamEvent(run, 'tool_call', { step: 0, tool });
  harness.context.handleStreamEvent(run, 'tool_started', { step: 0, id: 'started-spawn', name: 'spawn_subagent' });
  harness.context.handleStreamEvent(run, 'answer_superseded', { step: 0, instruction_version: 1, tool_calls: calls });
  assert.equal(run.pendingSpawnArgs.length, 2);
  assert.equal(run.plannedCalls[0].state, 'started');
  assert.equal(run.plannedCalls[1].state, 'planned');
  assert.doesNotMatch(run.plannedCalls[0].detail.textContent, /Not executed/);
  harness.context.handleStreamEvent(run, 'tool_result', { step: 0, id: 'started-spawn', tool: 'spawn_subagent', result: JSON.stringify({ task_id: 'first-worker', status: 'running' }) });
  harness.context.handleStreamEvent(run, 'answer_superseded', { step: 1, instruction_version: 2, tool_calls: [] });
  assert.equal(run.pendingSpawnArgs.length, 1);
  assert.equal(run.plannedCalls[0].state, 'completed');
  harness.context.handleStreamEvent(run, 'tool_result', { step: 0, id: 'remaining-spawn', tool: 'spawn_subagent', result: JSON.stringify({ task_id: 'second-worker', status: 'running' }) });
  assert.equal(run.workers.get('second-worker').data.instruction, 'remaining-spawn');
  assert.equal(run.workers.get('second-worker').data.instruction_version, 0);
  harness.context.stop();
});

test('spawn results match call IDs and old result frames can still match by step and tool name', () => {
  const harness = createHarness();
  const run = harness.context.beginRunContext();
  const calls = ['first', 'second'].map(id => ({ id, name: 'spawn_subagent', arguments: JSON.stringify({ task: id }) }));
  for (const tool of calls) harness.context.handleStreamEvent(run, 'tool_call', { step: 0, tool });
  harness.context.handleStreamEvent(run, 'tool_result', { step: 0, id: 'second', tool: 'spawn_subagent', result: JSON.stringify({ task_id: 'second-worker', status: 'running', instruction_version: 3 }) });
  assert.equal(run.workers.get('second-worker').data.instruction, 'second');
  assert.equal(run.workers.get('second-worker').data.instruction_version, 3);
  assert.equal(run.pendingSpawnArgs.length, 1);
  harness.context.handleStreamEvent(run, 'tool_result', { step: 0, tool: 'spawn_subagent', result: JSON.stringify({ task_id: 'first-worker', status: 'running' }) });
  assert.equal(run.workers.get('first-worker').data.instruction, 'first');
  assert.equal(run.pendingSpawnArgs.length, 0);
  harness.context.stop();
});

test('memory review renders saved facts, conflict evidence and permission requests as literal text', async () => {
  const malicious = '<img src=x onerror="alert(1)"><script>alert(2)</script>';
  const requests = [];
  const harness = createHarness(async url => {
    requests.push(url);
    if (url.endsWith('/conflicts')) return jsonResponse({ conflicts: [{ id: 'conflict-1', candidate: { content: malicious, source_ref: malicious }, existing_records: [{ content: 'Earlier preference', source_type: 'user_message' }], reason: malicious }] });
    if (url.endsWith('/pending')) return jsonResponse({ candidates: [{ id: 'pending-1', content: malicious }], durable: false });
    return jsonResponse({ records: [{ content: malicious }], summary: malicious });
  });
  harness.evaluate('memoryOpen = true');
  await harness.context.refreshMemory();
  assert.equal(requests.length, 3);
  const body = harness.document.getElementById('memory-body');
  assert.equal(body.querySelectorAll('img,script,iframe,a').length, 0);
  assert.match(body.textContent, /Earlier preference/);
  assert.match(body.textContent, /Keep existing/);
  assert.match(body.textContent, /Use proposed memory/);
  assert.match(body.textContent, /lost when the service restarts/);
  assert.match(body.textContent, /Allow saving/);
  assert.ok(body.textContent.includes(malicious));
  assert.equal(harness.document.getElementById('memory-status').textContent, 'Memory is up to date.');
});

test('a memory decision posts the selected resolution once and refreshes authoritative state', async () => {
  const submitted = deferred();
  const calls = [];
  const harness = createHarness(async (url, options = {}) => {
    calls.push({ url, options });
    if (options.method === 'POST') return submitted.promise;
    return jsonResponse(url.endsWith('/conflicts') ? { conflicts: [] } : url.endsWith('/pending') ? { candidates: [] } : { records: [{ content: 'New preference' }] });
  });
  harness.evaluate('memoryOpen = true');
  harness.context.renderMemory({ records: [] }, { conflicts: [{ id: 'proposal', candidate: { content: 'New preference' }, existing_records: [{ content: 'Old preference' }] }] }, { candidates: [] });
  const first = harness.context.decideMemory('/conflicts/proposal/resolve', { resolution: 'use_candidate' });
  await harness.context.decideMemory('/conflicts/proposal/resolve', { resolution: 'keep_existing' });
  assert.equal(calls.length, 1);
  assert.deepEqual(JSON.parse(calls[0].options.body), { resolution: 'use_candidate' });
  assert.ok(harness.document.getElementById('memory-body').querySelectorAll('button').every(button => button.disabled));
  submitted.resolve(jsonResponse({ record: { content: 'New preference' } }));
  await first;
  assert.equal(calls.length, 4);
  assert.match(harness.document.getElementById('memory-body').textContent, /New preference/);
  assert.doesNotMatch(harness.document.getElementById('memory-body').textContent, /Old preference/);
  assert.equal(harness.evaluate('memoryBusy'), false);
});

test('mixed memory neighbors only preselect one exact fact and send explicitly selected whole records', async () => {
  const calls = [];
  const harness = createHarness(async (url, options = {}) => {
    calls.push({ url, options });
    return jsonResponse({ records: [], conflicts: [], candidates: [] });
  });
  harness.evaluate('memoryOpen = true');
  harness.context.renderMemory({ records: [] }, { conflicts: [{
    id: 'mixed', candidate: { content: 'I prefer tea', fact_key: 'preference.drink', kind: 'user_fact', scope: 'global' },
    existing_records: [
      { id: 'same-fact', content: 'I prefer coffee', fact_key: 'preference.drink', kind: 'user_fact', scope: 'global' },
      { id: 'unrelated', content: 'I play tennis', fact_key: 'hobby.sport', kind: 'user_fact', scope: 'global' },
      { id: 'compound', content: 'I prefer coffee and my dog is named Bo', fact_key: '', kind: 'user_fact', scope: 'global' },
    ],
  }] }, { candidates: [] });
  const body = harness.document.getElementById('memory-body');
  const choices = body.querySelectorAll('input');
  assert.deepEqual(choices.map(choice => choice.checked), [true, false, false]);
  assert.match(body.textContent, /Replace this entire memory/);
  const useCandidate = body.querySelectorAll('button').find(button => button.textContent === 'Use proposed memory');
  choices[0].checked = false;
  choices[0].dispatchEvent({ type: 'change' });
  assert.equal(useCandidate.disabled, true);
  useCandidate.dispatchEvent({ type: 'click' });
  assert.equal(calls.length, 0);
  assert.match(body.textContent, /Unselected memories will be preserved/);
  choices[2].checked = true;
  choices[2].dispatchEvent({ type: 'change' });
  assert.equal(useCandidate.disabled, false);
  useCandidate.dispatchEvent({ type: 'click' });
  assert.deepEqual(JSON.parse(calls[0].options.body), { resolution: 'use_candidate', replace_record_ids: ['compound'] });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(harness.evaluate('memoryBusy'), false);
});

test('unstructured and ambiguous same-key memories require manual selection even after a failed decision', async () => {
  const scenarios = [
    { candidate: { fact_key: '' }, existing_records: [{ id: 'compound', fact_key: '', content: 'Two separate facts' }] },
    { candidate: { fact_key: 'same' }, existing_records: [{ id: 'first', fact_key: 'same' }, { id: 'second', fact_key: 'same' }] },
  ];
  for (const scenario of scenarios) {
    const proposal = { id: 'ambiguous', ...scenario };
    const harness = createHarness(async (url, options = {}) => {
      if (options.method === 'POST') return { ok: false, status: 409, json: async () => ({ detail: 'Refresh and review the replacement targets.' }) };
      return jsonResponse(url.endsWith('/conflicts') ? { conflicts: [proposal] } : { records: [], candidates: [] });
    });
    harness.evaluate('memoryOpen = true');
    harness.context.renderMemory({ records: [] }, { conflicts: [proposal] }, { candidates: [] });
    const body = harness.document.getElementById('memory-body');
    assert.ok(body.querySelectorAll('input').every(choice => !choice.checked));
    assert.equal(body.querySelectorAll('button').find(button => button.textContent === 'Use proposed memory').disabled, true);
    await harness.context.decideMemory('/conflicts/ambiguous/resolve', { resolution: 'use_candidate', replace_record_ids: ['first'] });
    assert.equal(body.querySelectorAll('button').find(button => button.textContent === 'Use proposed memory').disabled, true);
    assert.ok(body.querySelectorAll('input').every(choice => !choice.disabled));
  }
});

test('memory stale-decision errors refresh the panel and remain visible', async () => {
  const harness = createHarness(async (url, options = {}) => {
    if (options.method === 'POST') return { ok: false, status: 409, json: async () => ({ detail: 'This conflict changed. Refresh memory.' }) };
    return jsonResponse({ records: [], candidates: [], conflicts: [] });
  });
  harness.evaluate('memoryOpen = true');
  await harness.context.decideMemory('/conflicts/stale/resolve', { resolution: 'use_candidate' });
  assert.match(harness.document.getElementById('memory-status').textContent, /This conflict changed/);
  assert.equal(harness.evaluate('memoryBusy'), false);
  assert.equal(harness.document.getElementById('memory-refresh').disabled, false);
});

test('disabled memory is explained and closing the panel ignores late memory responses', async () => {
  const disabled = createHarness(async () => ({ ok: false, status: 404, json: async () => ({ detail: 'Long-term memory is not enabled.' }) }));
  disabled.evaluate('memoryOpen = true');
  await disabled.context.refreshMemory();
  assert.match(disabled.document.getElementById('memory-status').textContent, /not enabled/);
  const waiting = deferred();
  const harness = createHarness(() => waiting.promise);
  harness.evaluate('memoryOpen = true');
  const loading = harness.context.refreshMemory();
  harness.context.toggleMemory(false);
  waiting.resolve(jsonResponse({ records: [{ content: 'Late saved fact' }] }));
  await loading;
  assert.equal(harness.document.getElementById('memory-panel').hidden, true);
  assert.doesNotMatch(harness.document.getElementById('memory-body').textContent, /Late saved fact/);
});

test('conversation normalization filters corrupt stored entries and deduplicates IDs', () => {
  const harness = createHarness();
  const result = harness.evaluate(`normalizeConversations([
    null, [], 'bad', {},
    {id: '', title: 'bad', updatedAt: 1},
    {id: 'x'.repeat(201), title: 'bad', updatedAt: 1},
    {id: 7, title: 'bad', updatedAt: 1},
    {id: 'nan', title: 'bad', updatedAt: NaN},
    {id: 'infinite', title: 'bad', updatedAt: Infinity},
    {id: 'string-time', title: 'bad', updatedAt: '123'},
    {id: 'valid', title: 'Hello', updatedAt: 123, extra: 'discard'},
    {id: 'fallback', title: null, updatedAt: 456},
    {id: 'valid', title: 'Duplicate', updatedAt: 789}
  ])`);
  const normalized = JSON.parse(JSON.stringify(result));
  assert.equal(normalized.length, 5);
  assert.deepEqual(normalized.map(item => item.id).sort(), ['fallback', 'infinite', 'nan', 'string-time', 'valid']);
  assert.equal(normalized.find(item => item.id === 'fallback').title, 'New conversation');
  for (const id of ['infinite', 'nan', 'string-time']) assert.equal(normalized.find(item => item.id === id).updatedAt, 0);
  assert.ok(normalized.every(item => Object.keys(item).sort().join(',') === 'id,title,updatedAt'));
  assert.deepEqual(JSON.parse(JSON.stringify(harness.evaluate('normalizeConversations({})'))), []);
});

test('SSE framing survives every split of CRLF, CR, LF and multiline data', () => {
  const harness = createHarness();
  const input = ':keepalive\r\nevent:answer\r\ndata: first\r\ndata:second\r\n\r\n'
    + 'data: default\r\rid: ignored\nevent: text\ndata: token\n\n';
  const expected = [['answer', 'first\nsecond'], ['message', 'default'], ['text', 'token']];
  for (let split = 0; split <= input.length; split++) {
    const received = [];
    const parser = harness.context.createSSEParser((...event) => received.push(event));
    parser.push(input.slice(0, split));
    parser.push(input.slice(split));
    parser.finish();
    assert.deepEqual(received, expected, `split at character ${split}`);
  }
  const received = [];
  const parser = harness.context.createSSEParser((...event) => received.push(event));
  for (const character of input) parser.push(character);
  parser.finish();
  assert.deepEqual(received, expected);
});

test('SSE finish does not dispatch an unterminated event', () => {
  const harness = createHarness();
  for (const input of ['event: done\ndata: {}', 'event: done\ndata: {}\n']) {
    const received = [];
    const parser = harness.context.createSSEParser((...event) => received.push(event));
    parser.push(input);
    parser.finish();
    assert.deepEqual(received, []);
  }
});

test('SSE fields preserve data spacing and reset event names between frames', () => {
  const harness = createHarness();
  const received = [];
  const parser = harness.context.createSSEParser((...event) => received.push(event));
  parser.push('event:first\nevent:last\ndata:  spaced\n\ndata:\n\n:comment\n\n');
  parser.finish();
  assert.deepEqual(received, [['last', ' spaced'], ['message', '']]);
});

test('a second submission cannot start a concurrent run', async () => {
  const response = deferred();
  let requests = 0;
  const harness = createHarness(() => { requests++; return response.promise; });
  const first = harness.context.run('first task');
  const originalRun = harness.evaluate('activeRun');
  const second = harness.context.run('second task');
  assert.equal(requests, 1);
  assert.equal(harness.evaluate('activeRun'), originalRun);
  assert.doesNotMatch(harness.eventText(), /second task/);
  response.resolve(doneStream());
  await Promise.all([first, second]);
  assert.equal(harness.evaluate('activeRun'), null);
});

test('an old run finishing after stop cannot clear the new active run', async () => {
  const responses = [deferred(), deferred()];
  const signals = [];
  const harness = createHarness((_url, options) => {
    signals.push(options.signal);
    return responses[signals.length - 1].promise;
  });
  const oldPromise = harness.context.run('old task');
  harness.context.stop();
  assert.equal(signals[0].aborted, true);
  const newPromise = harness.context.run('new task');
  const newRun = harness.evaluate('activeRun');
  responses[0].resolve(streamResponse('event: answer\ndata: {"text":"stale answer"}\n\nevent: done\ndata: {"success":true}\n\n'));
  await oldPromise;
  assert.equal(harness.evaluate('activeRun'), newRun);
  assert.equal(signals[1].aborted, false);
  assert.doesNotMatch(harness.eventText(), /stale answer/);
  responses[1].resolve(doneStream());
  await newPromise;
  assert.equal(harness.evaluate('activeRun'), null);
});

test('reversed history responses only display the selected conversation', async () => {
  const responses = [deferred(), deferred()];
  let requests = 0;
  const harness = createHarness(() => responses[requests++].promise);
  harness.evaluate(`conversations.push({id:'a',title:'A',updatedAt:2},{id:'b',title:'B',updatedAt:3})`);
  const first = harness.context.selectConversation('a');
  const second = harness.context.selectConversation('b');
  responses[1].resolve(jsonResponse({ messages: [{ role: 'assistant', content: 'history B' }] }));
  await second;
  responses[0].resolve(jsonResponse({ messages: [{ role: 'assistant', content: 'stale history A' }] }));
  await first;
  assert.equal(harness.evaluate('currentConversationId'), 'b');
  assert.match(harness.eventText(), /history B/);
  assert.doesNotMatch(harness.eventText(), /stale history A/);
});

test('sending while history loads invalidates that history response', async () => {
  const history = deferred();
  const harness = createHarness(url => String(url).includes('/api/stream')
    ? Promise.resolve(doneStream()) : history.promise);
  harness.evaluate(`conversations.push({id:'a',title:'A',updatedAt:2})`);
  const loading = harness.context.selectConversation('a');
  await harness.context.run('fresh message');
  history.resolve(jsonResponse({ messages: [{ role: 'assistant', content: 'stale history' }] }));
  await loading;
  assert.match(harness.eventText(), /fresh message/);
  assert.doesNotMatch(harness.eventText(), /stale history/);
});

test('a new conversation invalidates pending history', async () => {
  const history = deferred();
  const harness = createHarness(() => history.promise);
  harness.evaluate(`conversations.push({id:'a',title:'A',updatedAt:2})`);
  const loading = harness.context.selectConversation('a');
  harness.context.newConversation();
  const selected = harness.evaluate('currentConversationId');
  history.resolve(jsonResponse({ messages: [{ role: 'assistant', content: 'stale history' }] }));
  await loading;
  assert.notEqual(selected, 'a');
  assert.equal(harness.evaluate('currentConversationId'), selected);
  assert.doesNotMatch(harness.eventText(), /stale history/);
});

test('UTF-8 text split into single bytes reaches the answer intact', async () => {
  const payload = 'event:answer\r\ndata:{"text":"你好，世界 🌍"}\r\n\r\nevent:done\r\ndata:{"success":true,"steps":3,"tokens":42}\r\n\r\n';
  const harness = createHarness(async () => streamResponse(payload, 1));
  await harness.context.run('UTF-8 task');
  assert.match(harness.eventText(), /你好，世界 🌍/);
  assert.doesNotMatch(harness.eventText(), /�/);
  assert.equal(harness.evaluate('activeRun'), null);
});

test('done keeps reading until EOF so the server can finish saving history', async () => {
  const eof = deferred();
  let reads = 0;
  let cancellations = 0;
  const response = streamResponse('');
  response.body.getReader = () => ({
    read() {
      reads++;
      if (reads === 1) return Promise.resolve({ done: false, value: new TextEncoder().encode('event: done\ndata: {"success":true}\n\n') });
      return eof.promise;
    },
    cancel() { cancellations++; }, releaseLock() {},
  });
  const harness = createHarness(async () => response);
  let settled = false;
  const running = harness.context.run('save history').then(() => { settled = true; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(reads, 2);
  assert.equal(cancellations, 0);
  assert.equal(settled, false);
  eof.resolve({ done: true });
  await running;
  assert.equal(cancellations, 0);
});

test('HTTP errors are reported instead of being treated as empty success streams', async () => {
  for (const status of [429, 503]) {
    const harness = createHarness(async () => ({
      ok: false, status, statusText: 'Unavailable',
      headers: { get: () => 'application/json' },
      json: async () => ({ detail: 'service unavailable' }),
      text: async () => '{"detail":"service unavailable"}',
      body: { getReader() { assert.fail('HTTP error body must not be read as SSE'); } },
    }));
    await harness.context.run('error task');
    assert.ok(harness.events.some(event => event.args[0] === 'error'));
    assert.match(harness.eventText(), status === 429 ? /Too many requests/ : /The service is busy/);
    assert.equal(harness.evaluate('activeRun'), null);
  }
});

test('EOF without a terminal event reports an interrupted run', async () => {
  const harness = createHarness(async () => streamResponse('event: answer\ndata: {"text":"partial answer"}\n\n'));
  await harness.context.run('unfinished task');
  assert.match(harness.eventText(), /partial answer/);
  assert.ok(harness.events.some(event => /error/.test(event.args[0])), 'missing done must produce an error event');
  assert.equal(harness.evaluate('activeRun'), null);
});

test('missing SSE content type or body fails before attempting to read a stream', async () => {
  for (const contentType of [null, 'application/json', 'text/html']) {
    let readerOpened = false;
    const harness = createHarness(async () => ({
      ok: true, status: 200, headers: { get: () => contentType },
      body: { getReader() { readerOpened = true; return { read: async () => ({ done: true }), releaseLock() {} }; } },
    }));
    await harness.context.run('invalid response');
    assert.equal(readerOpened, false);
    assert.ok(harness.events.some(event => event.args[0] === 'error'));
    assert.match(harness.eventText(), /did not return a valid output stream/);
  }
  const harness = createHarness(async () => ({
    ok: true, status: 200, headers: { get: () => 'text/event-stream' }, body: null,
  }));
  await harness.context.run('missing body');
  assert.ok(harness.events.some(event => event.args[0] === 'error'));
  assert.equal(harness.evaluate('activeRun'), null);
});

test('malformed event JSON reports an error and aborts the connection', async () => {
  let signal;
  const harness = createHarness(async (_url, options) => {
    signal = options.signal;
    return streamResponse('event: answer\ndata: {broken\n\n');
  });
  await harness.context.run('malformed output');
  assert.ok(harness.events.some(event => event.args[0] === 'error'));
  assert.match(harness.eventText(), /could not be parsed/);
  assert.equal(signal.aborted, true);
  assert.equal(harness.evaluate('activeRun'), null);
});

test('failed completion uses backend step and token totals and shows its stop reason', async () => {
  const harness = createHarness(async () => streamResponse(
    'event: think_start\ndata: {"step":0}\n\n'
    + 'event: done\ndata: {"success":false,"steps":5,"tokens":8765,"stop_reason":"budget"}\n\n',
  ));
  await harness.context.run('limited task');
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Run limit reached');
  assert.equal(harness.document.getElementById('metric-status').getAttribute('data-state'), 'waiting');
  assert.equal(harness.document.getElementById('metric-steps').textContent, '5');
  assert.equal(harness.document.getElementById('metric-tokens').textContent.replace(/\D/g, ''), '8765');
  assert.match(harness.eventText(), /budget/);
});

test('status colors reflect failure, waiting, cancellation and successful completion', () => {
  const harness = createHarness();
  const states = [
    [null, 'idle'], ['Waiting for a task', 'idle'], ['Connecting', 'running'], ['Thinking', 'running'],
    ['Completed', 'success'], ['Stopped receiving', 'stopped'], ['Cancelled', 'stopped'],
    ['Waiting for background tasks', 'waiting'], ['Run limit reached', 'waiting'], ['Run interrupted', 'error'], ['Run incomplete', 'error'],
  ];
  for (const [status, expected] of states) {
    assert.equal(harness.context.statusState(status), expected);
    const process = createElement('details');
    const runContext = { status, startedAt: Date.now(), steps: 1, process };
    harness.context.updateProcess(runContext);
    assert.equal(harness.document.getElementById('metric-status').getAttribute('data-state'), expected);
    assert.equal(process.getAttribute('data-state'), expected);
  }
});

test('suspended completion displays the run ID and a waiting state', async () => {
  const harness = createHarness(async () => streamResponse(
    'event: suspended\ndata: {"run_id":"waiting-run-123"}\n\n'
    + 'event: done\ndata: {"success":false,"steps":2,"tokens":30,"stop_reason":"suspended_on_jobs"}\n\n',
  ));
  await harness.context.run('background task');
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Waiting for background tasks');
  assert.match(harness.eventText(), /waiting-run-123/);
  assert.ok(harness.events.some(event => event.args[0] === 'suspended'));
  assert.ok(harness.events.every(event => event.args[0] !== 'error'));
  assert.equal(harness.evaluate('activeRun'), null);
});

test('Chinese composition and Shift Enter do not submit or prevent editing', () => {
  const harness = createHarness();
  harness.evaluate('let submitted = 0; run = () => { submitted++; };');
  for (const fields of [{ isComposing: true }, { keyCode: 229 }, { shiftKey: true }, { key: 'a' }]) {
    let prevented = false;
    harness.context.handleTaskKeydown({
      key: 'Enter', shiftKey: false, isComposing: false, keyCode: 13, ...fields,
      preventDefault() { prevented = true; },
    });
    assert.equal(prevented, false);
    assert.equal(harness.evaluate('submitted'), 0);
  }
  let prevented = false;
  harness.context.handleTaskKeydown({ key: 'Enter', preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(harness.evaluate('submitted'), 1);
});

test('answer HTML stays literal text and cannot create executable elements', async () => {
  const answer = '<img src=x onerror="alert(1)"><script>alert(2)</script><a href="javascript:alert(3)">link</a>';
  const harness = createHarness(async () => streamResponse(
    `event: answer\ndata: ${JSON.stringify({ text: answer })}\n\nevent: done\ndata: {"success":true}\n\n`,
  ));
  await harness.context.run('literal answer');
  const event = harness.events.find(item => item.args[0] === 'assistant');
  assert.ok(event);
  const content = event.element.querySelector('.message-content');
  assert.equal(content.innerHTML, `<p>${escapeHTML(answer)}</p>`);
  assert.doesNotMatch(content.innerHTML, /<(?:img|script|a)\b/i);
  assert.equal(content.children.length, 0);
});

test('Markdown renders headings, paragraphs, lists, code, tables and safe links', () => {
  const harness = createHarness();
  const markdown = '# A heading\n\nA **bold** paragraph with `inline <code>`.\n\n'
    + '- First\n- Second\n\n3. Third\n4. Fourth\n\n'
    + '```js\nconst x = "<script>";\n```\n\n'
    + '| Name | Value |\n| --- | ---: |\n| **A** | 42 |\n\n'
    + '[Open docs](https://example.com/docs?a=1&b=2)';
  const rendered = harness.context.renderMarkdown(markdown);
  assert.match(rendered, /<h1>A heading<\/h1>/);
  assert.match(rendered, /<p>A <strong>bold<\/strong> paragraph with <code>inline &lt;code&gt;<\/code>\.<\/p>/);
  assert.match(rendered, /<ul><li>First<\/li><li>Second<\/li><\/ul>/);
  assert.match(rendered, /<ol start="3"><li>Third<\/li><li>Fourth<\/li><\/ol>/);
  assert.match(rendered, /<pre><code class="language-js">const x = &quot;&lt;script&gt;&quot;;<\/code><\/pre>/);
  assert.match(rendered, /<th scope="col">Name<\/th>/);
  assert.match(rendered, /<td><strong>A<\/strong><\/td><td>42<\/td>/);
  assert.match(rendered, /<a href="https:\/\/example.com\/docs\?a=1&amp;b=2" target="_blank" rel="noopener noreferrer">Open docs<\/a>/);
});

test('Markdown rejects unsafe links and keeps raw HTML escaped in every block', () => {
  const harness = createHarness();
  for (const href of ['javascript:alert', 'JaVaScRiPt:alert', 'data:text/html,test', 'vbscript:run', 'file:///etc/passwd', '//example.com', 'https://', 'https://good.com\\@evil.com', 'javascript&#58;alert']) {
    const rendered = harness.context.renderMarkdown(`[unsafe](${href})`);
    assert.doesNotMatch(rendered, /<a\b/i, href);
  }
  const rendered = harness.context.renderMarkdown('# <img src=x onerror=alert(1)>\n\n'
    + '- <svg onload=alert(1)>\n\n'
    + '| Name | Value |\n| --- | --- |\n| <script>x</script> | **<iframe>** |\n\n'
    + '```html\n</code></pre><img src=x onerror=alert(1)>\n```\n\n'
    + '[<img src=x>](https://example.com/"onclick="x)');
  assert.doesNotMatch(rendered, /<(?:img|svg|script|iframe)\b/i);
  assert.match(rendered, /&lt;img/);
  assert.match(rendered, /&lt;\/code&gt;&lt;\/pre&gt;/);
  assert.doesNotMatch(rendered, /href="javascript:/i);
  assert.equal(harness.context.safeLink('https://example.com/'), 'https://example.com/');
  assert.equal(harness.context.safeLink('http://example.com/'), 'http://example.com/');
});

test('long unfinished Markdown delimiters do not repeatedly scan the remaining text', () => {
  const harness = createHarness();
  const samples = ['['.repeat(200000), '[x]('.repeat(50000), '`'.repeat(200000)];
  const started = performance.now();
  for (const value of samples) assert.equal(harness.context.renderInlineMarkdown(value), value);
  // A generous budget allows slow CI hosts while catching the old
  // quadratic scans on unfinished delimiter sequences.
  assert.ok(performance.now() - started < 5000, 'unfinished syntax should remain inexpensive to display');
});

test('reset restores empty activity and composer hints', () => {
  const harness = createHarness();
  harness.context.resetView();
  assert.match(harness.document.getElementById('activity-list').textContent, /Execution progress/);
  assert.ok(harness.document.getElementById('activity-list').querySelector('.activity-empty'));
  assert.equal(harness.document.getElementById('activity-list').children[0].tagName, 'DIV');
  assert.match(harness.document.getElementById('stats').textContent, /AI/);
});

test('inspector supports explicit state and returns focus on close', () => {
  const harness = createHarness();
  let focusCount = 0;
  harness.document.getElementById('inspector-toggle').focus = () => { focusCount++; };
  harness.context.toggleInspector(true);
  harness.context.toggleInspector(true);
  assert.equal(harness.document.getElementById('inspector').hidden, false);
  assert.equal(harness.document.getElementById('inspector-toggle').getAttribute('aria-pressed'), 'true');
  harness.context.toggleInspector(false);
  assert.equal(harness.document.getElementById('inspector').hidden, true);
  assert.equal(focusCount, 1);
});

test('entering the compact layout closes the inspector and restores toggle focus', () => {
  const harness = createHarness();
  let resize;
  let focusCount = 0;
  harness.context.window.addEventListener = (name, listener) => { if (name === 'resize') resize = listener; };
  harness.document.getElementById('inspector-toggle').focus = () => { focusCount++; };
  harness.context.bindEvents();
  harness.context.toggleInspector(true);
  harness.context.window.innerWidth = 1100;
  resize();
  assert.equal(harness.document.getElementById('inspector').hidden, true);
  assert.equal(focusCount, 1);
  harness.context.toggleInspector(true);
  harness.context.window.innerWidth = 900;
  resize();
  assert.equal(harness.document.getElementById('inspector').hidden, false, 'a panel opened in compact mode remains usable while resizing within that mode');
});

test('suspended terminal alias alone is a waiting state, not an error', async () => {
  const harness = createHarness(async () => doneStream({ success: false, stop_reason: 'suspended', run_id: 'resume-123' }));
  await harness.context.run('background job');
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Waiting for background tasks');
  assert.match(harness.eventText(), /resume-123/);
  assert.ok(harness.events.every(event => event.args[0] !== 'error'));
});

test('a late reader result after stop cannot update or clear the replacement run', async () => {
  const oldChunk = deferred();
  const newResponse = deferred();
  let requests = 0;
  const response = streamResponse('');
  response.body.getReader = () => ({ read: () => oldChunk.promise, releaseLock() {} });
  const harness = createHarness(async () => ++requests === 1 ? response : newResponse.promise);
  const oldPromise = harness.context.run('old reader');
  await new Promise(resolve => setImmediate(resolve));
  harness.context.stop();
  const newPromise = harness.context.run('replacement task');
  const replacement = harness.evaluate('activeRun');
  oldChunk.resolve({ done: false, value: new TextEncoder().encode('event: answer\ndata: {"text":"late stale answer"}\n\n') });
  await oldPromise;
  assert.equal(harness.evaluate('activeRun'), replacement);
  assert.doesNotMatch(harness.eventText(), /late stale answer/);
  assert.equal(harness.document.getElementById('btn-stop').hidden, false);
  newResponse.resolve(doneStream());
  await newPromise;
});

function sseEvent(name, data) {
  return `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;
}

test('parsed evidence shows source pages and unverified image warnings safely', async () => {
  const harness = createHarness(async () => streamResponse(
    sseEvent('rag_result', { retrieval_id: 'parsed', evidence: [ragChunk({
      asset_id: 'asset-123', page_start: 2, page_end: 4,
      extraction_methods: ['native_text', 'image_unverified', 'image_model_description'],
    })] }) + sseEvent('done', { success: true }),
  ));
  await harness.context.run('parsed source');
  const trace = harness.document.getElementById('trace').textContent;
  assert.match(trace, /Source asset IDasset-123/);
  assert.match(trace, /Source pages2–4/);
  assert.match(trace, /Extraction methodnative_text/);
  assert.match(trace, /Image extraction method is unverified/);
  assert.match(trace, /rather than verbatim source text/);
});

function ragChunk(overrides = {}) {
  return {
    chunk_id: 'child-001', document_id: 'document-001', parent_chunk_id: 'section-001',
    title: 'Migraine', section_path: ['Symptoms', 'When to seek help'],
    text: 'A headache can be accompanied by nausea.\nThis is retrieved evidence.',
    source_url: 'https://medlineplus.gov/migraine.html', publisher: 'MedlinePlus',
    rank: 1, bm25_score: 0, dense_score: 0.812345678, rrf_score: 0.03125, rerank_score: 9,
    text_truncated: false, ...overrides,
  };
}

function citationSource(overrides = {}) {
  return {
    citation_index: 1, retrieval_id: 'retrieval-1', document_id: 'document-001', version: 'v5',
    title: 'Migraine', publisher: 'MedlinePlus', source_url: 'https://medlineplus.gov/migraine.html',
    section_path: ['Symptoms'], parent_chunk_id: 'section-001', chunk_ids: ['child-001', 'child-002'],
    start: 100, end: 180, text: 'Delivered source window.', source_spans: [{ chunk_id: 'child-001', start: 100, end: 140 }],
    text_truncated: false, metadata_truncated: false, ...overrides,
  };
}
function citationSnapshot(sources = [citationSource()], extra = {}) {
  return { version: 1, sources, truncated: false, ambiguous_indices: [], ...extra };
}

test('answer citations are native buttons scoped to their own saved source windows', () => {
  const harness = createHarness();
  const first = harness.context.addMessage('assistant', 'First answer [E1].', { citations: citationSnapshot() });
  const second = harness.context.addMessage('assistant', 'Second answer [E1].', { citations: citationSnapshot([citationSource({ text: 'Another turn source.' })]) });
  assert.match(first.answerBody.innerHTML, /<button type="button" class="citation-link" data-citation-index="1"/);
  assert.match(first.answerBody.innerHTML, /aria-label="Show source E1"/);
  assert.notEqual(first.citationTargets.get(1).getAttribute('id'), second.citationTargets.get(1).getAttribute('id'));
  assert.match(first.citationPanel.textContent, /Delivered source window/);
  assert.match(first.citationPanel.textContent, /Source versionv5/);
  assert.match(first.citationPanel.textContent, /Source character range \[start, end\)100–180/);
  assert.match(first.citationPanel.textContent, /Source spanschild-001: 100–140/);
  let focused = false;
  first.citationTargets.get(1).querySelector('summary').focus = () => { focused = true; };
  // Native buttons dispatch click for keyboard activation as well as pointers.
  const button = createElement('button');
  button.className = 'citation-link';
  button.setAttribute('data-citation-index', '1');
  first.answerBody.appendChild(button);
  first.answerBody.dispatchEvent({ type: 'click', target: button });
  assert.equal(first.citationPanel.open, true);
  assert.equal(first.citationTargets.get(1).open, true);
  assert.equal(focused, true);
  assert.equal(Boolean(second.citationTargets.get(1).open), false);
});

test('citation parsing skips inline and fenced code, escaped labels and ordinary links', () => {
  const harness = createHarness();
  const answer = harness.context.addMessage('assistant', '**Supported [E1]**\n\n`[E1]` and \\[E1] and [E1](https://example.com/source)\n\n```text\n[E1]\n```', { citations: citationSnapshot() });
  assert.equal((answer.answerBody.innerHTML.match(/class="citation-link"/g) || []).length, 1);
  assert.match(answer.answerBody.innerHTML, /<code>\[E1\]<\/code>/);
  assert.match(answer.answerBody.innerHTML, /<a href="https:\/\/example.com\/source"[^>]*>E1<\/a>/);
  assert.match(answer.answerBody.innerHTML, /<pre><code class="language-text">\[E1\]<\/code><\/pre>/);
});

test('old, missing and ambiguous citation labels stay explicitly unavailable', () => {
  const harness = createHarness();
  const legacy = harness.context.addMessage('assistant', 'Legacy [E1].');
  assert.match(legacy.answerBody.innerHTML, /\[E1\] unavailable/);
  assert.match(legacy.citationPanel.textContent, /Older conversations/);
  const duplicate = harness.context.addMessage('assistant', 'Ambiguous [E1]; absent [E2].', {
    citations: citationSnapshot([citationSource(), citationSource({ document_id: 'other-document' })], { truncated: true }),
  });
  assert.equal(duplicate.citationTargets.size, 0);
  assert.doesNotMatch(duplicate.answerBody.innerHTML, /class="citation-link"/);
  assert.match(duplicate.citationPanel.textContent, /Ambiguous citations: \[E1\]/);
  assert.match(duplicate.citationPanel.textContent, /Source mapping unavailable: \[E2\]/);
  assert.match(duplicate.citationPanel.textContent, /snapshot is truncated/);
  const invalid = harness.context.addMessage('assistant', '[E1]', { citations: { version: 99, sources: [citationSource()] } });
  assert.equal(invalid.citationTargets.size, 0);
});

test('citation source text stays literal and unsafe source links cannot become executable', () => {
  const harness = createHarness();
  const attack = '<img src=x onerror=alert(1)>';
  const answer = harness.context.addMessage('assistant', 'Answer [E1].', { citations: citationSnapshot([citationSource({
    title: attack, text: attack, source_url: 'javascript:alert(1)', text_truncated: true, metadata_truncated: true,
    extraction_methods: ['image_model_description'], asset_id: 'asset-1', page_start: 2, page_end: 3,
  })]) });
  const card = answer.citationTargets.get(1);
  assert.equal(card.querySelectorAll('img').length, 0);
  assert.equal(card.querySelectorAll('a').length, 0);
  assert.equal(card.querySelector('.rag-chunk-text').textContent, attack);
  assert.match(card.textContent, /Non-HTTP\(S\) link/);
  assert.match(card.textContent, /Display truncated/);
  assert.match(card.textContent, /Source pages2–3/);
  assert.match(card.textContent, /rather than verbatim source text/);
  assert.equal(card.children[0].tagName, 'SUMMARY');
  assert.equal(card.children[1], card.querySelector('.rag-chunk-text'));
  const metadataPosition = card.children.indexOf(card.querySelector('dl'));
  assert.ok(card.querySelectorAll('.rag-note').every(warning => card.children.indexOf(warning) < metadataPosition));
});

test('done citations bind live answers without borrowing Worker or earlier retrieval labels', async () => {
  const worker = { retrieval_id: 'worker-retrieval', agent_name: 'researcher', evidence: [ragChunk({ text: 'Worker source' })], delivery: { source_windows: [citationSource({ text: 'Worker window' })] } };
  const harness = createHarness(async () => streamResponse(
    sseEvent('rag_result', worker) + sseEvent('answer', { text: 'Final answer [E1].' })
    + sseEvent('done', { success: true, citations: citationSnapshot([citationSource({ text: 'Leader saved window' })]), subagents: [{ task_id: 'worker-1', rag_results: [worker] }] }),
  ));
  await harness.context.run('Research');
  const answer = harness.document.getElementById('trace').querySelector('.answer');
  assert.match(answer.citationPanel.textContent, /Leader saved window/);
  assert.doesNotMatch(answer.citationPanel.textContent, /Worker window/);
  assert.match(answer.answerBody.innerHTML, /class="citation-link"/);
  assert.equal(answer.citationsPending, false);
  const empty = createHarness(async () => streamResponse(
    sseEvent('rag_result', worker) + sseEvent('answer', { text: '[E1]' })
    + sseEvent('done', { success: true, citations: citationSnapshot([]) }),
  ));
  await empty.context.run('Research');
  assert.equal(empty.document.getElementById('trace').querySelector('.answer').citationTargets.size, 0);
  assert.match(empty.document.getElementById('trace').querySelector('.answer').answerBody.innerHTML, /unavailable/);
});

test('interrupted streams change pending citations to unavailable without inventing a mapping', async () => {
  const harness = createHarness(async () => streamResponse(sseEvent('answer', { text: 'Partial [E1].' })));
  await harness.context.run('Research');
  const answer = harness.document.getElementById('trace').querySelector('.answer');
  assert.equal(answer.citationsPending, false);
  assert.match(answer.answerBody.innerHTML, /\[E1\] unavailable/);
  assert.equal(answer.citationTargets.size, 0);
});

test('history and HTTP resume restore saved citation snapshots with independently scoped sources', async () => {
  const history = createHarness(async () => jsonResponse({ messages: [
    { role: 'assistant', content: 'Saved answer [E1].', citations: citationSnapshot([citationSource({ text: 'Historical window' })]) },
    { role: 'assistant', content: 'Old answer [E1].' },
  ] }));
  await history.context.selectConversation('older-conversation');
  const answers = history.document.getElementById('trace').querySelectorAll('.answer');
  assert.match(answers[0].citationPanel.textContent, /Historical window/);
  assert.match(answers[0].answerBody.innerHTML, /class="citation-link"/);
  assert.match(answers[1].answerBody.innerHTML, /unavailable/);
  const resumed = createHarness(async url => jsonResponse(url.includes('/api/conversations/') ? { messages: [] } : {
    success: true, stop_reason: 'finished', answer: 'Recovered [E1].', conversation_id: 'saved-conversation',
    citations: citationSnapshot([citationSource({ text: 'Resumed window' })]),
  }));
  seedUnfinished(resumed);
  await resumed.context.recoverUnfinished('saved-run');
  const recovered = resumed.document.getElementById('trace').querySelector('.answer');
  assert.match(recovered.answerBody.innerHTML, /class="citation-link"/);
  assert.match(recovered.citationPanel.textContent, /Resumed window/);
});

test('delivery cards display E labels and actual windows independently from rerank positions', async () => {
  const harness = createHarness(async () => streamResponse(sseEvent('rag_result', {
    retrieval_id: 'retrieval-7', evidence: [ragChunk({ text: 'Full reranked text', rank: 1 })],
    delivery: { status: 'insufficient', selected_count: 2, omitted_count: 1, source_window_count: 1,
      selected_ids: ['child-001', 'child-002'], omitted_ids: ['child-003'],
      source_windows: [citationSource({ citation_index: 7, text: 'Actual delivered window', text_truncated: true })],
      selected_ids_truncated: true, truncated: true,
    },
  }) + sseEvent('done', { success: true })));
  await harness.context.run('Research');
  const retrieval = harness.document.getElementById('trace').querySelector('.rag-result');
  const delivery = retrieval.querySelector('.rag-delivery');
  assert.match(delivery.textContent, /\[E7\]/);
  assert.match(delivery.textContent, /Actual delivered window/);
  assert.doesNotMatch(delivery.textContent, /Full reranked text/);
  assert.match(delivery.textContent, /Selected chunks: 2 · Omitted chunks: 1 · Source windows: 1/);
  assert.match(delivery.textContent, /Omitted chunk IDschild-003/);
  assert.match(delivery.textContent, /Delivery display truncated/);
  assert.match(delivery.textContent, /Delivery status: insufficient/);
  assert.match(retrieval.textContent, /#1 · Migraine/);
  assert.match(retrieval.textContent, /Full reranked text/);
});

test('delivery media metadata comes from the whole window and never borrows a matched chunk page range', () => {
  const harness = createHarness();
  const chunk = ragChunk({ asset_id: 'asset-1', page_start: 2, page_end: 2, extraction_methods: ['native_text'] });
  const legacy = harness.context.renderDelivery({ delivery: { source_windows: [citationSource()] } }, [chunk]);
  assert.match(legacy.textContent, /Extraction method and page coverage for this delivery window are incomplete/);
  assert.doesNotMatch(legacy.textContent, /Source pages2/);
  assert.doesNotMatch(legacy.textContent, /Extraction methodnative_text/);
  const current = harness.context.renderDelivery({ delivery: { source_windows: [citationSource({
    asset_id: 'asset-1', page_start: 2, page_end: 5, extraction_methods: ['native_text', 'image_model_description'],
  })] } }, [chunk]);
  assert.match(current.textContent, /Source pages2–5/);
  assert.match(current.textContent, /image_model_description/);
  assert.doesNotMatch(current.textContent, /page coverage for this delivery window are incomplete/);
  const windowCard = current.querySelector('.rag-chunk');
  assert.equal(windowCard.children[1], windowCard.querySelector('.rag-chunk-text'));
  const ranked = harness.context.renderRagChunk(chunk, 0);
  assert.match(ranked.textContent, /Source pages2/);
  assert.ok(ranked.children.indexOf(ranked.querySelector('dl')) < ranked.children.indexOf(ranked.querySelector('.rag-chunk-text')));
});

test('Markdown exports retain each answer source snapshot, coordinates and unavailable warnings', () => {
  const harness = createHarness();
  harness.context.addMessage('assistant', 'First [E1].', { citations: citationSnapshot([citationSource({ text: '<script>source</script>\nSecond line', metadata_truncated: true })], { truncated: true }) });
  harness.context.addMessage('assistant', 'Second [E1].', { citations: citationSnapshot([citationSource({ title: 'Different turn', text: 'Different source' })]) });
  harness.context.addMessage('assistant', 'Legacy [E1].');
  const exported = harness.context.conversationMarkdown();
  assert.equal((exported.match(/### Sources for this answer/g) || []).length, 3);
  assert.match(exported, /#### \[E1\] Migraine/);
  assert.match(exported, /#### \[E1\] Different turn/);
  assert.match(exported, /Source character range \[start, end\): 100–180/);
  assert.match(exported, /Version: v5/);
  assert.match(exported, /Source: <https:\/\/medlineplus.gov\/migraine.html>/);
  assert.match(exported, /> \\<script\\>source\\<\/script\\>/);
  assert.match(exported, /Source mapping unavailable for this answer/);
  assert.match(exported, /Source snapshot truncated/);
});

test('routing appears before start, preserves normalized input, and updates repeated phases', async () => {
  const planned = {
    route: 'retrieval', original_task: '偏头疼什么表现', normalized_task: '偏头痛有哪些常见症状？',
    rewritten: true, needs_retrieval: true, reasoning: '医疗问题需要知识库证据。',
    skill_names: ['medical-evidence-answer'], router_enabled: true, routing_source: 'model', phase: 'planned',
  };
  const harness = createHarness(async () => streamResponse(
    sseEvent('routing', { ...planned, reasoning: '第一次分类' })
    + sseEvent('routing', planned) + sseEvent('start', { route: 'react' })
    + sseEvent('done', { success: true }), 7,
  ));
  await harness.context.run('偏头疼什么表现');
  const trace = harness.document.getElementById('trace');
  const cards = trace.querySelectorAll('.routing');
  assert.equal(cards.length, 1);
  assert.match(cards[0].textContent, /Intent classificationMedical knowledge retrieval/);
  assert.match(cards[0].textContent, /偏头疼什么表现/);
  assert.match(cards[0].textContent, /Normalized question · Rewritten偏头痛有哪些常见症状？/);
  assert.match(cards[0].textContent, /医疗问题需要知识库证据/);
  assert.match(cards[0].textContent, /medical-evidence-answer/);
  assert.doesNotMatch(cards[0].textContent, /第一次分类/);
  assert.equal(trace.querySelectorAll('.rag-result').length, 0);
  assert.match(trace.querySelector('.process-hint').textContent, /Intent classification/);
});

test('route escalation, disabled routing, and fallbacks are not presented as fresh model classifications', async () => {
  for (const [routingSource, expected] of [['disabled', /Intent classification is disabled/], ['fallback', /fallback execution plan/], ['static', /without model intent classification/]]) {
    const harness = createHarness(async () => streamResponse(
      sseEvent('routing', { route: 'direct', routing_source: routingSource, phase: 'planned' })
      + sseEvent('routing', { route: 'react', classified_route: 'direct', execution_route: 'retrieval', needs_retrieval: false, phase: 'escalated' })
      + sseEvent('done', { success: true }),
    ));
    await harness.context.run('question');
    const cards = harness.document.getElementById('trace').querySelectorAll('.routing');
    assert.equal(cards.length, 2);
    assert.match(cards[0].textContent, expected);
    assert.match(cards[0].textContent, /Normalized questionNot provided/);
    assert.match(cards[1].textContent, /Execution route escalatedTools and multi-step reasoning/);
    assert.match(cards[1].textContent, /Initial model classificationDirect answer/);
    assert.match(cards[1].textContent, /Actual execution routeMedical knowledge retrieval/);
  }
});

test('RAG shows final chunks and clearly distinguishes document IDs from parent section IDs', async () => {
  const evidence = ragChunk({ document_id: `doc-${'x'.repeat(250)}` });
  const candidate = ragChunk({ chunk_id: 'candidate-child', document_id: 'candidate-document', rerank_score: null });
  const harness = createHarness(async () => streamResponse(
    sseEvent('rag_result', {
      retrieval_id: 'retrieve-1', origin: 'initial', agent_name: 'leader', query: '偏头痛症状',
      status: 'sufficient', evidence_count: 1, candidate_count: 1, evidence: [evidence], candidates: [candidate],
    }) + sseEvent('done', { success: true }), 11,
  ));
  await harness.context.run('症状');
  const card = harness.document.getElementById('trace').querySelector('.rag-result');
  assert.equal(card.tagName, 'DETAILS');
  assert.equal(card.open, true);
  assert.match(card.textContent, /RAG retrieval #1 · Initial automatic retrievalSufficient evidence/);
  assert.match(card.textContent, /Candidates: 1 → Final evidence: 1 · leader/);
  const chunks = card.querySelectorAll('.rag-chunk');
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].tagName, 'DETAILS');
  assert.equal(chunks[0].children[0].tagName, 'SUMMARY');
  assert.match(chunks[0].textContent, new RegExp(`Parent document ID \\(document_id\\)${evidence.document_id}`));
  assert.match(chunks[0].textContent, /Child chunk ID \(chunk_id\)child-001/);
  assert.match(chunks[0].textContent, /Parent section chunk ID \(parent_chunk_id\)section-001/);
  assert.equal(chunks[0].querySelector('.rag-chunk-text').textContent, evidence.text);
  assert.match(chunks[0].querySelector('.rag-scores').textContent, /BM25 0Dense 0\.812346RRF 0\.03125Rerank 9/);
  assert.doesNotMatch(chunks[1].querySelector('.rag-scores').textContent, /Rerank/);
  const link = chunks[0].querySelector('a');
  assert.equal(link.getAttribute('href'), evidence.source_url);
  assert.equal(link.getAttribute('rel'), 'noopener noreferrer');
  assert.equal(link.getAttribute('target'), '_blank');
  const candidates = card.querySelector('.rag-candidates');
  assert.equal(Boolean(candidates.open), false);
  assert.match(candidates.textContent, /before reranking/);
  assert.match(candidates.textContent, /candidate-document/);
  assert.match(html, /\.trace-fields dd\{[^}]*overflow-wrap:anywhere/);
});

test('empty, degraded, conflicting and failed retrievals retain their actual status and truncation notices', async () => {
  const states = [['insufficient', 'Insufficient evidence'], ['conflicting', 'Conflicting evidence'], ['stale', 'Evidence may be outdated'], ['retrieval_failed', 'Retrieval failed']];
  const harness = createHarness(async () => streamResponse(
    states.map(([status], index) => sseEvent('rag_result', {
      retrieval_id: `status-${index}`, status, origin: 'tool', query: 'query',
      evidence_count: 0, candidate_count: 0, evidence: [], candidates: [],
      degraded_components: ['dense'], missing_information: ['需要补充年龄'],
    })).join('')
    + sseEvent('rag_result', { retrieval_id: 'truncated', status: 'sufficient', evidence_count: 2, candidate_count: 8,
      evidence: [ragChunk({ text_truncated: true })], candidates: [ragChunk()], payload_truncated: true, candidates_truncated: true })
    + sseEvent('done', { success: true }),
  ));
  await harness.context.run('query');
  const cards = harness.document.getElementById('trace').querySelectorAll('.rag-result');
  assert.equal(cards.length, 5);
  states.forEach(([, label], index) => {
    assert.match(cards[index].querySelector('.trace-badge').textContent, new RegExp(label));
    assert.match(cards[index].textContent, /No final evidence was selected for this retrieval/);
    assert.match(cards[index].textContent, /Degraded components: dense/);
    assert.match(cards[index].textContent, /需要补充年龄/);
    assert.equal(cards[index].querySelectorAll('.rag-chunk').length, 0);
  });
  assert.match(cards[4].textContent, /only part of this chunk text is shown/);
  assert.match(cards[4].textContent, /showing 1 \/ 2 final evidence entries/);
  assert.match(cards[4].textContent, /showing 1 \/ 8 candidates/);
});

test('routing and retrieved metadata stay literal text and unsafe source URLs never become links', async () => {
  const malicious = '<img src=x onerror="alert(1)"><script>alert(2)</script>';
  const unsafeURLs = ['javascript:alert(1)', 'data:text/html,hello', 'file:///C:/secret', '//evil.example', 'https://good.example\\@evil.example'];
  const harness = createHarness(async () => streamResponse(
    sseEvent('routing', { route: 'retrieval', original_task: malicious, normalized_task: malicious, reasoning: malicious, skill_names: [malicious] })
    + sseEvent('rag_result', { query: malicious, evidence: unsafeURLs.map(source_url => ragChunk({
      title: malicious, text: malicious, document_id: malicious, parent_chunk_id: malicious, publisher: malicious,
      chunk_id: malicious, section_path: [malicious], source_url,
    })), candidates: [] }) + sseEvent('done', { success: true }),
  ));
  await harness.context.run('safe render');
  const trace = harness.document.getElementById('trace');
  assert.equal(trace.querySelectorAll('img,script,iframe,a').length, 0);
  for (const body of trace.querySelectorAll('.rag-chunk-text')) {
    assert.equal(body.textContent, malicious);
    assert.equal(body.innerHTML, escapeHTML(malicious));
  }
  for (const field of trace.querySelectorAll('dd')) assert.doesNotMatch(field.innerHTML, /<(?:img|script|iframe)\b/i);
  assert.match(trace.querySelector('.rag-result').textContent, /Non-HTTP\(S\) link; cannot be opened/);
});

test('routing text and metadata truncation are explicit even when evidence counts look complete', async () => {
  for (const truncated of [false, true]) {
    const harness = createHarness(async () => streamResponse(
      sseEvent('routing', { route: 'retrieval', original_task: 'partial question', text_truncated: truncated })
      + sseEvent('rag_result', { evidence_count: 1, evidence: [ragChunk({ document_id: 'partial-document-id', metadata_truncated: truncated })], evidence_truncated: truncated })
      + sseEvent('done', { success: true }),
    ));
    await harness.context.run('truncation warnings');
    const trace = harness.document.getElementById('trace');
    const route = trace.querySelector('.routing');
    const retrieval = trace.querySelector('.rag-result');
    const chunk = retrieval.querySelector('.rag-chunk');
    if (truncated) {
      assert.match(route.querySelector('.warning').textContent, /only part of the question or routing rationale is shown/);
      assert.match(chunk.querySelector('summary').textContent, /Metadata truncated/);
      assert.match(chunk.querySelector('.warning').textContent, /Do not use truncated IDs as exact lookup keys/);
      assert.match(retrieval.textContent, /some final evidence details were omitted/);
    } else {
      assert.doesNotMatch(route.textContent, /Display truncated/);
      assert.doesNotMatch(chunk.textContent, /Metadata truncated|truncated IDs/);
      assert.doesNotMatch(retrieval.textContent, /some final evidence details were omitted/);
    }
  }
});

test('retrieval IDs deduplicate repeated updates and completed Worker results without mixing calls', async () => {
  const initial = { retrieval_id: 'same-retrieval', origin: 'initial', query: 'initial query', evidence: [ragChunk()], candidates: [] };
  const worker = { retrieval_id: 'worker-retrieval', origin: 'tool', query: 'worker query', agent_name: 'researcher', evidence: [ragChunk({ document_id: 'worker-document' })] };
  const harness = createHarness(async () => streamResponse(
    sseEvent('rag_result', initial) + sseEvent('rag_result', { ...initial, status: 'sufficient' })
    + sseEvent('done', { success: true, subagents: [{ task_id: 'worker-1', status: 'succeeded', rag_results: [initial, worker] }] }),
  ));
  await harness.context.run('research');
  const trace = harness.document.getElementById('trace');
  const cards = trace.querySelectorAll('.rag-result');
  assert.equal(cards.length, 2);
  assert.match(cards[0].textContent, /initial query/);
  assert.doesNotMatch(cards[0].textContent, /worker-document/);
  assert.match(cards[1].textContent, /RAG retrieval #2 · Tool retrieval/);
  assert.match(cards[1].textContent, /researcher/);
  assert.match(cards[1].textContent, /worker-document/);
  assert.match(trace.querySelector('.process-hint').textContent, /2 retrievals/);
});

test('missing and malformed optional trace fields are tolerated without inventing evidence', async () => {
  const harness = createHarness(async () => streamResponse(
    sseEvent('routing', { route: '__proto__', skill_names: { bad: true } })
    + sseEvent('rag_result', { status: '__proto__', evidence: [null, [], 'bad', {}], candidates: 'bad', evidence_count: '100', candidate_count: -1, missing_information: {}, degraded_components: null })
    + sseEvent('done', { success: true }),
  ));
  await harness.context.run('partial event');
  const trace = harness.document.getElementById('trace');
  assert.match(trace.querySelector('.routing').textContent, /Route not provided/);
  const card = trace.querySelector('.rag-result');
  assert.match(card.textContent, /Candidates: 0 → Final evidence: 1/);
  assert.match(card.textContent, /No chunk text was provided for this entry/);
  assert.match(card.textContent, /Parent document ID \(document_id\)Not provided/);
  assert.equal(card.querySelectorAll('.rag-chunk').length, 1);
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Completed');
});

test('stopped and cleared runs cannot append late routing or RAG cards to a new conversation', async () => {
  const responses = [deferred(), deferred()];
  let requests = 0;
  const harness = createHarness(() => responses[requests++].promise);
  const first = harness.context.run('old question');
  const oldRun = harness.evaluate('activeRun');
  harness.context.handleStreamEvent(oldRun, 'routing', { route: 'retrieval', original_task: 'old route' });
  harness.context.handleStreamEvent(oldRun, 'rag_result', { retrieval_id: 'old', evidence: [ragChunk({ text: 'old evidence' })] });
  harness.context.newConversation();
  const second = harness.context.run('new question');
  const nextRun = harness.evaluate('activeRun');
  harness.context.handleStreamEvent(oldRun, 'routing', { original_task: 'late route' });
  harness.context.handleStreamEvent(oldRun, 'rag_result', { retrieval_id: 'late', evidence: [ragChunk({ text: 'late evidence' })] });
  responses[0].resolve(streamResponse(sseEvent('rag_result', { evidence: [ragChunk({ text: 'stale stream' })] }) + sseEvent('done', { success: true })));
  await first;
  assert.equal(harness.evaluate('activeRun'), nextRun);
  responses[1].resolve(streamResponse(sseEvent('rag_result', { retrieval_id: 'new', evidence: [ragChunk({ text: 'new evidence' })] }) + sseEvent('done', { success: true })));
  await second;
  const trace = harness.document.getElementById('trace');
  assert.equal(trace.querySelectorAll('.routing').length, 0);
  assert.equal(trace.querySelectorAll('.rag-result').length, 1);
  assert.match(trace.textContent, /RAG retrieval #1/);
  assert.match(trace.textContent, /new evidence/);
  assert.doesNotMatch(trace.textContent, /old evidence|late evidence|late route|stale stream/);
});

function unfinishedTask(extra = {}) {
  return {
    run_id: 'saved-run', task: 'Analyze the saved report', conversation_id: 'saved-conversation',
    status: 'suspended', ready: true, resume_available: true, restart_available: false,
    created_at: 1789200000, updated_at: 1789200010, pending_jobs: [], ...extra,
  };
}

function seedUnfinished(harness, items = [unfinishedTask()]) {
  harness.context.__unfinishedItems = items;
  harness.evaluate('unfinishedItems = __unfinishedItems; unfinishedOpen = true; renderUnfinished();');
}

test('unfinished tasks are fetched only on user request and pagination never resumes work', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    return jsonResponse(calls.length === 1
      ? { runs: [unfinishedTask()], next_cursor: 'page+two/&' }
      : { runs: [unfinishedTask({ run_id: 'second', task: 'Another task' })], next_cursor: null });
  });
  assert.equal(calls.length, 0);
  harness.context.toggleUnfinished(true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /\/api\/runs\?limit=20$/);
  assert.equal(harness.document.getElementById('unfinished-panel').hidden, false);
  assert.match(harness.document.getElementById('unfinished-body').textContent, /Analyze the saved report/);
  assert.equal(harness.document.getElementById('unfinished-more').hidden, false);
  await harness.context.refreshUnfinished(true);
  assert.match(calls[1].url, /cursor=page%2Btwo%2F%26/);
  assert.equal(harness.evaluate('unfinishedItems.length'), 2);
  assert.equal(harness.document.getElementById('unfinished-more').hidden, true);
  assert.ok(calls.every(call => call.options.method !== 'POST'));
});

test('unfinished cards show human task details safely and allow only explicit eligible actions', () => {
  const harness = createHarness();
  const malicious = '<img src=x onerror=alert(1)>';
  seedUnfinished(harness, [
    unfinishedTask({ task: malicious, message: malicious, pending_jobs: [{ status: 'running' }] }),
    unfinishedTask({ run_id: 'waiting', ready: false }),
    unfinishedTask({ run_id: 'claimed', status: 'claimed' }),
    unfinishedTask({ run_id: 'running', status: 'running' }),
    unfinishedTask({ run_id: 'stopped', status: 'interrupted', restart_available: true }),
  ]);
  const body = harness.document.getElementById('unfinished-body');
  assert.match(body.textContent, /<img src=x onerror=alert\(1\)>/);
  assert.equal(body.querySelectorAll('img').length, 0);
  assert.match(body.textContent, /1 running/);
  assert.match(body.textContent, /Resume already started/);
  assert.deepEqual(body.querySelectorAll('button').map(button => button.disabled), [false, true, true, true, false, false]);
  assert.equal(body.querySelectorAll('button').at(-2).textContent, 'Review and restart');
});

test('closing or changing accounts discards delayed unfinished-list responses', async () => {
  for (const changeAccount of [false, true]) {
    const late = deferred();
    let signal;
    const harness = createHarness(async (_url, options) => { signal = options.signal; return late.promise; });
    harness.context.toggleUnfinished(true);
    if (changeAccount) harness.context.showLogin('Account changed');
    else harness.context.toggleUnfinished(false);
    late.resolve(jsonResponse({ runs: [unfinishedTask({ task: 'Old private task' })] }));
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(signal.aborted, true);
    assert.equal(harness.document.getElementById('unfinished-panel').hidden, true);
    assert.doesNotMatch(harness.document.getElementById('unfinished-body').textContent, /Old private task/);
  }
});

test('a newer unfinished refresh wins over a late older page', async () => {
  const responses = [deferred(), deferred()];
  let count = 0;
  const harness = createHarness(() => responses[count++].promise);
  harness.context.toggleUnfinished(true);
  const refresh = harness.context.refreshUnfinished();
  responses[1].resolve(jsonResponse({ runs: [unfinishedTask({ task: 'Current task' })] }));
  await refresh;
  responses[0].resolve(jsonResponse({ runs: [unfinishedTask({ task: 'Outdated task' })] }));
  await new Promise(resolve => setImmediate(resolve));
  const body = harness.document.getElementById('unfinished-body');
  assert.match(body.textContent, /Current task/);
  assert.doesNotMatch(body.textContent, /Outdated task/);
});

test('resume discovers a missing local conversation and renders its answer and metrics there', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    if (url.includes('/api/conversations/')) return jsonResponse({ messages: [{ role: 'user', content: 'Analyze the saved report' }] });
    return jsonResponse({ success: true, stop_reason: 'finished', answer: 'Recovered **answer**', conversation_id: 'saved-conversation', steps: 4, tokens: 321, subagents: [] });
  });
  seedUnfinished(harness);
  await harness.context.recoverUnfinished('saved-run');
  assert.equal(harness.evaluate('currentConversationId'), 'saved-conversation');
  assert.equal(harness.evaluate("conversations.find(item => item.id === 'saved-conversation').title"), 'Analyze the saved report');
  assert.equal(calls.length, 2);
  assert.match(calls[1].url, /\/api\/runs\/saved-run\/resume$/);
  assert.equal(calls[1].options.method, 'POST');
  assert.equal(calls[0].options.signal, calls[1].options.signal);
  assert.match(harness.eventText(), /Recovered \*\*answer\*\*/);
  assert.equal(harness.evaluate("visibleMessages.filter(item => item.role === 'user').length"), 1);
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Completed');
  assert.equal(harness.document.getElementById('metric-tokens').textContent, '321');
  assert.equal(harness.evaluate('activeRun'), null);
  assert.equal(harness.evaluate('unfinishedItems.length'), 0);
});

test('repeated resume clicks and Send cannot launch another turn while history is loading', async () => {
  const history = deferred();
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    if (url.includes('/api/conversations/')) return history.promise;
    return jsonResponse({ success: true, stop_reason: 'finished', answer: 'Done' });
  });
  seedUnfinished(harness);
  const first = harness.context.recoverUnfinished('saved-run');
  const active = harness.evaluate('activeRun');
  await harness.context.recoverUnfinished('saved-run');
  await harness.context.run('another task');
  assert.equal(harness.evaluate('activeRun'), active);
  assert.equal(calls.length, 1);
  history.resolve(jsonResponse({ messages: [] }));
  await first;
  assert.equal(calls.filter(call => call.options.method === 'POST').length, 1);
});

test('Disconnect aborts a resume and late JSON cannot replace a newer turn', async () => {
  const resume = deferred();
  const next = deferred();
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    if (url.includes('/api/conversations/')) return jsonResponse({ messages: [] });
    if (url.endsWith('/resume')) return resume.promise;
    return next.promise;
  });
  seedUnfinished(harness);
  const old = harness.context.recoverUnfinished('saved-run');
  await new Promise(resolve => setImmediate(resolve));
  const signal = calls.find(call => call.url.endsWith('/resume')).options.signal;
  harness.context.stop();
  assert.equal(signal.aborted, true);
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Disconnected');
  const current = harness.context.run('new task');
  const replacement = harness.evaluate('activeRun');
  resume.resolve(jsonResponse({ success: true, stop_reason: 'finished', answer: 'Late recovered answer' }));
  await old;
  assert.equal(harness.evaluate('activeRun'), replacement);
  assert.doesNotMatch(harness.eventText(), /Late recovered answer/);
  next.resolve(doneStream());
  await current;
});

test('Disconnect during recovery history loading prevents the resume POST', async () => {
  const history = deferred();
  const calls = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return history.promise; });
  seedUnfinished(harness);
  const opening = harness.context.recoverUnfinished('saved-run');
  harness.context.stop();
  assert.equal(harness.elements.get('welcome').hidden, true);
  history.resolve(jsonResponse({ messages: [{ role: 'assistant', content: 'Late history' }] }));
  await opening;
  assert.equal(calls.length, 1);
  assert.equal(calls[0].options.signal.aborted, true);
  assert.equal(harness.evaluate('activeRun'), null);
  assert.doesNotMatch(harness.eventText(), /Late history/);
});

test('changing accounts while reading a resumed JSON body clears all private recovery state', async () => {
  const body = deferred();
  const harness = createHarness(async url => url.includes('/api/conversations/')
    ? jsonResponse({ messages: [] }) : { ok: true, status: 200, json: () => body.promise });
  harness.evaluate("authEnabled = true; authUser = {user_id:'alice',username:'Alice'}");
  seedUnfinished(harness);
  const resuming = harness.context.recoverUnfinished('saved-run');
  await new Promise(resolve => setImmediate(resolve));
  harness.context.showLogin('Sign in again');
  body.resolve({ success: true, stop_reason: 'finished', answer: 'Alice private answer' });
  await resuming;
  assert.equal(harness.document.getElementById('trace').textContent, '');
  assert.equal(harness.document.getElementById('unfinished-body').textContent, '');
  assert.equal(harness.evaluate('unfinishedItems.length'), 0);
  assert.equal(harness.evaluate('activeRun'), null);
});

test('switching conversations while a resume is pending suppresses the old result', async () => {
  const response = deferred();
  const harness = createHarness(async url => url.endsWith('/resume') ? response.promise : jsonResponse({ messages: [] }));
  seedUnfinished(harness);
  const resuming = harness.context.recoverUnfinished('saved-run');
  await new Promise(resolve => setImmediate(resolve));
  await harness.context.selectConversation('another');
  response.resolve(jsonResponse({ success: true, stop_reason: 'finished', answer: 'Wrong conversation answer' }));
  await resuming;
  assert.equal(harness.evaluate('currentConversationId'), 'another');
  assert.doesNotMatch(harness.document.getElementById('trace').textContent, /Wrong conversation answer/);
});

test('interrupted tasks fill the original conversation draft without restarting automatically', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return jsonResponse({ messages: [] }); });
  seedUnfinished(harness, [unfinishedTask({ status: 'interrupted', restart_available: true, resume_available: false })]);
  await harness.context.recoverUnfinished('saved-run', 'restart');
  assert.equal(harness.document.getElementById('task').value, 'Analyze the saved report');
  assert.equal(harness.evaluate('currentConversationId'), 'saved-conversation');
  assert.equal(calls.length, 1);
  assert.ok(calls.every(call => call.options.method !== 'POST'));
  assert.match(harness.eventText(), /Some earlier actions may already have completed/);
  assert.match(harness.eventText(), /select Send/);
  assert.equal(harness.evaluate('activeRun'), null);
});

test('re-suspended resume results show a Fetch action and never auto-poll or auto-resume', async () => {
  const calls = [];
  const harness = createHarness(async (url, options) => {
    calls.push({ url, options });
    return jsonResponse(url.includes('/api/conversations/') ? { messages: [] }
      : { success: false, stop_reason: 'suspended_on_jobs', run_id: 'saved-run', steps: 2, tokens: 10 });
  });
  seedUnfinished(harness);
  await harness.context.recoverUnfinished('saved-run');
  assert.equal(calls.length, 2);
  assert.equal(harness.document.getElementById('metric-status').textContent, 'Waiting for background tasks');
  assert.ok(harness.document.getElementById('trace').querySelectorAll('button').some(button => button.textContent === 'Fetch unfinished tasks'));
  assert.equal(harness.evaluate('unfinishedItems[0].resume_available'), false);
  assert.ok(harness.events.every(event => event.args[0] !== 'error'));
});

test('stale, missing and overloaded resume errors are visible and require a fresh status check', async () => {
  for (const status of [404, 409, 429, 503]) {
    const harness = createHarness(async url => url.includes('/api/conversations/') ? jsonResponse({ messages: [] })
      : { ok: false, status, json: async () => ({ detail: `Service response ${status}` }) });
    seedUnfinished(harness);
    await harness.context.recoverUnfinished('saved-run');
    assert.match(harness.eventText(), new RegExp(`Service response ${status}`));
    assert.equal(harness.evaluate('activeRun'), null);
    assert.equal(harness.evaluate('unfinishedItems[0].resume_available'), false);
  }
});

test('empty and unavailable task lists show useful status without creating a turn', async () => {
  for (const response of [jsonResponse({ runs: [], next_cursor: null }), { ok: false, status: 503, json: async () => ({ detail: 'Store unavailable' }) }]) {
    const harness = createHarness(async () => response);
    harness.context.toggleUnfinished(true);
    await new Promise(resolve => setImmediate(resolve));
    assert.match(harness.document.getElementById('unfinished-status').textContent, /No unfinished tasks|Store unavailable/);
    assert.equal(harness.evaluate('activeRun'), null);
    assert.equal(harness.document.getElementById('unfinished-refresh').disabled, false);
  }
});

test('mismatched resume conversation and unconfirmed response never render an answer', async () => {
  for (const result of [{ success: true, stop_reason: 'finished', conversation_id: 'wrong', answer: 'Mismatched answer' }, { answer: 'Unconfirmed answer' }]) {
    const harness = createHarness(async url => jsonResponse(url.includes('/api/conversations/') ? { messages: [] } : result));
    seedUnfinished(harness);
    await harness.context.recoverUnfinished('saved-run');
    assert.equal(harness.evaluate("visibleMessages.some(item => item.role === 'assistant')"), false);
    assert.match(harness.eventText(), /Could not resume task/);
  }
});

test('the visible Disconnect control names its action and suspended notices expose recovery', () => {
  assert.match(html, /id="btn-stop"[^>]*aria-label="Disconnect current turn"/);
  assert.match(html, /<span>Disconnect<\/span>/);
  assert.match(html, /id="unfinished-toggle"[^>]*[\s\S]*?Fetch unfinished tasks/);
  assert.doesNotMatch(source, /Use the service resume endpoint/);
});

test('recovery keeps drafts with their original conversation and preserves edits made while loading', async () => {
  const loading = deferred();
  const harness = createHarness(async url => url.includes('saved-conversation') ? loading.promise : jsonResponse({ messages: [] }));
  harness.document.getElementById('task').value = 'Draft from the original conversation';
  seedUnfinished(harness, [unfinishedTask({ status: 'interrupted', restart_available: true })]);
  const opening = harness.context.recoverUnfinished('saved-run', 'restart');
  assert.equal(harness.document.getElementById('task').value, '');
  harness.document.getElementById('task').value = 'New draft typed while loading';
  loading.resolve(jsonResponse({ messages: [] }));
  await opening;
  assert.equal(harness.document.getElementById('task').value, 'New draft typed while loading');
  const replace = harness.document.getElementById('trace').querySelectorAll('button').find(button => button.textContent === 'Replace draft with saved task');
  assert.ok(replace);
  replace.dispatchEvent({ type: 'click' });
  assert.equal(harness.document.getElementById('task').value, 'Analyze the saved report');
  await harness.context.selectConversation('current');
  assert.equal(harness.document.getElementById('task').value, 'Draft from the original conversation');
  harness.context.showLogin();
  assert.equal(harness.evaluate('conversationDrafts.size'), 0);
});

test('a delayed list cannot reinsert a completed resume as an enabled action', async () => {
  const resume = deferred();
  const list = deferred();
  let listSignal;
  const harness = createHarness(async (url, options) => {
    if (url.endsWith('/resume')) return resume.promise;
    if (url.includes('/api/runs?')) { listSignal = options.signal; return list.promise; }
    return jsonResponse({ messages: [] });
  });
  seedUnfinished(harness);
  const resuming = harness.context.recoverUnfinished('saved-run');
  await new Promise(resolve => setImmediate(resolve));
  harness.context.toggleUnfinished(true);
  resume.resolve(jsonResponse({ success: true, stop_reason: 'finished', answer: 'Done' }));
  await resuming;
  assert.equal(listSignal.aborted, true);
  list.resolve(jsonResponse({ runs: [unfinishedTask()], next_cursor: null }));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(harness.evaluate('unfinishedItems.length'), 0);
  assert.equal(harness.document.getElementById('unfinished-body').querySelectorAll('button').length, 0);
});

test('failed resume invalidates the current refreshed row rather than a captured old item', async () => {
  const resume = deferred();
  const harness = createHarness(async url => url.endsWith('/resume') ? resume.promise
    : jsonResponse(url.includes('/api/runs?') ? { runs: [unfinishedTask({ task: 'Fresh list copy' })] } : { messages: [] }));
  seedUnfinished(harness);
  const resuming = harness.context.recoverUnfinished('saved-run');
  await new Promise(resolve => setImmediate(resolve));
  harness.context.toggleUnfinished(true);
  await new Promise(resolve => setImmediate(resolve));
  resume.resolve({ ok: false, status: 409, json: async () => ({ detail: 'Already claimed' }) });
  await resuming;
  assert.equal(harness.evaluate('unfinishedItems[0].task'), 'Fresh list copy');
  assert.equal(harness.evaluate('unfinishedItems[0].resume_available'), false);
  assert.equal(harness.document.getElementById('unfinished-body').querySelectorAll('button')[0].disabled, true);
});

test('drawer focus stays on an enabled heading and returns to visible mobile navigation', async () => {
  const response = deferred();
  const harness = createHarness(() => response.promise);
  let focused = '';
  for (const id of ['unfinished-heading', 'unfinished-refresh', 'unfinished-toggle', 'sidebar-toggle']) {
    harness.document.getElementById(id).focus = () => { focused = id; };
  }
  harness.context.window.innerWidth = 390;
  harness.context.toggleUnfinished(true);
  assert.equal(focused, 'unfinished-heading');
  assert.equal(harness.document.getElementById('unfinished-refresh').disabled, true);
  harness.context.toggleUnfinished(false);
  assert.equal(focused, 'sidebar-toggle');
  response.resolve(jsonResponse({ runs: [] }));
  await new Promise(resolve => setImmediate(resolve));
});

test('Dismiss removes only an interrupted record after confirmation and never cancels its jobs', async () => {
  const dismissed = deferred();
  const calls = [];
  const harness = createHarness(async (url, options) => { calls.push({ url, options }); return dismissed.promise; });
  seedUnfinished(harness, [unfinishedTask({ status: 'interrupted', restart_available: true }), unfinishedTask({ run_id: 'suspended' })]);
  const request = harness.context.dismissUnfinished('saved-run');
  await harness.context.dismissUnfinished('saved-run');
  await harness.context.dismissUnfinished('suspended');
  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /\/api\/runs\/saved-run$/);
  assert.equal(calls[0].options.method, 'DELETE');
  assert.equal(harness.evaluate('unfinishedItems.length'), 2);
  dismissed.resolve(jsonResponse({ dismissed: true }));
  await request;
  assert.equal(harness.evaluate('unfinishedItems.length'), 1);
  assert.equal(harness.evaluate('unfinishedItems[0].run_id'), 'suspended');
  assert.match(harness.document.getElementById('unfinished-status').textContent, /Background jobs were not cancelled/);
});

test('a refused dismissal retains the record and displays the server reason', async () => {
  const harness = createHarness(async () => ({ ok: false, status: 409, json: async () => ({ detail: 'Execution still owns this task' }) }));
  seedUnfinished(harness, [unfinishedTask({ status: 'interrupted', restart_available: true })]);
  await harness.context.dismissUnfinished('saved-run');
  assert.equal(harness.evaluate('unfinishedItems.length'), 1);
  assert.match(harness.document.getElementById('unfinished-status').textContent, /Execution still owns this task/);
  assert.equal(harness.evaluate('unfinishedBusy'), false);
});

test('activating a different account clears a same-ID conversation before its new history arrives', async () => {
  const history = deferred();
  const harness = createHarness(() => history.promise);
  harness.evaluate('checkHealth = async () => {}');
  harness.context.addMessage('assistant', 'Previous account private answer');
  harness.storage.set('playground.conversations.bob', JSON.stringify([{ id: 'current', title: 'Bob conversation', updatedAt: 1 }]));
  harness.context.activateUser({ user_id: 'bob', username: 'Bob' });
  assert.equal(harness.document.getElementById('trace').textContent, '');
  history.resolve(jsonResponse({ messages: [{ role: 'assistant', content: 'Bob answer' }] }));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(harness.evaluate('visibleMessages[0].content'), 'Bob answer');
  assert.equal(harness.evaluate('visibleMessages.length'), 1);
});
