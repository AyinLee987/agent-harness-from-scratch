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
    fetch: fetchImplementation, AbortController, TextDecoder, TextEncoder, URLSearchParams, URL,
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
  assert.equal(normalized.find(item => item.id === 'fallback').title, '新对话');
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
    assert.match(harness.eventText(), status === 429 ? /请求过于频繁/ : /服务暂时繁忙/);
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
    assert.match(harness.eventText(), /未返回有效的实时输出/);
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
  assert.match(harness.eventText(), /无法解析/);
  assert.equal(signal.aborted, true);
  assert.equal(harness.evaluate('activeRun'), null);
});

test('failed completion uses backend step and token totals and shows its stop reason', async () => {
  const harness = createHarness(async () => streamResponse(
    'event: think_start\ndata: {"step":0}\n\n'
    + 'event: done\ndata: {"success":false,"steps":5,"tokens":8765,"stop_reason":"budget_exceeded"}\n\n',
  ));
  await harness.context.run('limited task');
  assert.equal(harness.document.getElementById('metric-status').textContent, '达到运行限制');
  assert.equal(harness.document.getElementById('metric-status').getAttribute('data-state'), 'waiting');
  assert.equal(harness.document.getElementById('metric-steps').textContent, '5');
  assert.equal(harness.document.getElementById('metric-tokens').textContent.replace(/\D/g, ''), '8765');
  assert.match(harness.eventText(), /budget_exceeded/);
});

test('status colors reflect failure, waiting, cancellation and successful completion', () => {
  const harness = createHarness();
  const states = [
    [null, 'idle'], ['等待任务', 'idle'], ['正在连接', 'running'], ['正在思考', 'running'],
    ['已完成', 'success'], ['已停止接收', 'stopped'], ['已取消', 'stopped'],
    ['等待后台任务', 'waiting'], ['达到运行限制', 'waiting'], ['运行中断', 'error'], ['运行未完成', 'error'],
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
  assert.equal(harness.document.getElementById('metric-status').textContent, '等待后台任务');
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
  assert.match(harness.document.getElementById('activity-list').textContent, /执行进展/);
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
  assert.equal(harness.document.getElementById('metric-status').textContent, '等待后台任务');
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
  assert.match(trace, /原件资产 IDasset-123/);
  assert.match(trace, /原件页码2–4/);
  assert.match(trace, /解析方式native_text/);
  assert.match(trace, /图片解析方式未核实/);
  assert.match(trace, /并非直接原文/);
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
  assert.match(cards[0].textContent, /意图识别结果医疗知识检索/);
  assert.match(cards[0].textContent, /偏头疼什么表现/);
  assert.match(cards[0].textContent, /归一化问题 · 已改写偏头痛有哪些常见症状？/);
  assert.match(cards[0].textContent, /医疗问题需要知识库证据/);
  assert.match(cards[0].textContent, /medical-evidence-answer/);
  assert.doesNotMatch(cards[0].textContent, /第一次分类/);
  assert.equal(trace.querySelectorAll('.rag-result').length, 0);
  assert.match(trace.querySelector('.process-hint').textContent, /意图识别/);
});

test('route escalation, disabled routing, and fallbacks are not presented as fresh model classifications', async () => {
  for (const [routingSource, expected] of [['disabled', /意图识别未开启/], ['fallback', /回退执行计划/], ['static', /未进行模型意图识别/]]) {
    const harness = createHarness(async () => streamResponse(
      sseEvent('routing', { route: 'direct', routing_source: routingSource, phase: 'planned' })
      + sseEvent('routing', { route: 'react', classified_route: 'direct', execution_route: 'retrieval', needs_retrieval: false, phase: 'escalated' })
      + sseEvent('done', { success: true }),
    ));
    await harness.context.run('question');
    const cards = harness.document.getElementById('trace').querySelectorAll('.routing');
    assert.equal(cards.length, 2);
    assert.match(cards[0].textContent, expected);
    assert.match(cards[0].textContent, /归一化问题未提供/);
    assert.match(cards[1].textContent, /执行路线已升级工具与多步推理/);
    assert.match(cards[1].textContent, /模型初始分类直接回答/);
    assert.match(cards[1].textContent, /实际执行路径医疗知识检索/);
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
  assert.match(card.textContent, /RAG 检索 #1 · 首次自动检索证据充足/);
  assert.match(card.textContent, /召回候选 1 条 → 最终证据 1 条 · leader/);
  const chunks = card.querySelectorAll('.rag-chunk');
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].tagName, 'DETAILS');
  assert.equal(chunks[0].children[0].tagName, 'SUMMARY');
  assert.match(chunks[0].textContent, new RegExp(`父文档 ID \\(document_id\\)${evidence.document_id}`));
  assert.match(chunks[0].textContent, /子 chunk ID \(chunk_id\)child-001/);
  assert.match(chunks[0].textContent, /父章节 chunk ID \(parent_chunk_id\)section-001/);
  assert.equal(chunks[0].querySelector('.rag-chunk-text').textContent, evidence.text);
  assert.match(chunks[0].querySelector('.rag-scores').textContent, /BM25 0向量 0\.812346RRF 0\.03125重排 9/);
  assert.doesNotMatch(chunks[1].querySelector('.rag-scores').textContent, /重排/);
  const link = chunks[0].querySelector('a');
  assert.equal(link.getAttribute('href'), evidence.source_url);
  assert.equal(link.getAttribute('rel'), 'noopener noreferrer');
  assert.equal(link.getAttribute('target'), '_blank');
  const candidates = card.querySelector('.rag-candidates');
  assert.equal(Boolean(candidates.open), false);
  assert.match(candidates.textContent, /重排前/);
  assert.match(candidates.textContent, /candidate-document/);
  assert.match(html, /\.trace-fields dd\{[^}]*overflow-wrap:anywhere/);
});

test('empty, degraded, conflicting and failed retrievals retain their actual status and truncation notices', async () => {
  const states = [['insufficient', '证据不足'], ['conflicting', '证据存在冲突'], ['stale', '证据可能过时'], ['retrieval_failed', '检索失败']];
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
    assert.match(cards[index].textContent, /本次检索没有选出最终证据/);
    assert.match(cards[index].textContent, /降级组件：dense/);
    assert.match(cards[index].textContent, /需要补充年龄/);
    assert.equal(cards[index].querySelectorAll('.rag-chunk').length, 0);
  });
  assert.match(cards[4].textContent, /这里只显示该 chunk 正文的部分内容/);
  assert.match(cards[4].textContent, /当前展示 1 \/ 2 条最终证据/);
  assert.match(cards[4].textContent, /当前展示 1 \/ 8 条召回候选/);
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
  assert.match(trace.querySelector('.rag-result').textContent, /非 HTTP\(S\) 链接，不可打开/);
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
      assert.match(route.querySelector('.warning').textContent, /问题或路由判断依据仅显示部分内容/);
      assert.match(chunk.querySelector('summary').textContent, /元数据已截断/);
      assert.match(chunk.querySelector('.warning').textContent, /请勿将截断 ID 作为精确查询值/);
      assert.match(retrieval.textContent, /部分最终证据详情未展示/);
    } else {
      assert.doesNotMatch(route.textContent, /展示已截断/);
      assert.doesNotMatch(chunk.textContent, /元数据已截断|截断 ID/);
      assert.doesNotMatch(retrieval.textContent, /部分最终证据详情未展示/);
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
  assert.match(cards[1].textContent, /RAG 检索 #2 · 工具检索/);
  assert.match(cards[1].textContent, /researcher/);
  assert.match(cards[1].textContent, /worker-document/);
  assert.match(trace.querySelector('.process-hint').textContent, /2 次检索/);
});

test('missing and malformed optional trace fields are tolerated without inventing evidence', async () => {
  const harness = createHarness(async () => streamResponse(
    sseEvent('routing', { route: '__proto__', skill_names: { bad: true } })
    + sseEvent('rag_result', { status: '__proto__', evidence: [null, [], 'bad', {}], candidates: 'bad', evidence_count: '100', candidate_count: -1, missing_information: {}, degraded_components: null })
    + sseEvent('done', { success: true }),
  ));
  await harness.context.run('partial event');
  const trace = harness.document.getElementById('trace');
  assert.match(trace.querySelector('.routing').textContent, /未提供路由/);
  const card = trace.querySelector('.rag-result');
  assert.match(card.textContent, /召回候选 0 条 → 最终证据 1 条/);
  assert.match(card.textContent, /本条未提供 chunk 正文/);
  assert.match(card.textContent, /父文档 ID \(document_id\)未提供/);
  assert.equal(card.querySelectorAll('.rag-chunk').length, 1);
  assert.equal(harness.document.getElementById('metric-status').textContent, '已完成');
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
  assert.match(trace.textContent, /RAG 检索 #1/);
  assert.match(trace.textContent, /new evidence/);
  assert.doesNotMatch(trace.textContent, /old evidence|late evidence|late route|stale stream/);
});
