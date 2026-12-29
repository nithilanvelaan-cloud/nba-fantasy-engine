// Small read-only badges next to player names.
// It only ADDS its own <span> beside a name. It never clicks, edits or removes
// anything belonging to the page, and never talks to the server itself.
(() => {
  const MARK = "data-nba-advisor-badge";
  const WAIT = 400; // milliseconds: gather a burst of page changes into one pass
  let players = new Map(); // normalized name -> labels
  let enabled = true;
  let address = location.href;
  let timer = null;
  const targets = new WeakMap(); // badge -> { element, key }

  function setPlayers(list) {
    players = new Map();
    for (const player of list || []) {
      for (const name of player.match || []) players.set(name, player.labels);
    }
  }

  function textKey(element) {
    for (const node of element.childNodes) {
      if (node.nodeType === Node.TEXT_NODE) {
        const key = normalizeName(node.textContent);
        if (players.has(key)) return key;
      }
    }
    for (const child of element.children) {
      const key = textKey(child);
      if (key) return key;
    }
    return "";
  }

  function makeBadge(labels) {
    const badge = document.createElement("span");
    badge.setAttribute(MARK, labels.join("|"));
    badge.textContent = labels.join(" · ");
    badge.style.cssText =
      "display:inline-block;margin-left:4px;padding:0 5px;border-radius:8px;" +
      "font:600 10px/16px system-ui,sans-serif;white-space:nowrap;" +
      "background:#1d2330;color:#fff;pointer-events:none;vertical-align:middle";
    return badge;
  }

  // React reuses rows, so drop badges that no longer sit beside their player.
  function removeStale() {
    for (const badge of document.querySelectorAll(`[${MARK}]`)) {
      const target = targets.get(badge);
      const labels = target && players.get(target.key);
      const stillGood =
        enabled && labels && badge.previousElementSibling === target.element &&
        textKey(target.element) === target.key &&
        badge.getAttribute(MARK) === labels.join("|");
      if (!stillGood) badge.remove();
    }
  }

  function render() {
    removeStale();
    if (!enabled || !players.size || !document.body) return;
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const found = [];
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const text = node.textContent;
      if (text.length < 3 || text.length > 40) continue; // whole names only
      const key = normalizeName(text);
      if (players.has(key)) found.push([node, key]);
    }
    for (const [node, key] of found) {
      const parent = node.parentElement;
      if (!parent || parent.closest(`[${MARK}],script,style,textarea,select,option,svg`)) continue;
      if (parent.isContentEditable) continue;
      // Sit outside links and buttons, never inside them.
      const element = parent.closest("a,button,[role=button]") || parent;
      if (element === document.body || !element.parentElement) continue;
      if (element.nextElementSibling && element.nextElementSibling.hasAttribute(MARK)) continue;
      const badge = makeBadge(players.get(key));
      targets.set(badge, { element, key });
      element.after(badge);
    }
  }

  const observer = new MutationObserver(() => schedule());

  function draw() {
    timer = null;
    observer.disconnect(); // our own badges must not trigger another pass
    try {
      if (location.href !== address) {
        address = location.href;
        setPlayers([]); // another page or league: old badges may be wrong
        ask();
      }
      render();
    } finally {
      observer.observe(document.documentElement,
                       { childList: true, subtree: true, characterData: true });
    }
  }

  function schedule() {
    if (timer === null) timer = setTimeout(draw, WAIT);
  }

  function ask() {
    chrome.runtime.sendMessage({ type: "get_badges", url: location.href }, (answer) => {
      if (chrome.runtime.lastError || !answer) return;
      setPlayers(answer.badges);
      schedule();
    });
  }

  chrome.runtime.onMessage.addListener((message) => {
    if (message && message.type === "badges" && message.key === leagueKey(location.href)) {
      address = location.href;
      setPlayers(message.badges);
      schedule();
    }
  });
  chrome.storage.local.get("showBadges").then((saved) => {
    enabled = saved.showBadges !== false;
    schedule();
  });
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.showBadges) {
      enabled = changes.showBadges.newValue !== false;
      schedule();
    }
  });
  ask();
  schedule();
})();
