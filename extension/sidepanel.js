// The side panel: find the league in the current tab, ask the local server, draw it.
// Everything is drawn with textContent, so league or team names can't inject HTML.

const SERVER = "http://127.0.0.1:8765";
const START_COMMAND = ".venv/bin/python -m api.server";
const STEPS = ["Reading your league (read-only)", "Scoring every player with your league's rules",
               "Checking minutes, injuries, opponents, fatigue and altitude",
               "Ranking pickups, trades and start/sit moves"];
const BADGE_TEXT = { sell_high: "🔥 Sell High", buy_low: "❄️ Buy Low",
                     breakout: "📈 Hold (real breakout)", ir_free_add: "🩹 Move to IR + Free Add" };
const KINDS = { start_sit: "Start/Sit", ir: "IR move", injury: "Injury", stream: "Pickup",
                trade: "Trade", flag: "Watch", category: "Matchup", long_term: "Long view" };
const TABS = [["plan", "Action Plan"], ["long", "Long-Term (ROS & Playoffs)"],
              ["waivers", "All Waivers/Streamers"], ["trades", "Trades & Buy/Sell"],
              ["settings", "League Settings & Sync"]];

const out = document.getElementById("out");
const steps = document.getElementById("steps");
let latest = 0;        // ignores replies for a tab you've already left
let shownFor = null;   // league key on screen, so page-to-page clicks don't reload
let stepTimer = null;
let preview = false;   // you asked to see the demo while a real league is failing
let openTab = "plan";  // which tab you were reading, kept across refreshes

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function list(lines) {
  const ul = el("ul");
  for (const line of lines) ul.append(el("li", line));
  return ul;
}

function tags(...items) {
  const row = el("div", null, "tags");
  for (const [text, extra] of items) {
    if (text) row.append(el("span", text, "tag " + (extra || "")));
  }
  return row;
}

function warning(text) {
  return el("div", "⚠️ " + text.replace(/^Warning: /, ""), "warn");
}

function card(...children) {
  const box = el("div", null, "card");
  box.append(...children.filter(Boolean));
  return box;
}

function factors(data, names) {
  const found = [...new Set(names)].filter((n) => data.players[n]);
  if (!found.length) return null;
  const details = el("details");
  details.append(el("summary", "Factor breakdown"));
  for (const name of found) {
    const player = data.players[name];
    details.append(el("strong", name + (player.next_game ? ` · next: ${player.next_game}` : "")));
    if (player.low_confidence) details.append(tags(["❔ Low confidence"]));
    details.append(list(player.lines.length ? player.lines : ["No context data for this player."]));
  }
  return details;
}

function clips(data, name) {
  const found = (data.clips[name] || []).filter((c) => c.url.startsWith("https://www.nba.com/"));
  if (!found.length) return null;
  const box = el("div");
  box.append(el("div", `${name}: watch recent shots`, "soft"));
  const ul = el("ul");
  for (const clip of found) {
    const link = el("a", "▶ " + clip.text);
    link.href = clip.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const item = el("li");
    item.append(link);
    ul.append(item);
  }
  box.append(ul);
  return box;
}

function summary(data) {
  const league = data.league;
  const parts = [`Adds left: ${league.adds_left ?? "?"}`,
                 league.faab_left !== null ? `FAAB: $${Math.round(league.faab_left)}`
                                           : `Waivers: ${league.waiver_type}`];
  if (league.matchup.value) parts.push(`${league.matchup.label}: ${league.matchup.value}`);
  return card(el("strong", `${league.name} · ${league.team}`), el("div", parts.join("  |  "), "soft"));
}

// Show the first few, with the rest one click away.
function seeMore(cards, shown) {
  if (cards.length <= shown) return cards;
  const rest = el("div");
  rest.hidden = true;
  rest.append(...cards.slice(shown));
  const button = el("button", `See more (${cards.length - shown})`, "more");
  button.addEventListener("click", () => {
    rest.hidden = !rest.hidden;
    button.textContent = rest.hidden ? `See more (${cards.length - shown})` : "See less";
  });
  return [...cards.slice(0, shown), rest, button];
}

function actionCard(data, action) {
  const reasons = action.reasons.filter((r) => !action.warnings.includes(r));
  return card(
    tags([`#${action.priority} ${action.priority_name}`, "p" + action.priority],
         [KINDS[action.kind] || action.kind], [action.horizon], [BADGE_TEXT[action.label]],
         [action.low_confidence ? "❔ Low confidence" : ""]),
    el("strong", action.title), list(reasons), ...action.warnings.map(warning),
    ...action.players.map((n) => clips(data, n)), factors(data, action.players));
}

function streamerCard(data, idea) {
  const title = idea.ir_move
    ? `Move ${idea.ir_move} to IR + Free Add ${idea.name} (no drop needed)`
    : `Add ${idea.name}` + (idea.drop ? `, drop ${idea.drop}` : "");
  return card(
    tags([idea.label], ...idea.tags.map((t) => ["🎯 " + t]),
         [idea.ir_move ? BADGE_TEXT.ir_free_add : ""],
         [idea.low_confidence ? "❔ Low confidence" : ""]),
    el("strong", title),
    el("div", `This week ${idea.this_week.toFixed(1)}  |  Rest of season ${idea.ros_value.toFixed(0)}` +
              `  |  Playoff games ${idea.playoff_games} (${idea.playoff_light} light)`, "soft"),
    list([...idea.reasons, idea.bid + "."]),
    ...idea.warnings.map(warning), factors(data, [idea.name]));
}

function tradeCard(data, trade) {
  const lines = [...trade.reasons];
  if (trade.fill) lines.push(`Your open roster spot is filled by ${trade.fill}.`);
  if (trade.drop) lines.push(`You would need to drop ${trade.drop}.`);
  return card(
    trade.label ? tags(["🏆 " + trade.label]) : null,
    el("strong", `Offer ${trade.partner}: ${trade.give.join(" + ")} for ${trade.receive.join(" + ")}`),
    el("div", `Your lineup ${trade.my_gain.toFixed(1)} better once shooting evens out; theirs ` +
              `${trade.their_gain.toFixed(1)} better on season averages (per game).`, "soft"),
    list(lines), factors(data, [...trade.give, ...trade.receive]));
}

function section(into, title, cards, empty, shown = 4) {
  into.append(el("h2", title));
  if (cards.length) into.append(...seeMore(cards, shown));
  else into.append(el("p", empty, "soft"));
}

function ideaCard(data, idea) {
  return card(
    tags([idea.label]),
    el("strong", `Add ${idea.name}` + (idea.drop ? `, drop ${idea.drop}` : "")),
    el("div", `This week ${idea.this_week.toFixed(1)}  |  Rest of season ${idea.ros_value.toFixed(0)}` +
              `  |  Playoff games ${idea.playoff_games} (${idea.playoff_light} light)`, "soft"),
    list(idea.reasons), factors(data, [idea.name]));
}

function scheduleCard(data, flag) {
  return card(tags(["🏆 " + flag.label]), el("strong", flag.name), el("div", flag.reason),
              factors(data, [flag.name]));
}

function table(headings, rows) {
  const node = el("table");
  const head = el("tr");
  head.append(...headings.map((h) => el("th", h)));
  node.append(head);
  for (const row of rows) {
    const line = el("tr");
    line.append(...row.map((value) => el("td", value)));
    node.append(line);
  }
  return node;
}

// The league rules the advisor is using, so you can check them against your league.
function settingsList(settings) {
  if (!settings) return el("p", "League settings aren't available.", "soft");
  const r = settings.replacement;
  const p = settings.playoff_weeks;
  const rows = [
    ["Scoring", `${settings.scoring_type}: ${settings.formula}`],
    ["Teams", String(settings.team_count)],
    ["Roster slots", `${settings.roster_slots} (${settings.active_spots} starting, ` +
                     `${settings.bench_spots} bench, ${settings.ir_slots} IR)`],
    ["Weekly add limit", `${settings.weekly_add_limit}` +
                         (settings.adds_left === null ? "" : ` (${settings.adds_left} left this week)`)],
    ["Waivers", settings.waiver_type],
  ];
  if (r) {
    rows.push(["Replacement level", `${r.value} ${r.unit} (this league rosters ${r.rostered_spots} players)`]);
    if (r.drop_floor !== null) {
      rows.push(["Never-drop line", `Above ${r.drop_floor}: the top ${r.drop_floor_rank} players by season value`]);
    }
  }
  if (p) rows.push(["Fantasy playoffs", `Weeks ${p.weeks}: ${p.start} to ${p.end}`]);
  if (settings.unsupported.length) rows.push(["Not scored yet", settings.unsupported.join(", ")]);
  const dl = el("dl");
  for (const [name, value] of rows) dl.append(el("dt", name), el("dd", value));
  return dl;
}

function freshnessText(fresh) {
  if (!fresh || !fresh.data_through) return "Data fresh through: unknown";
  return `Data fresh through: ${fresh.data_through}` + (fresh.sample ? " (built-in sample)" : "") +
         (fresh.injury_report ? `  |  Injury report: ${fresh.injury_report}` : "");
}

function settingsBar(data) {
  const settings = data.settings;
  const bar = el("details", null, "card");
  const title = settings
    ? `⚙️ League Settings & Freshness: ${settings.scoring_type}, ${settings.team_count} teams`
    : "⚙️ League Settings & Freshness";
  bar.append(el("summary", title), el("div", freshnessText(data.freshness), "soft"),
             settingsList(settings));
  return bar;
}

// Asks the local server to download new games, then reloads the advice.
function syncBox(data) {
  const status = el("div", freshnessText(data.freshness), "soft");
  const button = el("button", "Sync Latest Data");
  const wait = () => new Promise((done) => setTimeout(done, 2000));
  button.addEventListener("click", async () => {
    button.disabled = true;
    status.textContent = "Syncing new games, injuries and news...";
    try {
      let job = await (await fetch(SERVER + "/sync", { method: "POST" })).json();
      while (job.running) {
        await wait();
        job = await (await fetch(SERVER + "/sync")).json();
      }
      const result = job.result || { messages: [job.message || "The sync didn't report back."] };
      const lines = [`Added ${result.new_games || 0} new game(s).`, ...(result.messages || [])];
      status.textContent = lines.join(" ");
      if (result.ok) await load(true);
    } catch (error) {
      status.textContent = "Couldn't reach the local server. Is it still running?";
    }
    button.disabled = false;
  });
  return card(el("strong", "Daily data"), status, button);
}

function planPane(data, pane) {
  if (data.punted.length) pane.append(card(warning(`Ignoring ${data.punted.join(", ")}: punted or out of reach.`)));
  section(pane, "Top priorities", data.actions.map((a) => actionCard(data, a)),
          "Nothing urgent right now. Your lineup looks set.", 5);
}

function longPane(data, pane) {
  pane.append(el("p", "Looks past this week: the rest of the season, and fantasy weeks 19-22.", "soft"));
  section(pane, "Long-term upgrades and playoff stashes", data.long_term.map((i) => ideaCard(data, i)),
          "No free agent is clearly a better long-term hold than what you have.");
  pane.append(el("h2", "Your roster: this week vs. the long run"));
  pane.append(table(["Player", "This week", "Rest of season", "Playoff games"],
    data.outlook.map((o) => [o.name + (o.protected ? " 🔒" : ""), o.this_week.toFixed(1),
                             o.ros_value.toFixed(0), `${o.playoff_games} (${o.playoff_light} light)`])));
  pane.append(el("p", "🔒 = never suggested as a drop.", "soft"));
  section(pane, "Playoff schedule watch", data.schedule_flags.map((f) => scheduleCard(data, f)),
          "No playoff schedule stands out.");
}

function waiverPane(data, pane) {
  section(pane, "Streamers (top 10)", data.streamers.map((s) => streamerCard(data, s)),
          data.streamer_note || "No streaming ideas right now.", 5);
}

function tradePane(data, pane) {
  section(pane, "Trade ideas", data.trades.map((t) => tradeCard(data, t)),
          "No fair trade helps both sides right now, so none is suggested.");
  section(pane, "Hot and cold shooters", data.flags.map((f) =>
    card(tags([BADGE_TEXT[f.label]]), el("strong", f.name), el("div", f.reason),
         clips(data, f.name), factors(data, [f.name]))),
    "No player is far enough from their shot quality to flag.");
  section(pane, "Playoff schedule buys and sells", data.schedule_flags.map((f) => scheduleCard(data, f)),
          "No playoff schedule stands out.");
}

function settingsPane(data, pane) {
  pane.append(el("h2", "Sync"), syncBox(data));
  pane.append(el("h2", "League settings"), card(settingsList(data.settings)));
  if (data.notices.length) {
    const notes = el("details");
    notes.append(el("summary", `Data notes (${data.notices.length})`), list(data.notices));
    pane.append(notes);
  }
}

const PANES = { plan: planPane, long: longPane, waivers: waiverPane, trades: tradePane,
                settings: settingsPane };

function tabBar(data) {
  const nav = el("nav");
  nav.setAttribute("role", "tablist");
  const holder = el("div");
  const show = (id) => {
    openTab = id;
    for (const button of nav.children) button.setAttribute("aria-selected", String(button.id === "tab-" + id));
    holder.replaceChildren();
    PANES[id](data, holder);
  };
  for (const [id, title] of TABS) {
    const button = el("button", title);
    button.type = "button";
    button.id = "tab-" + id;
    button.setAttribute("role", "tab");
    button.addEventListener("click", () => show(id));
    nav.append(button);
  }
  show(openTab);
  return [nav, holder];
}

function draw(data) {
  out.replaceChildren();
  if (data.banner) out.append(card(warning(data.banner)));
  if (data.demo && preview) {
    const back = el("button", "Back to my league");
    back.addEventListener("click", () => { preview = false; load(true); });
    out.append(card(warning("Demo preview: these are made-up teams, NOT your roster. Page badges are off."), back));
  } else if (data.demo) {
    out.append(el("p", "Demo Mode: this tab isn't a basketball league page, so here is a made-up league. " +
        "Open your ESPN, Sleeper or Yahoo league to see your own.", "soft"));
  }
  out.append(summary(data), settingsBar(data));
  if (data.cached) out.append(el("p", `Saved answer from ${data.age_seconds}s ago. Press Refresh for new data.`, "soft"));
  out.append(...tabBar(data));
}

function chooseTeam(data, key) {
  const select = el("select");
  for (const team of data.teams) {
    const option = el("option", team.name);
    option.value = team.id;
    select.append(option);
  }
  const button = el("button", "Use this team");
  button.addEventListener("click", async () => {
    await chrome.storage.local.set({ ["team:" + key]: select.value });
    load(false);
  });
  out.replaceChildren(card(el("strong", data.banner || "Which team is yours?"),
    el("p", "Pick it once and it's remembered for this league.", "soft"), select, " ", button));
}

// A real league that won't load: say why. Never fill the gap with demo players.
function errorCard(data) {
  const retry = el("button", "Retry");
  retry.addEventListener("click", () => load(true));
  const box = card(el("strong", "Couldn't load your league"),
    warning(data.message || "Something went wrong."),
    data.diagnostic ? el("p", data.diagnostic, "soft") : null, retry);
  if (data.detected) {
    const demo = el("button", "Preview Demo Mode");
    demo.addEventListener("click", () => { preview = true; load(false); });
    box.append(" ", demo);
  }
  out.replaceChildren(box);
}

function setupCard() {
  const retry = el("button", "Try again");
  retry.addEventListener("click", () => load(true));
  out.replaceChildren(card(
    el("strong", "Start the local server"),
    el("p", "The side panel needs the small program on your computer. Open Terminal, go to " +
            "your AI_MODEL_NBA folder, and run:"),
    el("code", START_COMMAND),
    el("p", "Leave that window open, then press Try again.", "soft"), retry));
}

function showSteps(on) {
  clearInterval(stepTimer);
  steps.hidden = !on;
  if (!on) return;
  let current = 0;
  const paint = () => {
    steps.replaceChildren(el("strong", "Calculating & Optimizing..."),
      ...STEPS.slice(0, current + 1).map((s, i) => el("div", (i < current ? "✓ " : "… ") + s)));
  };
  paint();
  stepTimer = setInterval(() => { current = Math.min(current + 1, STEPS.length - 1); paint(); }, 900);
}

// Your ESPN sign-in, straight from this browser. Sent only to 127.0.0.1, in the
// request body. It is never stored by the extension.
async function espnCookies() {
  const all = await chrome.cookies.getAll({ domain: "espn.com" });
  const ours = [".espn.com", "fantasy.espn.com", ".fantasy.espn.com"];
  // A later expiry means a newer sign-in. A session cookie has none: it is current.
  const expires = (c) => c.expirationDate || Number.MAX_SAFE_INTEGER;
  const value = (name) => {
    const found = all
      .filter((c) => c.name.toLowerCase() === name.toLowerCase() && c.value && ours.includes(c.domain))
      .sort((a, b) => expires(b) - expires(a));
    return found.length ? found[0].value : null;
  };
  let swid = value("SWID");
  if (swid) {
    try { swid = decodeURIComponent(swid); } catch (error) { /* already plain */ }
    swid = "{" + swid.replace(/[{}"]/g, "") + "}";
  }
  return { espn_s2: value("espn_s2"), swid }; // espn_s2 stays exactly as stored
}

async function sendBadges(tab, key, badges) {
  if (!key) return;
  const saved = (await chrome.storage.session.get("badges")).badges || {};
  saved[key] = badges;
  await chrome.storage.session.set({ badges: saved });
  try {
    await chrome.tabs.sendMessage(tab.id, { type: "badges", key, badges });
  } catch (error) {
    // The page was open before the extension loaded. Reloading the page fixes it.
  }
}

async function load(refresh) {
  const ticket = ++latest;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = (tab && tab.url) || ""; // only visible for the fantasy sites
  const key = leagueKey(url);
  if (key !== shownFor) preview = false;
  shownFor = key;
  document.getElementById("demo-row").hidden = Boolean(key);
  out.replaceChildren();
  showSteps(true);

  let data = null;
  let down = false;
  try {
    const mine = Boolean(key) && !preview;
    const body = { url: mine ? url : null, refresh, demo_scoring: document.getElementById("demo").value };
    if (mine) body.team_id = (await chrome.storage.local.get("team:" + key))["team:" + key] || null;
    if (mine && key.startsWith("espn:")) Object.assign(body, await espnCookies());
    const response = await fetch(SERVER + "/plan", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body), signal: AbortSignal.timeout(90000),
    });
    data = await response.json();
  } catch (error) {
    down = error.name !== "TimeoutError";
    data = { status: "error", message: "That took too long. Press Refresh to try again." };
  }
  if (ticket !== latest) return; // you switched tabs while we were working
  showSteps(false);

  try {
    if (data.status !== "ok") await sendBadges(tab, key, []); // no old tags after a failure
    if (down) { shownFor = null; setupCard(); }
    else if (data.status === "choose_team") chooseTeam(data, key);
    else if (data.status === "ok") {
      draw(data);
      await sendBadges(tab, key, data.badges);
    } else errorCard(data);
  } catch (error) {
    out.replaceChildren(card(warning("Couldn't show the results. Reload the extension and try again.")));
  }
}

// Reload only when the league changes, not on every click inside one league.
async function tabChanged() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (leagueKey((tab && tab.url) || "") !== shownFor) load(false);
}

document.getElementById("refresh").addEventListener("click", () => load(true));
document.getElementById("demo").addEventListener("change", () => load(false));
document.getElementById("badges").addEventListener("change", (event) => {
  chrome.storage.local.set({ showBadges: event.target.checked });
});
chrome.tabs.onActivated.addListener(tabChanged);
chrome.tabs.onUpdated.addListener((id, change, tab) => {
  if (tab.active && (change.url || change.status === "complete")) tabChanged();
});

chrome.storage.local.get("showBadges").then((saved) => {
  document.getElementById("badges").checked = saved.showBadges !== false;
});
load(false);
