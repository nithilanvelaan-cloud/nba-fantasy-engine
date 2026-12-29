// Shared by the background worker, the side panel and the page badges.

// Which league a web address shows ("espn:123"), or "" if it isn't one.
// The server has the full rules (api/leagues.py); this only keys saved choices.
function leagueKey(address) {
  try {
    const url = new URL(address);
    if (url.hostname === "fantasy.espn.com" && url.pathname.startsWith("/basketball")) {
      const id = url.searchParams.get("leagueId");
      return /^\d+$/.test(id || "") ? "espn:" + id : "";
    }
    let found = null;
    if (url.hostname === "sleeper.com") found = url.pathname.match(/^\/leagues\/(\d+)(\/|$)/);
    if (found) return "sleeper:" + found[1];
    if (url.hostname === "basketball.fantasysports.yahoo.com") {
      found = url.pathname.match(/^\/nba\/(\d+)(\/|$)/);
      if (found) return "yahoo:" + found[1];
    }
  } catch (error) {
    // Not a web address.
  }
  return "";
}

// The same simplification as src/player_matcher.py: no accents, dots or "Jr".
function normalizeName(name) {
  const special = { "đ": "d", "Đ": "D", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "ı": "i" };
  const words = String(name)
    .replace(/[đĐøØłŁı]/g, (c) => special[c])
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[.'’‘`]/g, "")
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
  if (words.length > 1 && ["jr", "sr", "ii", "iii", "iv"].includes(words[words.length - 1])) {
    words.pop();
  }
  return words.join(" ");
}
