// Opens the side panel from the toolbar button, and remembers each tab's badges.
importScripts("common.js");

function setUp() {
  chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
}
chrome.runtime.onInstalled.addListener(setUp);
chrome.runtime.onStartup.addListener(setUp);

// A page that just loaded asks for the badges the side panel already worked out.
chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (!message || message.type !== "get_badges" || !sender.tab) return false;
  chrome.storage.session
    .get("badges")
    .then((saved) => {
      const key = leagueKey(message.url);
      reply({ badges: (key && saved.badges && saved.badges[key]) || [] });
    })
    .catch(() => reply({ badges: [] }));
  return true; // the reply comes later
});
