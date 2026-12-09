const COLLECTOR_URL = "http://127.0.0.1:8765/clip";
const BADGE_TIMEOUT_MS = 3000;

function showBadge(tabId, text, color) {
  chrome.action.setBadgeBackgroundColor({ tabId, color });
  chrome.action.setBadgeText({ tabId, text });
  setTimeout(() => {
    chrome.action.setBadgeText({ tabId, text: "" });
  }, BADGE_TIMEOUT_MS);
}

chrome.action.onClicked.addListener(async (tab) => {
  if (!tab?.id || !tab.url || !/^https?:\/\//i.test(tab.url)) {
    return;
  }

  let payload;
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["extractor.js"],
    });
    payload = results?.[0]?.result;
  } catch (err) {
    console.error("JOB_Search extraction failed:", err);
    showBadge(tab.id, "ERR", "#dc2626");
    return;
  }

  const descriptionText = payload?.description_text?.trim() || "";
  if (descriptionText.length < 40) {
    showBadge(tab.id, "EMPTY", "#d97706");
    return;
  }

  try {
    const response = await fetch(COLLECTOR_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        ...payload,
        description_text: descriptionText,
      }),
    });

    if (!response.ok) {
      const errorBody = await response.text();
      console.error("JOB_Search collector error:", response.status, errorBody);
      showBadge(tab.id, "ERR", "#dc2626");
      return;
    }

    showBadge(tab.id, "OK", "#16a34a");
  } catch (err) {
    console.error("JOB_Search network error:", err);
    showBadge(tab.id, "ERR", "#dc2626");
  }
});
