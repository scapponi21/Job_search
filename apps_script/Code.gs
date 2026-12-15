/**
 * JOB_Search — Gmail Job Alert Triage to Google Sheets
 *
 * Reads recent LinkedIn and Indeed job alert emails, extracts canonical job keys
 * and tracking-free URLs matching the shared Core Data Contract, and appends
 * deduplicated rows to the active Google Sheet tab.
 */

const SEARCH_QUERY =
  'from:(linkedin.com OR indeed.com) (job OR alert OR hiring OR "picked for you") newer_than:7d';
const MAX_THREADS = 50;

const HEADERS = [
  "Job Key",
  "Date Received",
  "Platform / Sender",
  "Subject",
  "Job Title",
  "Job Link",
  "Job Snippet",
  "Gmail Link",
];

const GENERIC_LABELS = new Set([
  "view job",
  "apply",
  "apply now",
  "see job",
  "learn more",
  "view all jobs",
  "see matching results on indeed",
  "view",
  "job",
]);

/**
 * Main entry point: scans Gmail job alerts and appends new jobs to the active sheet.
 */
function processJobEmails() {
  const sheet = SpreadsheetApp.getActiveSpreadsheet().getActiveSheet();
  ensureHeaders_(sheet);

  const seenKeys = loadExistingJobKeys_(sheet);
  const threads = GmailApp.search(SEARCH_QUERY, 0, MAX_THREADS);
  const rowsToAppend = [];

  for (const thread of threads) {
    const threadId = thread.getId();
    const gmailLink = `https://mail.google.com/mail/u/0/#inbox/${threadId}`;
    const messages = thread.getMessages();

    for (const message of messages) {
      const htmlBody = message.getBody();
      if (!htmlBody) {
        continue;
      }

      const dateReceived = message.getDate();
      const sender = message.getFrom();
      const subject = message.getSubject() || "";
      const extractedJobs = extractJobsFromHtml_(htmlBody);

      for (const job of extractedJobs) {
        if (seenKeys.has(job.job_key)) {
          continue;
        }
        seenKeys.add(job.job_key);

        rowsToAppend.push([
          job.job_key,
          dateReceived,
          sender,
          subject,
          job.title || subject || "Untitled Job",
          job.url,
          job.snippet,
          gmailLink,
        ]);
      }
    }
  }

  if (rowsToAppend.length > 0) {
    const startRow = sheet.getLastRow() + 1;
    sheet
      .getRange(startRow, 1, rowsToAppend.length, HEADERS.length)
      .setValues(rowsToAppend);
  }
}

/**
 * Deletes any existing triggers for processJobEmails and schedules a daily 8:00 AM run.
 */
function setupDailyTrigger() {
  const triggers = ScriptApp.getProjectTriggers();
  for (const trigger of triggers) {
    if (trigger.getHandlerFunction() === "processJobEmails") {
      ScriptApp.deleteTrigger(trigger);
    }
  }

  ScriptApp.newTrigger("processJobEmails")
    .timeBased()
    .everyDays(1)
    .atHour(8)
    .create();
}

/**
 * Ensures row 1 has bold, frozen headers when the sheet is empty.
 *
 * @param {GoogleAppsScript.Spreadsheet.Sheet} sheet
 */
function ensureHeaders_(sheet) {
  if (sheet.getLastRow() === 0) {
    const headerRange = sheet.getRange(1, 1, 1, HEADERS.length);
    headerRange.setValues([HEADERS]);
    headerRange.setFontWeight("bold");
    sheet.setFrozenRows(1);
  }
}

/**
 * Loads existing Job Key values from Column A into a Set for deduplication.
 *
 * @param {GoogleAppsScript.Spreadsheet.Sheet} sheet
 * @return {Set<string>}
 */
function loadExistingJobKeys_(sheet) {
  const lastRow = sheet.getLastRow();
  const keys = new Set();
  if (lastRow <= 1) {
    return keys;
  }

  const values = sheet.getRange(2, 1, lastRow - 1, 1).getValues();
  for (const row of values) {
    const key = String(row[0] || "").trim();
    if (key) {
      keys.add(key);
    }
  }
  return keys;
}

/**
 * Extracts deduplicated job entries from an email HTML body.
 *
 * @param {string} html
 * @return {Array<{job_key: string, url: string, source: string, title: string, snippet: string}>}
 */
function extractJobsFromHtml_(html) {
  const anchorRegex = /<a\b[^>]*\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))[^>]*>([\s\S]*?)<\/a>/gi;
  const jobsByKey = new Map();

  let match;
  while ((match = anchorRegex.exec(html)) !== null) {
    const rawHref = match[1] || match[2] || match[3] || "";
    const decodedHref = decodeHtmlEntities_(rawHref).trim();
    const canonical = canonicalizeJobUrl_(decodedHref);
    if (!canonical) {
      continue;
    }

    const rawAnchorText = stripHtml_(match[4] || "");
    const cleanTitle = normalizeWhitespace_(rawAnchorText);
    const isGeneric = isGenericLabel_(cleanTitle);

    const windowStart = match.index + match[0].length;
    const localWindow = html.slice(windowStart, windowStart + 900);
    const snippet = truncateText_(normalizeWhitespace_(stripHtml_(localWindow)), 220);

    const existing = jobsByKey.get(canonical.job_key);
    if (!existing) {
      jobsByKey.set(canonical.job_key, {
        job_key: canonical.job_key,
        url: canonical.url,
        source: canonical.source,
        title: isGeneric ? "" : cleanTitle,
        snippet: snippet,
      });
    } else if (!existing.title && !isGeneric && cleanTitle) {
      existing.title = cleanTitle;
      if (!existing.snippet && snippet) {
        existing.snippet = snippet;
      }
    }
  }

  return Array.from(jobsByKey.values());
}

/**
 * Canonicalizes LinkedIn and Indeed URLs per the shared Core Data Contract,
 * stripping all personal tracking parameters.
 *
 * @param {string} rawUrl
 * @return {{job_key: string, url: string, source: string}|null}
 */
function canonicalizeJobUrl_(rawUrl) {
  if (!rawUrl || !/^https?:\/\//i.test(rawUrl)) {
    return null;
  }

  const hostMatch = rawUrl.match(/^https?:\/\/([^/?#]+)/i);
  const host = hostMatch ? hostMatch[1].toLowerCase() : "";

  // 1. LinkedIn
  if (host.endsWith("linkedin.com")) {
    const viewMatch = rawUrl.match(
      /linkedin\.com\/(?:comm\/)?jobs\/view\/(?:[^/?#]*-)?(\d+)/i
    );
    const currentMatch = rawUrl.match(/[?&]currentJobId=(\d+)/i);
    const id = (viewMatch && viewMatch[1]) || (currentMatch && currentMatch[1]);
    if (id) {
      return {
        job_key: `linkedin:${id}`,
        url: `https://www.linkedin.com/jobs/view/${id}/`,
        source: "linkedin",
      };
    }
    return null;
  }

  // 2. Indeed
  if (host.endsWith("indeed.com")) {
    const jkMatch = rawUrl.match(/[?&](?:v?jk)=([^&#]+)/i);
    if (jkMatch && jkMatch[1]) {
      const jk = jkMatch[1];
      const targetHost = host || "uk.indeed.com";
      return {
        job_key: `indeed:${jk}`,
        url: `https://${targetHost}/viewjob?jk=${jk}`,
        source: "indeed",
      };
    }
    return null;
  }

  return null;
}

/**
 * Checks whether an anchor label is a generic CTA rather than a job title.
 *
 * @param {string} label
 * @return {boolean}
 */
function isGenericLabel_(label) {
  if (!label) {
    return true;
  }
  return GENERIC_LABELS.has(label.toLowerCase().trim());
}

/**
 * Decodes common HTML entities in URLs and text.
 *
 * @param {string} text
 * @return {string}
 */
function decodeHtmlEntities_(text) {
  return String(text || "")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'")
    .replace(/&nbsp;/gi, " ")
    .replace(/&#(\d+);/g, (_, code) => String.fromCharCode(Number(code)));
}

/**
 * Strips HTML tags and decodes entities.
 *
 * @param {string} html
 * @return {string}
 */
function stripHtml_(html) {
  const withoutBlocks = String(html || "")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<[^>]+>/g, " ");
  return decodeHtmlEntities_(withoutBlocks);
}

/**
 * Collapses whitespace into single spaces.
 *
 * @param {string} text
 * @return {string}
 */
function normalizeWhitespace_(text) {
  return String(text || "").replace(/\s+/g, " ").trim();
}

/**
 * Truncates text cleanly to maxLen characters.
 *
 * @param {string} text
 * @param {number} maxLen
 * @return {string}
 */
function truncateText_(text, maxLen) {
  if (text.length <= maxLen) {
    return text;
  }
  return text.slice(0, maxLen - 3).trimEnd() + "...";
}
