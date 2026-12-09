(async () => {
  function firstText(selectors, root = document) {
    for (const selector of selectors) {
      const el = root.querySelector(selector);
      if (el) {
        const text = (el.innerText || el.textContent || "").trim();
        if (text) {
          return text;
        }
      }
    }
    return "";
  }

  function canonicalizeJob(rawUrl) {
    let parsed;
    try {
      parsed = new URL(rawUrl);
    } catch {
      const stripped = rawUrl.split(/[?#]/)[0];
      return { job_key: stripped, url: stripped, source: "other" };
    }

    const host = parsed.hostname.toLowerCase();

    // 1. LinkedIn
    if (host.endsWith("linkedin.com")) {
      const viewMatch = rawUrl.match(/linkedin\.com\/(?:comm\/)?jobs\/view\/(?:[^/?#]*-)?(\d+)/i);
      const currentMatch = rawUrl.match(/[?&]currentJobId=(\d+)/i);
      const id = viewMatch?.[1] || currentMatch?.[1];
      if (id) {
        return {
          job_key: `linkedin:${id}`,
          url: `https://www.linkedin.com/jobs/view/${id}/`,
          source: "linkedin",
        };
      }
      const stripped = rawUrl.split(/[?#]/)[0];
      return { job_key: stripped, url: stripped, source: "linkedin", missingId: true };
    }

    // 2. Indeed
    if (host.endsWith("indeed.com")) {
      const jkMatch = rawUrl.match(/[?&](?:v?jk)=([^&#]+)/i);
      if (jkMatch?.[1]) {
        const jk = jkMatch[1];
        const targetHost = host || "uk.indeed.com";
        return {
          job_key: `indeed:${jk}`,
          url: `https://${targetHost}/viewjob?jk=${jk}`,
          source: "indeed",
        };
      }
      const stripped = rawUrl.split(/[?#]/)[0];
      return { job_key: stripped, url: stripped, source: "indeed", missingId: true };
    }

    // 3. Direct Employer Portals (Fallback)
    const stripped = rawUrl.split(/[?#]/)[0];
    return {
      job_key: stripped,
      url: stripped,
      source: "other",
    };
  }

  function isOuterLinkedInChrome(text) {
    return (
      text.includes("About the company") ||
      text.includes("Trending employee content") ||
      text.includes("See more jobs like this") ||
      text.includes("LinkedIn Corporation")
    );
  }

  function findLinkedInAboutContainer() {
    const root = document.querySelector('[data-view-name="job-details"]') || document;
    const candidates = root.querySelectorAll("h1, h2, h3, h4, p, span");
    for (const heading of candidates) {
      const headingText = (heading.innerText || heading.textContent || "").trim().toLowerCase();
      if (headingText !== "about the job" && headingText !== "about this role") {
        continue;
      }

      let best = null;
      let container = heading.parentElement;
      for (let depth = 0; depth < 6 && container; depth++) {
        const text = (container.innerText || "").trim();
        if (isOuterLinkedInChrome(text)) {
          break;
        }
        if (text.length >= 120) {
          best = container;
        }
        container = container.parentElement;
      }
      if (best) {
        return best;
      }
    }
    return null;
  }

  async function expandLinkedInDescription(scopeRoot) {
    const scope = scopeRoot || document;
    const expandSelectors = [
      "button.jobs-description__footer-button",
      'button[aria-label*="Click to see more description"]',
      'button[aria-label*="Show more"]',
      '[data-testid="expandable-text-button"]',
    ];

    for (const selector of expandSelectors) {
      const btn = scope.querySelector(selector);
      if (btn && typeof btn.click === "function") {
        const label = (btn.innerText || btn.textContent || "").trim().toLowerCase();
        if (!label.includes("less")) {
          btn.click();
          await new Promise((resolve) => setTimeout(resolve, 200));
          return;
        }
      }
    }

    if (scopeRoot) {
      const buttons = scopeRoot.querySelectorAll("button, a[role='button']");
      for (const btn of buttons) {
        const label = (btn.innerText || btn.textContent || "").trim().toLowerCase();
        if (/^(?:…|\.\.\.)?\s*(?:show\s+more|see\s+more|more)$/.test(label)) {
          btn.click();
          await new Promise((resolve) => setTimeout(resolve, 200));
          return;
        }
      }
    }
  }

  function cleanLinkedInDescription(rawText) {
    let text = rawText.trim();

    // If an outer container was matched, slice cleanly from "About the job"
    const aboutMatch = text.match(/(?:^|\n)\s*About the job\s*\n/i);
    if (aboutMatch && aboutMatch.index !== undefined) {
      text = text.slice(aboutMatch.index + aboutMatch[0].length);
    }

    // Stop before trailing LinkedIn page sections if present
    const endMarkers = [
      "\nSet alert for similar jobs",
      "\nJob search faster with Premium",
      "\nAbout the company",
      "\nInterested in working with us in the future?",
      "\nTrending employee content",
      "\nMore jobs",
      "\nSee more jobs like this",
      "\nLinkedIn Corporation",
    ];
    let cutIndex = text.length;
    for (const marker of endMarkers) {
      const idx = text.indexOf(marker);
      if (idx !== -1 && idx < cutIndex) {
        cutIndex = idx;
      }
    }
    text = text.slice(0, cutIndex).trim();

    // Strip trailing expand/collapse button text
    text = text.replace(/(?:\n|\s)*(?:…|\.\.\.)?\s*(?:show\s+more|see\s+more|show\s+less|see\s+less|more)\s*$/i, "");
    return text.trim();
  }

  function parseLinkedInDocTitle() {
    // Typical format: "Data Engineer | AkzoNobel | LinkedIn"
    const cleaned = document.title.replace(/^\(\d+\)\s*/, "").trim();
    const parts = cleaned.split("|").map((p) => p.trim()).filter(Boolean);
    if (parts.length >= 2 && parts[parts.length - 1].toLowerCase() === "linkedin") {
      return {
        title: parts[0] || "",
        company: parts.length >= 3 ? parts[1] : "",
      };
    }
    return { title: "", company: "" };
  }

  const canonical = canonicalizeJob(window.location.href);
  const manualSelection = (window.getSelection()?.toString() || "").trim();

  let title = "";
  let company = "";
  let location = "";
  let descriptionText = "";

  if (canonical.source === "linkedin") {
    if (!canonical.missingId) {
      const detailPane = document.querySelector('[data-view-name="job-details"]') || document;
      const aboutContainer = findLinkedInAboutContainer();

      await expandLinkedInDescription(aboutContainer || detailPane);

      title = firstText(
        [
          ".job-details-jobs-unified-top-card__job-title h1",
          ".job-details-jobs-unified-top-card__job-title",
          ".jobs-unified-top-card__job-title",
          "h1.topcard__title",
          "h1",
        ],
        detailPane
      );
      company = firstText(
        [
          ".job-details-jobs-unified-top-card__company-name a",
          ".job-details-jobs-unified-top-card__company-name",
          ".jobs-unified-top-card__company-name",
          ".topcard__org-name-link",
        ],
        detailPane
      );
      location = firstText(
        [
          ".job-details-jobs-unified-top-card__primary-description-container .tvm__text",
          ".job-details-jobs-unified-top-card__bullet",
          ".jobs-unified-top-card__bullet",
          ".topcard__flavor--bullet",
        ],
        detailPane
      );

      if (!title || !company) {
        const parsedTitle = parseLinkedInDocTitle();
        if (!title) title = parsedTitle.title;
        if (!company) company = parsedTitle.company;
      }

      descriptionText = firstText([
        "#job-details",
        ".jobs-description__content",
        ".jobs-description-content__text",
        ".jobs-box__html-content",
        ".description__text",
        "article.jobs-description__container",
      ]);

      if (!descriptionText && aboutContainer) {
        const innerBox = firstText(['[data-testid="expandable-text-box"]'], aboutContainer);
        descriptionText = innerBox || (aboutContainer.innerText || "").trim();
      }

      if (descriptionText) {
        descriptionText = cleanLinkedInDescription(descriptionText);
      }
    }
  } else if (canonical.source === "indeed") {
    if (!canonical.missingId) {
      title = firstText([
        '[data-testid="jobsearch-JobInfoHeader-title"]',
        "h1.jobsearch-JobInfoHeader-title",
        '[data-testid="simpler-jobTitle"]',
        "h1",
      ]);
      company = firstText([
        '[data-testid="inlineHeader-companyName"]',
        '[data-testid="company-name"]',
        ".jobsearch-InlineCompanyRating-companyHeader",
      ]);
      location = firstText([
        '[data-testid="inlineHeader-companyLocation"]',
        '[data-testid="job-location"]',
        '[data-testid="jobsearch-JobInfoHeader-companyLocation"]',
      ]);
      descriptionText = firstText([
        "#jobDescriptionText",
        '[data-testid="jobsearch-JobComponent-description"]',
        ".jobsearch-jobDescriptionText",
      ]);
    }
  } else {
    title = firstText(["h1"]) || document.title.trim();
    descriptionText =
      firstText(["main", "article", '[role="main"]']) || (document.body?.innerText || "").trim();
  }

  if (!title) {
    title = firstText(["h1"]) || document.title.trim();
  }

  if (manualSelection.length > 80) {
    descriptionText = manualSelection;
  }

  return {
    job_key: canonical.job_key,
    source: canonical.source,
    url: canonical.url,
    title,
    company,
    location,
    description_text: descriptionText.trim(),
  };
})();
