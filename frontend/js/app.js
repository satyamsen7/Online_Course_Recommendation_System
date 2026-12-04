(() => {
  "use strict";

  // Same-origin by default (served at /app by FastAPI). Fall back to an
  // explicit host when the page is opened directly as a file.
  const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

  // ---------- Theme ----------
  const themeToggle = document.getElementById("themeToggle");
  const savedTheme = safeStorageGet("theme");
  if (savedTheme) document.documentElement.setAttribute("data-theme", savedTheme);
  updateThemeIcon();

  themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
    const next = current === "light" ? "dark" : "light";
    if (next === "light") {
      document.documentElement.setAttribute("data-theme", "light");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    safeStorageSet("theme", next);
    updateThemeIcon();
  });

  function updateThemeIcon() {
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    themeToggle.textContent = isLight ? "☀️" : "🌙";
  }

  function safeStorageGet(key) {
    try { return localStorage.getItem(key); } catch { return null; }
  }
  function safeStorageSet(key, val) {
    try { localStorage.setItem(key, val); } catch { /* ignore */ }
  }

  // ---------- Tabs ----------
  const tabs = document.querySelectorAll(".tab");
  const panels = document.querySelectorAll(".panel");

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => { t.classList.remove("active"); t.setAttribute("aria-selected", "false"); });
      panels.forEach((p) => p.classList.remove("active"));

      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      document.getElementById(`panel-${tab.dataset.tab}`).classList.add("active");
    });
  });

  // ---------- Toasts ----------
  const toastStack = document.getElementById("toastStack");
  function showToast(message) {
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = message;
    toastStack.appendChild(el);
    setTimeout(() => el.remove(), 4500);
  }

  // ---------- API status ----------
  const apiStatus = document.getElementById("apiStatus");
  async function checkHealth() {
    try {
      const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
      if (!res.ok) throw new Error();
      apiStatus.className = "status online";
      apiStatus.querySelector(".status-text").textContent = "API online";
    } catch {
      apiStatus.className = "status offline";
      apiStatus.querySelector(".status-text").textContent = "API unreachable";
    }
  }
  checkHealth();
  setInterval(checkHealth, 15000);

  // ---------- Difficulty badge helper ----------
  function difficultyBadge(level) {
    const key = (level || "").toLowerCase();
    const cls = key.includes("advanced") ? "badge-advanced" : key.includes("intermediate") ? "badge-intermediate" : "badge-beginner";
    return `<span class="badge ${cls}">${level ?? "—"}</span>`;
  }

  function stars(rating) {
    const r = Math.round(Number(rating) || 0);
    return "★".repeat(Math.max(0, Math.min(5, r))) + "☆".repeat(5 - Math.max(0, Math.min(5, r)));
  }

  function scorePercent(value) {
    const n = Number(value);
    if (Number.isNaN(n)) return 0;
    // similarity_score / hybrid_score are 0..1; predicted_score (SVD) can be
    // a small/arbitrary float, so clamp defensively either way.
    return Math.max(2, Math.min(100, Math.round(n * 100)));
  }

  function renderSkeleton(container, count = 6) {
    container.innerHTML = Array.from({ length: count }, () => `<div class="skeleton"></div>`).join("");
  }

  function renderEmpty(container, message) {
    container.innerHTML = `<div class="empty-state">${message}</div>`;
  }

  function renderError(container, message) {
    container.innerHTML = `<div class="error-state">⚠ ${message}</div>`;
  }

  function renderResults(container, items, scoreKey, scoreLabel) {
    if (!items || items.length === 0) {
      renderEmpty(container, "No recommendations found.");
      return;
    }
    container.innerHTML = items.map((item, i) => {
      const pct = scoreKey ? scorePercent(item[scoreKey]) : null;
      return `
        <article class="result-card" style="animation-delay:${i * 40}ms">
          <div class="result-top">
            <span class="result-title">${escapeHtml(item.course_name ?? "Unknown course")}</span>
            ${difficultyBadge(item.difficulty_level)}
          </div>
          <div class="result-meta">
            ${escapeHtml(item.instructor ?? "—")} · Course #${item.course_id ?? "—"}${item.course_price != null ? ` · $${Number(item.course_price).toFixed(0)}` : ""}
          </div>
          <div class="result-stars" title="Average rating ${item.avg_rating ?? "n/a"}">
            ${stars(item.avg_rating)} <span class="muted">(${Number(item.avg_rating ?? 0).toFixed(2)})</span>
          </div>
          ${pct !== null ? `
            <div class="score-bar"><span style="width:${pct}%"></span></div>
            <div class="score-label">${scoreLabel}: ${Number(item[scoreKey]).toFixed(4)}</div>
          ` : ""}
        </article>
      `;
    }).join("");
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str ?? "";
    return div.innerHTML;
  }

  async function fetchJson(url) {
    const res = await fetch(url, { cache: "no-store" });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(body.detail || `Request failed (${res.status})`);
    }
    return body;
  }

  function wireRangeDisplay(rangeId, labelId) {
    const range = document.getElementById(rangeId);
    const label = document.getElementById(labelId);
    range.addEventListener("input", () => { label.textContent = range.value; });
  }
  wireRangeDisplay("content-topn", "content-topn-val");
  wireRangeDisplay("cf-topn", "cf-topn-val");
  wireRangeDisplay("hybrid-topn", "hybrid-topn-val");
  wireRangeDisplay("describe-topn", "describe-topn-val");

  const describePriceRange = document.getElementById("describe-max-price");
  const describePriceLabel = document.getElementById("describe-price-val");
  describePriceRange.addEventListener("input", () => {
    describePriceLabel.textContent = describePriceRange.value >= 500 ? "Any" : `$${describePriceRange.value}`;
  });

  function setLoading(form, isLoading) {
    const btn = form.querySelector(".btn-primary");
    btn.disabled = isLoading;
    btn.querySelector(".spinner").hidden = !isLoading;
    btn.querySelector(".btn-label").textContent = isLoading ? "Loading…" : "Get Recommendations";
  }

  // ---------- Content-based ----------
  const contentForm = document.getElementById("form-content");
  const contentResults = document.getElementById("content-results");

  contentForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const courseId = document.getElementById("content-course-id").value;
    const topN = document.getElementById("content-topn").value;
    setLoading(contentForm, true);
    renderSkeleton(contentResults);
    try {
      const data = await fetchJson(`${API_BASE}/recommend/content/${courseId}?top_n=${topN}`);
      renderResults(contentResults, data.recommendations, "similarity_score", "Similarity");
    } catch (err) {
      renderError(contentResults, err.message);
      showToast(err.message);
    } finally {
      setLoading(contentForm, false);
    }
  });

  document.getElementById("content-random").addEventListener("click", async () => {
    try {
      const sample = await fetchJson(`${API_BASE}/api/courses/sample?n=1`);
      if (sample[0]) {
        document.getElementById("content-course-id").value = sample[0].course_id;
        contentForm.requestSubmit();
      }
    } catch (err) {
      showToast("Could not fetch a random course: " + err.message);
    }
  });

  // ---------- Collaborative ----------
  const cfForm = document.getElementById("form-collaborative");
  const cfResults = document.getElementById("collaborative-results");

  cfForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const userId = document.getElementById("cf-user-id").value;
    const topN = document.getElementById("cf-topn").value;
    setLoading(cfForm, true);
    renderSkeleton(cfResults);
    try {
      const data = await fetchJson(`${API_BASE}/recommend/collaborative/${userId}?top_n=${topN}`);
      renderResults(cfResults, data.recommendations, "predicted_score", "Predicted score");
    } catch (err) {
      renderError(cfResults, err.message);
      showToast(err.message);
    } finally {
      setLoading(cfForm, false);
    }
  });

  document.getElementById("cf-random").addEventListener("click", async () => {
    try {
      const sample = await fetchJson(`${API_BASE}/api/users/sample?n=1`);
      if (sample.user_ids && sample.user_ids[0]) {
        document.getElementById("cf-user-id").value = sample.user_ids[0];
        cfForm.requestSubmit();
      }
    } catch (err) {
      showToast("Could not fetch a random user: " + err.message);
    }
  });

  // ---------- Hybrid ----------
  const hybridForm = document.getElementById("form-hybrid");
  const hybridResults = document.getElementById("hybrid-results");

  hybridForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const userId = document.getElementById("hybrid-user-id").value;
    const topN = document.getElementById("hybrid-topn").value;
    setLoading(hybridForm, true);
    renderSkeleton(hybridResults);
    try {
      const data = await fetchJson(`${API_BASE}/recommend/hybrid/${userId}?top_n=${topN}`);
      renderResults(hybridResults, data.recommendations, "hybrid_score", "Hybrid score");
    } catch (err) {
      renderError(hybridResults, err.message);
      showToast(err.message);
    } finally {
      setLoading(hybridForm, false);
    }
  });

  document.getElementById("hybrid-random").addEventListener("click", async () => {
    try {
      const sample = await fetchJson(`${API_BASE}/api/users/sample?n=1`);
      if (sample.user_ids && sample.user_ids[0]) {
        document.getElementById("hybrid-user-id").value = sample.user_ids[0];
        hybridForm.requestSubmit();
      }
    } catch (err) {
      showToast("Could not fetch a random user: " + err.message);
    }
  });

  // ---------- Describe It (free-text search) ----------
  const describeForm = document.getElementById("form-describe");
  const describeResults = document.getElementById("describe-results");
  const describeQuery = document.getElementById("describe-query");

  document.querySelectorAll("#describe-chips .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      describeQuery.value = chip.dataset.query;
      describeForm.requestSubmit();
    });
  });

  describeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = describeQuery.value.trim();
    if (!query) return;

    const topN = document.getElementById("describe-topn").value;
    const difficulty = document.getElementById("describe-difficulty").value;
    const maxPriceRaw = document.getElementById("describe-max-price").value;
    const maxPrice = Number(maxPriceRaw) >= 500 ? null : maxPriceRaw;

    const params = new URLSearchParams({ query, top_n: topN });
    if (difficulty) params.set("difficulty", difficulty);
    if (maxPrice !== null) params.set("max_price", maxPrice);

    setLoading(describeForm, true);
    renderSkeleton(describeResults);
    try {
      const data = await fetchJson(`${API_BASE}/recommend/search?${params.toString()}`);
      if (!data.recommendations || data.recommendations.length === 0) {
        renderEmpty(describeResults, "No courses matched that description — try different words, or loosen the filters.");
      } else {
        renderResults(describeResults, data.recommendations, "match_score", "Match score");
      }
    } catch (err) {
      renderError(describeResults, err.message);
      showToast(err.message);
    } finally {
      setLoading(describeForm, false);
    }
  });

  // ---------- Dashboard chart ----------
  async function loadModelChart() {
    const note = document.getElementById("chartNote");
    try {
      const rows = await fetchJson(`${API_BASE}/api/models/comparison`);
      rows.sort((a, b) => a.rmse - b.rmse);

      const ctx = document.getElementById("modelChart");
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      const gridColor = isLight ? "rgba(0,0,0,0.08)" : "rgba(255,255,255,0.08)";
      const textColor = isLight ? "#5b6478" : "#9aa3b5";

      new Chart(ctx, {
        type: "bar",
        data: {
          labels: rows.map((r) => r.model.replace(/_/g, " ")),
          datasets: [
            {
              label: "RMSE",
              data: rows.map((r) => r.rmse),
              backgroundColor: rows.map((_, i) => i === 0 ? "#34e0c7" : "#7c9cff"),
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: textColor }, grid: { display: false } },
            y: { ticks: { color: textColor }, grid: { color: gridColor }, beginAtZero: false },
          },
        },
      });

      const best = rows[0];
      note.textContent = `Best: ${best.model.replace(/_/g, " ")} (RMSE ${best.rmse.toFixed(4)}, R² ${best.r2.toFixed(4)}). All 5 models land near the mean-guess baseline — see the finding below.`;
    } catch (err) {
      note.textContent = "Could not load model comparison — run `python main.py --train` first.";
    }
  }
  loadModelChart();
})();
