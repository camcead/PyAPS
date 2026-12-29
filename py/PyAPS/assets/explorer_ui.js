/* aps_explorer.py UI behaviours that are pure client state and don't
 * need a Dash server round-trip: the light/auto/dark theme toggle, the
 * settings-drawer backdrop's click-to-close and Escape-to-close, and
 * (defined now, inert until a later pass) per-card
 * collapse/expand.
 *
 * Everything below is delegated on `document` rather than attached to
 * individual elements. This isn't stylistic — Dash replaces tab-content
 * (and, less often, other parts of the layout) wholesale via its own
 * Output-driven re-renders, which silently orphans any listener
 * attached directly to a node that later gets swapped out. A single
 * document-level listener has nothing to orphan: it keeps working
 * regardless of how many times Dash re-renders around it.
 */
(function () {
  "use strict";

  var THEME_KEY = "pyaps-explorer-theme";

  function applyTheme(choice) {
    var root = document.documentElement;
    if (choice === "light") root.setAttribute("data-theme", "light");
    else if (choice === "dark") root.setAttribute("data-theme", "dark");
    else root.removeAttribute("data-theme");
    document.querySelectorAll("[data-theme-choice]").forEach(function (b) {
      b.classList.toggle("active", b.dataset.themeChoice === choice);
    });
    if (window.PyAPSPlots) window.PyAPSPlots.retheme();  // explorer_plots.js
  }

  // The banner (and its theme-toggle buttons) is part of Dash's initial
  // layout, hydrated client-side by dash-renderer — this script can run
  // before that hydration has produced the actual DOM nodes. Poll
  // briefly rather than assume an ordering that isn't guaranteed; give
  // up after 2s (40 * 50ms) so a genuinely missing banner (e.g. a
  // future layout change) doesn't spin forever.
  // "dark" (not "auto") is the fallback for a visitor with nothing
  // saved yet — explicit request (2026-08-16) to make dark mode the
  // default, not just "whatever the OS prefers." Mirrors
  // assets/style.css's own base :root now holding the dark values
  // (light became the override, triggered by an explicit choice or an
  // OS light preference) — the two are meant to always agree.
  var themeInitTries = 0;
  var themeInitTimer = setInterval(function () {
    themeInitTries += 1;
    if (document.querySelector("[data-theme-choice]") || themeInitTries > 40) {
      clearInterval(themeInitTimer);
      applyTheme(localStorage.getItem(THEME_KEY) || "dark");
    }
  }, 50);

  // Keeps the toggle's own .active button in sync if the user is on
  // "auto" and their OS theme flips while the page is already open.
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () {
    var saved = localStorage.getItem(THEME_KEY) || "dark";
    if (saved === "auto") applyTheme(saved);
  });

  document.addEventListener("click", function (e) {
    var themeBtn = e.target.closest("[data-theme-choice]");
    if (themeBtn) {
      var choice = themeBtn.dataset.themeChoice;
      localStorage.setItem(THEME_KEY, choice);
      applyTheme(choice);
      return;
    }

    // Backdrop click closes the drawer by clicking the real close
    // button, so it goes through the same server callback
    // (on_close_load_panel) as every other close path rather than
    // duplicating that logic here.
    if (e.target.id === "load-panel-backdrop") {
      var closeBtn = document.getElementById("close-load-panel");
      if (closeBtn) closeBtn.click();
      return;
    }

    // Card collapse/expand — matches nothing yet (no .card-classed
    // content exists in any tab yet), see the module docstring above.
    var head = e.target.closest(".card-head");
    if (head && !e.target.closest(".plot-toolbar")) {
      var card = head.closest(".card");
      if (card) card.classList.toggle("collapsed");
    }
  });

  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    var panel = document.getElementById("load-panel");
    var closeBtn = document.getElementById("close-load-panel");
    if (!panel || !closeBtn) return;
    // Only fire while the drawer is actually open, so Escape doesn't
    // steal focus from something else (e.g. the path-browser modal)
    // while the drawer is closed. Checking for the absence of the
    // closed-state's -100% offset (rather than an exact match against
    // the open value) sidesteps any browser-specific formatting of the
    // zero value in "translateX(0)".
    if (panel.style.transform.indexOf("-100%") === -1) {
      closeBtn.click();
    }
  });
})();
