/* Small shared behaviour. Everything works without this file except showing server errors inside HTMX swaps. */
(function () {
  "use strict";

  // Show our own error panels (bad upload, offline AI kitchen, rate limit) instead of htmx dropping 4xx/5xx replies.
  document.body.addEventListener("htmx:beforeSwap", function (e) {
    var status = e.detail.xhr.status;
    if (status === 422 || status === 429 || status === 503) { e.detail.shouldSwap = true; e.detail.isError = false; }
  });

  document.body.addEventListener("click", function (e) {
    if (e.target.closest && e.target.closest("[data-print]")) window.print();
  });

  // The three-step marker on the cook page follows where the visitor is.
  var stepper = document.getElementById("stepper");
  function setStep(n) {
    if (!stepper) return;
    Array.prototype.forEach.call(stepper.children, function (li, i) {
      if (i + 1 === n) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    });
  }
  document.body.addEventListener("htmx:afterSettle", function (e) {
    var t = e.detail.target || e.target;
    if (!t || !stepper) return;
    if (t.id === "results" || (t.closest && t.closest("#results"))) setStep(3);
    else if (t.id === "review" || (t.closest && t.closest("#review"))) setStep(2);
  });
  if (document.getElementById("results") && document.querySelector("#results .recipe-card")) setStep(3);
})();
