/* Progressive enhancement for the prediction form.
   Without this script the form posts normally and the server renders the page.
   With it, the form is sent with fetch (Accept: application/json), skeleton placeholders
   show while the model runs, and the result and history are swapped in place. */
(function () {
  "use strict";

  var form = document.getElementById("predict-form");
  if (!form || !window.fetch || !window.FormData) { return; }

  var results = document.getElementById("results");
  var skeleton = document.getElementById("skeleton");
  var history = document.getElementById("history");
  var submit = document.getElementById("submit");
  var notice = document.getElementById("form-notice");
  var noticeText = document.getElementById("form-notice-text");
  var noticeList = document.getElementById("form-notice-list");
  var tryAgain = document.getElementById("try-again");
  var submitLabel = submit ? submit.textContent : "";
  var firstField = (tryAgain.getAttribute("href") || "#f-audio").replace("#f-", "");

  function fieldBox(name) {
    return form.querySelector('[data-field="' + name + '"]');
  }

  function focusField(name) {
    var el = document.getElementById("f-" + name);
    if (el) { el.focus(); }
  }

  function clearErrors() {
    notice.hidden = true;
    noticeText.textContent = "";
    while (noticeList.firstChild) { noticeList.removeChild(noticeList.firstChild); }
    var boxes = form.querySelectorAll(".field");
    for (var i = 0; i < boxes.length; i++) {
      boxes[i].classList.remove("has-error");
      var err = boxes[i].querySelector(".field-error");
      if (err) { err.textContent = ""; }
    }
  }

  function showErrors(message, errors) {
    noticeText.textContent = message;
    firstField = null;
    var names = Object.keys(errors || {});
    for (var i = 0; i < names.length; i++) {
      var name = names[i];
      var li = document.createElement("li");
      li.textContent = errors[name];
      noticeList.appendChild(li);
      var box = fieldBox(name);
      if (box) {
        box.classList.add("has-error");
        var err = box.querySelector(".field-error");
        if (err) { err.textContent = errors[name]; }
      }
      if (!firstField) { firstField = name; }
    }
    tryAgain.setAttribute("href", "#f-" + (firstField || "audio"));
    tryAgain.dataset.retry = firstField ? "" : "resend";
    notice.hidden = false;
    notice.scrollIntoView({ block: "nearest" });
  }

  function busy(on) {
    skeleton.hidden = !on;
    results.hidden = on;
    submit.disabled = on;
    submit.textContent = on ? "Analysing" : submitLabel;
    form.setAttribute("aria-busy", on ? "true" : "false");
  }

  function send() {
    clearErrors();
    busy(true);
    fetch(form.getAttribute("action") || "/", {
      method: "POST",
      body: new FormData(form),
      headers: { "Accept": "application/json" }
    }).then(function (res) {
      return res.json().then(function (data) { return { ok: res.ok, status: res.status, data: data }; },
                            function () { return { ok: false, status: res.status, data: null }; });
    }).then(function (r) {
      busy(false);
      if (!r.ok || !r.data || r.data.error) {
        var d = r.data || {};
        showErrors(d.message || "The server could not handle this request (status " + r.status + ").", d.errors || {});
        return;
      }
      results.innerHTML = r.data.result_html;
      history.innerHTML = r.data.history_html;
      results.focus();
    }).catch(function () {
      busy(false);
      showErrors("We could not reach the server. Check that the app is still running.", {});
    });
  }

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    send();
  });

  tryAgain.addEventListener("click", function (ev) {
    ev.preventDefault();
    if (tryAgain.dataset.retry === "resend") {
      send();
      return;
    }
    focusField(firstField || "audio");
  });
}());
