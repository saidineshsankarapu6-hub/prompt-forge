/* PromptForge - conversational UI */
(function () {
  "use strict";

  var API = "";
  var $ = function (id) { return document.getElementById(id); };

  var INTENT_LABEL = {
    learn: "Learn", howto: "How-to", compare: "Compare", research: "Research",
    code: "Code", decide: "Decide", business: "Business", creative: "Creative",
    career: "Career", analyze: "Analyze", general: "General"
  };

  var ASSISTANTS = [
    ["ChatGPT", "https://chatgpt.com/"],
    ["Claude", "https://claude.ai/new"],
    ["Gemini", "https://gemini.google.com/app"],
    ["Perplexity", "https://www.perplexity.ai/"]
  ];

  var messages = $("messages");
  var thread = $("thread");
  var input = $("input");
  var history = [];      // persisted turns

  /* ══════ theme ══════ */
  var theme = "dark";
  try { theme = localStorage.getItem("pf_theme") || "dark"; } catch (e) {}
  function applyTheme() {
    if (theme === "light") document.documentElement.setAttribute("data-theme", "light");
    else document.documentElement.removeAttribute("data-theme");
    $("themeBtn").innerHTML = theme === "light" ? "&#9728;" : "&#9790;";
  }
  applyTheme();
  $("themeBtn").onclick = function () {
    theme = theme === "light" ? "dark" : "light";
    try { localStorage.setItem("pf_theme", theme); } catch (e) {}
    applyTheme();
  };

  /* ══════ toast ══════ */
  var toastTimer;
  function toast(msg) {
    var t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove("show"); }, 1900);
  }

  /* ══════ helpers ══════ */
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  // The logo mark, reused for every assistant avatar.
  function avatarNode() {
    var a = el("div", "avatar");
    a.innerHTML = '<svg class="logo"><use href="#pf-logo"/></svg>';
    return a;
  }

  function scrollDown() {
    requestAnimationFrame(function () { thread.scrollTop = thread.scrollHeight; });
  }
  function hideWelcome() {
    var w = $("welcome");
    if (w) w.remove();
  }

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      var ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); resolve(); } catch (e) { reject(e); }
      document.body.removeChild(ta);
    });
  }

  /* ══════ message rendering ══════ */
  function addUser(text) {
    hideWelcome();
    var wrap = el("div", "msg user");
    wrap.appendChild(el("div", "bubble", text));
    messages.appendChild(wrap);
    scrollDown();
  }

  function addTyping() {
    hideWelcome();
    var wrap = el("div", "msg bot");
    wrap.appendChild(avatarNode());
    var card = el("div", "card");
    var t = el("div", "typing");
    t.appendChild(el("i")); t.appendChild(el("i")); t.appendChild(el("i"));
    card.appendChild(t);
    wrap.appendChild(card);
    messages.appendChild(wrap);
    scrollDown();
    return wrap;
  }

  function addBot(data, sourceText) {
    var wrap = el("div", "msg bot");
    wrap.appendChild(avatarNode());

    var card = el("div", "card");

    var head = el("div", "card-head");
    head.appendChild(el("span", "card-title", "Your prompt"));
    head.appendChild(el("span", "tag", INTENT_LABEL[data.intent] || data.intent));
    head.appendChild(el("span", "card-meta",
      data.words + " words · " + data.ms + " ms"));
    card.appendChild(head);

    var pre = el("pre", "prompt", data.prompt);
    card.appendChild(pre);

    var foot = el("div", "card-foot");

    var copy = el("button", "copy", "Copy prompt");
    copy.onclick = function () {
      copyText(data.prompt).then(function () {
        copy.classList.add("done");
        copy.textContent = "Copied";
        toast("Copied — paste it into any AI");
        setTimeout(function () {
          copy.classList.remove("done");
          copy.textContent = "Copy prompt";
        }, 2200);
      }).catch(function () { toast("Copy failed — select the text manually"); });
    };
    foot.appendChild(copy);

    var again = el("button", "act", "↻ Variation");
    again.onclick = function () { send(sourceText, true); };
    foot.appendChild(again);

    // Each opener copies the prompt first, then opens that assistant so it is
    // already on the clipboard when the new tab lands.
    var right = el("div", "act-group");
    ASSISTANTS.forEach(function (a) {
      var b = el("button", "act", a[0]);
      b.title = "Copy the prompt and open " + a[0];
      b.onclick = function () {
        copyText(data.prompt).then(function () {
          toast("Copied — paste in the new tab");
          window.open(a[1], "_blank", "noopener");
        }).catch(function () { window.open(a[1], "_blank", "noopener"); });
      };
      right.appendChild(b);
    });
    foot.appendChild(right);

    card.appendChild(foot);
    wrap.appendChild(card);
    messages.appendChild(wrap);
    scrollDown();
  }

  /* ══════ payload ══════ */
  function flags() {
    var out = [];
    ["clarify", "examples", "sources", "selfcheck", "notruncate"].forEach(function (f) {
      var e = $("f_" + f);
      if (e && e.checked) out.push(f);
    });
    return out;
  }

  function payload(text) {
    return {
      request: text,
      intent: "auto",
      level: $("level").value,
      depth: $("depth").value,
      fmt: $("fmt").value,
      tone: $("tone").value,
      audience: $("audience").value.trim(),
      include: $("include").value.trim(),
      avoid: $("avoid").value.trim(),
      flags: flags(),
      engine: $("engine").value,
      variants: 1
    };
  }

  /* ══════ send ══════ */
  var busy = false;

  function send(text, isVariant) {
    text = (text || "").trim();
    if (!text || busy) return;

    busy = true;
    $("sendBtn").disabled = true;

    if (!isVariant) {
      addUser(text);
      input.value = "";
      grow();
      setDetect("");
    }

    var typing = addTyping();

    fetch(API + "/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload(text))
    })
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (d) {
        typing.remove();
        if (!d.prompt) { toast("Nothing came back — try rephrasing"); return; }
        addBot(d, text);
        history.push({ q: text, d: d });
        saveHistory();
      })
      .catch(function (e) {
        typing.remove();
        var wrap = el("div", "msg bot");
        wrap.appendChild(avatarNode());
        var card = el("div", "card");
        var p = el("pre", "prompt",
          "Could not reach the server.\n\nStart it with:\n    python serve.py\n\n(" + e.message + ")");
        card.appendChild(p);
        wrap.appendChild(card);
        messages.appendChild(wrap);
        scrollDown();
      })
      .then(function () {
        busy = false;
        $("sendBtn").disabled = false;
        input.focus();
      });
  }

  /* ══════ composer ══════ */
  function grow() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 190) + "px";
  }
  input.addEventListener("input", function () { grow(); detect(); });
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input.value); }
  });
  $("sendBtn").onclick = function () { send(input.value); };
  grow();

  /* ══════ suggestions ══════ */
  Array.prototype.forEach.call(document.querySelectorAll(".sug"), function (b) {
    b.onclick = function () { send(b.querySelector("b").textContent); };
  });

  /* ══════ tune panel ══════ */
  $("tuneBtn").onclick = function () {
    var t = $("tune");
    var open = t.hasAttribute("hidden");
    if (open) t.removeAttribute("hidden"); else t.setAttribute("hidden", "");
    this.classList.toggle("open", open);
  };

  /* ══════ live intent ══════ */
  var detectTimer;
  function setDetect(label) {
    var box = $("detect");
    if (!label) {
      box.classList.remove("on");
      $("detectText").textContent = "auto-detect";
    } else {
      box.classList.add("on");
      $("detectText").textContent = label;
    }
  }
  function detect() {
    clearTimeout(detectTimer);
    detectTimer = setTimeout(function () {
      var q = input.value.trim();
      if (!q) { setDetect(""); return; }
      fetch(API + "/api/detect?q=" + encodeURIComponent(q))
        .then(function (r) { return r.json(); })
        .then(function (d) { setDetect((INTENT_LABEL[d.intent] || d.intent) + " detected"); })
        .catch(function () {});
    }, 320);
  }

  /* ══════ persistence ══════ */
  function saveHistory() {
    try { localStorage.setItem("pf_chat", JSON.stringify(history.slice(-20))); }
    catch (e) {}
  }
  function loadHistory() {
    var saved = [];
    try { saved = JSON.parse(localStorage.getItem("pf_chat") || "[]"); }
    catch (e) { saved = []; }
    if (!saved.length) return;
    hideWelcome();
    saved.forEach(function (t) {
      addUser(t.q);
      addBot(t.d, t.q);
    });
    history = saved;
  }

  $("newBtn").onclick = function () {
    history = [];
    try { localStorage.removeItem("pf_chat"); } catch (e) {}
    messages.innerHTML = "";
    location.reload();
  };

  /* ══════ health ══════ */
  // Silently switch to the trained model once it exists. Nothing about which
  // generator produced a prompt is surfaced in the UI.
  fetch(API + "/api/health")
    .then(function (r) { return r.json(); })
    .then(function (d) {
      if (d.model && d.model.available) $("engine").value = "model";
    })
    .catch(function () {});

  loadHistory();
  input.focus();
})();
