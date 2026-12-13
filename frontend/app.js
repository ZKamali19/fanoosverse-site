/*
 * Chat interface of Fanoos (frontend/app.js).
 * Talks to the chat API (core/api) under /api. No build step and no
 * dependencies. All text from the server is inserted with textContent, never
 * as HTML.
 *
 * window.FANOOS_API_BASE can be set before this script to call an API on a
 * different origin (default: same origin, as behind Nginx).
 */
(function () {
  "use strict";

  var API = (window.FANOOS_API_BASE || "") + "/api";
  var STORE_KEY = "fanoos_session_id";
  var REQUEST_TIMEOUT_MS = 90000;

  var ERROR_TEXT = {
    rag_timeout: "پاسخ دادن بیش از حد طول کشید. لطفاً دوباره تلاش کنید.",
    rag_unavailable: "سامانه پاسخ‌گو در دسترس نیست. کمی بعد دوباره تلاش کنید.",
    rag_bad_response: "پاسخ سامانه نامعتبر بود. دوباره تلاش کنید.",
    invalid_request: "پیام معتبر نیست. متن پرسش را بررسی کنید.",
    message_too_long: "پیام خیلی طولانی است. آن را کوتاه‌تر کنید.",
    network: "اتصال به سرور برقرار نشد. اینترنت خود را بررسی کنید.",
    timeout: "پاسخی از سرور نرسید. دوباره تلاش کنید.",
    internal_error: "خطای ناگهانی در سرور رخ داد. دوباره تلاش کنید."
  };

  var EXAMPLES = [
    "مهندس یادگیری ماشین با PyTorch",
    "تحلیلگر داده با SQL در تهران",
    "آگهی دورکاری برای متخصص هوش مصنوعی"
  ];

  var messagesEl = document.getElementById("messages");
  var formEl = document.getElementById("composer");
  var inputEl = document.getElementById("input");
  var sendEl = document.getElementById("send");
  var newChatEl = document.getElementById("new-chat");

  var state = { sessionId: null, busy: false };

  /* ---------- small helpers ---------- */

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined && text !== null) { node.textContent = text; }
    return node;
  }

  function storageGet() {
    try { return window.localStorage.getItem(STORE_KEY); } catch (e) { return null; }
  }
  function storageSet(value) {
    try {
      if (value) { window.localStorage.setItem(STORE_KEY, value); }
      else { window.localStorage.removeItem(STORE_KEY); }
    } catch (e) { /* storage may be blocked; the chat still works */ }
  }

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function setBusy(busy) {
    state.busy = busy;
    sendEl.disabled = busy;
    inputEl.disabled = busy;
    if (!busy) { inputEl.focus(); }
  }

  function autoGrow() {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 160) + "px";
  }

  /* ---------- API ---------- */

  function ApiFailure(code, status) {
    this.code = code;
    this.status = status;
  }

  function request(method, path, body) {
    var controller = typeof AbortController === "function" ? new AbortController() : null;
    var timer = controller ? setTimeout(function () { controller.abort(); }, REQUEST_TIMEOUT_MS) : null;
    var options = { method: method, headers: {} };
    if (controller) { options.signal = controller.signal; }
    if (body !== undefined) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    return fetch(API + path, options).then(function (response) {
      return response.json().catch(function () { return null; }).then(function (data) {
        if (!response.ok) {
          var code = data && data.error && data.error.code ? data.error.code : "internal_error";
          throw new ApiFailure(code, response.status);
        }
        return data;
      });
    }, function (error) {
      var aborted = error && error.name === "AbortError";
      throw new ApiFailure(aborted ? "timeout" : "network", 0);
    }).then(function (data) {
      if (timer) { clearTimeout(timer); }
      return data;
    }, function (error) {
      if (timer) { clearTimeout(timer); }
      throw error;
    });
  }

  /* ---------- rendering ---------- */

  function removeWelcome() {
    var welcome = messagesEl.querySelector(".welcome");
    if (welcome) { welcome.remove(); }
  }

  function showWelcome() {
    messagesEl.textContent = "";
    var box = el("div", "welcome");
    box.appendChild(el("h2", null, "سلام! 👋"));
    box.appendChild(el("p", null,
      "درباره آگهی‌های شغلی حوزه کامپیوتر، داده و هوش مصنوعی بپرسید. " +
      "پاسخ همراه با آگهی‌های مورد استناد نمایش داده می‌شود."));
    var chips = el("div", "chips");
    EXAMPLES.forEach(function (example) {
      var chip = el("button", "chip", example);
      chip.type = "button";
      chip.addEventListener("click", function () { send(example); });
      chips.appendChild(chip);
    });
    box.appendChild(chips);
    messagesEl.appendChild(box);
  }

  function formatScore(score) {
    if (typeof score === "number" && score >= 0 && score <= 1) {
      return "ارتباط: " + Math.round(score * 100) + "٪";
    }
    return "";
  }

  function renderSources(sources) {
    var details = el("details", "sources");
    details.appendChild(el("summary", null, "منابع (" + sources.length + ")"));
    var list = el("ol", "source-list");
    sources.forEach(function (source, index) {
      var item = el("li", "source");
      var title = el("div", "source-title");
      title.appendChild(el("span", "source-num", String(index + 1)));
      title.appendChild(document.createTextNode(source.title || "آگهی بدون عنوان"));
      item.appendChild(title);
      var meta = [source.organization, source.location, formatScore(source.score)]
        .filter(function (part) { return part; }).join(" · ");
      if (meta) { item.appendChild(el("div", "source-meta", meta)); }
      if (source.snippet) { item.appendChild(el("div", "source-snippet", source.snippet)); }
      list.appendChild(item);
    });
    details.appendChild(list);
    return details;
  }

  function addMessage(role, text, sources) {
    removeWelcome();
    var row = el("div", "msg msg-" + role);
    var bubble = el("div", "bubble");
    bubble.appendChild(el("p", null, text));
    if (role === "assistant" && sources && sources.length) {
      bubble.appendChild(renderSources(sources));
    }
    row.appendChild(bubble);
    messagesEl.appendChild(row);
    scrollToBottom();
    return row;
  }

  function addTyping() {
    var row = el("div", "msg msg-assistant typing");
    row.setAttribute("role", "status");
    row.setAttribute("aria-label", "در حال نوشتن پاسخ");
    var bubble = el("div", "bubble");
    for (var i = 0; i < 3; i++) { bubble.appendChild(el("span", "dot")); }
    row.appendChild(bubble);
    messagesEl.appendChild(row);
    scrollToBottom();
    return row;
  }

  function addError(code, retry) {
    var row = el("div", "msg msg-assistant error");
    row.setAttribute("role", "alert");
    var bubble = el("div", "bubble");
    bubble.appendChild(el("p", null, ERROR_TEXT[code] || ERROR_TEXT.internal_error));
    var button = el("button", "btn ghost", "تلاش مجدد");
    button.type = "button";
    button.addEventListener("click", function () { row.remove(); retry(); });
    bubble.appendChild(button);
    row.appendChild(bubble);
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  /* ---------- chat flow ---------- */

  function ask(text, alreadyShown, resetTried) {
    var typing = addTyping();
    setBusy(true);
    request("POST", "/chat", { message: text, session_id: state.sessionId })
      .then(function (data) {
        typing.remove();
        state.sessionId = data.session_id;
        storageSet(state.sessionId);
        addMessage("assistant", data.answer, data.sources);
        setBusy(false);
      })
      .catch(function (error) {
        typing.remove();
        if (error.code === "session_not_found" && !resetTried) {
          state.sessionId = null;
          storageSet(null);
          setBusy(false);
          ask(text, alreadyShown, true);
          return;
        }
        setBusy(false);
        addError(error.code, function () { ask(text, true, false); });
      });
  }

  function send(text) {
    text = (text || "").trim();
    if (!text || state.busy) { return; }
    addMessage("user", text);
    inputEl.value = "";
    autoGrow();
    ask(text, true, false);
  }

  function restoreSession() {
    var saved = storageGet();
    if (!saved) { showWelcome(); return; }
    request("GET", "/sessions/" + encodeURIComponent(saved) + "/messages")
      .then(function (data) {
        state.sessionId = saved;
        if (!data.messages.length) { showWelcome(); return; }
        messagesEl.textContent = "";
        data.messages.forEach(function (message) {
          addMessage(message.role, message.content, message.sources);
        });
      })
      .catch(function (error) {
        if (error.code === "session_not_found") { storageSet(null); }
        showWelcome();
      });
  }

  function newChat() {
    if (state.busy) { return; }
    var old = state.sessionId;
    state.sessionId = null;
    storageSet(null);
    if (old) { request("DELETE", "/sessions/" + encodeURIComponent(old)).catch(function () {}); }
    showWelcome();
    inputEl.focus();
  }

  /* ---------- events ---------- */

  formEl.addEventListener("submit", function (event) {
    event.preventDefault();
    send(inputEl.value);
  });

  inputEl.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      send(inputEl.value);
    }
  });

  inputEl.addEventListener("input", autoGrow);
  newChatEl.addEventListener("click", newChat);

  restoreSession();
})();
