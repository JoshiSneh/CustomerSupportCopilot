(() => {
  "use strict";

  const API_ROOT = "/api/v1";
  const state = {
    conversations: [],
    conversationId: null,
    draftId: null,
    conversation: null,
    busy: false,
    pendingConversations: new Set(),
    pendingDrafts: new Set(),
    typingConversationId: null,
    pendingTypewriterAnswers: new Map(),
    typewriterRunIds: new Map(),
    deletingId: null,
  };

  const elements = {
    appShell: document.getElementById("app-shell"),
    sidebarScrim: document.getElementById("sidebar-scrim"),
    mobileMenu: document.getElementById("mobile-menu"),
    newChat: document.getElementById("new-chat"),
    search: document.getElementById("conversation-search"),
    conversationList: document.getElementById("conversation-list"),
    conversationCount: document.getElementById("conversation-count"),
    title: document.getElementById("conversation-title"),
    themeToggle: document.getElementById("theme-toggle"),
    themeColor: document.getElementById("theme-color-meta"),
    messageRegion: document.getElementById("message-region"),
    messages: document.getElementById("messages"),
    typing: document.getElementById("typing-status"),
    typingLabel: document.getElementById("typing-label"),
    typingDots: document.getElementById("typing-dots"),
    notice: document.getElementById("notice"),
    composer: document.getElementById("composer"),
    input: document.getElementById("message-input"),
    send: document.getElementById("send-button"),
    responseStyle: document.getElementById("response-style"),
    deleteDialog: document.getElementById("delete-dialog"),
    deleteDescription: document.getElementById("delete-description"),
    confirmDelete: document.getElementById("confirm-delete"),
  };

  async function api(path, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set("Accept", "application/json");
    if (options.body !== undefined) headers.set("Content-Type", "application/json");
    const response = await fetch(`${API_ROOT}${path}`, { ...options, headers });
    if (!response.ok) {
      let message = `Request failed (${response.status}).`;
      try {
        const payload = await response.json();
        message = payload.detail || payload.message || message;
      } catch (_) {
        // Keep the status-based message when the response is not JSON.
      }
      throw new Error(message);
    }
    if (response.status === 204) return null;
    return response.json();
  }

  function showNotice(message = "") {
    elements.notice.textContent = message;
    elements.notice.hidden = !message;
  }

  function applyTheme(theme, persist = true) {
    const selectedTheme = theme === "dark" ? "dark" : "light";
    const darkMode = selectedTheme === "dark";
    document.documentElement.dataset.theme = selectedTheme;
    elements.themeToggle.setAttribute("aria-pressed", String(darkMode));
    const label = darkMode ? "Switch to light mode" : "Switch to dark mode";
    elements.themeToggle.setAttribute("aria-label", label);
    elements.themeToggle.title = label;
    elements.themeColor.content = darkMode ? "#000000" : "#ffffff";
    if (persist) {
      try {
        localStorage.setItem("support-copilot-theme", selectedTheme);
      } catch (_) {
        // The selected theme still applies if browser storage is unavailable.
      }
    }
  }

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function inlineMarkup(value) {
    const codeParts = [];
    const withTokens = String(value).replace(/`([^`]+)`/g, (_, code) => {
      const index = codeParts.push(code) - 1;
      return `\u0000${index}\u0000`;
    });
    let result = escapeHtml(withTokens);
    result = result.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, label, url) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`,
    );
    result = result
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>");
    return result.replace(/\u0000(\d+)\u0000/g, (_, index) => `<code>${escapeHtml(codeParts[Number(index)])}</code>`);
  }

  function renderPlainMarkdown(container, markdown) {
    const lines = String(markdown).split(/\r?\n/);
    let index = 0;

    while (index < lines.length) {
      if (!lines[index].trim()) {
        index += 1;
        continue;
      }

      const heading = lines[index].match(/^#{1,3}\s+(.+)$/);
      if (heading) {
        const element = document.createElement("h3");
        element.innerHTML = inlineMarkup(heading[1]);
        container.append(element);
        index += 1;
        continue;
      }

      const firstListItem = lines[index].match(/^\s*([-*]|\d+[.)])\s+(.+)$/);
      if (firstListItem) {
        const ordered = /^\d/.test(firstListItem[1]);
        const list = document.createElement(ordered ? "ol" : "ul");
        while (index < lines.length) {
          const item = lines[index].match(/^\s*([-*]|\d+[.)])\s+(.+)$/);
          if (!item || /^\d/.test(item[1]) !== ordered) break;
          const listItem = document.createElement("li");
          listItem.innerHTML = inlineMarkup(item[2]);
          list.append(listItem);
          index += 1;
        }
        container.append(list);
        continue;
      }

      const paragraph = [];
      while (index < lines.length && lines[index].trim()) {
        paragraph.push(lines[index]);
        index += 1;
      }
      const element = document.createElement("p");
      element.innerHTML = inlineMarkup(paragraph.join("\n")).replaceAll("\n", "<br>");
      container.append(element);
    }
  }

  function renderMarkdown(container, markdown) {
    const parts = String(markdown || "").split(/```([\s\S]*?)```/g);
    parts.forEach((part, index) => {
      if (!part) return;
      if (index % 2 === 1) {
        const code = document.createElement("pre");
        const content = document.createElement("code");
        content.textContent = part.replace(/^[\w+-]+\r?\n/, "");
        code.append(content);
        container.append(code);
      } else {
        renderPlainMarkdown(container, part);
      }
    });
  }

  function formatUpdatedAt(value) {
    if (!value) return "Saved conversation";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "Saved conversation";
    return `Updated ${new Intl.DateTimeFormat(undefined, { dateStyle: "medium" }).format(date)}`;
  }

  function parseMessageDate(value) {
    if (!value) return null;
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? null : date;
  }

  function formatMessageTime(value) {
    const date = parseMessageDate(value);
    return date
      ? new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(date)
      : "";
  }

  function messageDateKey(date) {
    return `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}`;
  }

  function formatMessageDate(date) {
    const today = new Date();
    const yesterday = new Date(today);
    yesterday.setDate(today.getDate() - 1);
    if (messageDateKey(date) === messageDateKey(today)) return "Today";
    if (messageDateKey(date) === messageDateKey(yesterday)) return "Yesterday";
    return new Intl.DateTimeFormat(undefined, { dateStyle: "long" }).format(date);
  }

  function makeDayDivider(date) {
    const divider = document.createElement("div");
    divider.className = "day-divider";
    divider.setAttribute("role", "separator");
    const label = document.createElement("span");
    label.textContent = formatMessageDate(date);
    divider.append(label);
    return divider;
  }

  function displayConversationTitle(title) {
    const value = String(title || "").trim();
    if (!value || value.toLocaleLowerCase() === "new support case") return "New Support Case";
    return value;
  }

  function setNewConversationDraft({ focus = false, closeSidebarAfter = false } = {}) {
    state.conversationId = null;
    state.draftId = crypto.randomUUID();
    state.conversation = {
      id: null,
      title: "Support Resolution Copilot",
      messages: [],
    };
    elements.input.value = "";
    resizeInput();
    renderConversations();
    renderMessages();
    if (focus) elements.input.focus();
    if (closeSidebarAfter) closeSidebar();
  }

  function renderConversations() {
    const query = elements.search.value.trim().toLocaleLowerCase();
    const visible = state.conversations.filter((conversation) => {
      const title = (conversation.title || "").toLocaleLowerCase();
      const preview = (conversation.preview || "").toLocaleLowerCase();
      return !query || title.includes(query) || preview.includes(query);
    });

    elements.conversationCount.textContent = String(state.conversations.length);
    elements.conversationList.replaceChildren();
    if (!visible.length) {
      const empty = document.createElement("p");
      empty.className = "conversation-empty";
      empty.textContent = query ? "No conversations match your search." : "No saved conversations yet.";
      elements.conversationList.append(empty);
      return;
    }

    for (const conversation of visible) {
      const row = document.createElement("div");
      row.className = "conversation-item";

      const open = document.createElement("button");
      open.className = "conversation-open";
      open.type = "button";
      open.setAttribute("aria-current", conversation.id === state.conversationId ? "page" : "false");
      open.disabled = state.busy;
      open.title = displayConversationTitle(conversation.title);

      const title = document.createElement("span");
      title.className = "conversation-title";
      title.textContent = displayConversationTitle(conversation.title);
      const meta = document.createElement("span");
      meta.className = "conversation-meta";
      meta.textContent = state.pendingConversations.has(conversation.id)
        ? "Assistant is working…"
        : `${conversation.message_count || 0} messages · ${formatUpdatedAt(conversation.updated_at)}`;
      open.append(title, meta);
      open.addEventListener("click", () => selectConversation(conversation.id));

      const remove = document.createElement("button");
      remove.className = "conversation-delete";
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Delete ${displayConversationTitle(conversation.title)}`);
      remove.title = "Delete conversation";
      remove.disabled = state.busy || state.pendingConversations.has(conversation.id);
      remove.addEventListener("click", () => requestDelete(conversation));

      row.append(open, remove);
      elements.conversationList.append(row);
    }
  }

  function renderCitations(citations) {
    if (!Array.isArray(citations) || citations.length === 0) return null;
    const details = document.createElement("details");
    details.className = "sources";
    const summary = document.createElement("summary");
    summary.textContent = `Sources (${citations.length})`;
    const list = document.createElement("div");
    list.className = "source-list";

    for (const source of citations) {
      const card = document.createElement("article");
      card.className = "source-card";
      const title = document.createElement("h4");
      title.className = "source-title";
      const label = source.doc_id || source.source || "Support source";
      title.textContent = source.page_number != null ? `${label} · page ${source.page_number}` : label;
      const detailText = source.heading_path || source.ticket_id || source.source || source.source_type || "";
      card.append(title);
      if (detailText) {
        const detail = document.createElement("p");
        detail.className = "source-detail";
        detail.textContent = `${detailText}${source.source_type ? ` · ${source.source_type}` : ""}`;
        card.append(detail);
      }
      if (source.snippet) {
        const snippet = document.createElement("p");
        snippet.className = "source-snippet";
        snippet.textContent = source.snippet;
        card.append(snippet);
      }
      list.append(card);
    }

    details.append(summary, list);
    return details;
  }

  function makeMessage(message) {
    const role = message.role === "user" ? "user" : "assistant";
    const row = document.createElement("article");
    row.className = `message-row ${role}`;
    row.setAttribute("aria-label", role === "user" ? "Your message" : "Assistant message");

    const avatar = document.createElement("span");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = role === "user" ? "You" : "AI";

    const stack = document.createElement("div");
    stack.className = "message-stack";
    const sender = document.createElement("span");
    sender.className = "message-sender";
    sender.textContent = role === "user" ? "You" : "Assistant";
    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.append(sender);

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    const content = document.createElement("div");
    content.className = "message-content";
    renderMarkdown(content, message.content || "");
    bubble.append(content);
    const messageTime = formatMessageTime(message.created_at);
    if (messageTime) {
      const time = document.createElement("time");
      time.className = "message-time";
      time.dateTime = parseMessageDate(message.created_at).toISOString();
      time.textContent = messageTime;
      bubble.append(time);
    }
    stack.append(meta, bubble);

    if (role === "assistant") {
      const citations = renderCitations(message.citations);
      if (citations) stack.append(citations);
    }
    row.append(avatar, stack);
    return row;
  }

  function renderMessages() {
    const messages = state.conversation?.messages || [];
    elements.messages.replaceChildren();

    if (!messages.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      const mark = document.createElement("span");
      mark.className = "empty-state-mark";
      mark.setAttribute("aria-hidden", "true");
      mark.textContent = "SC";
      const heading = document.createElement("h2");
      heading.textContent = "What can I help you resolve?";
      const description = document.createElement("p");
      description.textContent = "Ask about the product manual or search the support-ticket history.";
      empty.append(mark, heading, description);
      elements.messages.append(empty);
    } else {
      let previousDateKey = null;
      for (const message of messages) {
        const date = parseMessageDate(message.created_at);
        if (date) {
          const dateKey = messageDateKey(date);
          if (dateKey !== previousDateKey) elements.messages.append(makeDayDivider(date));
          previousDateKey = dateKey;
        }
        elements.messages.append(makeMessage(message));
      }
      elements.messages.scrollTop = elements.messages.scrollHeight;
    }

    const conversationPending = state.conversationId
      ? state.pendingConversations.has(state.conversationId)
      : Boolean(state.draftId && state.pendingDrafts.has(state.draftId));
    const isTyping = Boolean(
      state.conversationId && state.typingConversationId === state.conversationId
    );
    elements.typing.hidden = !conversationPending;
    elements.typingLabel.textContent = isTyping ? "Assistant is responding" : "Assistant is thinking";
    elements.typingDots.hidden = isTyping;
    if (conversationPending) elements.messages.scrollTop = elements.messages.scrollHeight;
    elements.title.textContent = state.conversation
      ? displayConversationTitle(state.conversation.title)
      : "Support Resolution Copilot";
    updateComposer();
  }

  function updateComposer() {
    const conversationPending = state.conversationId
      ? state.pendingConversations.has(state.conversationId)
      : Boolean(state.draftId && state.pendingDrafts.has(state.draftId));
    const conversationLoaded = state.conversationId
      ? state.conversation?.id === state.conversationId
      : Boolean(state.draftId && state.conversation?.id === null);
    const canSend = elements.input.value.trim().length > 0
      && !state.busy
      && !conversationPending
      && conversationLoaded;
    elements.input.disabled = state.busy || conversationPending || !conversationLoaded;
    elements.send.disabled = !canSend;
    elements.newChat.disabled = state.busy;
    elements.responseStyle.disabled = state.busy;
  }

  async function refreshConversations() {
    const result = await api("/conversations?limit=25");
    state.conversations = (result.conversations || [])
      .filter((conversation) => Number(conversation.message_count) > 0);
    renderConversations();
  }

  async function loadConversation(conversationId = state.conversationId) {
    if (!conversationId) return;
    const conversation = await api(`/conversations/${encodeURIComponent(conversationId)}`);
    if (conversationId !== state.conversationId) return;
    state.conversation = conversation;
    renderMessages();
  }

  async function selectConversation(conversationId) {
    if (state.busy || conversationId === state.conversationId) return;
    state.conversationId = conversationId;
    state.draftId = null;
    state.conversation = null;
    renderConversations();
    renderMessages();
    closeSidebar();
    showNotice();
    try {
      await loadConversation(conversationId);
      await resumePendingTypewriter(conversationId);
    } catch (error) {
      showNotice(`Could not load this conversation: ${error.message}`);
    }
  }

  function createConversation() {
    if (state.busy) return;
    showNotice();
    setNewConversationDraft({ focus: true, closeSidebarAfter: true });
  }

  async function refreshCurrentConversation() {
    await Promise.all([loadConversation(), refreshConversations()]);
  }

  async function consumeEventStream(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalPayload = null;
    let streamError = null;

    function acceptBlock(block) {
      if (!block.trim()) return;
      let eventName = "message";
      const data = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (!data.length) return;
      const payload = JSON.parse(data.join("\n"));
      if (eventName === "completed") finalPayload = payload;
      if (eventName === "error") streamError = payload.message || "The support run failed.";
    }

    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";
      for (const block of blocks) acceptBlock(block);
      if (done) break;
    }
    if (buffer.trim()) acceptBlock(buffer);
    if (streamError) throw new Error(streamError);
    if (!finalPayload) throw new Error("The support API closed the stream before returning an answer.");
    return finalPayload;
  }

  function pageCanAnimate() {
    return document.visibilityState === "visible" && document.hasFocus();
  }

  function waitForPageToAnimate() {
    if (pageCanAnimate()) return Promise.resolve();

    return new Promise((resolve) => {
      const resume = () => {
        if (!pageCanAnimate()) return;
        document.removeEventListener("visibilitychange", resume);
        window.removeEventListener("focus", resume);
        resolve();
      };
      document.addEventListener("visibilitychange", resume);
      window.addEventListener("focus", resume);
      resume();
    });
  }

  async function animateAssistantAnswer(payload, conversationId) {
    if (state.conversationId !== conversationId || state.conversation?.id !== conversationId) {
      state.pendingTypewriterAnswers.set(conversationId, payload);
      return;
    }

    const lastMessage = state.conversation.messages.at(-1);
    if (lastMessage?.role !== "assistant" || lastMessage.content !== (payload.answer || "")) {
      state.conversation.messages.push({
        role: "assistant",
        content: payload.answer || "",
        citations: payload.citations || [],
        created_at: new Date().toISOString(),
      });
    }
    state.typingConversationId = conversationId;
    renderMessages();

    const content = elements.messages.lastElementChild?.querySelector(".message-content");
    let animationRunId = null;
    if (content && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      animationRunId = (state.typewriterRunIds.get(conversationId) || 0) + 1;
      state.typewriterRunIds.set(conversationId, animationRunId);
      state.pendingTypewriterAnswers.set(conversationId, payload);

      const walker = document.createTreeWalker(content, NodeFilter.SHOW_TEXT);
      const textNodes = [];
      let node;
      while ((node = walker.nextNode())) {
        if (node.textContent) textNodes.push(node);
      }

      const segments = textNodes.map((textNode) => {
        const span = document.createElement("span");
        const text = textNode.textContent;
        textNode.replaceWith(span);
        return { span, text, characters: Array.from(text) };
      });
      const characterCount = segments.reduce((total, segment) => total + segment.characters.length, 0);
      const batchSize = Math.max(1, Math.ceil(characterCount / 450));
      let activeSpan = null;

      typewriter:
      for (const segment of segments) {
        for (let index = 0; index < segment.characters.length; index += batchSize) {
          await waitForPageToAnimate();
          if (
            state.typewriterRunIds.get(conversationId) !== animationRunId
            || state.conversationId !== conversationId
          ) break typewriter;
          if (activeSpan) activeSpan.classList.remove("typewriter-cursor");
          activeSpan = segment.span;
          activeSpan.classList.add("typewriter-cursor");
          activeSpan.textContent += segment.characters.slice(index, index + batchSize).join("");
          if (state.conversationId === conversationId) {
            elements.messages.scrollTop = elements.messages.scrollHeight;
          }
          await new Promise((resolve) => window.setTimeout(resolve, 16));
        }
      }
      activeSpan?.classList.remove("typewriter-cursor");
      if (state.typewriterRunIds.get(conversationId) === animationRunId) {
        state.pendingTypewriterAnswers.delete(conversationId);
      }
    }

    if (
      animationRunId === null
      || state.typewriterRunIds.get(conversationId) === animationRunId
    ) {
      if (state.typingConversationId === conversationId) state.typingConversationId = null;
      if (state.conversationId === conversationId) renderMessages();
    }
  }

  async function resumePendingTypewriter(conversationId) {
    const payload = state.pendingTypewriterAnswers.get(conversationId);
    if (!payload) return;
    state.pendingTypewriterAnswers.delete(conversationId);
    await animateAssistantAnswer(payload, conversationId);
  }

  async function submitMessage(messageText) {
    const text = messageText.trim();
    const requestedConversationId = state.conversationId;
    const draftId = state.draftId;
    const conversation = state.conversation;
    const persistedMessageCount = conversation?.messages?.length || 0;
    const conversationLoaded = requestedConversationId
      ? conversation?.id === requestedConversationId
      : Boolean(draftId && conversation?.id === null);
    const requestPending = requestedConversationId
      ? state.pendingConversations.has(requestedConversationId)
      : Boolean(draftId && state.pendingDrafts.has(draftId));
    if (
      !text
      || state.busy
      || !conversationLoaded
      || requestPending
    ) return;

    showNotice();
    conversation.messages ||= [];
    conversation.messages.push({ role: "user", content: text, created_at: new Date().toISOString() });
    if (requestedConversationId) {
      state.pendingConversations.add(requestedConversationId);
    } else {
      state.pendingDrafts.add(draftId);
    }
    elements.input.value = "";
    resizeInput();
    renderMessages();
    renderConversations();

    let conversationId = requestedConversationId;
    try {
      if (!conversationId) {
        const created = await api("/conversations", {
          method: "POST",
          body: JSON.stringify({}),
        });
        conversationId = created.conversation_id;
        conversation.id = conversationId;
        conversation.title = created.title;
        state.pendingDrafts.delete(draftId);
        state.pendingConversations.add(conversationId);
        if (state.draftId === draftId && state.conversation === conversation) {
          state.conversationId = conversationId;
          state.draftId = null;
        }
        renderMessages();
        renderConversations();
      }

      const response = await fetch(
        `${API_ROOT}/conversations/${encodeURIComponent(conversationId)}/messages:stream`,
        {
          method: "POST",
          headers: { "Accept": "text/event-stream", "Content-Type": "application/json" },
          body: JSON.stringify({ message: text, message_id: crypto.randomUUID() }),
        },
      );
      if (!response.ok) {
        let detail = `The support API returned ${response.status}.`;
        try {
          const payload = await response.json();
          detail = payload.detail || detail;
        } catch (_) {
          // Keep the status-based error when the response is not JSON.
        }
        throw new Error(detail);
      }
      try {
        await refreshConversations();
      } catch (_) {
        // Continue consuming the response if refreshing the sidebar fails.
      }
      const result = await consumeEventStream(response);
      await animateAssistantAnswer(result, conversationId);
      await refreshConversations();
      if (state.conversationId === conversationId) await loadConversation(conversationId);
    } catch (error) {
      const requestIsSelected = conversationId
        ? state.conversationId === conversationId
        : state.draftId === draftId && state.conversation === conversation;
      if (requestIsSelected) {
        showNotice(`The support API could not complete this request. ${error.message}`);
      }

      if (conversationId) {
        try {
          await refreshConversations();
          if (state.conversationId === conversationId) {
            await loadConversation(conversationId);
            if ((state.conversation?.messages?.length || 0) <= persistedMessageCount) {
              elements.input.value ||= text;
            }
          }
        } catch (_) {
          // Keep the request error visible if reloading the conversation also fails.
        }
      } else if (requestIsSelected) {
        const lastMessage = conversation.messages.at(-1);
        if (lastMessage?.role === "user" && lastMessage.content === text) {
          conversation.messages.pop();
        }
        elements.input.value ||= text;
      }
    } finally {
      if (draftId) state.pendingDrafts.delete(draftId);
      if (requestedConversationId) state.pendingConversations.delete(requestedConversationId);
      if (conversationId) state.pendingConversations.delete(conversationId);
      if (conversationId && state.typingConversationId === conversationId) {
        state.typingConversationId = null;
      }
      if (
        (conversationId && state.conversationId === conversationId)
        || (!conversationId && state.draftId === draftId && state.conversation === conversation)
      ) renderMessages();
      renderConversations();
      updateComposer();
    }
  }

  function requestDelete(conversation) {
    if (state.busy || state.pendingConversations.has(conversation.id)) return;
    state.deletingId = conversation.id;
    elements.deleteDescription.textContent = `“${displayConversationTitle(conversation.title)}” and its saved messages and citations will be permanently deleted.`;
    elements.deleteDialog.showModal();
  }

  async function deleteConversation() {
    const conversationId = state.deletingId;
    if (!conversationId || state.busy || state.pendingConversations.has(conversationId)) return;
    elements.confirmDelete.disabled = true;
    try {
      await api(`/conversations/${encodeURIComponent(conversationId)}`, { method: "DELETE" });
      state.pendingTypewriterAnswers.delete(conversationId);
      state.typewriterRunIds.delete(conversationId);
      elements.deleteDialog.close();
      state.deletingId = null;
      await refreshConversations();
      if (state.conversationId === conversationId) {
        if (state.conversations.length) {
          state.conversationId = state.conversations[0].id;
          state.draftId = null;
          state.conversation = null;
          await loadConversation();
        } else {
          setNewConversationDraft();
        }
      }
      showNotice();
    } catch (error) {
      elements.deleteDialog.close();
      showNotice(`Could not delete this conversation. ${error.message}`);
    } finally {
      elements.confirmDelete.disabled = false;
      renderConversations();
      renderMessages();
    }
  }

  function resizeInput() {
    elements.input.style.height = "auto";
    elements.input.style.height = `${Math.min(elements.input.scrollHeight, 140)}px`;
  }

  function openSidebar() {
    elements.appShell.classList.add("sidebar-open");
    elements.sidebarScrim.hidden = false;
    elements.mobileMenu.setAttribute("aria-expanded", "true");
    elements.mobileMenu.setAttribute("aria-label", "Close conversations");
  }

  function closeSidebar() {
    elements.appShell.classList.remove("sidebar-open");
    elements.sidebarScrim.hidden = true;
    elements.mobileMenu.setAttribute("aria-expanded", "false");
    elements.mobileMenu.setAttribute("aria-label", "Open conversations");
  }

  async function loadPreferences() {
    const preferences = await api("/preferences");
    elements.responseStyle.value = preferences.response_style;
  }

  elements.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    submitMessage(elements.input.value);
  });
  elements.input.addEventListener("input", () => {
    resizeInput();
    updateComposer();
  });
  elements.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!elements.send.disabled) elements.composer.requestSubmit();
    }
  });
  elements.search.addEventListener("input", renderConversations);
  elements.newChat.addEventListener("click", createConversation);
  elements.themeToggle.addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
  elements.mobileMenu.addEventListener("click", () => {
    if (elements.appShell.classList.contains("sidebar-open")) closeSidebar();
    else openSidebar();
  });
  elements.sidebarScrim.addEventListener("click", closeSidebar);
  elements.confirmDelete.addEventListener("click", deleteConversation);
  elements.deleteDialog.addEventListener("close", () => { state.deletingId = null; });
  elements.responseStyle.addEventListener("change", async () => {
    const chosen = elements.responseStyle.value;
    try {
      const result = await api("/preferences", { method: "PUT", body: JSON.stringify({ response_style: chosen }) });
      elements.responseStyle.value = result.response_style;
      showNotice();
    } catch (error) {
      showNotice(`Could not save the response style. ${error.message}`);
      try { await loadPreferences(); } catch (_) { /* Keep the save error visible. */ }
    }
  });

  async function initialize() {
    try {
      await refreshConversations();
      if (state.conversations.length) {
        state.conversationId = state.conversations[0].id;
        state.draftId = null;
        await loadConversation();
      } else {
        setNewConversationDraft();
      }
      await loadPreferences();
      renderConversations();
      renderMessages();
    } catch (error) {
      showNotice(`Cannot connect to the support service. ${error.message} Refresh the page after the backend is available.`);
      updateComposer();
    }
  }

  applyTheme(document.documentElement.dataset.theme || "light", false);
  initialize();
})();
