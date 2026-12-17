
  const API = "/api/v1";
  const chat = document.getElementById("chat");
  const image = document.getElementById("image");
  const question = document.getElementById("question");
  const send = document.getElementById("send");
  const voice = document.getElementById("voice");
  const voiceStatus = document.getElementById("voice-status");
  const microphoneSelect = document.getElementById("microphone-select");
  const findMicrophones = document.getElementById("find-microphones");
  const microphoneStatus = document.getElementById("microphone-status");
  const attachment = document.getElementById("attachment");
  const preview = document.getElementById("preview");
  const filename = document.getElementById("filename");
  const remove = document.getElementById("remove");
  const clear = document.getElementById("clear");
  const status = document.getElementById("status");
  const confirmationBackdrop = document.getElementById("confirmation-backdrop");
  const confirmationDialog = document.getElementById("confirmation-dialog");
  const confirmationPanel = document.getElementById("confirmation-panel");
  const confirmationTitle = document.getElementById("confirmation-title");
  const confirmationStep = document.getElementById("confirmation-step");
  const confirmationInstructions = document.getElementById("confirmation-instructions");
  const confirmationFooter = document.getElementById("confirmation-footer");
  const workflowBackdrop = document.getElementById("workflow-backdrop");
  const workflowDialog = document.getElementById("workflow-dialog");
  const workflowPanel = document.getElementById("workflow-panel");
  const workflowTitle = document.getElementById("workflow-title");
  const workflowClose = document.getElementById("workflow-close");
  const workflowDone = document.getElementById("workflow-done");
  const MAX_BYTES = 10 * 1024 * 1024;
  const STORAGE_KEY = "thuocai.chat.v1";
  const CHAT_ENDPOINT = "/medicine-chat";
  const WORKFLOW_START_ENDPOINT = "/medicine-workflow/start";
  const SHOW_WORKFLOW_DETAILS = true;
  const MAX_RECORDING_MS = 60 * 1000;
  function createConversationId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID().replace(/-/g, "").toLowerCase();
    }
    const bytes = new Uint8Array(16);
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      window.crypto.getRandomValues(bytes);
      return Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
    }
    return Array.from({ length: 32 }, () => Math.floor(Math.random() * 16).toString(16)).join("");
  }
  let conversationId = createConversationId();
  let history = [];
  let transcript = [];
  let medicineCandidates = [];
  let pendingConfirmation = null;
  let workflowReturnFocus = null;
  let workflowLoadId = 0;
  let busy = false;
  let voiceBusy = false;
  let voiceRecording = false;
  let microphoneBusy = false;
  let selectedMicrophoneId = "";
  let voiceRecorder = null;
  let voiceStream = null;
  let voiceTimer = null;
  let voiceChunks = [];

  function welcomeHTML() {
    return '<div class="welcome"><div class="welcome-copy">'
      + '<p class="eyebrow">Đề tài nghiên cứu khoa học của sinh viên</p>'
      + '<h2>Hệ thống AI nhận dạng thuốc thông minh</h2>'
      + '<p>Hỗ trợ tra cứu thông tin dược phẩm từ hình ảnh. Bạn có thể hỏi bằng tin nhắn hoặc gửi ảnh thuốc để bắt đầu.</p>'
      + '<p class="prompt-label">Bạn có thể hỏi</p><div class="prompt-list">'
      + '<button class="prompt-chip" type="button" data-prompt="Thuốc này dùng để làm gì?">Thuốc này dùng để làm gì?</button>'
      + '<button class="prompt-chip" type="button" data-prompt="Tôi nên lưu ý gì khi sử dụng thuốc này?">Cần lưu ý gì khi dùng?</button>'
      + '</div></div></div>';
  }

  function saveConversation() {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          conversation_id: conversationId,
          history,
          transcript,
          medicine_candidates: medicineCandidates,
          pending_confirmation: pendingConfirmation,
        }),
      );
    } catch (_) { /* storage đầy hoặc bị chặn: bỏ qua */ }
  }

  function appendInlineFormatting(parent, text) {
    const tokenPattern = /(\*\*.+?\*\*|`[^`]+`|\*[^*]+\*)/g;
    let cursor = 0;
    let match;
    while ((match = tokenPattern.exec(text)) !== null) {
      parent.appendChild(document.createTextNode(text.slice(cursor, match.index)));
      const token = match[0];
      let tag = "span";
      let content = token;
      if (token.startsWith("**")) {
        tag = "strong";
        content = token.slice(2, -2);
      } else if (token.startsWith("`")) {
        tag = "code";
        content = token.slice(1, -1);
      } else if (token.startsWith("*")) {
        tag = "em";
        content = token.slice(1, -1);
      }
      const node = document.createElement(tag);
      node.textContent = content;
      parent.appendChild(node);
      cursor = match.index + token.length;
    }
    parent.appendChild(document.createTextNode(text.slice(cursor)));
  }

  function renderAssistantText(element, text) {
    element.replaceChildren();
    element.classList.add("formatted");
    const formattedText = text
      .replace(/\r\n?/g, "\n")
      .replace(/\s-\s(?=[A-ZÀ-Ỹ0-9][^\n]{1,60}\s+[—–])/g, "\n- ");
    const lines = formattedText.split("\n");
    let index = 0;
    while (index < lines.length) {
      if (!lines[index].trim()) {
        index += 1;
        continue;
      }
      const heading = lines[index].match(/^(#{1,3})\s+(.+)$/);
      if (heading) {
        const node = document.createElement("h" + (Number(heading[1].length) + 2));
        appendInlineFormatting(node, heading[2]);
        element.appendChild(node);
        index += 1;
        continue;
      }
      const bullet = lines[index].match(/^\s*[-*]\s+(.+)$/);
      const numbered = lines[index].match(/^\s*\d+[.)]\s+(.+)$/);
      if (bullet || numbered) {
        const list = document.createElement(bullet ? "ul" : "ol");
        while (index < lines.length) {
          const item = lines[index].match(
            bullet ? /^\s*[-*]\s+(.+)$/ : /^\s*\d+[.)]\s+(.+)$/,
          );
          if (!item) break;
          const listItem = document.createElement("li");
          appendInlineFormatting(listItem, item[1]);
          list.appendChild(listItem);
          index += 1;
        }
        element.appendChild(list);
        continue;
      }

      const paragraph = document.createElement("p");
      while (
        index < lines.length
        && lines[index].trim()
        && !/^#{1,3}\s+/.test(lines[index])
        && !/^\s*[-*]\s+/.test(lines[index])
        && !/^\s*\d+[.)]\s+/.test(lines[index])
      ) {
        if (paragraph.childNodes.length) paragraph.appendChild(document.createElement("br"));
        appendInlineFormatting(paragraph, lines[index]);
        index += 1;
      }
      element.appendChild(paragraph);
    }
  }

  function restoreConversation() {
    let data;
    try {
      data = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    } catch (_) {
      data = null;
    }
    if (!data) return;
    if (
      typeof data.conversation_id === "string"
      && /^[0-9a-f]{32}$/i.test(data.conversation_id)
    ) {
      conversationId = data.conversation_id.toLowerCase();
    }
    if (Array.isArray(data.history)) history = data.history;
    if (Array.isArray(data.medicine_candidates)) {
      medicineCandidates = data.medicine_candidates
        .filter((name) => typeof name === "string" && name.trim())
        .slice(0, 10);
    }
    if (Array.isArray(data.transcript)) {
      let restored = 0;
      data.transcript.forEach((message) => {
        if (message && typeof message.text === "string") {
          add(message.text, message.role === "user" ? "user" : "model",
            message.error ? "error" : null, false, null, message.workflow || null);
          restored += 1;
        }
      });
      if (restored) chat.scrollTop = chat.scrollHeight;
    }
    const restoredConfirmation = data.pending_confirmation;
    const hasRestorableConfirmation = restoredConfirmation
      && /^[0-9a-f]{32}$/i.test(restoredConfirmation.conversation_id || "")
      && /^[0-9a-f]{32}$/i.test(restoredConfirmation.run_id || "")
      && (
        restoredConfirmation.stage === "awaiting_crop_confirmation"
          ? Array.isArray(restoredConfirmation.crops)
            && restoredConfirmation.crops.length > 0
            && restoredConfirmation.crops.every(
              (crop) => Number.isInteger(crop.crop_id) && typeof crop.url === "string",
            )
          : restoredConfirmation.stage === "awaiting_medicine_confirmation"
            && Array.isArray(restoredConfirmation.groups)
            && restoredConfirmation.groups.length > 0
            && restoredConfirmation.groups.every(
              (group) => Number.isInteger(group.group_id)
                && Array.isArray(group.crop_urls),
            )
      );
    if (hasRestorableConfirmation) {
      pendingConfirmation = restoredConfirmation;
      renderConfirmationPanel(pendingConfirmation);
      openConfirmationModal();
      setConfirmationLock(true);
    }
    saveConversation();
  }

  function renderWorkflowInspection(body, workflow) {
    if (
      !workflow
      || !Array.isArray(workflow.steps)
      || !workflow.steps.some((step) => step && step.key === "assistant")
    ) return;
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = "workflow-inspection";
    trigger.textContent = "Xem các bước tra cứu";
    trigger.onclick = () => openWorkflowModal(workflow, trigger);
    body.appendChild(trigger);
  }

  function workflowStep(workflow, key) {
    return workflow.steps.find((step) => step && step.key === key);
  }

  function workflowJsonArtifact(step) {
    if (!step || !Array.isArray(step.artifacts)) return null;
    return step.artifacts.find((artifact) => (
      artifact
      && artifact.kind === "json"
      && typeof artifact.url === "string"
      && artifact.url.startsWith("/api/v1/workflow-runs/")
    )) || null;
  }

  async function loadWorkflowJson(step) {
    const artifact = workflowJsonArtifact(step);
    if (!artifact) throw Error("Thiếu thông tin của bước tra cứu này.");
    const response = await fetch(artifact.url);
    if (!response.ok) throw Error("Không tải được thông tin chi tiết. Hãy thử lại.");
    return response.json();
  }

  function workflowImageArtifacts(step) {
    if (!step || !Array.isArray(step.artifacts)) return [];
    return step.artifacts.filter((artifact) => (
      artifact
      && artifact.kind === "image"
      && typeof artifact.url === "string"
      && artifact.url.startsWith("/api/v1/workflow-runs/")
    ));
  }

  function workflowImageId(artifact) {
    if (!artifact || typeof artifact.label !== "string") return null;
    const match = artifact.label.match(
      /^(?:Mở phần ảnh|Mở vùng thuốc|Mở crop)\s+(\d+)$/i,
    );
    return match ? Number(match[1]) : null;
  }

  function workflowCropImages(workflow) {
    const images = new Map();
    workflowImageArtifacts(workflowStep(workflow, "yolo")).forEach((artifact) => {
      const cropId = workflowImageId(artifact);
      if (cropId !== null) images.set(cropId, artifact);
    });
    return images;
  }

  function workflowImageCard(url, title, alt) {
    if (typeof url !== "string" || !url.startsWith("/api/v1/workflow-runs/")) {
      return null;
    }
    const card = document.createElement("figure");
    card.className = "workflow-image-card";
    const image = document.createElement("img");
    image.src = url;
    image.alt = alt || title;
    image.loading = "lazy";
    const caption = document.createElement("figcaption");
    caption.textContent = title;
    card.append(image, caption);
    return card;
  }

  function addWorkflowSection(title, parent = workflowPanel, description = "") {
    const section = document.createElement("section");
    section.className = "workflow-detail-section";
    const heading = document.createElement("h3");
    heading.textContent = title;
    section.appendChild(heading);
    if (description) {
      const paragraph = document.createElement("p");
      paragraph.textContent = description;
      section.appendChild(paragraph);
    }
    parent.appendChild(section);
    return section;
  }

  function workflowStepPresentation(step, workflow) {
    const hasWritingStep = Boolean(workflowStep(workflow, "llm_request"));
    const presentations = {
      yolo: {
        title: "Từ ảnh ban đầu đến các nhóm ảnh bạn đã chọn",
        description: "Một ảnh được tách thành nhiều phần, rồi xếp theo nhóm bạn chọn.",
        summary: "Xem ảnh gốc và các phần ảnh trong từng nhóm bạn đã xếp.",
        action: "Xem ảnh đầu vào và các nhóm",
      },
      type_classification: {
        title: "Nhận biết phần ảnh bạn đã chọn",
        description: "Xem từng phần được nhận biết là viên, vỉ hay hộp.",
        summary: "Các phần ảnh bạn giữ lại đã được xếp loại.",
        action: "Xem kết quả",
      },
      ocr: {
        title: "Đọc chữ trên hộp hoặc vỉ",
        description: "Xem phần chữ đọc được từ ảnh bao bì.",
        summary: "Đối chiếu chữ đọc được trên hộp hoặc vỉ.",
        action: "Xem ảnh và nội dung đọc được",
      },
      mobilenet: {
        title: "So sánh với ảnh thuốc trong dữ liệu",
        description: "Xem ảnh bạn gửi cạnh các hình thuốc được gợi ý.",
        summary: "Tìm tối đa ba tên thuốc có hình gần giống cho mỗi nhóm.",
        action: "Xem ảnh so sánh",
      },
      medicine_confirmation: {
        title: "Tên thuốc bạn đã chọn",
        description: "Xem lựa chọn của bạn cho từng nhóm ảnh.",
        summary: "Các lựa chọn bạn xác nhận được dùng cho bước tra cứu tiếp theo.",
        action: "Xem lựa chọn",
      },
      local_indication_search: {
        title: "Thuốc có công dụng phù hợp trong dữ liệu",
        description: "Các tên dưới đây được lấy trực tiếp từ phần công dụng ghi trong tài liệu.",
        summary: "Chỉ liệt kê thuốc có thông tin trùng nội dung tra cứu.",
        action: "Xem thuốc và nguồn tài liệu",
      },
      text_search: {
        title: "Thông tin tra cứu được",
        description: "Xem nội dung và nguồn thông tin đã dùng.",
        summary: "Tìm thông tin thuốc trong tài liệu có sẵn.",
        action: "Xem thông tin",
      },
      medicine_relations: {
        title: "Thông tin về các thuốc dùng cùng",
        description: "Xem các mối liên hệ có trong dữ liệu hiện có.",
        summary: "Đối chiếu thông tin có trong dữ liệu; kết quả không xác nhận độ an toàn.",
        action: "Xem lưu ý",
      },
      assistant: {
        title: hasWritingStep ? "Trợ lý soạn câu trả lời dễ hiểu" : "Kết quả xác nhận",
        description: hasWritingStep
          ? "Xem câu hỏi, thông tin đã tra cứu và câu trả lời hoàn chỉnh."
          : "Xem kết quả sau khi bạn đánh dấu các hình không khớp.",
        summary: hasWritingStep
          ? "Trợ lý dùng thông tin đã tra cứu để soạn câu trả lời rõ ràng."
          : "Hiển thị kết quả dựa trên lựa chọn bạn vừa đánh dấu.",
        action: "Xem câu trả lời",
      },
    };
    return presentations[step.key] || {
      title: step.label || "Bước tra cứu",
      description: step.summary || "",
      action: "Xem chi tiết",
    };
  }

  function renderWorkflowOverview(workflow, loadId) {
    if (loadId !== workflowLoadId) return;
    workflowTitle.textContent = "Các bước tra cứu";
    workflowPanel.replaceChildren();
    const intro = document.createElement("p");
    intro.className = "workflow-overview-intro";
    intro.textContent = "Chọn một bước để xem ảnh đầu vào và kết quả.";
    workflowPanel.appendChild(intro);
    workflowPanel.scrollTop = 0;

    const visibleSteps = workflow.steps.filter((step) => (
      step
      && [
        "yolo",
        "ocr",
        "mobilenet",
        "medicine_confirmation",
        "local_indication_search",
        "text_search",
        "medicine_relations",
        "assistant",
      ].includes(step.key)
    ));
    visibleSteps.forEach((step, index) => {
      const presentation = workflowStepPresentation(step, workflow);
      const card = document.createElement("section");
      card.className = "workflow-stage-card";
      const number = document.createElement("span");
      number.className = "workflow-stage-number";
      number.textContent = String(index + 1).padStart(2, "0");
      const content = document.createElement("div");
      content.className = "workflow-stage-content";
      const heading = document.createElement("h3");
      heading.textContent = presentation.title;
      content.appendChild(heading);
      const summary = document.createElement("p");
      summary.textContent = presentation.summary || step.summary || presentation.description;
      content.appendChild(summary);
      const action = document.createElement("button");
      action.type = "button";
      action.className = "workflow-stage-button";
      action.textContent = presentation.action;
      action.onclick = () => openWorkflowStep(workflow, step, loadId);
      content.appendChild(action);
      card.append(number, content);
      workflowPanel.appendChild(card);
    });

    if (!visibleSteps.length) {
      const empty = document.createElement("p");
      empty.textContent = "Chưa có bước tra cứu nào để hiển thị.";
      workflowPanel.appendChild(empty);
    }
  }

  function appendWorkflowCrops(parent, cropIds, cropImages) {
    const grid = document.createElement("div");
    grid.className = "workflow-crop-grid";
    cropIds.forEach((cropId) => {
      const artifact = cropImages.get(Number(cropId));
      if (!artifact) return;
      const card = workflowImageCard(
        artifact.url,
        "Phần ảnh " + cropId,
        "Phần ảnh " + cropId + " được tìm thấy",
      );
      if (card) grid.appendChild(card);
    });
    if (grid.childElementCount) parent.appendChild(grid);
  }

  function addWorkflowResult(parent, title, value) {
    const card = document.createElement("div");
    card.className = "workflow-result-card";
    const heading = document.createElement("strong");
    heading.textContent = title;
    card.appendChild(heading);
    const content = document.createElement("p");
    content.textContent = value || "Chưa có thông tin.";
    card.appendChild(content);
    parent.appendChild(card);
    return card;
  }

  async function renderWorkflowStepDetail(workflow, step, loadId) {
    const presentation = workflowStepPresentation(step, workflow);
    workflowTitle.textContent = presentation.title;
    workflowPanel.replaceChildren();
    workflowPanel.scrollTop = 0;
    const back = document.createElement("button");
    back.type = "button";
    back.className = "workflow-back";
    back.textContent = "← Quay lại các bước";
    back.onclick = () => renderWorkflowOverview(workflow, loadId);
    workflowPanel.appendChild(back);
    const description = document.createElement("p");
    description.className = "workflow-detail-intro";
    description.textContent = presentation.description;
    workflowPanel.appendChild(description);

    const artifacts = workflowImageArtifacts(step);
    const cropImages = workflowCropImages(workflow);

    if (step.key === "yolo") {
      const original = artifacts.find((item) => item.label === "Mở ảnh gốc");
      const comparison = document.createElement("div");
      comparison.className = "workflow-io-grid";
      workflowPanel.appendChild(comparison);
      const input = addWorkflowSection("Ảnh đầu vào", comparison);
      if (original) {
        const figure = workflowImageCard(original.url, "Ảnh ban đầu", "Ảnh thuốc ban đầu");
        if (figure) input.appendChild(figure);
      }
      const output = addWorkflowSection("Các nhóm ảnh bạn đã chọn", comparison);
      const classificationStep = workflowStep(workflow, "type_classification");
      const rows = classificationStep
        ? await loadWorkflowJson(classificationStep)
        : [];
      if (loadId !== workflowLoadId) return;
      const groups = new Map();
      const ungrouped = [];
      (Array.isArray(rows) ? rows : []).forEach((row) => {
        if (!row) return;
        const cropId = row.crop_id ?? row.object;
        if (!Number.isInteger(cropId)) return;
        if (Number.isInteger(row.group_id)) {
          if (!groups.has(row.group_id)) groups.set(row.group_id, []);
          groups.get(row.group_id).push(cropId);
        } else {
          ungrouped.push(cropId);
        }
      });
      [...groups.entries()].sort((first, second) => first[0] - second[0])
        .forEach(([groupId, cropIds]) => {
          const group = document.createElement("section");
          group.className = "workflow-output-group";
          const label = document.createElement("h4");
          label.textContent = "Nhóm " + groupId;
          group.appendChild(label);
          appendWorkflowCrops(group, cropIds, cropImages);
          output.appendChild(group);
        });
      if (ungrouped.length) {
        const group = document.createElement("section");
        group.className = "workflow-output-group";
        const label = document.createElement("h4");
        label.textContent = "Các phần ảnh được tìm thấy";
        group.appendChild(label);
        appendWorkflowCrops(group, ungrouped, cropImages);
        output.appendChild(group);
      }
      if (!groups.size && !ungrouped.length) {
        const cropIds = artifacts
          .map(workflowImageId)
          .filter((cropId) => cropId !== null);
        appendWorkflowCrops(output, cropIds, cropImages);
      }
      return;
    }

    if (step.key === "type_classification") {
      const rows = await loadWorkflowJson(step);
      if (loadId !== workflowLoadId) return;
      const results = addWorkflowSection("Kết quả nhận biết");
      const typeNames = {
        vien: "Viên thuốc",
        vi: "Vỉ thuốc",
        hop: "Hộp thuốc",
      };
      (Array.isArray(rows) ? rows : []).forEach((row) => {
        if (!row) return;
        const cropId = row.crop_id ?? row.object;
        const card = document.createElement("div");
        card.className = "workflow-classification-card";
        const image = cropImages.get(Number(cropId));
        if (image) {
          const figure = workflowImageCard(
            image.url,
            "Phần ảnh " + cropId,
            "Phần ảnh dùng để nhận biết",
          );
          if (figure) card.appendChild(figure);
        }
        addWorkflowResult(
          card,
          "Phần ảnh " + cropId,
          typeNames[row.type] || "Chưa xác định được loại ảnh",
        );
        results.appendChild(card);
      });
      return;
    }

    if (step.key === "ocr") {
      const rows = await loadWorkflowJson(step);
      if (loadId !== workflowLoadId) return;
      const results = addWorkflowSection("Chữ đọc được từ ảnh");
      (Array.isArray(rows) ? rows : []).forEach((row) => {
        if (!row) return;
        const cropId = row.crop_id ?? row.object;
        const card = document.createElement("div");
        card.className = "workflow-classification-card";
        const image = cropImages.get(Number(cropId));
        if (image) {
          const figure = workflowImageCard(
            image.url,
            "Phần ảnh " + cropId,
            "Ảnh bao bì được đọc chữ",
          );
          if (figure) card.appendChild(figure);
        }
        addWorkflowResult(
          card,
          "Phần ảnh " + cropId,
          row.text || "Không đọc được chữ rõ ràng.",
        );
        results.appendChild(card);
      });
      return;
    }

    if (step.key === "mobilenet") {
      const groups = await loadWorkflowJson(step);
      if (loadId !== workflowLoadId) return;
      (Array.isArray(groups) ? groups : []).forEach((group) => {
        if (!group) return;
        const section = addWorkflowSection("Nhóm " + group.group_id);
        const comparison = document.createElement("div");
        comparison.className = "workflow-mobile-comparison";
        section.appendChild(comparison);
        const input = document.createElement("div");
        input.className = "workflow-mobile-input";
        const inputLabel = document.createElement("strong");
        inputLabel.textContent = "Ảnh bạn gửi";
        input.appendChild(inputLabel);
        appendWorkflowCrops(input, group.crop_ids || [group.object], cropImages);
        comparison.appendChild(input);

        const output = document.createElement("div");
        output.className = "workflow-mobile-output";
        const outputLabel = document.createElement("strong");
        outputLabel.className = "workflow-output-label";
        outputLabel.textContent = "Các hình thuốc được gợi ý";
        output.appendChild(outputLabel);
        const candidates = document.createElement("div");
        candidates.className = "workflow-candidate-grid";
        (group.candidates || []).forEach((candidate) => {
          if (!candidate) return;
          const card = document.createElement("article");
          card.className = "workflow-medicine-candidate";
          const title = document.createElement("h4");
          title.textContent = candidate.medicine_name || "Thuốc gợi ý";
          card.appendChild(title);
          if (typeof candidate.similarity === "number") {
            const score = document.createElement("p");
            score.className = "workflow-similarity";
            score.textContent = "Mức độ giống hình: "
              + (candidate.similarity * 100).toFixed(1) + "%";
            card.appendChild(score);
          }
          const urls = Array.isArray(candidate.image_urls)
            ? candidate.image_urls
            : (candidate.image_url ? [candidate.image_url] : []);
          const gallery = document.createElement("div");
          gallery.className = "workflow-candidate-images";
          urls.slice(0, 2).forEach((url, index) => {
            const figure = workflowImageCard(
              url,
              "Ảnh mẫu " + (index + 1),
              "Ảnh thuốc mẫu " + (index + 1) + " của " + candidate.medicine_name,
            );
            if (figure) gallery.appendChild(figure);
          });
          if (gallery.childElementCount) card.appendChild(gallery);
          candidates.appendChild(card);
        });
        if (candidates.childElementCount) output.appendChild(candidates);
        else {
          const empty = document.createElement("p");
          empty.textContent = "Chưa có hình gợi ý cho nhóm này.";
          output.appendChild(empty);
        }
        comparison.appendChild(output);
        const note = document.createElement("p");
        note.className = "workflow-detail-note";
        note.textContent = "Các hình này là gợi ý để bạn đối chiếu, chưa phải kết luận về tên thuốc.";
        section.appendChild(note);
      });
      return;
    }

    if (step.key === "medicine_confirmation") {
      const rows = await loadWorkflowJson(step);
      if (loadId !== workflowLoadId) return;
      (Array.isArray(rows) ? rows : []).forEach((row) => {
        if (!row) return;
        const section = addWorkflowSection("Nhóm " + row.group_id);
        appendWorkflowCrops(section, row.crop_ids || [], cropImages);
        addWorkflowResult(
          section,
          "Lựa chọn của bạn",
          row.confirmed && row.medicine_name
            ? row.medicine_name
            : "Không khớp ảnh nào",
        );
      });
      return;
    }

    if (step.key === "local_indication_search") {
      const data = await loadWorkflowJson(step);
      if (loadId !== workflowLoadId) return;
      const rows = Array.isArray(data.matched_medicines)
        ? data.matched_medicines
        : [];
      if (!rows.length) {
        addWorkflowResult(
          workflowPanel,
          "Kết quả dữ liệu",
          "Không tìm thấy thuốc có công dụng phù hợp trong dữ liệu hiện có.",
        );
        return;
      }
      rows.forEach((row) => {
        if (!row) return;
        const section = addWorkflowSection(row.medicine_name || "Thuốc");
        addWorkflowResult(section, "Thông tin ghi trong tài liệu", row.indication || "Không có nội dung công dụng.");
        if (row.source) {
          const source = document.createElement("p");
          source.className = "workflow-source";
          source.textContent = "Nguồn tài liệu: " + row.source;
          section.appendChild(source);
        }
      });
      return;
    }

    if (step.key === "text_search") {
      const rows = await loadWorkflowJson(step);
      if (loadId !== workflowLoadId) return;
      (Array.isArray(rows) ? rows : []).forEach((row) => {
        if (!row) return;
        const section = addWorkflowSection(row.medicine_name || "Thông tin thuốc");
        const answer = document.createElement("div");
        answer.className = "workflow-readable-text";
        renderAssistantText(answer, row.answer || "Chưa tìm thấy thông tin.");
        section.appendChild(answer);
        if (row.source) {
          const source = document.createElement("p");
          source.className = "workflow-source";
          source.textContent = "Nguồn tham khảo: " + row.source;
          section.appendChild(source);
        }
      });
      return;
    }

    if (step.key === "medicine_relations") {
      const data = await loadWorkflowJson(step);
      if (loadId !== workflowLoadId) return;
      const section = addWorkflowSection("Kết quả đối chiếu");
      const relation = document.createElement("p");
      relation.textContent = humanizeMedicineRelations(
        data.relations || step.summary || "Chưa có thông tin đối chiếu.",
      );
      section.appendChild(relation);
      const warnings = Array.isArray(data.warnings) ? data.warnings : [];
      warnings.forEach((warning) => {
        const item = document.createElement("p");
        item.className = "workflow-relation-warning";
        item.textContent = humanizeMedicineRelations(warning);
        section.appendChild(item);
      });
      const combinations = Array.isArray(data.candidate_combinations)
        ? data.candidate_combinations
        : [];
      if (combinations.length) {
        addWorkflowResult(
          section,
          "Các thuốc đã xác nhận",
          combinations
            .map((item) => (item.medicine_names || []).join(" + "))
            .filter(Boolean)
            .join("; "),
        );
      }
      const supported = combinations.flatMap((item) => item.support_relations || []);
      if (supported.length) {
        addWorkflowResult(
          section,
          "Tổ hợp được ưu tiên",
          "Dữ liệu có ghi nhận thông tin hỗ trợ giữa các thuốc đã chọn.",
        );
        supported.forEach((relationText) => {
          const item = document.createElement("p");
          item.className = "workflow-support-note";
          item.textContent = humanizeSupportRelation(relationText);
          section.appendChild(item);
        });
      } else if (
        combinations.length === 0
        && warnings.some((warning) => /ảnh hưởng lẫn nhau/i.test(warning))
      ) {
        addWorkflowResult(
          section,
          "Tổ hợp gợi ý",
          "Không giữ tổ hợp này trong danh sách gợi ý vì có thông tin thuốc có thể ảnh hưởng lẫn nhau.",
        );
      }
      return;
    }

    if (step.key === "assistant") {
      const answerData = await loadWorkflowJson(step);
      if (loadId !== workflowLoadId) return;
      const requestStep = workflowStep(workflow, "chat_input");
      const request = requestStep
        ? await loadWorkflowJson(requestStep)
        : {};
      if (loadId !== workflowLoadId) return;
      const medicineStep = workflowStep(workflow, "medicine_confirmation");
      const medicines = medicineStep
        ? await loadWorkflowJson(medicineStep)
        : [];
      if (loadId !== workflowLoadId) return;

      const input = addWorkflowSection("Thông tin được dùng để trả lời");
      addWorkflowResult(input, "Câu hỏi của bạn", request.question || "Câu hỏi về thuốc");
      const names = (Array.isArray(medicines) ? medicines : [])
        .filter((item) => item && item.confirmed && item.medicine_name)
        .map((item) => item.medicine_name);
      if (names.length) {
        addWorkflowResult(input, "Thuốc bạn đã chọn", [...new Set(names)].join(", "));
      }
      const textStep = workflowStep(workflow, "text_search");
      const lookupResults = textStep
        ? await loadWorkflowJson(textStep)
        : [];
      if (loadId !== workflowLoadId) return;
      const localStep = workflowStep(workflow, "local_indication_search");
      const localData = localStep
        ? await loadWorkflowJson(localStep)
        : {};
      if (loadId !== workflowLoadId) return;
      const evidence = Array.isArray(lookupResults)
        ? lookupResults
        : (
            localData && Array.isArray(localData.matched_medicines)
              ? localData.matched_medicines.map((row) => ({
                  medicine_name: row.medicine_name,
                  answer: row.indication,
                  source: row.source,
                }))
              : []
          );
      if (evidence.length) {
        const note = document.createElement("p");
        note.className = "workflow-detail-note";
        note.textContent = (
          "Các nội dung và nguồn dưới đây đã được gửi cho trợ lý làm căn cứ trả lời."
        );
        input.appendChild(note);
      }
      evidence.forEach((row) => {
        if (!row) return;
        const result = addWorkflowResult(
          input,
          "Thông tin đã gửi — " + (row.medicine_name || "Thuốc"),
          row.answer || "Chưa tìm thấy thông tin.",
        );
        if (row.source) {
          const source = document.createElement("p");
          source.className = "workflow-source";
          source.textContent = "Nguồn tham khảo: " + row.source;
          result.appendChild(source);
        }
      });
      if (!evidence.length) {
        addWorkflowResult(
          input,
          "Thông tin tra cứu",
          "Không tìm thấy nội dung tra cứu phù hợp để gửi cho trợ lý trong lượt này.",
        );
      }
      const output = addWorkflowSection("Câu trả lời đã soạn");
      const answer = document.createElement("div");
      answer.className = "workflow-readable-text";
      renderAssistantText(answer, answerData.answer || "Chưa có câu trả lời.");
      output.appendChild(answer);
      return;
    }

    const summary = addWorkflowSection("Thông tin của bước này");
    summary.appendChild(document.createTextNode(step.summary || "Chưa có thêm thông tin."));
  }

  function humanizeMedicineRelations(value) {
    const text = String(value).trim();
    if (/^Graph RAG:\s*không có quan hệ hỗ trợ hoặc xung đột phù hợp/i.test(text)) {
      return (
        "Trong dữ liệu hiện có, chưa tìm thấy thông tin cho biết các thuốc này "
        + "hỗ trợ hoặc ảnh hưởng lẫn nhau. Điều đó không có nghĩa là phối hợp "
        + "này chắc chắn an toàn."
      );
    }
    return text
      .replace(/^Graph RAG:\s*chưa xác định được thuốc để tra quan hệ\./i,
        "Chưa có tên thuốc được xác nhận để đối chiếu việc dùng cùng.")
      .replace(/^Graph RAG\s*[-:]\s*các quan hệ hỗ trợ tìm thấy:/i,
        "Thông tin về thuốc hỗ trợ đã ghi nhận:")
      .replace(/^Graph RAG\s*[-:]\s*các quan hệ đã ghi nhận:/i,
        "Thông tin về các thuốc dùng cùng đã ghi nhận:")
      .replace(/Xung đột thuốc có trong CSV nếu hai ứng viên này đúng:/gi,
        "Có thông tin cho thấy hai thuốc gợi ý có thể ảnh hưởng lẫn nhau nếu cả hai tên đều đúng:")
      .replace(/Xung đột có trong dữ liệu nếu hai lựa chọn này đúng:/gi,
        "Có thông tin cho thấy hai thuốc có thể ảnh hưởng lẫn nhau nếu cả hai tên đều đúng:")
      .replace(/^-?\s*Hỗ trợ:/gim, "Thông tin hỗ trợ:")
      .replace(/Xung đột đã ghi nhận:/gi, "Có thông tin cho thấy các thuốc có thể ảnh hưởng lẫn nhau:")
      .replace(/CSV hiện có/gi, "dữ liệu hiện có");
  }

  function humanizeSupportRelation(value) {
    const [pair, reason] = String(value).split(/:\s*/, 2);
    const names = pair.split(/\s+\+\s+/);
    if (names.length === 2) {
      return "Có thông tin ghi nhận " + names[0] + " có thể hỗ trợ "
        + names[1] + (reason ? ": " + reason : ".");
    }
    return String(value);
  }

  async function openWorkflowStep(workflow, step, loadId) {
    workflowTitle.textContent = workflowStepPresentation(step, workflow).title;
    workflowPanel.replaceChildren();
    const back = document.createElement("button");
    back.type = "button";
    back.className = "workflow-back";
    back.textContent = "← Quay lại các bước";
    back.onclick = () => renderWorkflowOverview(workflow, loadId);
    workflowPanel.appendChild(back);
    const loading = document.createElement("p");
    loading.className = "workflow-loading";
    loading.textContent = "Đang chuẩn bị hình ảnh và kết quả...";
    workflowPanel.appendChild(loading);
    try {
      await renderWorkflowStepDetail(workflow, step, loadId);
    } catch (error) {
      if (loadId !== workflowLoadId) return;
      workflowPanel.replaceChildren(back);
      const message = document.createElement("p");
      message.className = "workflow-warning";
      message.textContent = error.message || "Không tải được kết quả của bước này.";
      workflowPanel.appendChild(message);
    }
  }

  async function openWorkflowModal(workflow, trigger) {
    workflowReturnFocus = trigger;
    workflowPanel.replaceChildren();
    workflowBackdrop.hidden = false;
    const loadId = ++workflowLoadId;
    const loading = document.createElement("p");
    loading.className = "workflow-loading";
    loading.textContent = "Đang tải thông tin...";
    workflowPanel.appendChild(loading);
    workflowClose.focus();
    try {
      renderWorkflowOverview(workflow, loadId);
      if (loadId === workflowLoadId && workflowPanel.querySelector(".workflow-loading")) {
        workflowPanel.replaceChildren();
        const empty = document.createElement("p");
        empty.textContent = "Chưa có thêm thông tin để hiển thị.";
        workflowPanel.appendChild(empty);
      }
    } catch (error) {
      if (loadId !== workflowLoadId) return;
      workflowPanel.replaceChildren();
      const message = document.createElement("p");
      message.className = "workflow-warning";
      message.textContent = error.message || "Không tải được thông tin chi tiết.";
      workflowPanel.appendChild(message);
    }
  }

  workflowClose.onclick = closeWorkflowModal;
  workflowDone.onclick = closeWorkflowModal;
  workflowBackdrop.addEventListener("click", (event) => {
    if (event.target === workflowBackdrop) closeWorkflowModal();
  });
  workflowDialog.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeWorkflowModal();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = [workflowClose, workflowDone];
    if (event.shiftKey && document.activeElement === workflowClose) {
      event.preventDefault();
      workflowDone.focus();
    } else if (!event.shiftKey && document.activeElement === workflowDone) {
      event.preventDefault();
      workflowClose.focus();
    }
  });

  function closeWorkflowModal() {
    workflowLoadId += 1;
    workflowBackdrop.hidden = true;
    if (workflowReturnFocus && workflowReturnFocus.isConnected) {
      workflowReturnFocus.focus({ preventScroll: true });
    }
  }

  function setConfirmationLock(locked) {
    question.disabled = locked;
    image.disabled = locked;
    send.disabled = locked;
    voice.disabled = locked;
    microphoneSelect.disabled = locked;
    findMicrophones.disabled = locked;
    remove.disabled = locked;
    if (locked) openConfirmationModal();
    else closeConfirmationModal();
  }

  function openConfirmationModal() {
    confirmationBackdrop.hidden = false;
    requestAnimationFrame(() => {
      const firstControl = confirmationDialog.querySelector(
        'input:not([disabled]), select:not([disabled]), button:not([disabled])',
      );
      (firstControl || confirmationDialog).focus();
    });
  }

  function closeConfirmationModal() {
    confirmationBackdrop.hidden = true;
    question.focus({ preventScroll: true });
  }

  function showConfirmationError(message) {
    let error = confirmationPanel.querySelector(".confirmation-error");
    if (!error) {
      error = document.createElement("p");
      error.className = "confirmation-error";
      error.setAttribute("role", "alert");
      confirmationPanel.appendChild(error);
    }
    error.textContent = message;
  }

  async function postConfirmation(endpoint, payload) {
    const response = await fetch(API + endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let data = {};
    try { data = await response.json(); } catch (_) { data = {}; }
    if (!response.ok) {
      const detail = data.detail;
      throw Error(
        detail && typeof detail === "object"
          ? (detail.message || detail.msg || JSON.stringify(detail))
          : String(detail || "Không thể hoàn tất bước xác nhận."),
      );
    }
    return data;
  }

  function addConfirmationLabel(parent, text) {
    const label = document.createElement("label");
    label.textContent = text;
    parent.appendChild(label);
    return label;
  }

  function renderConfirmationPanel(data) {
    confirmationPanel.replaceChildren();
    confirmationPanel.classList.remove("medicine-confirmation-panel");
    confirmationFooter.replaceChildren();
    const cropStage = data.stage === "awaiting_crop_confirmation";
    confirmationTitle.textContent = cropStage
      ? "Chọn các phần thuốc trong ảnh"
      : "Chọn thuốc giống nhất";
    confirmationStep.textContent = cropStage ? "Bước 1/2" : "Bước 2/2";
    const instruction = document.createElement("p");
    instruction.id = "confirmation-instructions";
    instruction.textContent = cropStage
      ? "Chọn cùng nhóm cho các phần ảnh thuộc cùng một loại thuốc. Đánh dấu nếu phần ảnh đó không phải thuốc."
      : "Với mỗi nhóm, chọn hình thuốc giống nhất. Nếu không hình nào giống, chọn “Không khớp ảnh nào”.";
    confirmationPanel.appendChild(instruction);

    const items = cropStage ? data.crops : data.groups;
    if (!Array.isArray(items) || items.length === 0) {
      showConfirmationError(
        "Không tải được thông tin ảnh. Hãy thoát bước này rồi gửi lại ảnh.",
      );
      addConfirmationExitButton();
      return;
    }

    if (cropStage) {
      data.crops.forEach((crop) => {
        const card = document.createElement("div");
        card.className = "confirmation-card";
        card.dataset.cropId = String(crop.crop_id);
        const title = document.createElement("strong");
        title.textContent = "Phần ảnh " + crop.crop_id;
        card.appendChild(title);
        const previewImage = document.createElement("img");
        previewImage.src = crop.url;
        previewImage.alt = "Phần ảnh " + crop.crop_id + " được nhận diện";
        previewImage.loading = "lazy";
        card.appendChild(previewImage);
        const controls = document.createElement("div");
        controls.className = "confirmation-crop-controls";
        const groupLabel = addConfirmationLabel(controls, "Nhóm thuốc");
        const groupSelect = document.createElement("select");
        groupSelect.dataset.cropGroup = "true";
        groupSelect.dataset.cropId = String(crop.crop_id);
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "Chọn nhóm";
        groupSelect.appendChild(placeholder);
        const groupCount = data.crops.length;
        for (let groupId = 1; groupId <= groupCount; groupId += 1) {
          const option = document.createElement("option");
          option.value = String(groupId);
          option.textContent = "Nhóm " + groupId;
          groupSelect.appendChild(option);
        }
        groupLabel.appendChild(groupSelect);

        const notMedicineLabel = document.createElement("label");
        notMedicineLabel.className = "confirmation-not-medicine";
        const notMedicine = document.createElement("input");
        notMedicine.type = "checkbox";
        notMedicine.dataset.notMedicine = "true";
        notMedicine.dataset.cropId = String(crop.crop_id);
        notMedicineLabel.appendChild(notMedicine);
        notMedicineLabel.appendChild(
          document.createTextNode("Không phải thuốc"),
        );
        controls.appendChild(notMedicineLabel);
        groupSelect.addEventListener("change", () => {
          if (groupSelect.value) notMedicine.checked = false;
        });
        notMedicine.addEventListener("change", () => {
          if (notMedicine.checked) groupSelect.value = "";
        });
        card.appendChild(controls);
        confirmationPanel.appendChild(card);
      });
      addConfirmationExitButton();
      const action = document.createElement("button");
      action.type = "button";
      action.className = "confirmation-action";
      action.textContent = "Xác nhận ảnh và tiếp tục";
      action.onclick = submitCropConfirmation;
      confirmationFooter.appendChild(action);
      return;
    }

    confirmationPanel.classList.add("medicine-confirmation-panel");
    data.groups.forEach((group) => {
      const card = document.createElement("div");
      card.className = "confirmation-card confirmation-group-card";
      card.dataset.groupId = String(group.group_id);
      card.dataset.groupType = group.type;
      const title = document.createElement("strong");
      title.textContent = "Nhóm " + group.group_id;
      card.appendChild(title);

      const comparison = document.createElement("div");
      comparison.className = "confirmation-group-comparison";
      const source = document.createElement("div");
      source.className = "confirmation-group-source";
      const sourceTitle = document.createElement("span");
      sourceTitle.className = "confirmation-section-label";
      sourceTitle.textContent = "Ảnh trong nhóm";
      source.appendChild(sourceTitle);
      const representativeUrl = (group.crop_urls || [])[0];
      if (representativeUrl) {
        const cropImage = document.createElement("img");
        cropImage.src = representativeUrl;
        cropImage.alt = "Ảnh đại diện nhóm " + group.group_id;
        cropImage.loading = "lazy";
        source.appendChild(cropImage);
      }
      comparison.appendChild(source);

      const options = document.createElement("div");
      options.className = "confirmation-group-options";

      if (group.type === "vien") {
        const optionsTitle = document.createElement("span");
        optionsTitle.className = "confirmation-section-label";
        optionsTitle.textContent = "Chọn hình thuốc giống nhất";
        options.appendChild(optionsTitle);
        const candidates = document.createElement("div");
        candidates.className = "confirmation-candidates";
        const choices = group.candidates || [];
        choices.forEach((candidate) => {
          const choiceCard = document.createElement("label");
          choiceCard.className = "confirmation-candidate";
          const radio = document.createElement("input");
          radio.type = "radio";
          radio.name = "medicine-group-" + group.group_id;
          radio.value = candidate.medicine_id;
          radio.required = true;
          choiceCard.appendChild(radio);
          const details = document.createElement("span");
          details.textContent = candidate.medicine_name
            + (typeof candidate.similarity === "number"
              ? " · " + (candidate.similarity * 100).toFixed(1) + "%"
              : "");
          choiceCard.appendChild(details);
          const imageUrls = Array.isArray(candidate.image_urls)
            ? candidate.image_urls
            : (candidate.image_url ? [candidate.image_url] : []);
          if (imageUrls.length > 0) {
            const gallery = document.createElement("div");
            gallery.className = "confirmation-candidate-images";
            if (imageUrls.length === 1) gallery.classList.add("single-image");
            imageUrls.slice(0, 2).forEach((imageUrl, imageIndex) => {
              const referenceImage = document.createElement("img");
              referenceImage.src = imageUrl;
              referenceImage.alt = "Ảnh mẫu " + (imageIndex + 1)
                + " của " + candidate.medicine_name;
              referenceImage.loading = "lazy";
              gallery.appendChild(referenceImage);
            });
            choiceCard.appendChild(gallery);
          }
          radio.addEventListener("change", () => {
            options.querySelectorAll(".confirmation-candidate").forEach((item) => {
              item.classList.toggle(
                "selected",
                item.querySelector('input[type="radio"]').checked,
              );
            });
          });
          candidates.appendChild(choiceCard);
        });
        if (choices.length === 0) {
          const empty = document.createElement("p");
          empty.className = "confirmation-no-candidates";
          empty.textContent = "Chưa tìm được hình gợi ý cho nhóm này.";
          candidates.appendChild(empty);
        }
        options.appendChild(candidates);
        const noMatch = document.createElement("label");
        noMatch.className = "confirmation-candidate confirmation-none-candidate";
        const noMatchRadio = document.createElement("input");
        noMatchRadio.type = "radio";
        noMatchRadio.name = "medicine-group-" + group.group_id;
        noMatchRadio.value = "__none__";
        noMatchRadio.required = true;
        noMatch.appendChild(noMatchRadio);
        const noMatchText = document.createElement("span");
        noMatchText.textContent = "Không khớp ảnh nào";
        noMatch.appendChild(noMatchText);
        const noMatchDescription = document.createElement("small");
        noMatchDescription.textContent = "Không có hình nào giống thuốc trong ảnh.";
        noMatch.appendChild(noMatchDescription);
        noMatchRadio.addEventListener("change", () => {
          options.querySelectorAll(".confirmation-candidate").forEach((item) => {
            item.classList.toggle(
              "selected",
              item.querySelector('input[type="radio"]').checked,
            );
          });
        });
        options.appendChild(noMatch);
      } else {
        const label = addConfirmationLabel(options, "Thông tin đọc được trên hộp/vỉ");
        const select = document.createElement("select");
        select.dataset.ocrChoice = "true";
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "Chọn nội dung hoặc không khớp";
        select.appendChild(placeholder);
        (group.ocr_options || []).forEach((text) => {
          const option = document.createElement("option");
          option.value = text;
          option.textContent = text;
          select.appendChild(option);
        });
        const none = document.createElement("option");
        none.value = "__none__";
        none.textContent = "Không xác nhận được tên";
        select.appendChild(none);
        label.appendChild(select);
      }
      comparison.appendChild(options);
      card.appendChild(comparison);
      confirmationPanel.appendChild(card);
    });
    addConfirmationExitButton();
    const action = document.createElement("button");
    action.type = "button";
    action.className = "confirmation-action";
    action.textContent = "Xác nhận lựa chọn và tra cứu";
    action.onclick = submitMedicineConfirmation;
    confirmationFooter.appendChild(action);
  }

  function addConfirmationExitButton() {
    const exit = document.createElement("button");
    exit.type = "button";
    exit.className = "confirmation-exit";
    exit.textContent = "Thoát và chat tiếp";
    exit.onclick = exitPendingConfirmation;
    confirmationFooter.appendChild(exit);
  }

  confirmationDialog.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = [...confirmationDialog.querySelectorAll(
      'input:not([disabled]), select:not([disabled]), button:not([disabled])',
    )];
    if (!focusable.length) {
      event.preventDefault();
      confirmationDialog.focus();
      return;
    }
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  });

  async function submitCropConfirmation() {
    const action = confirmationFooter.querySelector(".confirmation-action");
    const assignments = [];
    const missingCropIds = [];
    const cards = confirmationPanel.querySelectorAll(".confirmation-card[data-crop-id]");
    for (const [index, card] of Array.from(cards).entries()) {
      const groupSelect = card.querySelector("select[data-crop-group]");
      const notMedicine = card.querySelector("input[data-not-medicine]");
      if (!groupSelect || !notMedicine || (!groupSelect.value && !notMedicine.checked)) {
        missingCropIds.push(card.dataset.cropId || String(index + 1));
        continue;
      }
      assignments.push({
        crop_id: Number(card.dataset.cropId),
        group_id: notMedicine.checked ? null : Number(groupSelect.value),
      });
    }
    if (missingCropIds.length) {
      const cropNames = missingCropIds.map((cropId) => "phần ảnh " + cropId).join(", ");
      showConfirmationError(
        "Bạn chưa chọn cho " + missingCropIds.length + " phần ảnh: " + cropNames
          + ". Hãy chọn nhóm hoặc đánh dấu “Không phải thuốc”.",
      );
      return;
    }
    action.disabled = true;
    busy = true;
    clear.disabled = true;
    try {
      const data = await postConfirmation("/medicine-workflow/confirm-crops", {
        conversation_id: pendingConfirmation.conversation_id,
        run_id: pendingConfirmation.run_id,
        assignments,
      });
      pendingConfirmation = data;
      saveConversation();
      renderConfirmationPanel(data);
    } catch (error) {
      showConfirmationError(error.message);
      action.disabled = false;
    } finally {
      busy = false;
      clear.disabled = false;
    }
  }

  async function exitPendingConfirmation() {
    if (busy || !pendingConfirmation) return;
    const buttons = confirmationFooter.querySelectorAll("button");
    buttons.forEach((button) => { button.disabled = true; });
    busy = true;
    clear.disabled = true;
    try {
      await postConfirmation("/medicine-workflow/cancel", {
        conversation_id: pendingConfirmation.conversation_id,
        run_id: pendingConfirmation.run_id,
      });
      const questionText = pendingConfirmation.question;
      pendingConfirmation = null;
      confirmationPanel.replaceChildren();
      confirmationFooter.replaceChildren();
      setConfirmationLock(false);
      const cancellationMessage =
        "Đã thoát bước xác nhận ảnh. Ảnh này chưa được tra cứu; bạn có thể tiếp tục chat bình thường.";
      if (questionText) {
        history.push(
          { role: "user", parts: [{ text: questionText }] },
          { role: "model", parts: [{ text: cancellationMessage }] },
        );
        history = history.slice(-10);
      }
      add(
        cancellationMessage,
        "model",
      );
      saveConversation();
    } catch (error) {
      showConfirmationError(error.message);
      buttons.forEach((button) => { button.disabled = false; });
    } finally {
      busy = false;
      clear.disabled = false;
    }
  }

  async function submitMedicineConfirmation() {
    const action = confirmationFooter.querySelector(".confirmation-action");
    const choices = [];
    for (const card of confirmationPanel.querySelectorAll(".confirmation-card[data-group-id]")) {
      const groupId = Number(card.dataset.groupId);
      if (card.dataset.groupType === "vien") {
        const selected = card.querySelector('input[type="radio"]:checked');
        if (!selected) {
          showConfirmationError(
            "Hãy chọn hình thuốc giống nhất hoặc “Không khớp ảnh nào” cho từng nhóm.",
          );
          return;
        }
        choices.push({
          group_id: groupId,
          selection: selected.value,
        });
      } else {
        const selected = card.querySelector("select[data-ocr-choice]");
        if (!selected || !selected.value) {
          showConfirmationError(
            "Hãy chọn nội dung đọc được hoặc “Không xác nhận được tên”.",
          );
          return;
        }
        choices.push({
          group_id: groupId,
          selection: selected.value,
        });
      }
    }
    action.disabled = true;
    busy = true;
    clear.disabled = true;
    try {
      const data = await postConfirmation("/medicine-workflow/confirm-matches", {
        conversation_id: pendingConfirmation.conversation_id,
        run_id: pendingConfirmation.run_id,
        choices,
      });
      const questionText = pendingConfirmation.question;
      const workflow = data.workflow_run || null;
      pendingConfirmation = null;
      confirmationPanel.replaceChildren();
      confirmationFooter.replaceChildren();
      setConfirmationLock(false);
      history.push(
        { role: "user", parts: [{ text: questionText }] },
        { role: "model", parts: [{ text: data.answer }] },
      );
      history = history.slice(-10);
      medicineCandidates = (data.predictions || [])
        .map((item) => item.medicine_name)
        .filter((name) => typeof name === "string" && name.trim());
      medicineCandidates = [...new Set(medicineCandidates)].slice(0, 10);
      add(data.answer, "model", null, true, null, workflow);
      saveConversation();
    } catch (error) {
      showConfirmationError(error.message);
      action.disabled = false;
    } finally {
      busy = false;
      clear.disabled = false;
    }
  }

  function add(text, role, extraClass, remember = true, imageSrc = null, workflow = null) {
    const welcome = document.querySelector(".welcome");
    if (welcome) welcome.remove();
    const box = document.createElement("div");
    box.className = "message " + role + (role === "user" && imageSrc ? " has-image" : "");
    const body = document.createElement("div");
    if (role === "model") {
      const meta = document.createElement("div");
      meta.className = "meta";
      const brandLogo = document.querySelector(".brand .logo");
      if (brandLogo) {
        const logoMark = brandLogo.cloneNode(true);
        logoMark.className = "meta-logo";
        logoMark.setAttribute("aria-hidden", "true");
        meta.appendChild(logoMark);
      }
      const label = document.createElement("span");
      label.textContent = "Trợ lý thuốc";
      meta.appendChild(label);
      body.appendChild(meta);
    }
    const bubble = document.createElement("div");
    bubble.className = "bubble" + (extraClass ? " " + extraClass : "");
    if (text === null) {
      bubble.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
    } else if (role === "user" && imageSrc) {
      const imagePreview = document.createElement("img");
      imagePreview.src = imageSrc;
      imagePreview.alt = "Ảnh thuốc đã gửi";
      bubble.appendChild(imagePreview);
      const messageText = document.createElement("div");
      messageText.textContent = text;
      bubble.appendChild(messageText);
    } else if (role === "model" && extraClass !== "error") {
      renderAssistantText(bubble, text);
    } else {
      bubble.textContent = text;
    }
    body.appendChild(bubble);
    if (SHOW_WORKFLOW_DETAILS && role === "model" && workflow) {
      renderWorkflowInspection(body, workflow);
    }
    box.appendChild(body);
    chat.appendChild(box);
    chat.scrollTop = chat.scrollHeight;
    if (remember && typeof text === "string") {
      transcript.push({
        role,
        text,
        error: extraClass === "error",
        workflow: workflow || null,
      });
      saveConversation();
    }
    return box;
  }

  function clearImage() {
    if (preview.src) URL.revokeObjectURL(preview.src);
    image.value = "";
    preview.removeAttribute("src");
    filename.textContent = "";
    attachment.classList.remove("show");
  }

  function focusQuestion() {
    requestAnimationFrame(() => question.focus({ preventScroll: true }));
  }

  function setStatus(online) {
    status.classList.toggle("offline", !online);
    status.querySelector("span").textContent = online ? "Đang hoạt động" : "Mất kết nối";
  }

  async function checkHealth() {
    try {
      const response = await fetch(API + "/health", { cache: "no-store" });
      setStatus(response.ok);
    } catch (_) {
      setStatus(false);
    }
  }

  function friendlyError(response, detail) {
    if (response.status === 413) return "Ảnh quá lớn. Vui lòng chọn ảnh nhỏ hơn 10 MB.";
    if (response.status === 415) return "Tệp bạn chọn không phải ảnh. Hãy chọn JPG, PNG hoặc WEBP.";
    if (
      response.status === 503
      && detail
      && typeof detail === "object"
      && detail.workflow_run
    ) {
      return "Chưa thể hoàn tất câu trả lời. Vui lòng thử lại.";
    }
    const detailText = Array.isArray(detail)
      ? detail.map((item) => item && item.msg ? item.msg : String(item)).join("; ")
      : detail && typeof detail === "object"
        ? (detail.msg || detail.message || JSON.stringify(detail))
        : String(detail || "");
    if (response.status === 503 && /GEMINI_API_KEY/i.test(detailText)) {
      return "Máy chủ chưa cấu hình GEMINI_API_KEY. Hãy đặt biến môi trường này rồi khởi động lại server.";
    }
    if (response.status === 503 && /DEEPSEEK_API_KEY/i.test(detailText)) {
      return "Máy chủ chưa cấu hình DEEPSEEK_API_KEY. Hãy thêm key vào .env rồi khởi động lại server.";
    }
    if (detailText) return detailText;
    return "Máy chủ trả lỗi " + response.status + ". Vui lòng thử lại.";
  }

  image.onchange = () => {
    const file = image.files[0];
    if (!file) {
      focusQuestion();
      return;
    }
    if (!file.type.startsWith("image/")) {
      clearImage();
      add("Vui lòng chọn tệp ảnh (JPG, PNG hoặc WEBP).", "model", "error", false);
      focusQuestion();
      return;
    }
    if (file.size > MAX_BYTES) {
      clearImage();
      add("Ảnh quá lớn. Vui lòng chọn ảnh nhỏ hơn 10 MB.", "model", "error", false);
      focusQuestion();
      return;
    }
    if (preview.src) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(file);
    filename.textContent = file.name;
    attachment.classList.add("show");
    focusQuestion();
  };
  image.addEventListener("cancel", focusQuestion);

  remove.onclick = () => {
    clearImage();
    focusQuestion();
  };

  clear.onclick = async () => {
    if (busy || voiceBusy) return;
    clear.disabled = true;
    try {
      const response = await fetch(API + "/workflow-runs", { method: "DELETE" });
      if (!response.ok) throw Error("Could not clear previous workflow outputs.");
    } catch (_) {
      add(
        "Chưa thể xóa kết quả của cuộc trò chuyện trước nên mình chưa tạo chat mới. Hãy thử lại.",
        "model",
        "error",
        false,
      );
      clear.disabled = false;
      return;
    }
    history = [];
    transcript = [];
    medicineCandidates = [];
    pendingConfirmation = null;
    conversationId = createConversationId();
    try { localStorage.removeItem(STORAGE_KEY); } catch (_) { /* bỏ qua */ }
    clearImage();
    confirmationPanel.replaceChildren();
    confirmationFooter.replaceChildren();
    setConfirmationLock(false);
    question.value = "";
    chat.innerHTML = welcomeHTML();
    saveConversation();
    clear.disabled = false;
    question.focus();
  };

  async function ask() {
    if (busy || pendingConfirmation || voiceBusy) return;
    const text = question.value.trim();
    const file = image.files[0];
    if (!text) {
      add("Bạn hãy nhập câu hỏi trước khi gửi nhé.", "model", "error", false);
      question.focus();
      return;
    }
    busy = true;
    send.disabled = true;
    voice.disabled = true;
    const messageImageUrl = file ? URL.createObjectURL(file) : null;
    add(text, "user", null, true, messageImageUrl);
    if (file) clearImage();
    question.value = "";
    question.style.height = "42px";
    const pending = add(null, "model");
    const bubble = pending.querySelector(".bubble");
    const form = new FormData();
    form.append("question", text);
    if (file) form.append("image", file);
    form.append("history", JSON.stringify(history));
    form.append("medicine_candidates", JSON.stringify(medicineCandidates));
    form.append("conversation_id", conversationId);
    let failedWorkflow = null;
    try {
      const endpoint = file ? WORKFLOW_START_ENDPOINT : CHAT_ENDPOINT;
      const response = await fetch(API + endpoint, { method: "POST", body: form });
      let data = {};
      try { data = await response.json(); } catch (_) { data = {}; }
      if (!response.ok) {
        if (
          data.detail
          && typeof data.detail === "object"
          && data.detail.workflow_run
        ) {
          failedWorkflow = data.detail.workflow_run;
        }
        if (SHOW_WORKFLOW_DETAILS && failedWorkflow) {
          renderWorkflowInspection(pending.lastElementChild, failedWorkflow);
        }
        throw Error(friendlyError(response, data.detail));
      }
      if (file) {
        pendingConfirmation = data;
        renderConfirmationPanel(data);
        pending.remove();
        setConfirmationLock(true);
        saveConversation();
        setStatus(true);
        return;
      }
      const answer = (data.answer || "").trim() || "Mình chưa có câu trả lời cho ảnh này.";
      bubble.classList.remove("error");
      renderAssistantText(bubble, answer);
      const workflow = data.workflow_run || null;
      if (SHOW_WORKFLOW_DETAILS && workflow) {
        renderWorkflowInspection(pending.lastElementChild, workflow);
      }
      if (file) {
        const combinationNames = data.candidate_combinations?.[0]?.medicine_names;
        if (Array.isArray(combinationNames)) {
          medicineCandidates = [...new Set(
            combinationNames.filter((name) => typeof name === "string" && name.trim()),
          )].slice(0, 10);
        } else {
          const names = [];
          for (const prediction of data.predictions || []) {
            if (typeof prediction.medicine_name === "string") {
              names.push(prediction.medicine_name);
            } else if (Array.isArray(prediction.top_k)) {
              const best = prediction.top_k.find(
                (candidate) => candidate && typeof candidate.medicine_name === "string",
              );
              if (best) names.push(best.medicine_name);
            }
          }
          medicineCandidates = [...new Set(names)].slice(0, 10);
        }
      } else if (
        typeof data.medicine_name === "string"
        && !medicineCandidates.some(
          (name) => name.toLocaleLowerCase() === data.medicine_name.toLocaleLowerCase(),
        )
      ) {
        medicineCandidates = [data.medicine_name];
      }
      transcript.push({ role: "model", text: answer, error: false, workflow });
      history.push(
        { role: "user", parts: [{ text: text }] },
        { role: "model", parts: [{ text: answer }] }
      );
      history = history.slice(-10);
      saveConversation();
      setStatus(true);
    } catch (error) {
      const message = "Mình gặp lỗi: " + error.message;
      bubble.classList.add("error");
      bubble.textContent = message;
      transcript.push({
        role: "model",
        text: message,
        error: true,
        workflow: failedWorkflow,
      });
      saveConversation();
      if (!navigator.onLine) setStatus(false);
    } finally {
      busy = false;
      send.disabled = Boolean(pendingConfirmation || voiceBusy);
      voice.disabled = Boolean(pendingConfirmation || voiceBusy);
      chat.scrollTop = chat.scrollHeight;
      if (!pendingConfirmation) question.focus();
    }
  }

  send.onclick = ask;
  chat.onclick = (event) => {
    const prompt = event.target.closest("[data-prompt]");
    if (!prompt) return;
    question.value = prompt.dataset.prompt;
    question.dispatchEvent(new Event("input"));
    question.focus();
  };
  question.onkeydown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      ask();
    }
  };
  question.oninput = () => {
    question.style.height = "42px";
    question.style.height = Math.min(question.scrollHeight, 120) + "px";
  };

  function updateVoiceControls() {
    voice.disabled = Boolean(
      pendingConfirmation || busy || (voiceBusy && !voiceRecording),
    );
    send.disabled = Boolean(pendingConfirmation || busy || voiceBusy);
    microphoneSelect.disabled = Boolean(pendingConfirmation || busy || voiceBusy || microphoneBusy);
    findMicrophones.disabled = Boolean(pendingConfirmation || busy || voiceBusy || microphoneBusy);
    voice.classList.toggle("recording", voiceRecording);
    voice.title = voiceRecording ? "Dừng ghi âm" : "Nhập câu hỏi bằng giọng nói";
    voice.setAttribute("aria-label", voiceRecording ? "Dừng ghi âm" : "Bắt đầu ghi âm");
  }

  function showVoiceStatus(message, isError = false) {
    voiceStatus.textContent = message;
    voiceStatus.hidden = !message;
    voiceStatus.classList.toggle("error", isError);
  }

  async function refreshMicrophoneList() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      microphoneStatus.textContent = "Trình duyệt chưa hỗ trợ xem danh sách micro.";
      return;
    }
    try {
      const inputs = (await navigator.mediaDevices.enumerateDevices())
        .filter((device) => device.kind === "audioinput");
      const namedInputs = inputs.filter((device) => device.label);
      microphoneSelect.replaceChildren();
      const defaultDevice = inputs.find((device) => device.deviceId === "default");
      const defaultOption = document.createElement("option");
      defaultOption.value = "";
      defaultOption.textContent = defaultDevice && defaultDevice.label
        ? "Mặc định — " + defaultDevice.label
        : "Micro mặc định";
      microphoneSelect.appendChild(defaultOption);
      if (!namedInputs.length) {
        selectedMicrophoneId = "";
        microphoneStatus.textContent = "Cho phép truy cập micro để xem tên thiết bị.";
        return;
      }

      let microphoneNumber = 0;
      for (const device of inputs) {
        if (!device.label || device.deviceId === "default") continue;
        microphoneNumber += 1;
        const option = document.createElement("option");
        option.value = device.deviceId;
        option.textContent = device.label || "Micro " + microphoneNumber;
        microphoneSelect.appendChild(option);
      }

      const selectionExists = [...microphoneSelect.options].some(
        (option) => option.value === selectedMicrophoneId,
      );
      if (!selectionExists) selectedMicrophoneId = "";
      microphoneSelect.value = selectedMicrophoneId;
      microphoneStatus.textContent = selectionExists
        ? "Lần ghi âm tiếp theo sẽ dùng micro đã chọn."
        : "Đã tìm thấy " + namedInputs.length + " micro. Chọn thiết bị muốn dùng.";
    } catch (error) {
      microphoneStatus.textContent = "Không thể đọc danh sách micro: " + error.message;
    }
  }

  async function findAvailableMicrophones() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      microphoneStatus.textContent = "Trình duyệt chưa hỗ trợ truy cập micro.";
      return;
    }
    microphoneBusy = true;
    updateVoiceControls();
    microphoneStatus.textContent = "Đang tìm micro...";
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream.getTracks().forEach((track) => track.stop());
      await refreshMicrophoneList();
    } catch (error) {
      microphoneStatus.textContent = error.name === "NotAllowedError"
        ? "Bạn cần cho phép trình duyệt dùng micro để xem danh sách."
        : "Không thể mở micro: " + error.message;
    } finally {
      if (stream) stream.getTracks().forEach((track) => track.stop());
      microphoneBusy = false;
      updateVoiceControls();
    }
  }

  microphoneSelect.onchange = () => {
    selectedMicrophoneId = microphoneSelect.value;
    const option = microphoneSelect.options[microphoneSelect.selectedIndex];
    microphoneStatus.textContent = "Lần ghi âm tiếp theo sẽ dùng: " + option.textContent;
  };
  findMicrophones.onclick = findAvailableMicrophones;
  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener("devicechange", refreshMicrophoneList);
  }

  function encodeWav(samples, sampleRate) {
    const bytesPerSample = 2;
    const buffer = new ArrayBuffer(44 + samples.length * bytesPerSample);
    const view = new DataView(buffer);
    const writeText = (offset, text) => {
      for (let index = 0; index < text.length; index += 1) {
        view.setUint8(offset + index, text.charCodeAt(index));
      }
    };
    writeText(0, "RIFF");
    view.setUint32(4, 36 + samples.length * bytesPerSample, true);
    writeText(8, "WAVE");
    writeText(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * bytesPerSample, true);
    view.setUint16(32, bytesPerSample, true);
    view.setUint16(34, 16, true);
    writeText(36, "data");
    view.setUint32(40, samples.length * bytesPerSample, true);
    for (let index = 0; index < samples.length; index += 1) {
      const sample = Math.max(-1, Math.min(1, samples[index]));
      view.setInt16(
        44 + index * bytesPerSample,
        sample < 0 ? sample * 0x8000 : sample * 0x7fff,
        true,
      );
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  async function convertRecordingToWav(blob) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const OfflineContextClass = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!AudioContextClass || !OfflineContextClass) {
      throw new Error("Trình duyệt này chưa hỗ trợ xử lý ghi âm.");
    }
    const context = new AudioContextClass();
    try {
      const decoded = await context.decodeAudioData(await blob.arrayBuffer());
      const sampleRate = 16000;
      const frameCount = Math.max(1, Math.ceil(decoded.duration * sampleRate));
      const offlineContext = new OfflineContextClass(1, frameCount, sampleRate);
      const mono = offlineContext.createBuffer(1, decoded.length, decoded.sampleRate);
      const monoSamples = mono.getChannelData(0);
      for (let channel = 0; channel < decoded.numberOfChannels; channel += 1) {
        const channelSamples = decoded.getChannelData(channel);
        for (let index = 0; index < channelSamples.length; index += 1) {
          monoSamples[index] += channelSamples[index] / decoded.numberOfChannels;
        }
      }
      const source = offlineContext.createBufferSource();
      source.buffer = mono;
      source.connect(offlineContext.destination);
      source.start();
      const resampled = await offlineContext.startRendering();
      return encodeWav(resampled.getChannelData(0), sampleRate);
    } finally {
      await context.close();
    }
  }

  async function transcribeRecording(blob) {
    try {
      if (!blob.size) throw new Error("Không ghi được âm thanh. Hãy thử lại.");
      showVoiceStatus("Đang chuyển lời nói thành chữ...");
      const wav = await convertRecordingToWav(blob);
      const form = new FormData();
      form.append("audio", wav, "question.wav");
      const response = await fetch(API + "/speech-to-text", {
        method: "POST",
        body: form,
      });
      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error("Máy chủ không trả lời được yêu cầu nhận dạng giọng nói.");
      }
      if (!response.ok) {
        throw new Error(data.detail || "Chưa thể chuyển lời nói thành chữ.");
      }
      const text = typeof data.text === "string" ? data.text.trim() : "";
      if (!text) throw new Error("Mình chưa nghe rõ lời nói. Bạn hãy thử ghi âm lại nhé.");
      const existingText = question.value.trim();
      question.value = existingText ? existingText + " " + text : text;
      question.dispatchEvent(new Event("input"));
      showVoiceStatus("Đã thêm nội dung nhận dạng vào ô nhập. Bạn có thể sửa lại trước khi gửi.");
      question.focus();
    } catch (error) {
      showVoiceStatus(error.message || "Chưa thể nhận dạng lời nói.", true);
    } finally {
      voiceBusy = false;
      voiceRecording = false;
      voiceRecorder = null;
      updateVoiceControls();
    }
  }

  function stopVoiceRecording() {
    if (!voiceRecorder || voiceRecorder.state !== "recording") return;
    voiceRecording = false;
    window.clearTimeout(voiceTimer);
    showVoiceStatus("Đang chuyển lời nói thành chữ...");
    updateVoiceControls();
    voiceRecorder.stop();
  }

  async function startVoiceRecording() {
    if (voiceBusy || microphoneBusy || busy || pendingConfirmation) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
      showVoiceStatus("Trình duyệt này chưa hỗ trợ ghi âm. Hãy thử mở trang bằng Chrome hoặc Edge.", true);
      return;
    }
    voiceBusy = true;
    updateVoiceControls();
    try {
      const audioConstraints = selectedMicrophoneId
        ? { deviceId: { exact: selectedMicrophoneId } }
        : true;
      voiceStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
      await refreshMicrophoneList();
      voiceChunks = [];
      voiceRecorder = new MediaRecorder(voiceStream);
      voiceRecorder.addEventListener("dataavailable", (event) => {
        if (event.data.size) voiceChunks.push(event.data);
      });
      voiceRecorder.addEventListener("stop", () => {
        const recording = new Blob(voiceChunks, {
          type: voiceChunks[0]?.type || "audio/webm",
        });
        voiceChunks = [];
        if (voiceStream) {
          voiceStream.getTracks().forEach((track) => track.stop());
          voiceStream = null;
        }
        transcribeRecording(recording);
      }, { once: true });
      voiceRecorder.start();
      voiceRecording = true;
      showVoiceStatus("Đang ghi âm. Nhấn nút micro lần nữa để dừng.");
      updateVoiceControls();
      voiceTimer = window.setTimeout(stopVoiceRecording, MAX_RECORDING_MS);
    } catch (error) {
      if (voiceStream) {
        voiceStream.getTracks().forEach((track) => track.stop());
        voiceStream = null;
      }
      voiceBusy = false;
      voiceRecording = false;
      const message = error.name === "NotAllowedError"
        ? "Bạn chưa cấp quyền dùng micro. Hãy cho phép truy cập micro rồi thử lại."
        : error.name === "NotFoundError"
          ? "Không tìm thấy micro đã chọn. Hãy chọn một micro khác."
          : error.name === "OverconstrainedError"
            ? "Micro đã chọn không còn khả dụng. Hãy chọn một micro khác."
          : error.message || "Không thể bắt đầu ghi âm.";
      showVoiceStatus(message, true);
      updateVoiceControls();
    }
  }

  voice.onclick = () => {
    if (voiceRecording) stopVoiceRecording();
    else startVoiceRecording();
  };

  refreshMicrophoneList();
  restoreConversation();
  checkHealth();
