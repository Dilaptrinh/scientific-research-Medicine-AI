from fastapi.responses import HTMLResponse


CHAT_PAGE = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Thuốc AI</title>
  <style>
    :root {
      color-scheme: light;
      --ink:#1d302b; --muted:#78817a; --green:#245a4d; --green-dark:#163b34;
      --lime:#d8ed9c; --paper:#f5f4ee; --surface:#fffefa; --line:#e4e6dc;
      --red:#a12828; --shadow:0 12px 36px rgba(29,48,43,.07);
    }
    * { box-sizing:border-box; }
    html, body { width:100%; height:100%; overflow:hidden; }
    body { margin:0; color:var(--ink); font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
      background:var(--paper); }
    button, textarea { font:inherit; }
    button:focus-visible, label:focus-within {
      outline:3px solid #a9c876; outline-offset:3px;
    }
    .app { width:100%; height:100vh; height:100dvh; min-height:0; display:flex; overflow:hidden; }
    .sidebar { min-height:0; flex:0 0 258px; display:flex; flex-direction:column; overflow-y:auto;
      padding:30px 22px 22px; color:#f3f5ed; background:var(--green-dark); }
    .brand { display:flex; align-items:center; gap:12px; padding:0 8px; }
    .logo { flex:0 0 38px; width:38px; height:38px; display:grid; place-items:center;
      color:var(--green-dark); border-radius:12px; background:var(--lime); }
    .logo svg { width:24px; height:24px; }
    .brand-name { margin:0; font-size:15px; font-weight:650; letter-spacing:-.3px; }
    .brand small { display:block; margin-top:2px; color:#afc0b9; font-size:11px; }
    .side-label { margin:50px 8px 12px; color:#95aaa1; font-size:10px; font-weight:650;
      letter-spacing:1.2px; text-transform:uppercase; }
    .side-note { display:flex; align-items:flex-start; gap:11px; padding:14px 10px;
      border-top:1px solid rgba(255,255,255,.14); }
    .side-note + .side-note { border-top:0; }
    .side-note svg { flex:0 0 18px; width:18px; height:18px; margin-top:2px; color:var(--lime); }
    .side-note strong { display:block; color:#f3f5ed; font-size:12px; font-weight:550; }
    .side-note span { display:block; margin-top:3px; color:#afc0b9; font-size:11px; line-height:1.5; }
    .side-footer { margin-top:auto; padding:18px 8px 2px; color:#afc0b9; font-size:11px;
      line-height:1.6; border-top:1px solid rgba(255,255,255,.14); }
    .side-footer strong { display:block; margin-bottom:5px; color:#f3f5ed; font-size:12px; font-weight:550; }
    .workspace { min-width:0; height:100vh; height:100dvh; min-height:0; flex:1;
      display:flex; flex-direction:column; overflow:hidden; }
    .topbar { flex:0 0 72px; display:flex; align-items:center; justify-content:space-between; gap:16px;
      padding:0 clamp(22px,4vw,60px); border-bottom:1px solid var(--line); }
    .topbar-label { color:var(--muted); font-size:11px; font-weight:600; letter-spacing:.8px;
      text-transform:uppercase; }
    .topbar-actions { display:flex; align-items:center; gap:18px; }
    .mobile-brand { display:none; align-items:center; gap:9px; font-size:14px; font-weight:650; }
    .mobile-brand .logo { width:32px; height:32px; flex-basis:32px; border-radius:10px; }
    .mobile-brand .logo svg { width:20px; height:20px; }
    .status { flex:0 0 auto; color:#4b6d59; font-size:12px; }
    .status.offline { color:#a8473e; }
    .status i { display:inline-block; width:7px; height:7px; margin-right:7px; border-radius:50%;
      background:#76a773; }
    .status.offline i { background:#c9685e; }
    .icon { flex:0 0 38px; width:38px; height:38px; display:grid; place-items:center;
      color:#586860; border:1px solid var(--line); border-radius:11px; background:var(--surface);
      cursor:pointer; transition:transform .18s ease,background .18s ease,border-color .18s ease; }
    .icon:hover { transform:translateY(-2px); border-color:#c5d0bf; background:#fff; }
    .icon svg { width:17px; height:17px; }
    #chat { width:100%; flex:1; min-height:0; overflow-y:auto;
      overscroll-behavior:contain; align-self:stretch;
      padding:clamp(34px,6vh,70px)
        max(clamp(22px,5vw,72px),calc(50% - 520px + clamp(22px,5vw,72px))) 28px;
      scroll-behavior:smooth; }
    .welcome { min-height:100%; display:grid; grid-template-columns:minmax(0,1.15fr) minmax(240px,.85fr);
      align-items:center; gap:clamp(28px,6vw,76px); padding:16px 0 50px; animation:up .35s ease-out; }
    .welcome-copy { max-width:510px; }
    .welcome .eyebrow { display:flex; align-items:center; gap:9px; margin:0 0 18px;
      color:var(--green); font-size:11px; font-weight:650; letter-spacing:1.1px; text-transform:uppercase; }
    .welcome .eyebrow::before { width:20px; height:1px; content:""; background:var(--green); }
    .welcome h2 { margin:0; color:var(--ink); font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
      font-size:clamp(38px,5vw,62px); font-weight:620; letter-spacing:-.04em; line-height:1.08; }
    .welcome-copy > p { max-width:390px; margin:20px 0 0; color:#6d7972; font-size:15px; line-height:1.75; }
    .prompt-label { margin:34px 0 11px; color:#879088; font-size:10px; font-weight:650;
      letter-spacing:1px; text-transform:uppercase; }
    .prompt-list { display:flex; flex-wrap:wrap; gap:8px; }
    .prompt-chip { padding:8px 12px; color:#43584f; text-align:left; border:1px solid #dfe4d9;
      border-radius:999px; background:transparent; font-size:12px; cursor:pointer;
      transition:background .18s ease,border-color .18s ease,transform .18s ease; }
    .prompt-chip:hover { transform:translateY(-2px); border-color:#b9c9b0; background:#fffefa; }
    .welcome-card { position:relative; padding:25px 24px 21px; border:1px solid #e4e6dc;
      border-radius:16px; background:rgba(255,254,250,.72); box-shadow:var(--shadow); }
    .welcome-card-head { display:flex; align-items:center; justify-content:space-between; gap:10px;
      padding-bottom:17px; border-bottom:1px solid var(--line); }
    .welcome-card-head strong { font-size:12px; font-weight:600; }
    .welcome-card-head span { color:#8b958c; font-size:10px; }
    .step { display:grid; grid-template-columns:30px 1fr; gap:12px; align-items:start; padding-top:19px; }
    .step-number { width:27px; height:27px; display:grid; place-items:center; color:var(--green);
      border:1px solid #d7e1d0; border-radius:50%; font-size:10px; font-weight:650; }
    .step strong { display:block; font-size:12px; font-weight:600; }
    .step p { margin:3px 0 0; color:#7c867e; font-size:11px; line-height:1.55; }
    .message { display:flex; gap:11px; margin:22px 0; align-items:flex-end; animation:up .2s ease-out; }
    .message.user { justify-content:flex-end; }
    .message > div { min-width:0; max-width:84%; }
    .bubble { width:fit-content; max-width:100%; padding:13px 16px; line-height:1.65; white-space:pre-wrap;
      border:1px solid var(--line); border-radius:15px 15px 15px 4px; background:var(--surface);
      overflow-wrap:anywhere; }
    .bubble.formatted { white-space:normal; }
    .bubble.formatted p { margin:0 0 10px; }
    .bubble.formatted p:last-child { margin-bottom:0; }
    .bubble.formatted h3, .bubble.formatted h4, .bubble.formatted h5 {
      margin:2px 0 9px; color:var(--green-dark); line-height:1.4; }
    .bubble.formatted h3 { font-size:16px; }
    .bubble.formatted h4 { font-size:14px; }
    .bubble.formatted h5 { font-size:13px; }
    .bubble.formatted ul, .bubble.formatted ol { margin:4px 0 12px; padding-left:22px; }
    .bubble.formatted li + li { margin-top:5px; }
    .bubble.formatted strong { color:#244d40; font-weight:700; }
    .bubble.formatted code { padding:1px 5px; border-radius:5px; background:#f0f2eb;
      font: .9em ui-monospace,SFMono-Regular,Consolas,monospace; }
    .user .bubble { color:#f8f8f2; border-color:var(--green); border-radius:15px 15px 4px 15px;
      background:var(--green); }
    .user .bubble img { display:block; width:min(280px,100%); max-height:220px; margin:-3px 0 10px;
      object-fit:cover; border-radius:9px; }
    .bubble.error { color:var(--red); border-color:#eed7d2; background:#fff5f2; }
    .meta { display:flex; align-items:center; gap:5px; margin:0 4px 5px;
      color:#718078; font-size:10px; font-weight:600; }
    .meta-logo { flex:0 0 15px; width:15px; height:15px; display:grid; place-items:center;
      color:var(--green-dark); border-radius:5px; background:var(--lime); }
    .meta-logo svg { width:11px; height:11px; }
    .workflow-inspection { margin-top:9px; padding:8px 10px; border:1px solid var(--line);
      border-radius:10px; background:#f8f8f2; font-size:11px; }
    .workflow-inspection summary { color:var(--green-dark); font-weight:650; cursor:pointer; }
    .workflow-folder { margin:8px 0; color:var(--muted); font-size:10px; overflow-wrap:anywhere; }
    .workflow-step { padding:8px 0; border-top:1px solid var(--line); }
    .workflow-step strong { color:var(--ink); }
    .workflow-step p { margin:3px 0 0; color:var(--muted); }
    .workflow-artifact-list { display:flex; flex-wrap:wrap; gap:7px; margin-top:6px; }
    .workflow-artifact { display:inline-flex; flex-direction:column; gap:4px; color:var(--green);
      text-decoration:underline; }
    .workflow-artifact img { display:block; width:min(240px,100%); max-height:190px;
      object-fit:contain; border:1px solid var(--line); border-radius:7px; background:white; }
    .typing { display:inline-flex; gap:4px; padding:4px 2px; }
    .typing span { width:6px; height:6px; border-radius:50%; background:#739282; animation:blink 1.2s infinite; }
    .typing span:nth-child(2) { animation-delay:.2s; }
    .typing span:nth-child(3) { animation-delay:.4s; }
    .composer-wrap { position:sticky; bottom:0; z-index:2; width:100%; max-width:1040px;
      flex:0 0 auto; align-self:center; padding:0 clamp(22px,5vw,72px) 20px;
      background:var(--paper); }
    .composer { padding:10px 12px 9px; border:1px solid #dfe2d8; border-radius:16px;
      background:var(--surface); box-shadow:0 6px 24px rgba(29,48,43,.055);
      transition:border-color .18s ease,box-shadow .18s ease; }
    .attachment { display:none; align-items:center; gap:9px; margin:0 2px 9px; padding:7px 9px;
      color:#526078; font-size:12px; background:#f1f3eb; border-radius:9px; }
    .attachment.show { display:flex; }
    .attachment img { width:35px; height:35px; object-fit:cover; border-radius:7px; }
    .attachment span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .attachment button { margin-left:auto; padding:0 5px; color:#738078; border:0; background:none;
      font-size:18px; cursor:pointer; }
    .row { display:flex; gap:9px; align-items:center; }
    textarea { flex:1; min-width:0; resize:none; height:42px; max-height:120px; overflow-y:auto;
      scrollbar-width:none; -ms-overflow-style:none;
      padding:10px 5px; border:0; outline:0; color:var(--ink); background:transparent; }
    textarea::-webkit-scrollbar { display:none; }
    .icon, #send { border:0; cursor:pointer; }
    .icon { flex:0 0 38px; width:38px; height:38px; display:grid; place-items:center; color:#63736a;
      background:#f0f2eb; border-radius:10px; font-size:19px; }
    .icon svg { width:18px; height:18px; }
    #send { flex:0 0 42px; width:42px; height:42px; display:grid; place-items:center; color:#fff;
      border-radius:11px; background:var(--green); transition:transform .18s ease,background .18s ease; }
    #send:hover:not(:disabled) { transform:translateY(-2px); background:var(--green-dark); }
    #send svg { width:18px; height:18px; }
    button:disabled { opacity:.55; cursor:wait; }
    .hint { margin:8px 4px 0; color:#8a938c; font-size:10px; }
    @keyframes up { from { opacity:0; transform:translateY(7px); } to { opacity:1; transform:none; } }
    @keyframes blink { 0%,80%,100% { opacity:.25; } 40% { opacity:1; } }
    @media(max-width:800px) {
      .sidebar { flex-basis:220px; padding-right:15px; padding-left:15px; }
      .welcome { grid-template-columns:minmax(0,1.1fr) minmax(210px,.9fr); gap:28px; }
      .welcome-card { padding:20px 18px; }
    }
    @media(max-width:640px) {
      .app { min-height:0; }
      .sidebar { display:none; }
      .workspace { min-height:0; }
      .topbar { flex-basis:62px; padding:0 16px; }
      .mobile-brand { display:flex; }
      .topbar-label { display:none; }
      .topbar-actions { gap:12px; }
      .status { font-size:0; }
      .status i { margin-right:0; }
      #chat { padding:36px 20px 22px; }
      .message { gap:8px; margin:16px 0; }
      .message.model > div { max-width:82%; }
      .model .bubble { padding:10px 12px; font-size:14px; line-height:1.5; }
      .model .bubble.formatted p { margin-bottom:8px; }
      .model .bubble.formatted ul, .model .bubble.formatted ol { margin:3px 0 9px; padding-left:19px; }
      .model .bubble.formatted li + li { margin-top:3px; }
      .welcome { min-height:0; grid-template-columns:1fr; gap:30px; padding:12px 0 36px; }
      .welcome h2 { font-size:clamp(40px,11vw,56px); }
      .welcome-copy > p { margin-top:16px; font-size:14px; }
      .prompt-label { margin-top:26px; }
      .welcome-card { max-width:440px; }
      .composer-wrap { padding:0 12px 12px; }
      .composer { padding:8px 9px; }
      .hint { font-size:9px; }
    }
    @media(prefers-reduced-motion:reduce) {
      *, *::before, *::after { scroll-behavior:auto !important; animation-duration:.01ms !important;
        animation-iteration-count:1 !important; transition-duration:.01ms !important; }
    }
  </style>
</head>
<body>
<main class="app">
  <aside class="sidebar" aria-label="Thông tin Thuốc AI">
    <div class="brand">
      <div class="logo" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none">
          <g transform="rotate(-42 11 13)">
            <rect x="6.5" y="4.5" width="9" height="17" rx="4.5" fill="currentColor"/>
            <path d="M6.8 13h8.4" stroke="var(--lime)" stroke-width="1.6"/>
          </g>
          <path d="M18.5 4.5v4m-2-2h4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        </svg>
      </div>
      <div><p class="brand-name">Thuốc AI</p><small>Trợ lý nhận diện và giải đáp thuốc</small></div>
    </div>
    <p class="side-label">Bắt đầu an toàn</p>
    <div class="side-note">
      <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="4"
        stroke="currentColor" stroke-width="1.6"/><path d="m8 12 2.5 2.5L16 9" stroke="currentColor"
        stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
      <div><strong>Chụp rõ nhãn thuốc</strong><span>Ảnh sáng, nét giúp việc nhận diện thuận lợi hơn.</span></div>
    </div>
    <div class="side-note">
      <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3.8 19 7v5.1c0 4.1-2.8 6.9-7 8.1-4.2-1.2-7-4-7-8.1V7l7-3.2Z"
        stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M9 12h6m-3-3v6" stroke="currentColor"
        stroke-width="1.6" stroke-linecap="round"/></svg>
      <div><strong>Trao đổi có ngữ cảnh</strong><span>Đặt câu hỏi tiếp theo để làm rõ thông tin.</span></div>
    </div>
    <div class="side-footer">
      <strong>Lưu ý về sức khỏe</strong>
      Kết quả chỉ để tham khảo, không thay thế tư vấn từ bác sĩ hoặc dược sĩ.
    </div>
  </aside>
  <section class="workspace">
    <header class="topbar">
      <div class="mobile-brand">
        <div class="logo" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none">
          <g transform="rotate(-42 11 13)">
            <rect x="6.5" y="4.5" width="9" height="17" rx="4.5" fill="currentColor"/>
            <path d="M6.8 13h8.4" stroke="var(--lime)" stroke-width="1.6"/>
          </g>
          <path d="M18.5 4.5v4m-2-2h4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        </svg></div>
        <span>Thuốc AI</span>
      </div>
      <span class="topbar-label">Không gian tra cứu</span>
      <div class="topbar-actions">
        <div id="status" class="status"><i></i><span>Đang kiểm tra...</span></div>
        <button id="clear" class="icon" title="Cuộc trò chuyện mới" aria-label="Cuộc trò chuyện mới">
          <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 5v14M5 12h14" stroke="currentColor"
            stroke-width="1.8" stroke-linecap="round"/></svg>
        </button>
      </div>
    </header>
    <div id="chat">
      <div class="welcome">
        <div class="welcome-copy">
          <p class="eyebrow">Tra cứu thuốc cùng AI</p>
          <h2>Tìm hiểu thuốc,<br>bắt đầu từ đây.</h2>
          <p>Bạn có thể hỏi bằng tin nhắn hoặc gửi ảnh thuốc để nhận diện và tìm hiểu thêm theo ngữ cảnh.</p>
          <p class="prompt-label">Bạn có thể hỏi</p>
          <div class="prompt-list">
            <button class="prompt-chip" type="button" data-prompt="Thuốc này dùng để làm gì?">Thuốc này dùng để làm gì?</button>
            <button class="prompt-chip" type="button" data-prompt="Tôi nên lưu ý gì khi sử dụng thuốc này?">Cần lưu ý gì khi dùng?</button>
          </div>
        </div>
        <div class="welcome-card" aria-label="Cách bắt đầu cuộc trò chuyện">
          <div class="welcome-card-head"><strong>Bắt đầu theo cách của bạn</strong><span>2 cách</span></div>
          <div class="step"><span class="step-number">01</span><div><strong>Hỏi bằng tin nhắn</strong>
            <p>Nêu tên thuốc hoặc điều bạn muốn tìm hiểu.</p></div></div>
          <div class="step"><span class="step-number">02</span><div><strong>Nêu điều bạn muốn biết</strong>
            <p>Thêm ảnh nếu muốn nhận diện hộp, vỉ hoặc viên thuốc.</p></div></div>
        </div>
      </div>
    </div>
    <div class="composer-wrap">
      <div class="composer">
        <div id="attachment" class="attachment">
          <img id="preview" alt="">
          <span id="filename"></span>
          <button id="remove" title="Bỏ ảnh" aria-label="Bỏ ảnh">×</button>
        </div>
        <div class="row">
          <label class="icon" title="Chọn ảnh" aria-label="Chọn ảnh">
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 5v14M5 12h14" stroke="currentColor"
              stroke-width="1.8" stroke-linecap="round"/></svg>
            <input id="image" type="file" accept="image/*" hidden>
          </label>
          <textarea id="question" rows="1" placeholder="Nhập câu hỏi về thuốc..." autocomplete="off"
            aria-label="Câu hỏi về thuốc"></textarea>
          <button id="send" title="Gửi" aria-label="Gửi câu hỏi">
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m4 5 16 7-16 7 3-7-3-7Z"
              stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M7 12h13"
              stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>
          </button>
        </div>
      </div>
      <div class="hint">AI có thể mắc lỗi. Hãy dùng thông tin như tài liệu tham khảo.</div>
    </div>
  </section>
</main>
<script>
  const API = "/api/v1";
  const chat = document.getElementById("chat");
  const image = document.getElementById("image");
  const question = document.getElementById("question");
  const send = document.getElementById("send");
  const attachment = document.getElementById("attachment");
  const preview = document.getElementById("preview");
  const filename = document.getElementById("filename");
  const remove = document.getElementById("remove");
  const clear = document.getElementById("clear");
  const status = document.getElementById("status");
  const MAX_BYTES = 10 * 1024 * 1024;
  const STORAGE_KEY = "thuocai.chat.v1";
  const CHAT_ENDPOINT = "/medicine-chat";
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
  let busy = false;

  function welcomeHTML() {
    return '<div class="welcome"><div class="welcome-copy">'
      + '<p class="eyebrow">Tra cứu thuốc cùng AI</p><h2>Tìm hiểu thuốc,<br>bắt đầu từ đây.</h2>'
      + '<p>Bạn có thể hỏi bằng tin nhắn hoặc gửi ảnh thuốc để nhận diện và tìm hiểu thêm theo ngữ cảnh.</p>'
      + '<p class="prompt-label">Bạn có thể hỏi</p><div class="prompt-list">'
      + '<button class="prompt-chip" type="button" data-prompt="Thuốc này dùng để làm gì?">Thuốc này dùng để làm gì?</button>'
      + '<button class="prompt-chip" type="button" data-prompt="Tôi nên lưu ý gì khi sử dụng thuốc này?">Cần lưu ý gì khi dùng?</button>'
      + '</div></div><div class="welcome-card" aria-label="Cách bắt đầu cuộc trò chuyện">'
      + '<div class="welcome-card-head"><strong>Bắt đầu theo cách của bạn</strong><span>2 cách</span></div>'
      + '<div class="step"><span class="step-number">01</span><div><strong>Hỏi bằng tin nhắn</strong>'
      + '<p>Nêu tên thuốc hoặc điều bạn muốn tìm hiểu.</p></div></div>'
      + '<div class="step"><span class="step-number">02</span><div><strong>Nêu điều bạn muốn biết</strong>'
      + '<p>Thêm ảnh nếu muốn nhận diện hộp, vỉ hoặc viên thuốc.</p></div></div></div>';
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
    const lines = text.replace(/\\r\\n?/g, "\\n").split("\\n");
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

  function renderWorkflowInspection(body, workflow) {
    if (!workflow || !Array.isArray(workflow.steps) || !workflow.steps.length) return;
    const details = document.createElement("details");
    details.className = "workflow-inspection";
    const summary = document.createElement("summary");
    summary.textContent = "Kiểm tra quy trình xử lý";
    details.appendChild(summary);

    if (typeof workflow.folder_path === "string") {
      const folder = document.createElement("p");
      folder.className = "workflow-folder";
      const expiry = new Date(workflow.expires_at);
      const expiryText = Number.isNaN(expiry.getTime())
        ? ""
        : " — lưu đến " + expiry.toLocaleDateString("vi-VN");
      folder.textContent = "Thư mục trên máy: " + workflow.folder_path + expiryText;
      details.appendChild(folder);
    }

    workflow.steps.forEach((step) => {
      if (!step || typeof step.label !== "string") return;
      const section = document.createElement("section");
      section.className = "workflow-step";
      const title = document.createElement("strong");
      const statusText = {
        completed: " — Hoàn tất",
        warning: " — Cần xem lại",
        error: " — Lỗi",
      }[step.status] || "";
      title.textContent = step.label + statusText;
      section.appendChild(title);
      if (typeof step.summary === "string") {
        const description = document.createElement("p");
        description.textContent = step.summary;
        section.appendChild(description);
      }

      if (Array.isArray(step.artifacts) && step.artifacts.length) {
        const artifactList = document.createElement("div");
        artifactList.className = "workflow-artifact-list";
        step.artifacts.forEach((artifact) => {
          if (
            !artifact
            || typeof artifact.label !== "string"
            || typeof artifact.url !== "string"
            || !artifact.url.startsWith("/api/v1/workflow-runs/")
          ) return;
          const link = document.createElement("a");
          link.className = "workflow-artifact";
          link.href = artifact.url;
          link.target = "_blank";
          link.rel = "noopener";
          if (artifact.kind === "image") {
            const imagePreview = document.createElement("img");
            imagePreview.src = artifact.url;
            imagePreview.alt = artifact.label;
            imagePreview.loading = "lazy";
            link.appendChild(imagePreview);
          }
          const label = document.createElement("span");
          label.textContent = artifact.label;
          link.appendChild(label);
          artifactList.appendChild(link);
        });
        if (artifactList.childNodes.length) section.appendChild(artifactList);
      }
      details.appendChild(section);
    });
    body.appendChild(details);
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
    saveConversation();
  }

  function add(text, role, extraClass, remember = true, imageSrc = null, workflow = null) {
    const welcome = document.querySelector(".welcome");
    if (welcome) welcome.remove();
    const box = document.createElement("div");
    box.className = "message " + role;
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
      label.textContent = "Thuốc AI";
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
    if (role === "model" && workflow) renderWorkflowInspection(body, workflow);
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
      return "Chưa thể hoàn tất câu trả lời. Mở phần kiểm tra quy trình để xem các bước đã chạy.";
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
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      clearImage();
      add("Vui lòng chọn tệp ảnh (JPG, PNG hoặc WEBP).", "model", "error", false);
      return;
    }
    if (file.size > MAX_BYTES) {
      clearImage();
      add("Ảnh quá lớn. Vui lòng chọn ảnh nhỏ hơn 10 MB.", "model", "error", false);
      return;
    }
    if (preview.src) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(file);
    filename.textContent = file.name;
    attachment.classList.add("show");
  };

  remove.onclick = clearImage;

  clear.onclick = async () => {
    if (busy) return;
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
    conversationId = createConversationId();
    try { localStorage.removeItem(STORAGE_KEY); } catch (_) { /* bỏ qua */ }
    clearImage();
    question.value = "";
    chat.innerHTML = welcomeHTML();
    saveConversation();
    clear.disabled = false;
    question.focus();
  };

  async function ask() {
    if (busy) return;
    const text = question.value.trim();
    const file = image.files[0];
    if (!text) {
      add("Bạn hãy nhập câu hỏi trước khi gửi nhé.", "model", "error", false);
      question.focus();
      return;
    }
    busy = true;
    send.disabled = true;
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
      const response = await fetch(API + CHAT_ENDPOINT, { method: "POST", body: form });
      let data = {};
      try { data = await response.json(); } catch (_) { data = {}; }
      if (!response.ok) {
        if (
          data.detail
          && typeof data.detail === "object"
          && data.detail.workflow_run
        ) {
          failedWorkflow = data.detail.workflow_run;
          renderWorkflowInspection(pending.lastElementChild, failedWorkflow);
        }
        throw Error(friendlyError(response, data.detail));
      }
      const answer = (data.answer || "").trim() || "Mình chưa có câu trả lời cho ảnh này.";
      bubble.classList.remove("error");
      renderAssistantText(bubble, answer);
      const workflow = data.workflow_run || null;
      if (workflow) renderWorkflowInspection(pending.lastElementChild, workflow);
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
      send.disabled = false;
      chat.scrollTop = chat.scrollHeight;
      question.focus();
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

  restoreConversation();
  checkHealth();
</script>
</body></html>"""


def chat_page() -> HTMLResponse:
    return HTMLResponse(CHAT_PAGE)


LOCAL_CHAT_PAGE = CHAT_PAGE.replace(
    "<title>Thuốc AI</title>",
    "<title>Thuốc AI - Local RAG</title>",
).replace(
    "<small>Trợ lý nhận diện và giải đáp thuốc</small>",
    "<small>Local RAG - không dùng LLM</small>",
).replace(
    'const CHAT_ENDPOINT = "/medicine-chat";',
    'const CHAT_ENDPOINT = "/local-rag-chat";',
).replace(
    "AI có thể mắc lỗi. Hãy dùng thông tin như tài liệu tham khảo.",
   "Kết quả lấy trực tiếp từ Image RAG và Text RAG local.",
)


def local_chat_page() -> HTMLResponse:
    return HTMLResponse(LOCAL_CHAT_PAGE)
