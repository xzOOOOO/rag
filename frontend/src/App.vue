<script setup>
import { computed, nextTick, onMounted, ref, watch } from "vue";
import {
  Activity,
  Bot,
  Brain,
  CheckCircle2,
  ChevronRight,
  Clock,
  Database,
  FileText,
  Layers,
  LoaderCircle,
  MessageSquare,
  Plus,
  RefreshCw,
  Send,
  Sparkles,
  Trash2,
  UploadCloud,
  UserRound,
  Wifi,
  WifiOff,
  X,
} from "lucide-vue-next";
import {
  askQuestion,
  askQuestionStream,
  checkHealth,
  deleteSession,
  listDocuments,
  listSessionMessages,
  listSessions,
  uploadDocuments,
} from "./api/client";

const STORAGE_KEY = "rag-studio:user-id";
const DEFAULT_PROMPTS = [
  "总结已入库文档的核心观点",
  "列出文档中最值得关注的风险点",
  "帮我把相关内容整理成三点结论",
];

const userId = ref(localStorage.getItem(STORAGE_KEY) || "default");
const sessions = ref([]);
const activeSessionId = ref("");
const messages = ref([]);
const question = ref("");
const health = ref({ state: "checking", version: "-" });
const loadingSessions = ref(false);
const sending = ref(false);
const useStream = ref(true);
const lastTrace = ref(null);
const selectedFiles = ref([]);
const documents = ref([]);
const uploadLog = ref([]);
const uploading = ref(false);
const loadingDocuments = ref(false);
const loadingMessages = ref(false);
const dragging = ref(false);
const errorMessage = ref("");
const chatScroll = ref(null);
const fileInput = ref(null);

const activeSession = computed(() =>
  sessions.value.find((session) => session.session_id === activeSessionId.value),
);

const healthLabel = computed(() => {
  if (health.value.state === "online") return "在线";
  if (health.value.state === "offline") return "离线";
  return "检测中";
});

const traceSpans = computed(() => lastTrace.value?.spans || []);
const traceTotal = computed(() => lastTrace.value?.total_duration_ms || 0);
const traceMaxDuration = computed(() =>
  Math.max(...traceSpans.value.map((span) => Number(span.duration_ms) || 0), 1),
);

const currentMode = computed(() => (useStream.value ? "SSE" : "JSON"));
const canSend = computed(() => question.value.trim().length > 0 && !sending.value);
const hasFiles = computed(() => selectedFiles.value.length > 0);
const documentCount = computed(() => documents.value.length);

watch(userId, (value) => {
  localStorage.setItem(STORAGE_KEY, value || "default");
  startNewChat();
  refreshSessions();
  refreshDocuments();
});

async function refreshHealth() {
  health.value = { ...health.value, state: "checking" };
  try {
    const result = await checkHealth();
    health.value = {
      state: "online",
      version: result?.version || "1.0.0",
    };
  } catch {
    health.value = {
      state: "offline",
      version: "-",
    };
  }
}

async function refreshSessions({ showError = false } = {}) {
  if (!userId.value.trim()) return;

  loadingSessions.value = true;
  try {
    sessions.value = await listSessions(userId.value.trim());
  } catch (error) {
    sessions.value = [];
    if (showError) {
      errorMessage.value = `会话加载失败：${error.message}`;
    }
  } finally {
    loadingSessions.value = false;
  }
}

async function refreshDocuments({ showError = false } = {}) {
  if (!userId.value.trim()) return;

  loadingDocuments.value = true;
  try {
    documents.value = await listDocuments(userId.value.trim());
  } catch (error) {
    documents.value = [];
    if (showError) {
      errorMessage.value = `文档加载失败：${error.message}`;
    }
  } finally {
    loadingDocuments.value = false;
  }
}

function mapHistoryMessage(message) {
  const metadata = message.metadata || {};
  const isAssistant = message.role === "assistant";

  return {
    id: message.message_id,
    role: message.role,
    content: message.content,
    timestamp: message.timestamp,
    metadata,
    meta: isAssistant ? (metadata.is_chitchat ? "闲聊响应" : "RAG 响应") : "",
  };
}

function restoreTraceFromMessages(historyMessages) {
  const lastAssistantWithTrace = [...historyMessages]
    .reverse()
    .find((message) => message.role === "assistant" && message.metadata?.trace);

  lastTrace.value = lastAssistantWithTrace?.metadata?.trace || null;
}

async function loadSessionMessages(sessionId) {
  loadingMessages.value = true;
  try {
    const historyMessages = await listSessionMessages(userId.value.trim(), sessionId);
    messages.value = historyMessages.map(mapHistoryMessage);
    restoreTraceFromMessages(messages.value);
    scrollChatToBottom();
  } catch (error) {
    messages.value = [];
    lastTrace.value = null;
    errorMessage.value = `对话记录加载失败：${error.message}`;
  } finally {
    loadingMessages.value = false;
  }
}

function startNewChat() {
  activeSessionId.value = "";
  messages.value = [];
  lastTrace.value = null;
  question.value = "";
}

async function selectSession(session) {
  activeSessionId.value = session.session_id;
  messages.value = [];
  lastTrace.value = null;
  await loadSessionMessages(session.session_id);
}

async function removeSession(sessionId) {
  try {
    await deleteSession(userId.value.trim(), sessionId);
    if (activeSessionId.value === sessionId) {
      startNewChat();
    }
    await refreshSessions();
  } catch (error) {
    errorMessage.value = `删除失败：${error.message}`;
  }
}

async function scrollChatToBottom() {
  await nextTick();
  if (chatScroll.value) {
    chatScroll.value.scrollTop = chatScroll.value.scrollHeight;
  }
}

function addMessage(role, content, extra = {}) {
  const message = {
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    role,
    content,
    ...extra,
  };
  messages.value.push(message);
  scrollChatToBottom();
  return message;
}

async function sendQuestion(text = question.value) {
  const prompt = text.trim();
  if (!prompt || sending.value) return;

  errorMessage.value = "";
  sending.value = true;
  question.value = "";

  addMessage("user", prompt);
  const assistantMessage = addMessage("assistant", "", {
    loading: true,
    meta: "正在检索知识库",
  });

  try {
    const payload = useStream.value
      ? await askQuestionStream({
          userId: userId.value.trim(),
          question: prompt,
          sessionId: activeSessionId.value,
          onEvent: (event) => {
            assistantMessage.content = event.answer || "";
            assistantMessage.meta = event.is_chitchat ? "闲聊响应" : "RAG 响应";
            scrollChatToBottom();
          },
        })
      : await askQuestion({
          userId: userId.value.trim(),
          question: prompt,
          sessionId: activeSessionId.value,
        });

    assistantMessage.content = payload?.answer || "没有返回内容";
    assistantMessage.loading = false;
    assistantMessage.meta = payload?.is_chitchat ? "闲聊响应" : "RAG 响应";
    activeSessionId.value = payload?.session_id || activeSessionId.value;
    lastTrace.value = payload?.trace || null;
    await refreshSessions();
  } catch (error) {
    assistantMessage.content = `请求失败：${error.message}`;
    assistantMessage.loading = false;
    assistantMessage.failed = true;
    errorMessage.value = error.message;
  } finally {
    sending.value = false;
    scrollChatToBottom();
  }
}

function handleComposerKeydown(event) {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    sendQuestion();
  }
}

function chooseFiles() {
  fileInput.value?.click();
}

function setFiles(fileList) {
  selectedFiles.value = Array.from(fileList || []);
}

function clearFiles() {
  selectedFiles.value = [];
  if (fileInput.value) {
    fileInput.value.value = "";
  }
}

function removeSelectedFile(index) {
  selectedFiles.value.splice(index, 1);
}

async function submitUpload() {
  if (!hasFiles.value || uploading.value) return;

  uploading.value = true;
  errorMessage.value = "";

  const files = [...selectedFiles.value];
  try {
    const result = await uploadDocuments(userId.value.trim(), files);
    uploadLog.value.unshift({
      id: `${Date.now()}`,
      status: result.status,
      message: result.message,
      stats: result.stats,
      count: files.length,
    });
    clearFiles();
    await refreshDocuments({ showError: true });
  } catch (error) {
    uploadLog.value.unshift({
      id: `${Date.now()}`,
      status: "error",
      message: error.message,
      stats: null,
      count: files.length,
    });
    errorMessage.value = `入库失败：${error.message}`;
  } finally {
    uploading.value = false;
  }
}

function onDrop(event) {
  dragging.value = false;
  setFiles(event.dataTransfer.files);
}

function formatDate(value) {
  if (!value) return "-";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(value));
}

function formatDuration(value) {
  const duration = Number(value) || 0;
  if (duration >= 1000) {
    return `${(duration / 1000).toFixed(2)}s`;
  }
  return `${duration.toFixed(0)}ms`;
}

function statText(stats) {
  if (!stats) return "无统计";
  return Object.entries(stats)
    .map(([key, value]) => `${key}: ${value}`)
    .join(" / ");
}

onMounted(() => {
  refreshHealth();
  refreshSessions();
  refreshDocuments();
});
</script>

<template>
  <div class="app-shell">
    <aside class="side-panel">
      <header class="brand">
        <div class="brand-mark">
          <Sparkles :size="22" />
        </div>
        <div>
          <p class="eyebrow">Knowledge Console</p>
          <h1>RAG Studio</h1>
        </div>
      </header>

      <section class="user-panel">
        <label for="user-id">用户 ID</label>
        <div class="input-with-icon">
          <UserRound :size="18" />
          <input id="user-id" v-model="userId" type="text" spellcheck="false" />
        </div>
      </section>

      <section class="status-strip" :class="health.state">
        <component :is="health.state === 'online' ? Wifi : health.state === 'offline' ? WifiOff : LoaderCircle" :size="18" />
        <span>{{ healthLabel }}</span>
        <small>v{{ health.version }}</small>
        <button class="icon-button" type="button" title="刷新状态" @click="refreshHealth">
          <RefreshCw :size="16" />
        </button>
      </section>

      <div class="section-heading">
        <span>会话</span>
        <button class="icon-button solid" type="button" title="新建会话" @click="startNewChat">
          <Plus :size="17" />
        </button>
      </div>

      <div class="session-list">
        <button
          v-for="session in sessions"
          :key="session.session_id"
          class="session-item"
          :class="{ active: session.session_id === activeSessionId }"
          type="button"
          @click="selectSession(session)"
        >
          <MessageSquare :size="17" />
          <span>
            <strong>{{ session.title }}</strong>
            <small>{{ formatDate(session.updated_at) }}</small>
          </span>
          <ChevronRight :size="16" />
        </button>

        <div v-if="!loadingSessions && sessions.length === 0" class="empty-list">
          <Bot :size="20" />
          <span>暂无会话</span>
        </div>

        <div v-if="loadingSessions" class="empty-list loading">
          <LoaderCircle :size="20" />
          <span>加载中</span>
        </div>
      </div>
    </aside>

    <main class="workspace">
      <header class="workspace-header">
        <div>
          <p class="eyebrow">Ask with Retrieval</p>
          <h2>{{ activeSession?.title || "新会话" }}</h2>
        </div>

        <div class="header-actions">
          <button class="mode-toggle" :class="{ active: useStream }" type="button" @click="useStream = !useStream">
            <Activity :size="17" />
            {{ currentMode }}
          </button>
          <button
            v-if="activeSessionId"
            class="icon-button danger"
            type="button"
            title="删除当前会话"
            @click="removeSession(activeSessionId)"
          >
            <Trash2 :size="17" />
          </button>
        </div>
      </header>

      <section class="metric-row">
        <div class="metric-tile">
          <Database :size="18" />
          <span>
            <small>会话数</small>
            <strong>{{ sessions.length }}</strong>
          </span>
        </div>
        <div class="metric-tile accent">
          <Clock :size="18" />
          <span>
            <small>最近耗时</small>
            <strong>{{ traceTotal ? formatDuration(traceTotal) : "-" }}</strong>
          </span>
        </div>
        <div class="metric-tile warm">
          <Brain :size="18" />
          <span>
            <small>响应模式</small>
            <strong>{{ currentMode }}</strong>
          </span>
        </div>
      </section>

      <section ref="chatScroll" class="chat-panel">
        <div v-if="loadingMessages" class="empty-chat compact">
          <LoaderCircle :size="24" class="spin" />
          <h3>正在加载对话记录</h3>
        </div>

        <div v-else-if="messages.length === 0" class="empty-chat">
          <div class="empty-visual">
            <div class="node main"><Brain :size="24" /></div>
            <div class="node one"><FileText :size="18" /></div>
            <div class="node two"><Layers :size="18" /></div>
            <div class="node three"><Bot :size="18" /></div>
          </div>
          <h3>把问题交给知识库</h3>
          <p>上传资料后，从这里开始提问。</p>
          <div class="prompt-row">
            <button v-for="prompt in DEFAULT_PROMPTS" :key="prompt" type="button" @click="sendQuestion(prompt)">
              {{ prompt }}
            </button>
          </div>
        </div>

        <article v-for="message in messages" :key="message.id" class="message" :class="[message.role, { failed: message.failed }]">
          <div class="message-avatar">
            <component :is="message.role === 'user' ? UserRound : Bot" :size="18" />
          </div>
          <div class="message-bubble">
            <div v-if="message.loading && !message.content" class="typing">
              <span></span>
              <span></span>
              <span></span>
            </div>
            <p v-else>{{ message.content }}</p>
            <small v-if="message.meta">{{ message.meta }}</small>
          </div>
        </article>
      </section>

      <footer class="composer">
        <textarea
          v-model="question"
          rows="2"
          placeholder="输入你的问题，Ctrl + Enter 发送"
          @keydown="handleComposerKeydown"
        ></textarea>
        <button class="send-button" type="button" :disabled="!canSend" @click="sendQuestion()">
          <LoaderCircle v-if="sending" :size="18" class="spin" />
          <Send v-else :size="18" />
          发送
        </button>
      </footer>
    </main>

    <aside class="insight-panel">
      <section class="upload-panel">
        <div class="panel-heading">
          <div>
            <p class="eyebrow">Ingestion</p>
            <h2>文档入库</h2>
          </div>
          <UploadCloud :size="22" />
        </div>

        <div
          class="dropzone"
          :class="{ dragging }"
          @click="chooseFiles"
          @dragover.prevent="dragging = true"
          @dragleave.prevent="dragging = false"
          @drop.prevent="onDrop"
        >
          <input
            ref="fileInput"
            type="file"
            multiple
            accept=".txt,.pdf,.docx,.md,.markdown"
            @change="setFiles($event.target.files)"
          />
          <UploadCloud :size="26" />
          <strong>拖放文件或点击选择</strong>
          <span>TXT / PDF / DOCX / Markdown</span>
        </div>

        <div v-if="hasFiles" class="file-list">
          <div v-for="(file, index) in selectedFiles" :key="`${file.name}-${file.size}`" class="file-row">
            <FileText :size="17" />
            <span>{{ file.name }}</span>
            <button class="icon-button" type="button" title="移除文件" @click="removeSelectedFile(index)">
              <X :size="15" />
            </button>
          </div>
        </div>

        <button class="upload-button" type="button" :disabled="!hasFiles || uploading" @click="submitUpload">
          <LoaderCircle v-if="uploading" :size="18" class="spin" />
          <CheckCircle2 v-else :size="18" />
          入库
        </button>

        <div v-if="uploadLog.length" class="upload-log">
          <div v-for="item in uploadLog.slice(0, 3)" :key="item.id" class="log-item" :class="item.status">
            <strong>{{ item.message }}</strong>
            <small>{{ item.count }} 个文件 · {{ statText(item.stats) }}</small>
          </div>
        </div>

        <div class="documents-head">
          <span>已入库文档</span>
          <button class="icon-button" type="button" title="刷新文档" @click="refreshDocuments({ showError: true })">
            <RefreshCw :size="15" :class="{ spin: loadingDocuments }" />
          </button>
        </div>

        <div v-if="loadingDocuments" class="documents-empty">
          <LoaderCircle :size="18" class="spin" />
          <span>加载中</span>
        </div>

        <div v-else-if="documents.length" class="document-list">
          <div v-for="document in documents" :key="document.document_id" class="document-row">
            <FileText :size="17" />
            <span>
              <strong>{{ document.filename }}</strong>
              <small>{{ document.chunk_count }} 个父级块 · {{ formatDate(document.updated_at) }}</small>
            </span>
          </div>
        </div>

        <div v-else class="documents-empty">
          <FileText :size="18" />
          <span>暂无入库文档</span>
        </div>
      </section>

      <section class="trace-panel">
        <div class="panel-heading">
          <div>
            <p class="eyebrow">Trace</p>
            <h2>调用链路</h2>
          </div>
          <Activity :size="22" />
        </div>

        <div v-if="lastTrace" class="trace-summary">
          <div>
            <small>Request ID</small>
            <strong>{{ lastTrace.request_id || "-" }}</strong>
          </div>
          <div>
            <small>Total</small>
            <strong>{{ formatDuration(traceTotal) }}</strong>
          </div>
        </div>

        <div v-if="traceSpans.length" class="trace-list">
          <div v-for="span in traceSpans" :key="`${span.name}-${span.duration_ms}`" class="trace-row">
            <div class="trace-row-head">
              <span>{{ span.name }}</span>
              <strong>{{ formatDuration(span.duration_ms) }}</strong>
            </div>
            <div class="bar">
              <i :style="{ width: `${Math.max((span.duration_ms / traceMaxDuration) * 100, 6)}%` }"></i>
            </div>
          </div>
        </div>

        <div v-else class="trace-empty">
          <Activity :size="20" />
          <span>暂无调用记录</span>
        </div>
      </section>

      <section class="pipeline-panel">
        <div class="pipeline-title">
          <Layers :size="18" />
          <strong>RAG Pipeline</strong>
        </div>
        <div class="pipeline-map">
          <span>Chunk</span>
          <i></i>
          <span>Hybrid</span>
          <i></i>
          <span>Rerank</span>
          <i></i>
          <span>Answer</span>
        </div>
      </section>
    </aside>

    <div v-if="errorMessage" class="toast">
      <span>{{ errorMessage }}</span>
      <button class="icon-button" type="button" title="关闭" @click="errorMessage = ''">
        <X :size="15" />
      </button>
    </div>
  </div>
</template>
