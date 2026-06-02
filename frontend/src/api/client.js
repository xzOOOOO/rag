const API_BASE = import.meta.env.VITE_API_BASE || "";

function buildHeaders(userId, json = true) {
  const headers = {
    "X-User-ID": userId,
  };

  if (json) {
    headers["Content-Type"] = "application/json";
  }

  return headers;
}

async function parseError(response) {
  try {
    const data = await response.json();
    return data?.detail || data?.message || response.statusText;
  } catch {
    return response.statusText;
  }
}

async function request(path, options = {}, userId) {
  const response = await fetch(`${API_BASE}${path}`, options);

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  if (response.status === 204) {
    return null;
  }

  return response.json();
}

export function checkHealth() {
  return request("/health");
}

export function listSessions(userId, limit = 30) {
  return request(
    `/api/sessions?limit=${encodeURIComponent(limit)}`,
    {
      headers: buildHeaders(userId, false),
    },
    userId,
  );
}

export function deleteSession(userId, sessionId) {
  return request(
    `/api/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "DELETE",
      headers: buildHeaders(userId, false),
    },
    userId,
  );
}

export function listSessionMessages(userId, sessionId, limit = 100) {
  return request(
    `/api/sessions/${encodeURIComponent(sessionId)}/messages?limit=${encodeURIComponent(limit)}`,
    {
      headers: buildHeaders(userId, false),
    },
    userId,
  );
}

export function listDocuments(userId, limit = 50) {
  return request(
    `/api/documents?limit=${encodeURIComponent(limit)}`,
    {
      headers: buildHeaders(userId, false),
    },
    userId,
  );
}

export function askQuestion({ userId, question, sessionId }) {
  return request(
    "/api/chat",
    {
      method: "POST",
      headers: buildHeaders(userId),
      body: JSON.stringify({
        question,
        session_id: sessionId || null,
        stream: false,
      }),
    },
    userId,
  );
}

export async function askQuestionStream({ userId, question, sessionId, onEvent }) {
  const response = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: buildHeaders(userId),
    body: JSON.stringify({
      question,
      session_id: sessionId || null,
      stream: true,
    }),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  if (!response.body) {
    throw new Error("当前浏览器不支持流式响应读取");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalPayload = null;

  while (true) {
    const { done, value } = await reader.read();

    if (done) {
      break;
    }

    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop() || "";

    for (const event of events) {
      const data = event
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trim())
        .join("\n");

      if (!data) {
        continue;
      }

      if (data === "[DONE]") {
        return finalPayload;
      }

      const payload = JSON.parse(data);
      if (payload.error) {
        throw new Error(payload.error);
      }

      finalPayload = payload;
      onEvent?.(payload);
    }
  }

  return finalPayload;
}

export function uploadDocuments(userId, files) {
  const formData = new FormData();
  const endpoint = files.length > 1 ? "/api/ingest/files" : "/api/ingest/file";
  const fieldName = files.length > 1 ? "files" : "file";

  for (const file of files) {
    formData.append(fieldName, file);
  }

  return request(
    endpoint,
    {
      method: "POST",
      headers: buildHeaders(userId, false),
      body: formData,
    },
    userId,
  );
}
