# RAG Studio Frontend

Vue 3 + Vite 前端界面，默认代理到本地 FastAPI 服务 `http://localhost:8000`。

## 启动

```bash
cd frontend
npm install
npm run dev
```

访问 `http://localhost:5173`。

## 接口

- `GET /health`
- `GET /api/sessions`
- `GET /api/sessions/{session_id}/messages`
- `DELETE /api/sessions/{session_id}`
- `GET /api/documents`
- `POST /api/chat`
- `POST /api/chat/stream`
- `POST /api/ingest/file`
- `POST /api/ingest/files`

业务接口都会携带 `X-User-ID` 请求头，界面左侧可以切换用户 ID。
