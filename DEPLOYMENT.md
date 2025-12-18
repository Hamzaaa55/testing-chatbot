# Backend Deployment Guide

## Docker Build & Run

### Build the Docker Image
```bash
cd backend
docker build -t rag-chatbot-backend:latest .
```

### Run Locally (for testing)
```bash
docker run -d \
  --name rag-chatbot \
  -p 8000:8000 \
  -e QDRANT_URL="your_qdrant_url" \
  -e QDRANT_API_KEY="your_qdrant_api_key" \
  -e QDRANT_COLLECTION_NAME="book_collection" \
  -e NVIDIA_API_KEY="your_nvidia_api_key" \
  rag-chatbot-backend:latest
```

---

## Required Environment Variables

| Variable | Required | Description | Example |
|----------|----------|-------------|---------|
| `QDRANT_URL` | ✅ Yes | Qdrant Cloud endpoint | `https://xyz.qdrant.io:6333` |
| `QDRANT_API_KEY` | ✅ Yes | Qdrant API key | `your-qdrant-api-key` |
| `QDRANT_COLLECTION_NAME` | No | Collection name (default: `book_collection`) | `my_book_collection` |
| `NVIDIA_API_KEY` | ✅ Yes | NVIDIA AI Endpoints API key | `nvapi-xxx` |
| `NVIDIA_EMBEDDING_MODEL` | No | Embedding model (default: `nvidia/llama-3.2-nemoretriever-300m-embed-v2`) | |
| `NVIDIA_LLM_MODEL` | No | LLM model (default: `meta/llama-4-maverick-17b-128e-instruct`) | |
| `CORS_ORIGINS` | No | Allowed frontend origins (default: `http://localhost:3000`) | `https://your-frontend.com` |

---

## Hosting Platforms

### Option 1: Railway.app
```bash
# Install Railway CLI
npm install -g @railway/cli

# Login and deploy
railway login
railway init
railway up
```
Set environment variables in Railway dashboard.

### Option 2: Render.com
1. Connect GitHub repo
2. Select `backend/Dockerfile`
3. Add environment variables in dashboard
4. Deploy

### Option 3: Google Cloud Run
```bash
# Build and push to GCR
gcloud builds submit --tag gcr.io/PROJECT_ID/rag-chatbot

# Deploy
gcloud run deploy rag-chatbot \
  --image gcr.io/PROJECT_ID/rag-chatbot \
  --platform managed \
  --allow-unauthenticated \
  --set-env-vars "QDRANT_URL=xxx,QDRANT_API_KEY=xxx,NVIDIA_API_KEY=xxx"
```

### Option 4: AWS App Runner / ECS
Push to ECR and deploy via App Runner or ECS Fargate.

---

## What to Change When Hosting

### 1. Update Frontend API URL

In `physical-ai-book/src/theme/Root.tsx`, change:
```tsx
// FROM (local development)
apiUrl="http://localhost:8000"

// TO (production)
apiUrl="https://your-backend-url.com"
```

### 2. Update CORS Origins

Set the `CORS_ORIGINS` environment variable to your frontend's production URL:
```bash
CORS_ORIGINS=https://your-frontend-domain.com
```

Multiple origins (comma-separated):
```bash
CORS_ORIGINS=https://frontend.com,https://www.frontend.com
```

### 3. Verify Qdrant Collection

Make sure your Qdrant collection has data ingested. You can:
- Run the ingestion script locally before deploying
- Create an admin endpoint for ingestion
- Pre-populate via Qdrant Cloud console

---

## Checklist Before Deploying

- [ ] Qdrant collection created with 2048 dimensions
- [ ] Documents ingested into Qdrant
- [ ] NVIDIA API key is valid and has credits
- [ ] Frontend URL added to CORS_ORIGINS
- [ ] Frontend updated with backend production URL
- [ ] Health check endpoint tested: `GET /health`

---

## Testing the Deployment

```bash
# Health check
curl https://your-backend-url.com/health

# Chat test
curl -X POST https://your-backend-url.com/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is this course about?", "top_k": 3}'
```
