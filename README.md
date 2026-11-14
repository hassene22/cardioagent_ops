# CardioAgent-Ops 🫀
Plateforme Micro-Services Conteneurisée (Docker), MLOps, LLM Fine-Tuning, RAG & Multi-Agents IA pour l'Analyse Cardio-Acoustique.

## Démarrage Rapide

```bash
# 1. Cloner le dépôt
git clone <votre-depot>
cd cardioagent-ops

# 2. Lancer les 6 micro-services avec Docker Compose
docker compose up --build
```

## Accès aux Services
- **API Gateway**: http://localhost:8000/docs
- **MLflow Tracking**: http://localhost:5000
- **Vector DB (Qdrant)**: http://localhost:6333/dashboard
- **Ollama LLM Server**: http://localhost:11434
