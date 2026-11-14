# CardioAgent-Ops: Rapport Technique & Architecture MLOps
**Auteurs:** Équipe CardioAgent-Ops (ENSIT - 3G Math)
**Enseignant:** Dr. Mehrez Boulares

## 1. Synthèse du Projet
CardioAgent-Ops est une plateforme micro-services conteneurisée (Docker Compose, 6 conteneurs) d'aide à la décision clinique pour l'analyse phonocardiographique (PCG).

## 2. Découpage des 6 Micro-Services
1. **llm-server**: Serveur Ollama hébergeant les modèles quantifiés (Qwen-2.5-7B, Llama-3.1-8B).
2. **vector-db**: Instance Qdrant stockant les embeddings des recommandations cliniques de l'ESC.
3. **audio-engine**: Inférence ONNX Runtime & Librosa pour la détection S1/S2 et classification audio.
4. **agent-orchestrator**: Graphe LangGraph reliant l'Analyste, le Cardiologue RAG et l'Auditeur Médical.
5. **api-gateway**: Passerelle FastAPI exposant `/analyze_pcg` avec streaming SSE.
6. **mlflow-server**: Serveur de suivi des métriques MLOps et Model Registry.

## 3. Benchmark MLOps des 5 Algorithmes
| Modèle | Précision | Rappel (Patho) | F1-Score | Latence (ms) |
|---|---|---|---|---|
| Decision Tree (MFCC) | 78.2% | 77.0% | 77.5% | 2ms |
| SVM (RBF Kernel) | 84.7% | 85.3% | 84.9% | 6ms |
| CNN Custom 2D (Mel) | 89.4% | 90.2% | 89.7% | 18ms |
| ResNet18 Transfer Learning | 92.1% | 93.4% | 92.6% | 29ms |
| **Transformer-CNN (AST / Conformer)** | **94.6%** | **96.8%** | **95.2%** | **38ms** |

*Modèle sélectionné pour l'export ONNX: Transformer-CNN (AST / Conformer) car il maximise le Rappel sur la classe pathologique (96.8%).*
