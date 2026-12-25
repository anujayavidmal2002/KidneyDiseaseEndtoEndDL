# Kidney Disease Classification - End-to-End Deep Learning Pipeline

An end-to-end deep learning pipeline for kidney disease classification from CT scan images using TensorFlow, with MLflow experiment tracking and DVC for reproducible ML workflows. Features automated data ingestion, model training with transfer learning, and comprehensive evaluation in a production-ready architecture.

## Overview

An end-to-end MLOps system for kidney disease classification from CT scans. A VGG16 transfer-learning model is trained through a DVC pipeline, tracked in MLflow, served as a containerised FastAPI service on Kubernetes, and monitored for performance and input drift, with automated retraining when drift is detected.

> Research/educational project. The model is not a medical device and its output must not be used for clinical decisions.

## Features

- **Transfer learning**: CNN (VGG16 backbone, ImageNet weights) fine-tuned on CT images
- **Reproducible pipeline**: DVC stages for ingestion, base model, training, drift reference and evaluation
- **Experiment tracking and registry**: MLflow logs parameters, metrics and the model (`MLFLOW_TRACKING_URI`)
- **Inference API**: FastAPI `/predict`, `/health`, Prometheus `/metrics`
- **Containers**: Docker image for the API; Kubernetes manifests with probes, HPA-ready resources and an init container that pulls the promoted model from S3
- **GitOps delivery**: GitHub Actions builds and pushes the image to ECR and updates the manifests; ArgoCD syncs `k8s/` to the cluster
- **Infrastructure as code**: Terraform for VPC, EKS, ECR, S3, IRSA and GitHub OIDC roles
- **Monitoring**: Prometheus scrape config and alert rules (error rate, latency, model not loaded, input drift), Grafana dashboard
- **Data drift detection**: Population Stability Index (PSI) of image features against the training distribution
- **Automated retraining**: weekly drift check; the full pipeline is re-run and redeployed only when drift is detected

## Technology Stack

- **Machine Learning**: Python, TensorFlow/Keras, VGG16 transfer learning
- **Experiment Tracking**: MLflow
- **Data and pipeline versioning**: DVC
- **Serving**: FastAPI, Uvicorn, Docker
- **Orchestration and GitOps**: Kubernetes, Kustomize, ArgoCD
- **Cloud and IaC**: AWS (EKS, ECR, S3, IAM), Terraform
- **CI/CD**: GitHub Actions
- **Observability**: Prometheus, Grafana, Prometheus Operator alert rules

## Architecture

```
          ┌──────────── GitHub Actions ────────────┐
 push ──► │ test ─► build image ─► ECR             │
          │         └► commit new tag to k8s/      │
          └────────────────────────────────────────┘
                                 │  ArgoCD syncs k8s/
 weekly ─► drift-check ─► (drift?) ─► dvc repro ─► S3 models/current ─► rollout restart
                                 ▼
 client ─► Service ─► kidney-api pods (FastAPI + TF)  ◄── init container: s3 sync models/current
                         │
                         ├─ /metrics ─► Prometheus ─► alerts + Grafana
                         └─ inference_stats.jsonl ─► drift check
```

## Project Structure

```
KidneyDiseaseEndtoEndDL/
├── src/
│   └── cnnClassifier/
│       ├── components/          # Core ML components
│       ├── config/             # Configuration management
│       ├── constants/          # Project constants
│       ├── entity/            # Data classes and entities
│       ├── pipeline/          # Pipeline stages
│       └── utils/             # Utility functions
├── research/                   # Jupyter notebooks for experimentation
├── artifacts/                  # Generated artifacts and models
├── config/                    # Configuration files
├── dvc.yaml                   # DVC pipeline definition
└── params.yaml               # Model parameters
```

## Pipeline Stages

### 1. Data Ingestion
- Downloads and extracts CT scan image datasets
- Organizes data into proper directory structure
- Validates data integrity

### 2. Base Model Preparation  
- Configures pre-trained CNN models
- Sets up transfer learning architecture
- Prepares model for fine-tuning

### 3. Model Training
- Implements data augmentation techniques
- Fine-tunes pre-trained models on kidney disease data
- Saves trained model artifacts

### 4. Model Evaluation
- Evaluates model performance on validation data
- Logs metrics and parameters to MLflow
- Generates comprehensive evaluation reports

## Getting Started

### Prerequisites
- Python 3.8+
- Git
- DVC

### Installation

1. Clone the repository:
```bash
git clone https://github.com/anujayavidmal2002/KidneyDiseaseEndtoEndDL.git
cd KidneyDiseaseEndtoEndDL
```

2. Create and activate virtual environment:
```bash
python -m venv kidney
kidney\Scripts\activate  # On Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure MLflow tracking (optional):
```bash
# Set your DagHub credentials
export MLFLOW_TRACKING_URI="https://dagshub.com/your-username/KidneyDiseaseEndtoEndDL.mlflow"
export MLFLOW_TRACKING_USERNAME="your-username"  
export MLFLOW_TRACKING_PASSWORD="your-token"
```

### Running the Pipeline

Execute the complete pipeline using DVC:
```bash
dvc repro
```

Or run individual stages:
```bash
python src/cnnClassifier/pipeline/stage_01_data_ingestion.py
python src/cnnClassifier/pipeline/stage_02_prepare_base_model.py
python src/cnnClassifier/pipeline/stage_03_model_training.py
python -m cnnClassifier.monitoring.drift build-reference --data artifacts/data_ingestion/kidney-ct-scan-image --out artifacts/monitoring/reference_stats.json
python src/cnnClassifier/pipeline/stage_04_model_evaluation.py
```

### Running the API locally

```bash
pip install -r requirements-serving.txt
uvicorn cnnClassifier.serving.app:create_app --factory --port 8000
curl -F "file=@sample.png" http://localhost:8000/predict
```

Environment variables: `MODEL_PATH`, `CLASS_INDICES_PATH`, `REFERENCE_STATS_PATH`, `INFERENCE_LOG_PATH` (optional, enables the drift log).

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Configuration

The project uses YAML-based configuration management:

- `config/config.yaml`: Main configuration file
- `params.yaml`: Model hyperparameters and training settings
- `dvc.yaml`: Pipeline stage definitions

## Experiment Tracking

Experiments are tracked with MLflow. Set `MLFLOW_TRACKING_URI` to a server (DagHub or self-hosted); it defaults to a local `./mlruns` store. The evaluation stage logs:
- Model parameters and hyperparameters
- Loss and accuracy
- The trained model (registered as `VGG16Model` when using a database-backed tracking server)

## Deployment

1. **Infrastructure**: `cd terraform && terraform init && terraform apply -var artifacts_bucket_name=<unique-name>`, then note the outputs (`ecr_repository_url`, `irsa_role_arn`, `github_ci_role_arn`).
2. **Manifests**: replace the `REPLACE-*` placeholders in `k8s/` (account, region, bucket, IRSA role ARN).
3. **GitHub**: set repository variables `AWS_ROLE_ARN`, `AWS_REGION`, `ARTIFACTS_BUCKET`, `CLUSTER_NAME`, and secrets for MLflow if used.
4. **ArgoCD**: install ArgoCD in the cluster, then `kubectl apply -n argocd -f argocd/application.yaml`.
5. **Monitoring**: install `kube-prometheus-stack`; the ServiceMonitor, alert rules and Grafana dashboard are part of `k8s/`.
6. **Push to `main`**: CI tests, builds and pushes the image, and ArgoCD rolls it out.

### Retraining

`.github/workflows/retrain.yml` runs every Monday (and on demand). It rebuilds the drift reference, checks PSI between the training data and the API's inference log, and only if drift is detected it reruns the full pipeline, uploads the new artifacts to `s3://<bucket>/models/current/` and restarts the API.

## Known gaps

- The log-shipper sidecar uploads the inference log every 5 minutes, so records from the last window before a pod is terminated can be lost.
- Promotion is gated on accuracy only: a candidate is promoted if it is within 0.01 of the served model. Latency and calibration are not compared.
- The Terraform, Kubernetes and workflow files were written without a live cluster. They have been syntax-checked (YAML and HCL parsing), not built, validated with `terraform validate` or `kustomize build`, or applied.

## Model Performance

The model uses transfer learning with pre-trained CNN architectures to achieve optimal performance on kidney disease classification tasks. Detailed performance metrics are available in the MLflow tracking interface.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Medical imaging datasets used for training
- TensorFlow and Keras communities
- MLflow and DVC development
