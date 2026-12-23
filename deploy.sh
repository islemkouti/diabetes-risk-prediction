#!/bin/bash
# Deploys the app to Google Cloud Run. Run it in Cloud Shell: bash deploy.sh
set -e
cd "$(dirname "$0")"
PROJECT=$(gcloud config get-value project 2>/dev/null)
if [ -z "$PROJECT" ] || [ "$PROJECT" = "(unset)" ]; then
  gcloud projects list
  read -r -p "Paste the PROJECT_ID shown above: " PROJECT
  gcloud config set project "$PROJECT"
fi
echo "Project: $PROJECT"
echo "1/3 Turning on the services..."
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com compute.googleapis.com
echo "2/3 Giving the build permission..."
NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
for i in 1 2 3 4 5 6; do
  if gcloud projects add-iam-policy-binding "$PROJECT" \
      --member="serviceAccount:${NUMBER}-compute@developer.gserviceaccount.com" \
      --role=roles/run.builder --condition=None >/dev/null; then break; fi
  if [ "$i" = 6 ]; then echo "Could not give the permission. Send a screenshot."; exit 1; fi
  sleep 15
done
sleep 60
echo "3/3 Building and deploying (several minutes)..."
gcloud run deploy diabetes-app --source . --region europe-west1 \
  --memory 2Gi --cpu 1 --min-instances 0 --max-instances 1 \
  --timeout 3600 --allow-unauthenticated --quiet
echo "DONE. Your link:"
gcloud run services describe diabetes-app --region europe-west1 --format='value(status.url)'
