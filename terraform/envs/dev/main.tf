# dev environment: wires the modules together. Used from class 2 (VM only)
# through class 5-6 (add GKE) and class 8 (integrator case).
#
# No project id, credentials or other secrets are hardcoded here: they come
# from variables, which in CI are populated from repository variables /
# Workload Identity Federation (see .github/workflows/deploy.yml).

terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  # Class 2 (no image yet): nginx on 80. From class 3: the container on app_port.
  app_port    = var.servicio_patron_image == "" ? 80 : var.app_port
  name_prefix = "tpfinal-petroleo-dev"
}

module "network" {
  source = "../../modules/network"

  name_prefix = local.name_prefix
  region      = var.region
  app_port    = local.app_port

  app_source_ranges  = var.app_source_ranges
  enable_vm_firewall = var.enable_vm
}

# The registry is created by ONE env only (enable_artifact_registry): both
# envs live in the same project and region, so creating it twice fails with
# "409 already exists". The other env just uses its URL.
module "artifact_registry" {
  source = "../../modules/artifact-registry"
  count  = var.enable_artifact_registry ? 1 : 0

  project_id    = var.project_id
  region        = var.region
  repository_id = "tpfinal-petroleo"
}

module "vm" {
  source = "../../modules/vm"
  count  = var.enable_vm ? 1 : 0

  name            = "${local.name_prefix}-vm"
  zone            = var.zone
  environment     = "dev"
  subnetwork_id   = module.network.subnetwork_id
  container_image = var.servicio_patron_image
  app_port        = local.app_port
  spot            = var.spot
  nginx_title     = var.nginx_title
}

# GKE is optional in dev: classes 1-4 only need the VM. Toggle it on once
# you reach class 5.
module "gke" {
  source = "../../modules/gke"
  count  = var.enable_gke ? 1 : 0

  name           = "${local.name_prefix}-gke"
  zone           = var.zone
  environment    = "dev"
  network_id     = module.network.network_id
  subnetwork_id  = module.network.subnetwork_id
  machine_type   = "e2-standard-2"
  node_count     = 2
  min_node_count = 2
  max_node_count       = 2
  node_service_account = google_service_account.gke_nodes.email
  workload_pool        = "${var.project_id}.svc.id.goog"

  depends_on = [
    google_project_iam_member.gke_nodes,
    google_artifact_registry_repository_iam_member.gke_reader
  ]
}

locals {
  artifact_registry_url = "${var.region}-docker.pkg.dev/${var.project_id}/tpfinal-petroleo"
}

resource "google_storage_bucket" "modelos" {
  name                        = "${var.project_id}-tpfinal-modelos"
  project                     = var.project_id
  location                    = var.region
  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = false
}

resource "google_service_account" "gke_nodes" {
  project      = var.project_id
  account_id   = "tpfinal-gke-nodes"
  display_name = "Nodos GKE - Trabajo Final"
}

resource "google_project_iam_member" "gke_nodes" {
  project = var.project_id
  role    = "roles/container.defaultNodeServiceAccount"
  member  = "serviceAccount:${google_service_account.gke_nodes.email}"
}

resource "google_artifact_registry_repository_iam_member" "gke_reader" {
  project    = var.project_id
  location   = var.region
  repository = "tpfinal-petroleo"
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.gke_nodes.email}"

  depends_on = [module.artifact_registry]
}

data "google_project" "current" {
  project_id = var.project_id
}

locals {
  workload_identity_base = "principal://iam.googleapis.com/projects/${data.google_project.current.number}/locations/global/workloadIdentityPools/${var.project_id}.svc.id.goog/subject/ns/tpfinal-petroleo/sa"
}

resource "google_storage_bucket_iam_member" "api_reader" {
  bucket = google_storage_bucket.modelos.name
  role   = "roles/storage.objectViewer"
  member = "${local.workload_identity_base}/api"

  depends_on = [module.gke]
}

resource "google_storage_bucket_iam_member" "trainer_reader" {
  bucket = google_storage_bucket.modelos.name
  role   = "roles/storage.objectViewer"
  member = "${local.workload_identity_base}/trainer"

  depends_on = [module.gke]
}

resource "google_storage_bucket_iam_member" "trainer_writer" {
  bucket = google_storage_bucket.modelos.name
  role   = "roles/storage.objectCreator"
  member = "${local.workload_identity_base}/trainer"

  depends_on = [module.gke]
}
