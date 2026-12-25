variable "region" {
  description = "AWS region for all resources"
  type        = string
  default     = "ap-south-1"
}

variable "project" {
  description = "Project name, used as a prefix and tag"
  type        = string
  default     = "kidney-mlops"
}

variable "cluster_version" {
  description = "EKS Kubernetes version"
  type        = string
  default     = "1.29"
}

variable "vpc_cidr" {
  description = "CIDR block for the VPC"
  type        = string
  default     = "10.20.0.0/16"
}

variable "artifacts_bucket_name" {
  description = "Globally unique S3 bucket for DVC data, model artifacts and the served model prefix"
  type        = string
}

variable "github_repository" {
  description = "GitHub repository allowed to deploy via OIDC, in owner/name form"
  type        = string
  default     = "anujayavidmal2002/KidneyDiseaseEndtoEndDL"
}

variable "github_branch" {
  description = "Branch whose workflows may assume the CI role"
  type        = string
  default     = "main"
}
