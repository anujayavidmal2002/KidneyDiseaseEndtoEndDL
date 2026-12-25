output "cluster_name" {
  value = module.eks.cluster_name
}

output "kubeconfig_command" {
  description = "Run this to point kubectl at the new cluster"
  value       = "aws eks update-kubeconfig --region ${var.region} --name ${module.eks.cluster_name}"
}

output "ecr_repository_url" {
  value = aws_ecr_repository.kidney_api.repository_url
}

output "artifacts_bucket" {
  value = aws_s3_bucket.artifacts.bucket
}

output "irsa_role_arn" {
  description = "Put this into k8s/serviceaccount.yaml"
  value       = aws_iam_role.kidney_api.arn
}

output "github_ci_role_arn" {
  description = "Store this as the AWS_ROLE_ARN repository variable in GitHub"
  value       = aws_iam_role.github_ci.arn
}
