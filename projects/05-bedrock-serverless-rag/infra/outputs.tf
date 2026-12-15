output "api_url" {
  description = "POST questions to <api_url>/ask"
  value       = aws_apigatewayv2_stage.default.invoke_url
}

output "bucket_name" {
  description = "Upload .md/.txt files under docs/ to ingest them."
  value       = aws_s3_bucket.docs.bucket
}

output "api_key" {
  description = "Send as the x-api-key header. Read with: terraform output -raw api_key"
  value       = random_password.api_key.result
  sensitive   = true
}
