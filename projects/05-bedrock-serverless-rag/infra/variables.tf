variable "project_name" {
  description = "Prefix for all resource names."
  type        = string
  default     = "serverless-rag"
}

variable "aws_region" {
  description = "Region with Bedrock access to the chosen models."
  type        = string
  default     = "us-east-1"
}

variable "chat_model_id" {
  description = "Bedrock model or cross-region inference profile ID used for answers."
  type        = string
  default     = "us.anthropic.claude-3-5-haiku-20241022-v1:0"
}

variable "embed_model_id" {
  description = "Bedrock embedding model ID."
  type        = string
  default     = "amazon.titan-embed-text-v2:0"
}

variable "top_k" {
  description = "Number of chunks passed to the model."
  type        = number
  default     = 4
}

variable "log_retention_days" {
  type    = number
  default = 14
}

variable "throttle_rate_limit" {
  description = "Steady-state requests per second allowed by API Gateway (protects your Bedrock bill)."
  type        = number
  default     = 5
}

variable "throttle_burst_limit" {
  type    = number
  default = 10
}
