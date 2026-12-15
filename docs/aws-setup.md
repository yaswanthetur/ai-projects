# AWS and Amazon Bedrock setup

Every project runs offline for tests (`LLM_PROVIDER=fake`, `EMBEDDINGS_PROVIDER=hashing`). To get real
answers and evaluation numbers you need an AWS account with Bedrock model access.

## 1. Enable model access

In the AWS console, open **Amazon Bedrock → Model access** in your region (default `us-east-1`) and enable:

| Purpose | Model ID used by default |
|---|---|
| Chat / reasoning | `us.anthropic.claude-3-5-haiku-20241022-v1:0` (cross-region inference profile) |
| Embeddings | `amazon.titan-embed-text-v2:0` |
| Reranking (optional, project 02) | `cohere.rerank-v3-5:0` |

Any newer Claude model works. Set `BEDROCK_CHAT_MODEL` to its model or inference-profile ID.

## 2. Credentials

Install the [AWS CLI](https://aws.amazon.com/cli/) and run `aws configure` (or `aws sso login`). The SDK picks
up credentials automatically. The identity needs:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel", "bedrock:Rerank", "bedrock:ApplyGuardrail"],
      "Resource": "*"
    }
  ]
}
```

Project 05 deploys infrastructure with Terraform, which additionally needs permissions for S3, DynamoDB,
Lambda, IAM, API Gateway, and CloudWatch Logs.

## 3. Environment

Copy `.env.example` to `.env` (or export the variables) and set your region and model IDs:

```powershell
$env:AWS_REGION = "us-east-1"
$env:LLM_PROVIDER = "bedrock"
$env:EMBEDDINGS_PROVIDER = "bedrock"
```

## 4. Cost

Everything is pay-per-request with no idle cost (no OpenSearch clusters or provisioned capacity).
Running every evaluation in this repo once with Claude 3.5 Haiku uses roughly a few hundred thousand
tokens, which costs well under a few US dollars at current on-demand prices. Run
`terraform destroy` when you are done with project 05.
